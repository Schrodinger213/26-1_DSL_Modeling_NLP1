# ft_arxiv.py  —  Arxiv 논문 데이터 SOP 학습 → best_models/ 저장

import random, os, json, itertools, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from datetime import datetime
from scipy.stats import kendalltau
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)


# ── NLTK ──────────────────────────────────────────────────────
import nltk
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')
from nltk.tokenize import sent_tokenize


# ── 데이터 로드 ────────────────────────────────────────────────
file_path   = 'arxiv-metadata-oai-snapshot.json'
cutoff_date = datetime(2016, 5, 25)
papers_data = []

with open(file_path, 'r', encoding='utf-8') as f:
    for line in f:
        doc        = json.loads(line)
        paper_date = datetime.strptime(doc.get('update_date'), '%Y-%m-%d')
        if paper_date <= cutoff_date:
            papers_data.append(doc['abstract'].strip().replace('\n', ' '))

print(f'총 {len(papers_data)}개의 논문 확보')

n_data = 400000
papers_data = papers_data[:min(len(papers_data), n_data)]

train_docs, temp_docs = train_test_split(papers_data, test_size=0.1, random_state=42)
val_docs,   test_docs = train_test_split(temp_docs,   test_size=0.5, random_state=42)

print(f'train : {len(train_docs)}, val : {len(val_docs)}, test : {len(test_docs)}')


# ── 문장 분할 ─────────────────────────────────────────────────
def split_logic3(text):
    sentences = sent_tokenize(text)
    if len(sentences) < 4:
        return sentences

    addition       = ['additionally', 'furthermore', 'moreover', 'besides', 'likewise', 'similarly']
    contrast       = ['in contrast', 'on the contrary', 'on the other hand', 'conversely',
                      'however', 'nevertheless', 'nonetheless']
    result         = ['accordingly', 'consequently', 'therefore', 'thus', 'hence', 'as a result']
    sequence       = ['initially', 'after that', 'meanwhile', 'subsequently', 'finally']
    demonstratives = ['this', 'that', 'these', 'those', 'such', 'the former', 'the latter']
    all_markers    = addition + contrast + result + sequence + demonstratives

    potential_split_points = []
    for i in range(1, len(sentences)):
        lower_s   = sentences[i].lower().strip()
        is_marker = any(lower_s.startswith(m) for m in all_markers)
        score     = 10.0 if is_marker else random.uniform(0, 15)
        potential_split_points.append({'index': i, 'score': score})

    potential_split_points.sort(key=lambda x: x['score'], reverse=True)
    selected = sorted([p['index'] for p in potential_split_points[:3]])

    chunks, start_idx = [], 0
    for cut_idx in selected:
        chunks.append(' '.join(sentences[start_idx:cut_idx]))
        start_idx = cut_idx
    chunks.append(' '.join(sentences[start_idx:]))
    return chunks  # [제시문, A, B, C]


# ── Dataset ───────────────────────────────────────────────────
class SOPDataset(Dataset):
    def __init__(self, docs, tokenizer, max_length=256):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = []

        for doc in docs:
            text      = doc['abstract'] if isinstance(doc, dict) else doc
            sentences = split_logic3(text)
            for i in range(len(sentences) - 1):
                s1, s2 = sentences[i], sentences[i + 1]
                self.samples.append((s1, s2, 0))  # 정방향
                self.samples.append((s2, s1, 1))  # 역방향

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1, s2, label = self.samples[idx]
        enc = self.tokenizer(
            s1, s2,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
            return_token_type_ids=True
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item['labels'] = torch.tensor(label, dtype=torch.long)
        return item


# ── EarlyStopping ─────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = None

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print('[EarlyStopping] 조기 종료')
                return True
        return False


# ── 모델 아키텍처 ──────────────────────────────────────────────
from transformers import AutoModel

class TransformerSOPModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder    = encoder
        H               = encoder.config.hidden_size
        self.attn_layer = nn.Linear(H, 1)
        self.classifier = nn.Linear(H, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        if not getattr(self.encoder.config, 'type_vocab_size', 0):
            token_type_ids = None
        out          = self.encoder(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    token_type_ids=token_type_ids)
        h            = out.last_hidden_state
        attn_logits  = self.attn_layer(h)
        attn_logits  = attn_logits.masked_fill(
            attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=1)
        context      = (attn_weights * h).sum(dim=1)
        return self.classifier(context), attn_weights


class PaperBiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=128):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn        = nn.LSTM(embed_dim, hidden_size,
                                  batch_first=True, bidirectional=True)
        H               = hidden_size * 2
        self.W1         = nn.Linear(H, H, bias=False)
        self.W2         = nn.Linear(H, H, bias=False)
        self.v          = nn.Linear(H, 1,  bias=False)
        self.classifier = nn.Linear(H, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x            = self.embedding(input_ids)
        h, (hn, _)   = self.rnn(x)
        Q            = torch.cat([hn[-2], hn[-1]], dim=-1)
        score        = self.v(torch.tanh(self.W1(h) + self.W2(Q.unsqueeze(1))))
        score        = score.masked_fill(
            attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)
        context      = (attn_weights * h).sum(dim=1)
        return self.classifier(context), attn_weights


class PaperCNNModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, num_filters=64):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs      = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2)
            for k in [1, 3, 5, 7]
        ])
        H               = num_filters * 4
        self.W1         = nn.Linear(H, H, bias=False)
        self.W2         = nn.Linear(H, H, bias=False)
        self.v          = nn.Linear(H, 1,  bias=False)
        self.classifier = nn.Linear(H, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x            = self.embedding(input_ids)
        x_t          = x.transpose(1, 2)
        h            = torch.cat(
            [torch.relu(conv(x_t)) for conv in self.convs],
            dim=1).transpose(1, 2)
        mask_f       = attention_mask.unsqueeze(-1).float()
        Q            = (h * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        score        = self.v(torch.tanh(self.W1(h) + self.W2(Q.unsqueeze(1))))
        score        = score.masked_fill(
            attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)
        context      = (attn_weights * h).sum(dim=1)
        return self.classifier(context), attn_weights


class PaperAverageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, proj_size=256):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.projection = nn.Linear(embed_dim, proj_size)
        H               = proj_size
        self.W1         = nn.Linear(H, H, bias=False)
        self.W2         = nn.Linear(H, H, bias=False)
        self.v          = nn.Linear(H, 1,  bias=False)
        self.classifier = nn.Linear(H, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x            = torch.relu(self.projection(self.embedding(input_ids)))
        mask_f       = attention_mask.unsqueeze(-1).float()
        Q            = (x * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        score        = self.v(torch.tanh(self.W1(x) + self.W2(Q.unsqueeze(1))))
        score        = score.masked_fill(
            attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)
        context      = (attn_weights * x).sum(dim=1)
        return self.classifier(context), attn_weights

print('모델 클래스 로드 완료')


# ── 학습 / 평가 함수 ───────────────────────────────────────────
from transformers import get_linear_schedule_with_warmup

def train_model(model, train_loader, val_loader, save_path,
                lr=5e-5, epochs=2, model_label='model'):
    no_decay = ['bias', 'LayerNorm.weight']
    params = [
        {'params': [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters()
                    if     any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer      = AdamW(params, lr=lr)
    total_steps    = len(train_loader) * epochs
    scheduler      = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )
    early_stopping = EarlyStopping(patience=3, min_delta=0.001)
    best_val_loss  = float('inf')

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f'[{model_label}] Epoch {epoch+1} Train'):
            optimizer.zero_grad()
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch['labels'].to(device)

            logits, _ = model(input_ids, attention_mask, token_type_ids)
            loss      = F.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_train_loss += loss.item()

        avg_train = total_train_loss / len(train_loader)

        model.eval()
        total_val_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                token_type_ids = batch.get('token_type_ids')
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)
                labels = batch['labels'].to(device)

                logits, _ = model(input_ids, attention_mask, token_type_ids)
                total_val_loss += F.cross_entropy(logits, labels).item()
                correct        += (torch.argmax(logits, -1) == labels).sum().item()
                total          += labels.size(0)

        avg_val = total_val_loss / len(val_loader)
        val_acc = correct / total
        print(f'  Epoch {epoch+1} | Train Loss: {avg_train:.4f} | '
              f'Val Loss: {avg_val:.4f} | Val Acc: {val_acc:.4f}')

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_path)
            print(f'  저장 완료 ({save_path})')

        if early_stopping(avg_val):
            break

    print(f'[{model_label}] 학습 완료. Best Val Loss: {best_val_loss:.4f}')
    return model


def evaluate_model(model, test_loader, model_label='model'):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f'[{model_label}] Test'):
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            token_type_ids = batch.get('token_type_ids')
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            labels = batch['labels'].to(device)

            logits, _ = model(input_ids, attention_mask, token_type_ids)
            total_loss += F.cross_entropy(logits, labels).item()
            correct    += (torch.argmax(logits, -1) == labels).sum().item()
            total      += labels.size(0)

    loss = total_loss / len(test_loader)
    acc  = correct / total
    print(f'[{model_label}] Test Loss: {loss:.4f} | Test Acc: {acc:.4f}')
    return loss, acc


# ── Gradient / Attention 상관 분석 ────────────────────────────
def get_gradient_importance(model, input_ids, attention_mask, token_type_ids=None):
    model.eval()

    if isinstance(model, TransformerSOPModel):
        cfg = model.encoder.config
        if not getattr(cfg, 'type_vocab_size', 0):
            token_type_ids = None
        embeddings = model.encoder.get_input_embeddings()
    else:
        embeddings = model.embedding

    embed_out = [None]

    def hook_fn(module, inp, out):
        out = out.requires_grad_(True)
        embed_out[0] = out
        out.retain_grad()
        return out

    handle = embeddings.register_forward_hook(hook_fn)

    with torch.no_grad():
        logits_for_pred, _ = model(input_ids=input_ids,
                                   attention_mask=attention_mask,
                                   token_type_ids=token_type_ids)
    target_class = int(logits_for_pred[0].argmax().item())

    use_cudnn = not isinstance(model, PaperBiLSTMModel)
    with torch.backends.cudnn.flags(enabled=use_cudnn):
        logits, attn_weights = model(input_ids=input_ids,
                                     attention_mask=attention_mask,
                                     token_type_ids=token_type_ids)
        model.zero_grad()
        logits[0, target_class].backward()
    handle.remove()

    if embed_out[0] is None or embed_out[0].grad is None:
        seq_len = int(attention_mask[0].sum().item())
        return np.ones(seq_len) / seq_len

    grad = embed_out[0].grad[0]
    g    = grad.norm(dim=-1)[attention_mask[0].bool()].detach().cpu().numpy()
    return g / (g.sum() + 1e-9)


def get_attention_scores(attn_weights, attention_mask):
    mask = attention_mask[0].bool()
    return attn_weights[0, :, 0][mask].detach().cpu().numpy()


def compute_attn_grad_correlation(model, dataloader, n_samples=200):
    correlations = []
    error_counts = {}
    model.eval()
    count = 0

    for batch in dataloader:
        if count >= n_samples:
            break

        input_ids      = batch['input_ids'][:1].to(device)
        attention_mask = batch['attention_mask'][:1].to(device)
        token_type_ids = batch.get('token_type_ids')
        if token_type_ids is not None:
            token_type_ids = token_type_ids[:1].to(device)

        try:
            grad_scores = get_gradient_importance(
                model, input_ids, attention_mask, token_type_ids)

            with torch.no_grad():
                _, attn_weights = model(input_ids, attention_mask, token_type_ids)
            attn_scores = get_attention_scores(attn_weights, attention_mask)

            min_len = min(len(grad_scores), len(attn_scores))
            if min_len < 2 or np.allclose(grad_scores, grad_scores[0]):
                count += 1
                continue

            tau, p = kendalltau(attn_scores[:min_len], grad_scores[:min_len])
            if not np.isnan(tau):
                correlations.append({'tau': tau, 'sig': p < 0.05})

        except Exception as e:
            etype = type(e).__name__
            error_counts[etype] = error_counts.get(etype, 0) + 1

        count += 1

    if error_counts:
        print(f'  에러: {error_counts}')
    if not correlations:
        print('  유효한 상관계수 없음')
        return {'tau': np.array([float('nan')]), 'sig_frac': 0.0}

    taus     = np.array([r['tau'] for r in correlations])
    sig_frac = np.mean([r['sig'] for r in correlations])
    print(f'  유효 샘플: {len(correlations)}/{count}')
    print(f'  Kendall τ: {taus.mean():.4f} ± {taus.std():.4f}  |  Sig.Frac(p<0.05): {sig_frac:.2%}')
    return {'tau': taus, 'sig_frac': sig_frac}


# ── PMR ───────────────────────────────────────────────────────
def _invert_permutation(perm):
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


class PMRTestDataset(Dataset):
    def __init__(self, docs, tokenizer, max_length=256):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = []

        for doc in docs:
            text     = doc['abstract'] if isinstance(doc, dict) else doc
            segments = split_logic3(text)
            if len(segments) >= 3:
                shuffled_indices  = list(range(1, len(segments)))
                random.shuffle(shuffled_indices)
                final_shuffle     = [0] + shuffled_indices
                shuffled_segments = [segments[i] for i in final_shuffle]
                correct_order     = _invert_permutation(final_shuffle)
                self.samples.append({
                    'shuffled_segments': shuffled_segments,
                    'correct_order'    : correct_order,
                    'original_segments': segments
                })

    def __len__(self): return len(self.samples)


def predict_pmr_order_fixed(model, tokenizer, segments, device):
    other     = list(range(1, len(segments)))
    best_order, max_score = None, -float('inf')

    model.eval()
    with torch.no_grad():
        for combo in itertools.permutations(other):
            order = [0] + list(combo)
            score = 0
            for i in range(len(order) - 1):
                s1, s2 = segments[order[i]], segments[order[i + 1]]
                enc    = tokenizer(s1, s2,
                                   return_tensors='pt',
                                   padding=True,
                                   truncation=True,
                                   return_token_type_ids=True).to(device)
                logits, _ = model(**enc)
                score    += logits[0][0].item()
            if score > max_score:
                max_score  = score
                best_order = order
    return list(best_order)


def compute_pmr(model, tokenizer, pmr_dataset, n_samples=None, device=device, label=''):
    total_samples = len(pmr_dataset.samples)
    if n_samples is None or n_samples > total_samples:
        n_samples = total_samples

    correct_count = 0
    for sample in tqdm(pmr_dataset.samples[:n_samples], desc=f'PMR [{label}]'):
        pred   = predict_pmr_order_fixed(model, tokenizer,
                                         sample['shuffled_segments'], device)
        actual = [sample['shuffled_segments'][i] for i in pred]
        if actual == sample['original_segments']:
            correct_count += 1

    pmr = correct_count / n_samples * 100
    print(f'[{label}] PMR: {pmr:.2f}% ({correct_count}/{n_samples})')
    return pmr


# ── 실험 설정 ──────────────────────────────────────────────────
from transformers import BertTokenizer, BertModel

shared_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

BASE = 'best_models'
os.makedirs(BASE, exist_ok=True)

EXPERIMENTS = {
    'BERT': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: TransformerSOPModel(
            BertModel.from_pretrained('bert-base-uncased')),
        'lr1'       : 5e-5,
        'lr2'       : 2e-5,
        'batch_size': 64,
        'save_path' : f'{BASE}/bert_sop_ft.pth',
    },
    'Paper_BiLSTM': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperBiLSTMModel(
            vocab_size=shared_tokenizer.vocab_size),
        'lr1'       : 1e-3,
        'lr2'       : 3e-4,
        'batch_size': 64,
        'save_path' : f'{BASE}/paper_bilstm_sop_ft.pth',
    },
    'Paper_CNN': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperCNNModel(
            vocab_size=shared_tokenizer.vocab_size),
        'lr1'       : 1e-3,
        'lr2'       : 3e-4,
        'batch_size': 64,
        'save_path' : f'{BASE}/paper_cnn_sop_ft.pth',
    },
    'Paper_Average': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperAverageModel(
            vocab_size=shared_tokenizer.vocab_size),
        'lr1'       : 1e-3,
        'lr2'       : 3e-4,
        'batch_size': 64,
        'save_path' : f'{BASE}/paper_avg_sop_ft.pth',
    },
}

print('실험 모델:', list(EXPERIMENTS.keys()))


# ── 학습 실행 (Phase 1 → Phase 2) ─────────────────────────────
results = {}

for model_name, cfg in EXPERIMENTS.items():
    print('\n' + '=' * 60)
    print(f'  실험 시작: {model_name}')
    print('=' * 60)

    tokenizer = cfg['tokenizer']

    train_ds = SOPDataset(train_docs, tokenizer)
    val_ds   = SOPDataset(val_docs,   tokenizer)
    test_ds  = SOPDataset(test_docs,  tokenizer)
    pmr_ds   = PMRTestDataset(test_docs, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'])
    test_loader  = DataLoader(test_ds,  batch_size=cfg['batch_size'])

    # Phase 1: 원본 LR (2 epoch)
    print(f'\n  [Phase 1] lr={cfg["lr1"]}, epochs=2')
    model = cfg['model_fn']().to(device)
    model = train_model(model, train_loader, val_loader,
                        save_path=cfg['save_path'],
                        lr=cfg['lr1'], epochs=2,
                        model_label=f'{model_name}_P1')

    # Phase 2: 낮은 LR (1 epoch)
    print(f'\n  [Phase 2] lr={cfg["lr2"]}, epochs=1')
    model.load_state_dict(torch.load(cfg['save_path'], map_location=device))
    model = train_model(model, train_loader, val_loader,
                        save_path=cfg['save_path'],
                        lr=cfg['lr2'], epochs=1,
                        model_label=f'{model_name}_P2')

    model.load_state_dict(torch.load(cfg['save_path'], map_location=device))
    model.to(device)
    test_loss, test_acc = evaluate_model(model, test_loader, model_name)

    pmr = compute_pmr(model, tokenizer, pmr_ds,
                      n_samples=None, device=device, label=model_name)

    print(f'  [{model_name}] Attention-Gradient 상관 분석 중...')
    corrs = compute_attn_grad_correlation(model, test_loader, n_samples=200)

    results[model_name] = {
        'test_loss' : test_loss,
        'test_acc'  : test_acc,
        'pmr'       : pmr,
        'corr_mean' : corrs['tau'].mean(),
        'corr_std'  : corrs['tau'].std(),
        'corr_dist' : corrs['tau'],
        'sig_frac'  : corrs['sig_frac'],
    }

    gc.collect()
    torch.cuda.empty_cache()

print('\n모든 실험 완료!')


# ── 결과 저장 ──────────────────────────────────────────────────
import pickle

print('\n' + '─' * 65)
print(f"{'모델':<16} {'Test Acc':>10} {'PMR(%)':>10} {'Kendall τ':>12} {'τ std':>8}")
print('─' * 65)
for mname, r in results.items():
    print(f"{mname:<16} {r['test_acc']:>10.4f} {r['pmr']:>10.2f} "
          f"{r['corr_mean']:>12.4f} {r['corr_std']:>8.4f}")
print('─' * 65)

save_dict = {
    mname: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in r.items()}
    for mname, r in results.items()
}

with open(f'{BASE}/experiment_results_ft.pkl', 'wb') as f:
    pickle.dump(save_dict, f)

print(f'결과 저장 완료: {BASE}/experiment_results_ft.pkl')
