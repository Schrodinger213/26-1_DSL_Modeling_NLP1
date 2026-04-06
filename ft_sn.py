# ft_sn.py  —  수능영어 데이터 파인튜닝 → best_models_ft2/ 저장
# 체크포인트 소스: best_models/  (ft_arxiv.py 출력물)

import random, os, json, itertools, glob, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from scipy.stats import kendalltau, pearsonr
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


# ── 수능영어 JSON 데이터 로드 ──────────────────────────────────
# 구조: sn_dataset/{year}/{문제번호}.json  →  questions[번호]['text']
DATA_ROOT = 'sn_dataset'

json_files = []
for year in range(2017, 2026):
    pattern = os.path.join(DATA_ROOT, str(year), '*.json')
    found   = sorted(glob.glob(pattern))
    json_files.extend(found)
    print(f'  {year}: {len(found)}개 파일')
print(f'\n총 JSON 파일 수: {len(json_files)}')


def load_all_texts(json_files):
    all_texts = []
    skipped   = 0
    for fpath in json_files:
        fname = os.path.basename(fpath)
        year  = None
        for y in range(2017, 2026):
            if f'/{y}/' in fpath or f'\\{y}\\' in fpath:
                year = y; break
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception as e:
            print(f'  {fname} 로드 실패: {e}'); continue
        questions = data.get('questions', {})
        for qnum, qdata in questions.items():
            text = qdata.get('text', '').strip()
            if not text or len(text) < 100:
                skipped += 1; continue
            all_texts.append({'source': fname, 'year': year,
                               'number': int(qnum), 'text': text})
    print(f'수집 완료: {len(all_texts)}개 문제 본문  (스킵: {skipped})')
    return all_texts


all_texts = load_all_texts(json_files)
for item in all_texts[:2]:
    print(f"  [{item['year']}] Q{item['number']}: {item['text'][:80]}...")


# ── split_logic3 ──────────────────────────────────────────────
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
    return chunks


processed    = []
skipped      = 0
chunk_counts = {}
for item in all_texts:
    chunks = split_logic3(item['text'])
    if len(chunks) < 2:
        skipped += 1; continue
    processed.append({'chunks': chunks, 'source': item['source'],
                       'year': item['year'], 'number': item['number']})
    c = min(len(chunks), 4)
    chunk_counts[c] = chunk_counts.get(c, 0) + 1

print(f'split_logic3 적용 완료: {len(processed)}개  (스킵: {skipped})')
print(f'청크 수 분포: {chunk_counts}')


# ── 데이터 분할 (8:1:1) ───────────────────────────────────────
train_docs, temp_docs = train_test_split(processed, test_size=0.2, random_state=42)
val_docs,   test_docs = train_test_split(temp_docs,  test_size=0.5, random_state=42)

print(f'Train: {len(train_docs)}, Val: {len(val_docs)}, Test: {len(test_docs)} 문항')


# ── SOPDataset ────────────────────────────────────────────────
class SOPDataset(Dataset):
    def __init__(self, docs, tokenizer, max_length=256):
        self.tokenizer  = tokenizer
        self.max_length = max_length
        self.samples    = []
        for doc in docs:
            chunks = doc['chunks']
            n      = len(chunks)
            for i in range(n):
                for j in range(n):
                    if i == j: continue
                    label = 0 if i < j else 1
                    self.samples.append((chunks[i], chunks[j], label))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s1, s2, label = self.samples[idx]
        enc = self.tokenizer(s1, s2, truncation=True, padding='max_length',
                             max_length=self.max_length, return_tensors='pt',
                             return_token_type_ids=True)
        return {'input_ids':      enc['input_ids'].squeeze(0),
                'attention_mask': enc['attention_mask'].squeeze(0),
                'token_type_ids': enc['token_type_ids'].squeeze(0),
                'labels':         torch.tensor(label, dtype=torch.long)}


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
        out         = self.encoder(input_ids=input_ids,
                                   attention_mask=attention_mask,
                                   token_type_ids=token_type_ids)
        h           = out.last_hidden_state
        attn_logits = self.attn_layer(h)
        attn_logits = attn_logits.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(attn_logits, dim=1)
        context      = (attn_weights * h).sum(dim=1)
        return self.classifier(context), attn_weights


class PaperBiLSTMModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, hidden_size=128):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn        = nn.LSTM(embed_dim, hidden_size, batch_first=True, bidirectional=True)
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
        score        = score.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)
        context      = (attn_weights * h).sum(dim=1)
        return self.classifier(context), attn_weights


class PaperCNNModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=300, num_filters=64):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs      = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in [1, 3, 5, 7]])
        H               = num_filters * 4
        self.W1         = nn.Linear(H, H, bias=False)
        self.W2         = nn.Linear(H, H, bias=False)
        self.v          = nn.Linear(H, 1,  bias=False)
        self.classifier = nn.Linear(H, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        x            = self.embedding(input_ids)
        x_t          = x.transpose(1, 2)
        h            = torch.cat([torch.relu(conv(x_t)) for conv in self.convs],
                                  dim=1).transpose(1, 2)
        mask_f       = attention_mask.unsqueeze(-1).float()
        Q            = (h * mask_f).sum(1) / mask_f.sum(1).clamp(min=1)
        score        = self.v(torch.tanh(self.W1(h) + self.W2(Q.unsqueeze(1))))
        score        = score.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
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
        score        = score.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
        attn_weights = torch.softmax(score, dim=1)
        context      = (attn_weights * x).sum(dim=1)
        return self.classifier(context), attn_weights

print('모델 클래스 로드 완료')


# ── Partial Freeze ────────────────────────────────────────────
# BERT : embeddings + encoder[0~9] 동결, encoder[-2:] + pooler + head 업데이트
# Paper: embedding 동결, 나머지 업데이트
def _print_trainable(model):
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  학습 파라미터: {trainable:,} / {total:,} ({trainable/total*100:.1f}%)')


def freeze_transformer_partial(model: TransformerSOPModel):
    enc = model.encoder
    for param in enc.parameters():
        param.requires_grad = False
    if hasattr(enc, 'encoder') and hasattr(enc.encoder, 'layer'):
        for param in enc.encoder.layer[-2:].parameters():
            param.requires_grad = True
        print('  해제: encoder.layer[-2:] (layer[10~11])')
    elif hasattr(enc, 'layer'):
        for param in enc.layer[-2:].parameters():
            param.requires_grad = True
        print('  해제: layer[-2:]')
    if hasattr(enc, 'pooler') and enc.pooler is not None:
        for param in enc.pooler.parameters():
            param.requires_grad = True
    for param in model.attn_layer.parameters():
        param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True
    _print_trainable(model)


def freeze_bilstm_partial(model: PaperBiLSTMModel):
    for param in model.embedding.parameters():
        param.requires_grad = False
    for m in [model.rnn, model.W1, model.W2, model.v, model.classifier]:
        for param in m.parameters():
            param.requires_grad = True
    _print_trainable(model)


def freeze_cnn_partial(model: PaperCNNModel):
    for param in model.embedding.parameters():
        param.requires_grad = False
    for m in [model.convs, model.W1, model.W2, model.v, model.classifier]:
        for param in m.parameters():
            param.requires_grad = True
    _print_trainable(model)


def freeze_average_partial(model: PaperAverageModel):
    for param in model.embedding.parameters():
        param.requires_grad = False
    for m in [model.projection, model.W1, model.W2, model.v, model.classifier]:
        for param in m.parameters():
            param.requires_grad = True
    _print_trainable(model)


# ── Gradient 추출 (Jain & Wallace 2019) ───────────────────────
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
        out = out.detach().requires_grad_(True)
        embed_out[0] = out
        return out
    handle = embeddings.register_forward_hook(hook_fn)

    with torch.no_grad():
        logits_pred, _ = model(input_ids=input_ids,
                               attention_mask=attention_mask,
                               token_type_ids=token_type_ids)
    target_class = int(logits_pred[0].argmax().item())

    use_cudnn = not isinstance(model, PaperBiLSTMModel)
    try:
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            logits, attn_weights = model(input_ids=input_ids,
                                         attention_mask=attention_mask,
                                         token_type_ids=token_type_ids)
            if embed_out[0] is None:
                handle.remove()
                seq_len = int(attention_mask[0].sum().item())
                return np.ones(seq_len) / seq_len
            grad = torch.autograd.grad(
                logits[0, target_class], embed_out[0],
                retain_graph=False, create_graph=False)[0]
    except Exception:
        handle.remove()
        seq_len = int(attention_mask[0].sum().item())
        return np.ones(seq_len) / seq_len
    handle.remove()
    if grad is None:
        seq_len = int(attention_mask[0].sum().item())
        return np.ones(seq_len) / seq_len
    g = grad[0].norm(dim=-1)[attention_mask[0].bool()].detach().cpu().numpy()
    return g / (g.sum() + 1e-9)


def get_attention_scores(attn_weights, attention_mask):
    mask = attention_mask[0].bool()
    return attn_weights[0, :, 0][mask].detach().cpu().numpy()


# ── Kendall τ 상관 분석 ────────────────────────────────────────
def compute_attn_grad_correlation(model, dataloader, n_samples=200, device=device):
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
            if min_len < 2: count += 1; continue
            if np.allclose(grad_scores, grad_scores[0]): count += 1; continue
            tau, p = kendalltau(attn_scores[:min_len], grad_scores[:min_len])
            if not np.isnan(tau):
                correlations.append({'tau': tau, 'sig': p < 0.05,
                                     'attn': attn_scores[:min_len],
                                     'grad': grad_scores[:min_len]})
        except Exception as e:
            etype = type(e).__name__
            error_counts[etype] = error_counts.get(etype, 0) + 1
        count += 1

    if error_counts: print(f'  에러: {error_counts}')
    if not correlations:
        print('  유효한 상관계수 없음')
        return {'tau': np.array([float('nan')]), 'sig_frac': 0.0, 'pairs': []}

    taus     = np.array([r['tau'] for r in correlations])
    sig_frac = np.mean([r['sig'] for r in correlations])
    print(f'  유효 샘플: {len(correlations)}/{count}')
    print(f'  Kendall τ: {taus.mean():.4f} ± {taus.std():.4f}  |  Sig.Frac(p<0.05): {sig_frac:.2%}')
    return {'tau': taus, 'sig_frac': sig_frac, 'pairs': correlations}


# ── EarlyStopping + 학습 / 평가 함수 ──────────────────────────
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.001):
        self.patience  = patience
        self.min_delta = min_delta
        self.counter   = 0
        self.best_loss = None

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            self.counter   = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                print('[EarlyStopping] 조기 종료')
                return True
        return False


from transformers import get_linear_schedule_with_warmup

def train_model(model, train_loader, val_loader, save_path,
                lr=5e-6, epochs=40, model_label='model'):
    no_decay        = ['bias', 'LayerNorm.weight']
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [
        {'params': [p for n, p in trainable_named
                    if not any(nd in n for nd in no_decay)], 'weight_decay': 0.01},
        {'params': [p for n, p in trainable_named
                    if     any(nd in n for nd in no_decay)], 'weight_decay': 0.0},
    ]
    optimizer      = AdamW(params, lr=lr)
    total_steps    = len(train_loader) * epochs
    scheduler      = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps)
    early_stopping = EarlyStopping(patience=5, min_delta=0.001)
    best_val_loss  = float('inf')
    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        for batch in tqdm(train_loader, desc=f'[{model_label}] Epoch {epoch+1}/{epochs}'):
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
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step(); scheduler.step()
            total_train_loss += loss.item()

        avg_train = total_train_loss / len(train_loader)
        train_losses.append(avg_train)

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
        val_losses.append(avg_val)
        print(f'  Epoch {epoch+1:2d} | Train: {avg_train:.4f} | '
              f'Val: {avg_val:.4f} | Val Acc: {val_acc:.4f}')

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            torch.save(model.state_dict(), save_path)
            print(f'  Best 저장 ({save_path})')

        if early_stopping(avg_val):
            break

    print(f'[{model_label}] 완료. Best Val Loss: {best_val_loss:.4f}')
    return model, train_losses, val_losses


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


# ── PMR (Perfect Match Rate) ──────────────────────────────────
def predict_order(model, tokenizer, chunks, device):
    other      = list(range(1, len(chunks)))
    best_order = None
    max_score  = -float('inf')
    model.eval()
    with torch.no_grad():
        for combo in itertools.permutations(other):
            order = [0] + list(combo)
            score = 0
            for i in range(len(order) - 1):
                s1, s2 = chunks[order[i]], chunks[order[i + 1]]
                enc    = tokenizer(s1, s2, return_tensors='pt', padding=True,
                                   truncation=True, max_length=256,
                                   return_token_type_ids=True).to(device)
                logits, _ = model(**enc)
                score    += logits[0][0].item()
            if score > max_score:
                max_score  = score
                best_order = order
    return list(best_order)


def compute_pmr(model, tokenizer, docs, device, label='', n_samples=None):
    if n_samples is not None:
        docs = docs[:n_samples]
    correct_count = 0; skipped = 0
    for doc in tqdm(docs, desc=f'PMR [{label}]'):
        chunks = doc['chunks']
        if len(chunks) < 3: skipped += 1; continue
        try:
            pred    = predict_order(model, tokenizer, chunks, device)
            correct = list(range(len(chunks)))
            if pred == correct:
                correct_count += 1
        except Exception:
            skipped += 1
    valid = len(docs) - skipped
    pmr   = correct_count / valid * 100 if valid > 0 else 0.0
    print(f'[{label}] PMR: {pmr:.2f}% ({correct_count}/{valid})  스킵: {skipped}')
    return pmr


# ── 실험 설정 ──────────────────────────────────────────────────
from transformers import BertTokenizer, BertModel

shared_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

BASE_SRC = 'best_models'       # ft_arxiv.py 저장물
BASE_DST = 'best_models_ft2'   # 수능 파인튜닝 저장
os.makedirs(BASE_DST, exist_ok=True)

FT_EPOCHS   = 40
FT_LR_BERT  = 1e-5
FT_LR_PAPER = 1e-5

EXPERIMENTS = {
    'BERT': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: TransformerSOPModel(
            BertModel.from_pretrained('bert-base-uncased')),
        'freeze_fn' : freeze_transformer_partial,
        'ckpt_path' : f'{BASE_SRC}/bert_sop_ft.pth',
        'save_path' : f'{BASE_DST}/bert_suneung_ft2.pth',
        'lr'        : FT_LR_BERT,
        'batch_size': 32,
    },
    'Paper_BiLSTM': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperBiLSTMModel(
            vocab_size=shared_tokenizer.vocab_size),
        'freeze_fn' : freeze_bilstm_partial,
        'ckpt_path' : f'{BASE_SRC}/paper_bilstm_sop_ft.pth',
        'save_path' : f'{BASE_DST}/bilstm_suneung_ft2.pth',
        'lr'        : FT_LR_PAPER,
        'batch_size': 64,
    },
    'Paper_CNN': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperCNNModel(
            vocab_size=shared_tokenizer.vocab_size),
        'freeze_fn' : freeze_cnn_partial,
        'ckpt_path' : f'{BASE_SRC}/paper_cnn_sop_ft.pth',
        'save_path' : f'{BASE_DST}/cnn_suneung_ft2.pth',
        'lr'        : FT_LR_PAPER,
        'batch_size': 64,
    },
    'Paper_Average': {
        'tokenizer' : shared_tokenizer,
        'model_fn'  : lambda: PaperAverageModel(
            vocab_size=shared_tokenizer.vocab_size),
        'freeze_fn' : freeze_average_partial,
        'ckpt_path' : f'{BASE_SRC}/paper_avg_sop_ft.pth',
        'save_path' : f'{BASE_DST}/avg_suneung_ft2.pth',
        'lr'        : FT_LR_PAPER,
        'batch_size': 64,
    },
}

print('실험 설정 완료')
print(f'체크포인트 소스: {BASE_SRC}')
print(f'저장 경로:       {BASE_DST}')
print(f'모델: {list(EXPERIMENTS.keys())}')


# ── 파인튜닝 실행 ──────────────────────────────────────────────
import gc

results     = {}
loss_curves = {}

for model_name, cfg in EXPERIMENTS.items():
    print('\n' + '=' * 65)
    print(f'  수능 파인튜닝: {model_name}')
    print('=' * 65)

    tokenizer = cfg['tokenizer']

    train_ds = SOPDataset(train_docs, tokenizer)
    val_ds   = SOPDataset(val_docs,   tokenizer)
    test_ds  = SOPDataset(test_docs,  tokenizer)
    print(f'  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)} 쌍')

    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg['batch_size'],
                              shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=cfg['batch_size'],
                              shuffle=False, num_workers=2, pin_memory=True)

    model = cfg['model_fn']()

    ckpt = cfg['ckpt_path']
    if os.path.exists(ckpt):
        model.load_state_dict(torch.load(ckpt, map_location='cpu'))
        print(f'  체크포인트 로드: {ckpt}')
    else:
        print(f'  체크포인트 없음 ({ckpt}), HuggingFace 초기화 사용')

    cfg['freeze_fn'](model)
    model = model.to(device)

    model, tr_losses, va_losses = train_model(
        model, train_loader, val_loader,
        save_path=cfg['save_path'],
        lr=cfg['lr'],
        epochs=FT_EPOCHS,
        model_label=model_name)

    loss_curves[model_name] = {'train': tr_losses, 'val': va_losses}

    model.load_state_dict(torch.load(cfg['save_path'], map_location=device))
    test_loss, test_acc = evaluate_model(model, test_loader, model_name)

    print(f'  Kendall τ 분석 중...')
    corr_result = compute_attn_grad_correlation(
        model, test_loader, n_samples=200, device=device)

    print(f'  PMR 계산 중...')
    pmr = compute_pmr(model, tokenizer, test_docs, device,
                      label=model_name, n_samples=100)

    results[model_name] = {
        'test_loss' : test_loss,
        'test_acc'  : test_acc,
        'pmr'       : pmr,
        'corr_mean' : float(np.nanmean(corr_result['tau'])),
        'corr_std'  : float(np.nanstd(corr_result['tau'])),
        'sig_frac'  : corr_result['sig_frac'],
        'corr_dist' : corr_result['tau'],
        'pairs'     : corr_result['pairs'],
    }

    del model, train_ds, val_ds, test_ds
    del train_loader, val_loader, test_loader
    gc.collect(); torch.cuda.empty_cache()

print('\n전체 파인튜닝 완료')


# ── 결과 요약 테이블 ───────────────────────────────────────────
print('-' * 75)
header = f"{'모델':<16} {'Test Acc':>10} {'PMR(%)':>9} {'Kendall τ':>11} {'τ std':>9} {'Sig%':>8}"
print(header)
print('-' * 75)
for mname, r in results.items():
    row = (f"{mname:<16} {r['test_acc']:>10.4f} {r['pmr']:>9.2f} "
           f"{r['corr_mean']:>11.4f} {r['corr_std']:>9.4f} {r['sig_frac']:>8.2%}")
    print(row)
print('-' * 75)


# ── 시각화 ────────────────────────────────────────────────────
model_names = list(results.keys())
n_models    = len(model_names)
COLORS      = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']

# Figure 1: Kendall τ 분포 박스플롯
fig1, ax1 = plt.subplots(figsize=(8, 5))
corr_data = [results[m]['corr_dist'] for m in model_names]
bp = ax1.boxplot(corr_data, labels=model_names, patch_artist=True,
                 medianprops=dict(color='red', linewidth=2),
                 flierprops=dict(marker='o', markersize=3, alpha=0.4))
for patch, col in zip(bp['boxes'], COLORS):
    patch.set_facecolor(col); patch.set_alpha(0.6)
ax1.axhline(0, color='gray', linestyle='--', alpha=0.5, label='τ = 0')
ylim = ax1.get_ylim()
for i, m in enumerate(model_names):
    ax1.text(i + 1, ylim[0] - (ylim[1] - ylim[0]) * 0.06,
             f"μ={results[m]['corr_mean']:.3f}",
             ha='center', fontsize=8, color='dimgray')
ax1.set_title('Attention–Gradient Kendall τ 분포', fontsize=13)
ax1.set_ylabel('Kendall τ', fontsize=11)
ax1.set_xlabel('Model', fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{BASE_DST}/fig1_kendall_tau.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 2: Attention vs Gradient 산점도
fig2, axes2 = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5), sharey=False)
if n_models == 1: axes2 = [axes2]

for ax, mname, col in zip(axes2, model_names, COLORS):
    pairs = results[mname]['pairs']
    all_attn, all_grad = [], []
    for p in pairs[:50]:
        all_attn.extend(p['attn'].tolist())
        all_grad.extend(p['grad'].tolist())

    if len(all_attn) > 1:
        all_attn = np.array(all_attn)
        all_grad = np.array(all_grad)
        ax.scatter(all_attn, all_grad, alpha=0.25, s=8, color=col)
        z = np.polyfit(all_attn, all_grad, 1)
        xline = np.linspace(all_attn.min(), all_attn.max(), 100)
        ax.plot(xline, np.poly1d(z)(xline), 'r-', linewidth=1.5, label='trend')
        r_val, _ = pearsonr(all_attn, all_grad)
        tau_mean = results[mname]['corr_mean']
        ax.set_title(f'{mname}\nPearson r={r_val:.3f} | Kendall τ={tau_mean:.3f}', fontsize=9)
    else:
        ax.set_title(f'{mname}\n(데이터 부족)', fontsize=9)
    ax.set_xlabel('Attention weight', fontsize=9)
    ax.set_ylabel('Gradient importance', fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

fig2.suptitle('Attention vs. Gradient Importance (토큰 수준)', fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(f'{BASE_DST}/fig2_attn_grad_scatter.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 3: Test Acc + PMR 바차트
fig3, ax3 = plt.subplots(figsize=(8, 5))
x    = np.arange(n_models)
w    = 0.35
accs = [results[m]['test_acc'] for m in model_names]
pmrs = [results[m]['pmr'] / 100 for m in model_names]

b1 = ax3.bar(x - w / 2, accs, w, label='Test Acc',  color='steelblue',  alpha=0.85)
b2 = ax3.bar(x + w / 2, pmrs, w, label='PMR (0~1)', color='darkorange', alpha=0.85)

for bar in b1:
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
for bar in b2:
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
             f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

ax3.set_xticks(x)
ax3.set_xticklabels(model_names, rotation=15, ha='right', fontsize=10)
ax3.set_ylim(0, 1.15)
ax3.set_ylabel('Score', fontsize=11)
ax3.set_title('모델별 성능 비교 — Test Acc & PMR', fontsize=13)
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f'{BASE_DST}/fig3_acc_pmr.png', dpi=150, bbox_inches='tight')
plt.show()

# Figure 4: Loss 커브
fig4, axes4 = plt.subplots(1, n_models, figsize=(5 * n_models, 4), sharey=False)
if n_models == 1: axes4 = [axes4]

for ax, mname, col in zip(axes4, model_names, COLORS):
    tr = loss_curves[mname]['train']
    va = loss_curves[mname]['val']
    ep = list(range(1, len(tr) + 1))
    ax.plot(ep, tr, 'o-',  color=col,    label='Train', linewidth=1.5)
    ax.plot(ep, va, 's--', color='gray', label='Val',   linewidth=1.5)
    ax.set_title(mname, fontsize=10)
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylabel('Loss',  fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

fig4.suptitle('학습 커브 (Train / Val Loss)', fontsize=12, y=1.02)
plt.tight_layout()
plt.savefig(f'{BASE_DST}/fig4_loss_curves.png', dpi=150, bbox_inches='tight')
plt.show()


# ── 결과 저장 ──────────────────────────────────────────────────
save_dict = {
    mname: {
        'test_loss' : r['test_loss'],
        'test_acc'  : r['test_acc'],
        'pmr'       : r['pmr'],
        'corr_mean' : r['corr_mean'],
        'corr_std'  : r['corr_std'],
        'sig_frac'  : r['sig_frac'],
        'corr_dist' : r['corr_dist'].tolist()
                      if hasattr(r['corr_dist'], 'tolist') else r['corr_dist'],
    }
    for mname, r in results.items()
}

with open(f'{BASE_DST}/results.pkl', 'wb') as f:
    pickle.dump(save_dict, f)

with open(f'{BASE_DST}/results.json', 'w', encoding='utf-8') as f:
    json.dump(save_dict, f, ensure_ascii=False, indent=2)

print(f'저장 완료: {BASE_DST}/results.pkl, results.json')
