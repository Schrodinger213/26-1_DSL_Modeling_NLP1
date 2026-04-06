# test_sn.py  —  수능영어 전체 JSON 모델 테스트
# 4개 모델(BERT, BiLSTM, CNN, Average) × 전체 sn_dataset JSON
# 출력: test_results/accuracy_results.json, token_results.json, summary.json

import os, json, glob, itertools, collections
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import re
import warnings
warnings.filterwarnings('ignore')

# ── 경로 설정 ──────────────────────────────────────────────────
MODEL_DIR = 'best_models_ft2'
JSON_DIR  = 'sn_dataset'
SAVE_DIR  = 'test_results'
TOP_K     = 10

MODEL_PATHS = {
    'BERT'    : f'{MODEL_DIR}/bert_suneung_ft2.pth',
    'BiLSTM'  : f'{MODEL_DIR}/bilstm_suneung_ft2.pth',
    'CNN'     : f'{MODEL_DIR}/cnn_suneung_ft2.pth',
    'Average' : f'{MODEL_DIR}/avg_suneung_ft2.pth',
}

ANSWER_TO_ORDER = {
    1: ['box', 'A', 'C', 'B'],
    2: ['box', 'B', 'A', 'C'],
    3: ['box', 'B', 'C', 'A'],
    4: ['box', 'C', 'A', 'B'],
    5: ['box', 'C', 'B', 'A'],
}

os.makedirs(SAVE_DIR, exist_ok=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {device}')


# ── JSON 파일 수집 ─────────────────────────────────────────────
json_files = sorted(glob.glob(os.path.join(JSON_DIR, '**', '*.json'), recursive=True))

print(f'총 {len(json_files)}개 JSON 파일 발견')
for f in json_files[:5]:
    print(' ', f)
if len(json_files) > 5:
    print(f'  ... 외 {len(json_files)-5}개')


# ── 모델 클래스 ───────────────────────────────────────────────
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
        attn_logits  = attn_logits.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e9)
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
        self.v          = nn.Linear(H, 1, bias=False)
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
        self.v          = nn.Linear(H, 1, bias=False)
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
        self.v          = nn.Linear(H, 1, bias=False)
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


# ── 모델 로드 ─────────────────────────────────────────────────
from transformers import BertTokenizer, BertModel

tokenizer  = BertTokenizer.from_pretrained('bert-base-uncased')
vocab_size = tokenizer.vocab_size

def load_models():
    configs = {
        'BERT'    : lambda: TransformerSOPModel(BertModel.from_pretrained('bert-base-uncased')),
        'BiLSTM'  : lambda: PaperBiLSTMModel(vocab_size),
        'CNN'     : lambda: PaperCNNModel(vocab_size),
        'Average' : lambda: PaperAverageModel(vocab_size),
    }
    loaded = {}
    for name, fn in configs.items():
        ckpt = MODEL_PATHS[name]
        if not os.path.exists(ckpt):
            print(f'  [{name}] 체크포인트 없음: {ckpt}')
            continue
        m = fn()
        m.load_state_dict(torch.load(ckpt, map_location='cpu'))
        m.eval().to(device)
        loaded[name] = m
        print(f'  [{name}] 로드 완료')
    return loaded

models = load_models()


# ── 헬퍼 함수 ─────────────────────────────────────────────────
def parse_csat_question(q_data):
    text  = q_data['question_text']
    parts = re.split(r'\(([ABC])\)', text)
    segments = {'box': parts[0].strip()}
    for i in range(1, len(parts) - 1, 2):
        segments[parts[i]] = parts[i + 1].strip()
    if not all(k in segments for k in ['A', 'B', 'C']):
        return None
    return segments


def _encode(s1, s2, max_length=256):
    enc = tokenizer(s1, s2, truncation=True, padding='max_length',
                    max_length=max_length, return_tensors='pt',
                    return_token_type_ids=True)
    return (enc['input_ids'].to(device),
            enc['attention_mask'].to(device),
            enc.get('token_type_ids', torch.zeros_like(enc['input_ids'])).to(device))


def get_pair_scores(model, s1, s2):
    input_ids, attention_mask, token_type_ids = _encode(s1, s2)
    mask   = attention_mask[0].bool().cpu()
    tokens = [t for t, m in zip(
        tokenizer.convert_ids_to_tokens(input_ids[0].tolist()), mask) if m]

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
    pred_label   = int(logits_pred[0].argmax().item())
    target_class = pred_label

    use_cudnn = not isinstance(model, PaperBiLSTMModel)
    try:
        with torch.backends.cudnn.flags(enabled=use_cudnn):
            logits, attn_weights = model(input_ids=input_ids,
                                          attention_mask=attention_mask,
                                          token_type_ids=token_type_ids)
            grad = torch.autograd.grad(
                logits[0, target_class], embed_out[0],
                retain_graph=False, create_graph=False)[0]
    except Exception:
        handle.remove()
        n = len(tokens)
        return tokens, np.ones(n) / n, np.ones(n) / n, pred_label
    handle.remove()

    attn_np = attn_weights[0, :, 0][mask].detach().cpu().numpy()
    if grad is not None:
        g       = grad[0].norm(dim=-1)[mask].detach().cpu().numpy()
        grad_np = g / (g.sum() + 1e-9)
    else:
        grad_np = np.ones(len(tokens)) / len(tokens)

    return tokens, attn_np, grad_np, pred_label


def aggregate_topk(model, segments, top_k=10):
    """A↔B↔C 6쌍의 attention/gradient 점수를 토큰 단위로 합산 → Top-K"""
    SPECIAL    = {'[CLS]', '[SEP]', '[PAD]'}
    labels     = ['A', 'B', 'C']
    attn_accum = collections.defaultdict(float)
    grad_accum = collections.defaultdict(float)

    for i, j in itertools.permutations(range(3), 2):
        la, lb = labels[i], labels[j]
        tokens, attn_np, grad_np, _ = get_pair_scores(model, segments[la], segments[lb])
        for tok, a, g in zip(tokens, attn_np, grad_np):
            if tok in SPECIAL or not tok.replace('##', '').isalpha():
                continue
            attn_accum[tok] += float(a)
            grad_accum[tok] += float(g)

    attn_topk = sorted(attn_accum.items(), key=lambda x: -x[1])[:top_k]
    grad_topk = sorted(grad_accum.items(), key=lambda x: -x[1])[:top_k]
    return attn_topk, grad_topk


def predict_order(model, segments):
    """
    chunks[0] = box 고정, 나머지 A/B/C 순열(6가지) 중
    인접 쌍 logit[0] 합이 최대인 순서 선택
    """
    labels     = ['A', 'B', 'C']
    best_order = None
    max_score  = -float('inf')

    model.eval()
    with torch.no_grad():
        for perm in itertools.permutations(labels):
            full  = ['box'] + list(perm)
            score = 0.0
            for i in range(len(full) - 1):
                s1 = segments[full[i]]
                s2 = segments[full[i + 1]]
                input_ids, attention_mask, token_type_ids = _encode(s1, s2)
                logits, _ = model(input_ids=input_ids,
                                  attention_mask=attention_mask,
                                  token_type_ids=token_type_ids)
                score += logits[0, 0].item()
            if score > max_score:
                max_score  = score
                best_order = list(perm)

    return ['box'] + best_order


def order_to_code(order):
    for code, seq in ANSWER_TO_ORDER.items():
        if seq == order:
            return code
    return None


# ── 전체 JSON 테스트 실행 ──────────────────────────────────────
accuracy_results = {}
token_results    = {}

total_correct = {m: 0 for m in models}
total_q       = 0
skipped_q     = 0

for json_path in json_files:
    file_id = os.path.splitext(os.path.basename(json_path))[0]

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f'  {file_id} 로드 실패: {e}')
        continue

    questions = data.get('questions', {})
    acc_file  = {}
    tok_file  = {}

    for q_str, q_data in questions.items():
        answer = q_data.get('answer')
        if answer not in ANSWER_TO_ORDER:
            skipped_q += 1
            continue

        segments = parse_csat_question(q_data)
        if segments is None:
            skipped_q += 1
            continue

        total_q += 1
        acc_q = {'answer': answer, 'answer_order': ANSWER_TO_ORDER[answer], 'models': {}}
        tok_q = {'models': {}}

        for mname, model in models.items():
            pred_order = predict_order(model, segments)
            pred_code  = order_to_code(pred_order)
            is_correct = (pred_code == answer)
            if is_correct:
                total_correct[mname] += 1

            attn_topk, grad_topk = aggregate_topk(model, segments, top_k=TOP_K)

            acc_q['models'][mname] = {
                'pred_order' : pred_order,
                'pred_code'  : pred_code,
                'correct'    : is_correct,
            }
            tok_q['models'][mname] = {
                'attn_top10' : [{'token': t, 'score': round(s, 5)} for t, s in attn_topk],
                'grad_top10' : [{'token': t, 'score': round(s, 5)} for t, s in grad_topk],
            }

        acc_file[q_str] = acc_q
        tok_file[q_str] = tok_q

    accuracy_results[file_id] = acc_file
    token_results[file_id]    = tok_file
    print(f'  {file_id}  ({len(acc_file)}문항 처리)')

print(f'\n총 {total_q}문항 처리 완료  (스킵: {skipped_q})')


# ── 정답률 요약 ────────────────────────────────────────────────
print(f'\n{"═"*50}')
print(f'  전체 정답률 요약  (총 {total_q}문항)')
print(f'{"═"*50}')
for mname in models:
    acc = total_correct[mname] / total_q * 100 if total_q else 0
    print(f'  {mname:<14} {total_correct[mname]:>4}/{total_q}  ({acc:.1f}%)')

print(f'\n{"─"*50}')
print('  파일별 정답률')
print(f'{"─"*50}')
for file_id, acc_file in accuracy_results.items():
    n = len(acc_file)
    if n == 0:
        continue
    per_model = {}
    for mname in models:
        c = sum(1 for q in acc_file.values() if q['models'].get(mname, {}).get('correct'))
        per_model[mname] = f'{c}/{n}'
    row = '  '.join(f'{m}:{v}' for m, v in per_model.items())
    print(f'  {file_id:<10}  {row}')


# ── 결과 저장 ──────────────────────────────────────────────────
acc_path = os.path.join(SAVE_DIR, 'accuracy_results.json')
with open(acc_path, 'w', encoding='utf-8') as f:
    json.dump(accuracy_results, f, ensure_ascii=False, indent=2)
print(f'\n정답 결과 저장: {acc_path}')

tok_path = os.path.join(SAVE_DIR, 'token_results.json')
with open(tok_path, 'w', encoding='utf-8') as f:
    json.dump(token_results, f, ensure_ascii=False, indent=2)
print(f'토큰 결과 저장: {tok_path}')

summary = {
    'total_questions' : total_q,
    'skipped'         : skipped_q,
    'overall_accuracy': {
        mname: {
            'correct' : total_correct[mname],
            'total'   : total_q,
            'acc_pct' : round(total_correct[mname] / total_q * 100, 2) if total_q else 0
        }
        for mname in models
    },
    'per_file_accuracy': {}
}
for file_id, acc_file in accuracy_results.items():
    n = len(acc_file)
    summary['per_file_accuracy'][file_id] = {
        mname: {
            'correct': sum(1 for q in acc_file.values()
                           if q['models'].get(mname, {}).get('correct')),
            'total'  : n
        }
        for mname in models
    }

sum_path = os.path.join(SAVE_DIR, 'summary.json')
with open(sum_path, 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f'요약 저장: {sum_path}')
