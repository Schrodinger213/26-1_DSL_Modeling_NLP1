"""
finetune1_pipeline.py
──────────────────────────────────────────────────────────
[1차 수능 도메인 파인튜닝]

train_epoch_save.py 로 학습된 coherence_model_epoch_N.pk 를
불러온 뒤, 수능 파인튜닝 1차 데이터로 추가 학습합니다.

  데이터:
    data/parsed/parsed_finetune1_train.json
    data/parsed/parsed_finetune1_dev.json

  출력:
    checkpoints/coherence_model_finetune1.pk   (최종 / best)

실행:
  python finetune1_pipeline.py                          # 자동 체크포인트 탐색
  python finetune1_pipeline.py --ckpt path/epoch_7.pk  # 직접 지정
  python finetune1_pipeline.py --epochs 5
──────────────────────────────────────────────────────────
"""

import argparse
import json
import os
import re
from datetime import datetime

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer, get_cosine_schedule_with_warmup

from dataset import get_sent_boundary, get_span_representation
from model import FusionClassifier
from utils import mask_position_for_fusion


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
FINETUNE1_CONFIG = {
    "model_name":      "roberta-large",
    "num_epochs":      5,
    "batch_size":      32,
    "learning_rate":   1e-5,
    "encoder_lr":      1e-6,
    "dropout":         0.1,
    "max_text_length": 256,
    "max_sent_num":    10,
    "max_rel_num":     10,
    "num_workers":     0,
}


# ──────────────────────────────────────────────
# 유틸
# ──────────────────────────────────────────────

def resolve_checkpoint_dir(base_dir: str) -> str:
    candidates = [
        os.environ.get("VESSL_OUTPUT_DIR"),
        os.environ.get("VESSL_ARTIFACT_DIR"),
        os.environ.get("OUTPUT_DIR"),
        os.path.join(base_dir, "checkpoints"),
        os.path.join(os.getcwd(), "checkpoints"),
    ]
    for c in candidates:
        if not c:
            continue
        d = c if os.path.basename(c) == "checkpoints" else os.path.join(c, "checkpoints")
        try:
            os.makedirs(d, exist_ok=True)
            t = os.path.join(d, ".write_test")
            with open(t, "w") as f:
                f.write("ok")
            os.remove(t)
            return d
        except OSError:
            continue
    raise RuntimeError("No writable checkpoint directory found.")


def append_log(path: str, message: str):
    with open(path, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def get_rel_list(data_dir: str) -> list[str]:
    rels = {"entity", "expansion.conjunction"}
    targets = []
    for split in ["train", "dev", "test"]:
        targets.append(os.path.join(data_dir, "parsed", f"parsed_{split}.json"))
    for split in ["train", "dev"]:
        targets.append(os.path.join(data_dir, "parsed", f"parsed_finetune1_{split}.json"))

    for path in targets:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    s = json.loads(line)
                    for r in s.get("rels", []):
                        rels.add(str(r).lower().strip())
                except json.JSONDecodeError:
                    continue
    return sorted(rels)


def find_best_base_ckpt(ckpt_dir: str) -> str | None:
    """epoch_N.pk 중 가장 높은 N을 반환. 없으면 best/latest .pk 탐색."""
    best_ep, best_path = -1, None
    if os.path.exists(ckpt_dir):
        for fname in os.listdir(ckpt_dir):
            m = re.match(r"coherence_model_epoch_(\d+)\.pk$", fname)
            if m:
                ep = int(m.group(1))
                if ep > best_ep:
                    best_ep, best_path = ep, os.path.join(ckpt_dir, fname)
        if best_path:
            return best_path
        # fallback
        for fname in ["coherence_model_best.pk", "coherence_model_latest.pk",
                      "coherence_model_best.pt", "coherence_model_latest.pt"]:
            p = os.path.join(ckpt_dir, fname)
            if os.path.exists(p):
                return p
    return None


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

def build_sample_features(sample, tokenizer, label_to_id, rel_to_id, cfg):
    sents = sample.get("sents", [])
    if not sents:
        raise ValueError("No sents in sample")

    whole_document, sent_start_ids, sent_end_ids = get_sent_boundary(sents, tokenizer)
    doc_res = tokenizer(
        text=whole_document, padding="max_length", truncation=True,
        max_length=cfg["max_text_length"], return_tensors="pt",
    )
    input_ids      = doc_res.input_ids.squeeze(0)
    attention_mask = doc_res.attention_mask.squeeze(0)

    max_sn, max_rn = cfg["max_sent_num"], cfg["max_rel_num"]
    np_ss = np.zeros(max_sn, dtype=np.int32)
    np_se = np.ones(max_sn,  dtype=np.int32)
    real_sn = min(len(sents), max_sn)
    np_ss[:real_sn] = sent_start_ids[:real_sn]
    np_se[:real_sn] = sent_end_ids[:real_sn]

    fallback = rel_to_id.get("entity", 0)
    rel_sent_ids = []
    for rel, span in zip(sample.get("rels", []), sample.get("spans", [])):
        if len(span) < 2 or span[0] == span[1]:
            continue
        rel_sent_ids.append((rel_to_id.get(str(rel).lower().strip(), fallback), span[0], span[1]))

    expand_sent_mask, sent_rel_mask, rel_ids, positions = mask_position_for_fusion(
        max_sn, real_sn, max_rn, rel_sent_ids
    )
    label_id = label_to_id.get(str(sample.get("score", "0")).strip(), 0)

    return (
        input_ids, attention_mask,
        torch.tensor(np_ss), torch.tensor(np_se),
        torch.tensor(expand_sent_mask), torch.tensor(sent_rel_mask),
        torch.tensor(rel_ids), torch.tensor(positions[0]), torch.tensor(positions[1]),
        torch.tensor(label_id),
    )


class Finetune1Dataset(torch.utils.data.Dataset):
    def __init__(self, file_name, tokenizer, label_to_id, rel_to_id, cfg):
        self.tokenizer   = tokenizer
        self.label_to_id = label_to_id
        self.rel_to_id   = rel_to_id
        self.cfg         = cfg
        self.samples     = []
        print(f"Loading {file_name} ...")
        with open(file_name, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    self.samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        print(f"  → {len(self.samples):,} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return build_sample_features(
            self.samples[idx], self.tokenizer,
            self.label_to_id, self.rel_to_id, self.cfg
        )


# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, encoder, dataloader, device):
    model.eval(); encoder.eval()
    total_loss, correct, total = 0.0, 0, 0
    loss_fct = torch.nn.BCEWithLogitsLoss()
    for batch in tqdm(dataloader, desc="Eval"):
        batch = tuple(t.to(device) for t in batch)
        (inp, msk, ss, se, smsk, srmsk, rids, ps, pe, lbl) = batch
        doc_out = encoder(input_ids=inp, attention_mask=msk)
        sv = get_span_representation(ss, se, doc_out.last_hidden_state, msk)
        logits, _ = model(sent_vectors=sv, sent_mask=smsk, rel_ids=rids,
                          pos_start=ps, pos_end=pe, sent_rel_mask=srmsk, flag="Eval")
        total_loss += loss_fct(logits, lbl.float()).item()
        preds = (logits > 0.0).long()
        correct += (preds == lbl).sum().item()
        total   += lbl.size(0)
    avg = total_loss / max(len(dataloader), 1)
    acc = correct / total if total > 0 else 0.0
    return avg, acc, correct, total


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",       type=str, default=None)
    parser.add_argument("--epochs",     type=int, default=FINETUNE1_CONFIG["num_epochs"])
    parser.add_argument("--batch_size", type=int, default=FINETUNE1_CONFIG["batch_size"])
    args_cli = parser.parse_args()

    cfg = dict(FINETUNE1_CONFIG)
    cfg["num_epochs"] = args_cli.epochs
    cfg["batch_size"] = args_cli.batch_size

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    base_dir       = os.path.dirname(os.path.abspath(__file__))
    data_dir       = os.path.join(base_dir, "data")
    checkpoint_dir = resolve_checkpoint_dir(base_dir)
    log_path       = os.path.join(base_dir, "finetune1_log.txt")

    append_log(log_path, f"\n===== Finetune1 started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")

    # ── Encoder ──────────────────────────────────────────────────
    print(f"Loading {cfg['model_name']} ...")
    tokenizer = RobertaTokenizer.from_pretrained(cfg["model_name"])
    encoder   = RobertaModel.from_pretrained(cfg["model_name"]).to(device)

    for param in encoder.parameters():
        param.requires_grad = False
    num_layers = len(encoder.encoder.layer)
    for i in range(num_layers - 4, num_layers):  # 4개 레이어 (구버전 설정 복원)
        for p in encoder.encoder.layer[i].parameters():
            p.requires_grad = True
    for p in encoder.pooler.parameters():
        p.requires_grad = True

    # ── Rel list ─────────────────────────────────────────────────
    label_list  = ["0", "1"]
    label_to_id = {l: i for i, l in enumerate(label_list)}
    rel_list    = get_rel_list(data_dir)
    rel_to_id   = {r: i for i, r in enumerate(rel_list)}
    print(f"Relations ({len(rel_list)}): {rel_list}")

    # ── 데이터 로드 (finetune1) ───────────────────────────────────
    train_file = os.path.join(data_dir, "parsed", "parsed_finetune1_train.json")
    dev_file   = os.path.join(data_dir, "parsed", "parsed_finetune1_dev.json")
    for f in [train_file, dev_file]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"파일 없음: {f}\n  먼저 파인튜닝 데이터 준비 스크립트를 실행하세요.")

    train_dataset = Finetune1Dataset(train_file, tokenizer, label_to_id, rel_to_id, cfg)
    dev_dataset   = Finetune1Dataset(dev_file,   tokenizer, label_to_id, rel_to_id, cfg)
    train_loader  = DataLoader(train_dataset, batch_size=cfg["batch_size"],
                               shuffle=True, num_workers=cfg["num_workers"],
                               pin_memory=torch.cuda.is_available())
    dev_loader    = DataLoader(dev_dataset, batch_size=cfg["batch_size"],
                               shuffle=False, num_workers=cfg["num_workers"],
                               pin_memory=torch.cuda.is_available())
    print(f"Train: {len(train_dataset):,} pairs | Dev: {len(dev_dataset):,} pairs")

    # ── 모델 초기화 ───────────────────────────────────────────────
    class Args: pass
    ma = Args()
    ma.input_size   = encoder.config.hidden_size
    ma.hidden_size  = 256
    ma.embed_dim    = 300
    ma.max_sent_num = cfg["max_sent_num"]
    ma.max_rel_num  = cfg["max_rel_num"]
    ma.dropout      = cfg["dropout"]
    ma.rel_list     = rel_list
    model = FusionClassifier(ma).to(device)

    # ── 베이스 체크포인트 로드 (model + encoder 가중치만) ──────────
    base_ckpt_path = args_cli.ckpt or find_best_base_ckpt(checkpoint_dir)
    if base_ckpt_path and os.path.exists(base_ckpt_path):
        print(f"Loading base checkpoint: {base_ckpt_path}")
        ckpt = torch.load(base_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "encoder_state_dict" in ckpt:
            encoder.load_state_dict(ckpt["encoder_state_dict"])
            print(f"  ✅ Encoder restored (epoch={ckpt.get('epoch','?')})")
        else:
            print("  ℹ️  encoder_state_dict 없음 — pretrained RoBERTa 사용")
        # 옵티마이저·스케줄러는 의도적으로 로드하지 않음 (fresh start)
    else:
        print("[WARN] 베이스 체크포인트 없음 — 비훈련 가중치로 시작")

    # ── Optimizer & Scheduler (항상 fresh) ───────────────────────
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = AdamW([
        {"params": encoder_params,       "lr": cfg["encoder_lr"],    "weight_decay": 0.01},
        {"params": model.parameters(),   "lr": cfg["learning_rate"], "weight_decay": 0.01},
    ])
    scaler           = torch.cuda.amp.GradScaler()
    ranking_loss_fct = torch.nn.MarginRankingLoss(margin=1.0)  # 1.5는 loss 불안정, 복원

    total_steps  = len(train_loader) * cfg["num_epochs"]
    warmup_steps = total_steps // 10
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(f"\n{'='*60}")
    print(f" Finetune1: epochs={cfg['num_epochs']} | batch={cfg['batch_size']}")
    print(f" fusion_lr={cfg['learning_rate']} | encoder_lr={cfg['encoder_lr']}")
    print(f"{'='*60}\n")

    best_acc = -1.0

    for epoch in range(1, cfg["num_epochs"] + 1):
        model.train(); encoder.train()
        total_train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            batch = tuple(t.to(device) for t in batch)
            (inp, msk, ss, se, smsk, srmsk, rids, ps, pe, lbl) = batch

            with torch.cuda.amp.autocast():
                doc_out = encoder(input_ids=inp, attention_mask=msk)
                sv = get_span_representation(ss, se, doc_out.last_hidden_state, msk)
                outputs  = model(sent_vectors=sv, sent_mask=smsk, rel_ids=rids,
                                 pos_start=ps, pos_end=pe, sent_rel_mask=srmsk,
                                 labels=lbl, flag="Train")
                bce_loss = outputs[0]
                logits   = outputs[1]

                pos_mask = (lbl == 1)
                neg_mask = (lbl == 0)
                if pos_mask.any() and neg_mask.any():
                    n = min(pos_mask.sum(), neg_mask.sum())
                    ranking_loss = ranking_loss_fct(
                        logits[pos_mask][:n], logits[neg_mask][:n],
                        torch.ones(n, device=device),
                    )
                    loss = bce_loss + 1.0 * ranking_loss
                else:
                    loss = bce_loss

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + encoder_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = total_train_loss / max(len(train_loader), 1)
        dev_loss, dev_acc, dev_ok, dev_tot = evaluate(model, encoder, dev_loader, device)

        print(f"\nEpoch {epoch} | Train Loss: {avg_loss:.4f} | "
              f"Dev Loss: {dev_loss:.4f} | Dev Pairwise Acc: {dev_acc*100:.2f}% ({dev_ok}/{dev_tot})\n")
        append_log(log_path,
                   f"Epoch {epoch} | Train Loss: {avg_loss:.4f} | "
                   f"Dev Pairwise Acc: {dev_acc*100:.2f}%")

        # ── 저장: 항상 finetune1.pk 로 덮어쓰기 + best 따로 ────────
        save_dict = {
            "model_state_dict":   model.state_dict(),
            "encoder_state_dict": encoder.state_dict(),
            "epoch":              epoch,
            "dev_pairwise_acc":   dev_acc,
            "finetune1_config":   cfg,
            "rel_list":           rel_list,
        }

        ft1_path = os.path.join(checkpoint_dir, "coherence_model_finetune1.pk")
        torch.save(save_dict, ft1_path)
        print(f"  Saved: {ft1_path}")


        if dev_acc > best_acc:
            best_acc  = dev_acc
            best_path = os.path.join(checkpoint_dir, "coherence_model_finetune1_best.pk")
            torch.save(save_dict, best_path)
            print(f"  🔥 Best! {dev_acc*100:.2f}% → {best_path}")


    print(f"\n{'='*60}")
    print(f"✅ Finetune1 Done! Best Pairwise Acc: {best_acc*100:.2f}%")
    print(f"   coherence_model_finetune1.pk (최종)")
    print(f"   coherence_model_finetune1_best.pk (최고)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
