import json
import os
import re
from datetime import datetime

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import RobertaModel, RobertaTokenizer

from dataset import get_sent_boundary, get_span_representation
from model import FusionClassifier
from utils import mask_position_for_fusion


TRAIN_CONFIG = {
    "model_name": "roberta-large",
    "num_epochs": 12,
    "batch_size": 32,
    "learning_rate": 5e-5,
    "encoder_lr": 2e-6,
    "dropout": 0.1,
    "max_text_length": 256,
    "max_sent_num": 10,
    "max_rel_num": 10,
    "num_workers": 4,
}

def resolve_checkpoint_dir(base_dir):
    """Find and return a writable directory to store checkpoints."""
    candidate_dirs = [
        os.environ.get("VESSL_OUTPUT_DIR"),
        os.environ.get("VESSL_ARTIFACT_DIR"),
        os.environ.get("OUTPUT_DIR"),
        os.path.join(base_dir, "checkpoints"),
        os.path.join(os.getcwd(), "checkpoints"),
    ]

    for candidate in candidate_dirs:
        if not candidate:
            continue
        checkpoint_dir = (
            candidate
            if os.path.basename(candidate) == "checkpoints"
            else os.path.join(candidate, "checkpoints")
        )
        try:
            os.makedirs(checkpoint_dir, exist_ok=True)
            test_path = os.path.join(checkpoint_dir, ".write_test")
            with open(test_path, "w", encoding="utf-8") as file_obj:
                file_obj.write("ok")
            os.remove(test_path)
            return checkpoint_dir
        except OSError:
            continue

    raise RuntimeError("No writable checkpoint directory found.")


def append_log(log_paths, message):
    """Append a message to the specified log file paths."""
    for log_path in log_paths:
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(message + "\n")


def inspect_jsonl_file(file_name):
    """Check the status (total line count, valid JSON count, etc.) of a given JSONL file."""
    total_non_empty = 0
    valid_json = 0
    invalid_json = 0

    with open(file_name, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue
            total_non_empty += 1
            try:
                json.loads(line)
                valid_json += 1
            except json.JSONDecodeError:
                invalid_json += 1

    file_size_mb = os.path.getsize(file_name) / (1024 * 1024)
    print(f"[DATA CHECK] {file_name}")
    print(
        f"[DATA CHECK] size={file_size_mb:.2f} MB | non-empty lines={total_non_empty:,} | "
        f"valid json={valid_json:,} | invalid json={invalid_json:,}"
    )
    return {
        "size_mb": file_size_mb,
        "total_non_empty": total_non_empty,
        "valid_json": valid_json,
        "invalid_json": invalid_json,
    }


def get_rel_list(data_dir):
    """Collect and return a list of all discourse relations from parsed files in the data directory."""
    rels = {"entity", "expansion.conjunction"}

    for split in ["train", "dev", "test"]:
        path = os.path.join(data_dir, "parsed", f"parsed_{split}.json")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as file_obj:
            for line in file_obj:
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    continue
                for rel in sample.get("rels", []):
                    rels.add(str(rel).lower().strip())

    return sorted(rels)


def build_sample_features(
    sample,
    tokenizer,
    label_to_id,
    rel_to_id,
    max_text_length=256,
    max_sent_num=10,
    max_rel_num=10,
):
    """Generate tensor features from a single document sample dictionary for model training."""
    sents = sample.get("sents", [])
    if not sents:
        raise ValueError("Sample has no sentences.")

    whole_document, sent_start_ids, sent_end_ids = get_sent_boundary(sents, tokenizer)
    doc_res = tokenizer(
        text=whole_document,
        padding="max_length",
        truncation=True,
        max_length=max_text_length,
        return_tensors="pt",
    )

    input_ids = doc_res.input_ids.squeeze(0)
    attention_mask = doc_res.attention_mask.squeeze(0)

    np_sent_start_ids = np.zeros(max_sent_num, dtype=np.int32)
    np_sent_end_ids = np.ones(max_sent_num, dtype=np.int32)
    real_sent_num = min(len(sents), max_sent_num)
    np_sent_start_ids[:real_sent_num] = sent_start_ids[:real_sent_num]
    np_sent_end_ids[:real_sent_num] = sent_end_ids[:real_sent_num]

    fallback_rel_id = rel_to_id.get("entity", 0)
    rel_sent_ids = []
    for rel, span in zip(sample.get("rels", []), sample.get("spans", [])):
        if len(span) < 2:
            continue
        start_sent_id, end_sent_id = span[0], span[1]
        if start_sent_id == end_sent_id:
            continue
        rel_name = str(rel).lower().strip()
        rel_id = rel_to_id.get(rel_name, fallback_rel_id)
        rel_sent_ids.append((rel_id, start_sent_id, end_sent_id))

    expand_sent_mask, sent_rel_mask, rel_ids, positions = mask_position_for_fusion(
        max_sent_num,
        real_sent_num,
        max_rel_num,
        rel_sent_ids,
    )

    label_name = str(sample.get("score", "0")).lower().strip()
    label_id = label_to_id.get(label_name, 0)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "sent_start_ids": torch.tensor(np_sent_start_ids),
        "sent_end_ids": torch.tensor(np_sent_end_ids),
        "sent_mask": torch.tensor(expand_sent_mask),
        "sent_rel_mask": torch.tensor(sent_rel_mask),
        "rel_ids": torch.tensor(rel_ids),
        "pos_start": torch.tensor(positions[0]),
        "pos_end": torch.tensor(positions[1]),
        "label_id": torch.tensor(label_id),
    }


class DynamicCoherenceDataset(torch.utils.data.Dataset):
    """Dataset class that reads JSONL data files and converts them for PyTorch model training."""
    def __init__(
        self,
        file_name,
        tokenizer,
        label_to_id,
        rel_to_id,
        max_text_length=256,
        max_sent_num=10,
        max_rel_num=10,
    ):
        self.tokenizer = tokenizer
        self.label_to_id = label_to_id
        self.rel_to_id = rel_to_id
        self.max_text_length = max_text_length
        self.max_sent_num = max_sent_num
        self.max_rel_num = max_rel_num
        self.samples = []

        print(f"Loading data from {file_name}...")
        with open(file_name, "r", encoding="utf-8") as file_obj:
            for line in file_obj:
                if not line.strip():
                    continue
                try:
                    self.samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        print(f"Loaded {len(self.samples)} samples.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        features = build_sample_features(
            sample=self.samples[idx],
            tokenizer=self.tokenizer,
            label_to_id=self.label_to_id,
            rel_to_id=self.rel_to_id,
            max_text_length=self.max_text_length,
            max_sent_num=self.max_sent_num,
            max_rel_num=self.max_rel_num,
        )
        return (
            features["input_ids"],
            features["attention_mask"],
            features["sent_start_ids"],
            features["sent_end_ids"],
            features["sent_mask"],
            features["sent_rel_mask"],
            features["rel_ids"],
            features["pos_start"],
            features["pos_end"],
            features["label_id"],
        )


def encode_sent_vectors(encoder, input_ids, attention_mask, sent_start_ids, sent_end_ids):
    """Extract span representations corresponding to each sentence from a tokenized document using a pre-trained language model."""
    with torch.no_grad():
        doc_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
        return get_span_representation(
            span_starts=sent_start_ids,
            span_ends=sent_end_ids,
            hidden_states=doc_outputs.last_hidden_state,
            attention_mask=attention_mask,
        )


def evaluate(model, encoder, dataloader, device):
    """Evaluate batch-level pairwise loss and accuracy of the model using a given dataloader."""
    model.eval()
    encoder.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    loss_fct = torch.nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch = tuple(t.to(device) for t in batch)
            (
                input_ids,
                attention_mask,
                sent_start_ids,
                sent_end_ids,
                batch_sent_mask,
                batch_sent_rel_mask,
                batch_rel_ids,
                batch_start_pos,
                batch_end_pos,
                batch_label_ids,
            ) = batch

            sent_vectors = encode_sent_vectors(
                encoder,
                input_ids,
                attention_mask,
                sent_start_ids,
                sent_end_ids,
            )
            logits, _ = model(
                sent_vectors=sent_vectors,
                sent_mask=batch_sent_mask,
                rel_ids=batch_rel_ids,
                pos_start=batch_start_pos,
                pos_end=batch_end_pos,
                sent_rel_mask=batch_sent_rel_mask,
                flag="Eval",
            )

            loss = loss_fct(logits, batch_label_ids.float())
            total_loss += loss.item()
            preds = (logits > 0.0).long()
            correct += (preds == batch_label_ids).sum().item()
            total += batch_label_ids.size(0)

    avg_loss = total_loss / max(len(dataloader), 1)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy, correct, total


def evaluate_document_accuracy(
    model,
    encoder,
    dev_file,
    tokenizer,
    device,
    label_to_id,
    rel_to_id,
    config,
):
    """
    Evaluate Document-Level Accuracy.
    Considers it correct if the score of a positive sample is higher than the scores of all negative samples in the same group.
    """
    samples = []
    with open(dev_file, "r", encoding="utf-8") as file_obj:
        for line in file_obj:
            if not line.strip():
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    groups = {}
    for sample in samples:
        sample_id = sample.get("id", "")
        base_id = re.sub(r"_(pos|neg)_.*$", "", sample_id) or sample_id
        groups.setdefault(base_id, []).append(sample)

    def score_sample(sample):
        features = build_sample_features(
            sample=sample,
            tokenizer=tokenizer,
            label_to_id=label_to_id,
            rel_to_id=rel_to_id,
            max_text_length=config["max_text_length"],
            max_sent_num=config["max_sent_num"],
            max_rel_num=config["max_rel_num"],
        )

        input_ids = features["input_ids"].unsqueeze(0).to(device)
        attention_mask = features["attention_mask"].unsqueeze(0).to(device)
        sent_start_ids = features["sent_start_ids"].unsqueeze(0).to(device)
        sent_end_ids = features["sent_end_ids"].unsqueeze(0).to(device)
        sent_vectors = encode_sent_vectors(
            encoder,
            input_ids,
            attention_mask,
            sent_start_ids,
            sent_end_ids,
        )

        logits, _ = model(
            sent_vectors=sent_vectors,
            sent_mask=features["sent_mask"].unsqueeze(0).to(device),
            rel_ids=features["rel_ids"].unsqueeze(0).to(device),
            pos_start=features["pos_start"].unsqueeze(0).to(device),
            pos_end=features["pos_end"].unsqueeze(0).to(device),
            sent_rel_mask=features["sent_rel_mask"].unsqueeze(0).to(device),
            flag="Eval",
        )
        return logits.item()

    model.eval()
    encoder.eval()
    doc_correct = 0
    doc_total = 0
    skipped = 0

    with torch.no_grad():
        for _, group in tqdm(groups.items(), desc="Doc-Level Accuracy"):
            pos_samples = [sample for sample in group if str(sample.get("score", "0")).strip() == "1"]
            neg_samples = [sample for sample in group if str(sample.get("score", "0")).strip() == "0"]

            if not pos_samples or not neg_samples:
                skipped += 1
                continue

            pos_score = score_sample(pos_samples[0])
            neg_scores = [score_sample(sample) for sample in neg_samples]

            if pos_score > max(neg_scores):
                doc_correct += 1
            doc_total += 1

    doc_acc = doc_correct / doc_total if doc_total > 0 else 0.0
    print(
        f"\nDocument-Level Accuracy: {doc_acc:.4f} ({doc_correct}/{doc_total}) "
        f"[skipped {skipped} groups]"
    )
    return doc_acc, doc_correct, doc_total


def main():
    """Main function that executes the entire training pipeline."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    checkpoint_dir = resolve_checkpoint_dir(base_dir)
    log_paths = [os.path.join(base_dir, "training_log.txt")]
    append_log(log_paths, f"\n===== Run started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} =====")
    append_log(log_paths, f"Checkpoint directory: {checkpoint_dir}")
    print(f"Checkpoint directory: {checkpoint_dir}")

    model_name = TRAIN_CONFIG["model_name"]
    print(f"Loading {model_name} encoder and tokenizer...")
    tokenizer = RobertaTokenizer.from_pretrained(model_name)
    encoder = RobertaModel.from_pretrained(model_name).to(device)
    
    # Freeze all layers first
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Unfreeze the last 4 layers + pooler for fine-tuning
    num_layers = len(encoder.encoder.layer)
    unfreeze_from = num_layers - 4
    for i in range(unfreeze_from, num_layers):
        for param in encoder.encoder.layer[i].parameters():
            param.requires_grad = True
    for param in encoder.pooler.parameters():
        param.requires_grad = True
        
    print(f"Encoder: Frozen layers 0-{unfreeze_from-1}, Fine-tuning layers {unfreeze_from}-{num_layers-1} + pooler")

    label_list = ["0", "1"]
    label_to_id = {label: idx for idx, label in enumerate(label_list)}
    rel_list = get_rel_list(data_dir)
    rel_to_id = {rel: idx for idx, rel in enumerate(rel_list)}
    print(f"Discourse Relations detected ({len(rel_list)}): {rel_list}")

    train_file = os.path.join(data_dir, "parsed", "parsed_train.json")
    dev_file = os.path.join(data_dir, "parsed", "parsed_dev.json")
    train_file_stats = inspect_jsonl_file(train_file)
    dev_file_stats = inspect_jsonl_file(dev_file)

    print("Loading Training Dataset...")
    train_dataset = DynamicCoherenceDataset(
        file_name=train_file,
        tokenizer=tokenizer,
        label_to_id=label_to_id,
        rel_to_id=rel_to_id,
        max_text_length=TRAIN_CONFIG["max_text_length"],
        max_sent_num=TRAIN_CONFIG["max_sent_num"],
        max_rel_num=TRAIN_CONFIG["max_rel_num"],
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    print("Loading Dev Dataset...")
    dev_dataset = DynamicCoherenceDataset(
        file_name=dev_file,
        tokenizer=tokenizer,
        label_to_id=label_to_id,
        rel_to_id=rel_to_id,
        max_text_length=TRAIN_CONFIG["max_text_length"],
        max_sent_num=TRAIN_CONFIG["max_sent_num"],
        max_rel_num=TRAIN_CONFIG["max_rel_num"],
    )
    dev_dataloader = DataLoader(
        dev_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=False,
        num_workers=TRAIN_CONFIG["num_workers"],
        pin_memory=torch.cuda.is_available(),
    )

    print(f"[DATA CHECK] len(train_dataset)={len(train_dataset):,} | len(dev_dataset)={len(dev_dataset):,}")
    print(f"[DATA CHECK] train valid-json match={len(train_dataset) == train_file_stats['valid_json']}")
    print(f"[DATA CHECK] dev valid-json match={len(dev_dataset) == dev_file_stats['valid_json']}")
    print(
        f"[DATA CHECK] train batches/epoch={len(train_dataloader):,} | "
        f"dev batches={len(dev_dataloader):,} | batch_size={TRAIN_CONFIG['batch_size']}"
    )

    class Args:
        pass

    args = Args()
    args.input_size = encoder.config.hidden_size
    args.hidden_size = 256
    args.embed_dim = 300
    args.max_sent_num = TRAIN_CONFIG["max_sent_num"]
    args.max_rel_num = TRAIN_CONFIG["max_rel_num"]
    args.dropout = TRAIN_CONFIG["dropout"]
    args.rel_list = rel_list

    print("Initializing Coherence Fusion Model...")
    model = FusionClassifier(args).to(device)
    
    # Differential LR: very small encoder LR to avoid catastrophic forgetting (to12)
    encoder_params = [p for p in encoder.parameters() if p.requires_grad]
    optimizer = AdamW([
        {'params': encoder_params, 'lr': TRAIN_CONFIG["encoder_lr"], 'weight_decay': 0.01},
        {'params': model.parameters(), 'lr': TRAIN_CONFIG["learning_rate"], 'weight_decay': 0.01},
    ])
    
    # Mixed precision & Margin Loss
    scaler = torch.cuda.amp.GradScaler()
    ranking_loss_fct = torch.nn.MarginRankingLoss(margin=1.0)
    
    # Cosine LR Scheduler with Warmup
    total_steps = len(train_dataloader) * TRAIN_CONFIG["num_epochs"]
    warmup_steps = total_steps // 10
    from transformers import get_cosine_schedule_with_warmup
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    print(
        f"[TRAIN CONFIG] epochs={TRAIN_CONFIG['num_epochs']} | "
        f"batch_size={TRAIN_CONFIG['batch_size']} | fusion_lr={TRAIN_CONFIG['learning_rate']} | encoder_lr={TRAIN_CONFIG['encoder_lr']}"
    )
    append_log(
        log_paths,
        f"Training config: epochs={TRAIN_CONFIG['num_epochs']}, "
        f"batch_size={TRAIN_CONFIG['batch_size']}, fusion_lr={TRAIN_CONFIG['learning_rate']}, encoder_lr={TRAIN_CONFIG['encoder_lr']}",
    )

    # ================= [Auto-Resume Logic] =================
    start_epoch = 1
    best_pairwise_acc = float("-inf")
    latest_ckpt_path = os.path.join(checkpoint_dir, "coherence_model_latest.pk")

    if os.path.exists(latest_ckpt_path):
        print(f"Resuming from checkpoint: {latest_ckpt_path}")
        append_log(log_paths, f"Resuming from checkpoint: {latest_ckpt_path}")
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "encoder_state_dict" in ckpt:
            encoder.load_state_dict(ckpt["encoder_state_dict"])
            print("  Encoder fine-tuned weights restored.")
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print("  Optimizer state restored.")
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            print("  Scheduler state restored.")
        if "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            print("  AMP scaler state restored.")
        start_epoch = ckpt.get("epoch", 0) + 1
        best_pairwise_acc = ckpt.get("best_pairwise_acc", float("-inf"))
        print(f"Resumed at epoch {start_epoch} (Best Pairwise Acc so far: {best_pairwise_acc:.4f})")
    else:
        print("No checkpoint found. Starting from scratch.")
    # =======================================================
    
    for epoch in range(start_epoch, TRAIN_CONFIG["num_epochs"] + 1):
        model.train()
        encoder.train()  # Fine-tuning last 4 layers: must be in train mode for Dropout
        total_train_loss = 0.0

        mid_eval_interval = 5000  # 매 N 배치마다 중간 val 평가
        train_iter = tqdm(train_dataloader, desc=f"Epoch {epoch} Training")
        for step, batch in enumerate(train_iter):
            batch = tuple(t.to(device) for t in batch)
            (
                input_ids,
                attention_mask,
                sent_start_ids,
                sent_end_ids,
                batch_sent_mask,
                batch_sent_rel_mask,
                batch_rel_ids,
                batch_start_pos,
                batch_end_pos,
                batch_label_ids,
            ) = batch

            with torch.cuda.amp.autocast():
                # encoder를 직접 호출 (encode_sent_vectors는 no_grad로 감싸져 있어
                # 학습 루프에서 사용하면 encoder gradient가 전혀 흐르지 않음)
                doc_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
                sent_vectors = get_span_representation(
                    span_starts=sent_start_ids,
                    span_ends=sent_end_ids,
                    hidden_states=doc_outputs.last_hidden_state,
                    attention_mask=attention_mask,
                )

                outputs = model(
                    sent_vectors=sent_vectors,
                    sent_mask=batch_sent_mask,
                    rel_ids=batch_rel_ids,
                    pos_start=batch_start_pos,
                    pos_end=batch_end_pos,
                    sent_rel_mask=batch_sent_rel_mask,
                    labels=batch_label_ids,
                    flag="Train",
                )
                
                bce_loss = outputs[0]
                logits = outputs[1]
                
                # Margin Ranking Loss calculation
                pos_mask = (batch_label_ids == 1)
                neg_mask = (batch_label_ids == 0)
                if pos_mask.any() and neg_mask.any():
                    pos_logits = logits[pos_mask]
                    neg_logits = logits[neg_mask]
                    min_len = min(len(pos_logits), len(neg_logits))
                    ranking_loss = ranking_loss_fct(
                        pos_logits[:min_len],
                        neg_logits[:min_len],
                        torch.ones(min_len, device=device)
                    )
                    loss = bce_loss + 0.5 * ranking_loss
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
            train_iter.set_postfix({"loss": f"{loss.item():.4f}"})

            # 중간 val 평가: 매 mid_eval_interval 배치마다 dev loss/accuracy 출력
            if (step + 1) % mid_eval_interval == 0:
                mid_loss, mid_acc, mid_correct, mid_total = evaluate(
                    model, encoder, dev_dataloader, device
                )
                avg_so_far = total_train_loss / (step + 1)
                print(
                    f"  [Epoch {epoch} | Step {step+1}] "
                    f"Train Loss (avg so far): {avg_so_far:.4f} | "
                    f"Dev Loss: {mid_loss:.4f} | "
                    f"Dev Pairwise Acc: {mid_acc * 100:.2f}% ({mid_correct}/{mid_total})"
                )
                append_log(
                    log_paths,
                    f"  [Epoch {epoch} | Step {step+1}] "
                    f"Train Loss (avg): {avg_so_far:.4f} | "
                    f"Dev Loss: {mid_loss:.4f} | "
                    f"Dev Pairwise Acc: {mid_acc * 100:.2f}%",
                )
                model.train()
                encoder.train()

        avg_train_loss = total_train_loss / max(len(train_dataloader), 1)
        dev_loss, dev_acc, dev_correct, dev_total = evaluate(model, encoder, dev_dataloader, device)

        print(f"\nEpoch {epoch} Summary:")
        print(f" Train Loss: {avg_train_loss:.4f}")
        print(f" Dev Loss:   {dev_loss:.4f} | Dev Pairwise Accuracy: {dev_acc * 100:.2f}% ({dev_correct}/{dev_total})")

        append_log(
            log_paths,
            f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | "
            f"Dev Pairwise Acc: {dev_acc * 100:.2f}%",
        )

        save_dict = {
            "model_state_dict": model.state_dict(),
            "encoder_state_dict": encoder.state_dict(),      # to12: encoder weights 포함
            "optimizer_state_dict": optimizer.state_dict(),  # to12: resume 완전 복원용
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "epoch": epoch,
            "best_pairwise_acc": max(best_pairwise_acc, dev_acc),
            "train_config": TRAIN_CONFIG,
            "rel_list": rel_list,
        }
        latest_path = os.path.join(checkpoint_dir, "coherence_model_latest.pk")
        torch.save(save_dict, latest_path)
        print(f"Latest checkpoint saved to: {latest_path}")

        if dev_acc > best_pairwise_acc:
            best_pairwise_acc = dev_acc
            best_path = os.path.join(checkpoint_dir, "coherence_model_best.pk")
            torch.save(save_dict, best_path)
            print(f"New best Pairwise Acc: {dev_acc:.4f}. Saved to: {best_path}")

    # ================= [모든 에폭 완료 후 Doc-Level Accuracy 최종 평가] =================
    print("\n" + "="*60)
    print("All epochs done. Running final Document-Level Accuracy evaluation...")
    print("="*60)
    doc_acc, doc_correct, doc_total = evaluate_document_accuracy(
        model=model,
        encoder=encoder,
        dev_file=dev_file,
        tokenizer=tokenizer,
        device=device,
        label_to_id=label_to_id,
        rel_to_id=rel_to_id,
        config=TRAIN_CONFIG,
    )
    append_log(
        log_paths,
        f"[FINAL] Dev Doc Acc: {doc_acc * 100:.2f}% ({doc_correct}/{doc_total})",
    )
    print(f"[FINAL] Dev Document-Level Accuracy: {doc_acc * 100:.2f}% ({doc_correct}/{doc_total})")


if __name__ == "__main__":
    main()
