import json
import os
import torch
import itertools
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer
from model import FusionClassifier

def get_rel_list(data_dir=None):
    rels = {"entity", "expansion.conjunction"}

    if data_dir is not None:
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

def get_sent_boundary(sents, tokenizer):
    whole_document = " ".join(sents)
    cur_text = ""
    sent_start_ids = []
    sent_end_ids = []
    for sent in sents:
        if cur_text == "":
            start_pos = 1
        else:
            start_pos = 1 + len(tokenizer.tokenize(cur_text))
        cur_text = cur_text + " " + sent
        end_pos = 1 + len(tokenizer.tokenize(cur_text))
        sent_start_ids.append(start_pos)
        sent_end_ids.append(end_pos)
    return (whole_document, sent_start_ids, sent_end_ids)

def inter_sentential_rels(rels, spans):
    rel_sent_ids = []
    for rel, span in zip(rels, spans):
        start_sent_id = span[0]
        end_sent_id = span[1]
        if start_sent_id != end_sent_id:
            rel_sent_ids.append((rel, start_sent_id, end_sent_id))
    return rel_sent_ids

def get_span_representation(span_starts, span_ends, hidden_states, attention_mask):
    N = hidden_states.size(0)
    M = span_starts.size(1)
    input_len = torch.sum(attention_mask, dim=-1).to(hidden_states.device)  
    span_offset = torch.cumsum(input_len, dim=0).to(hidden_states.device)  
    span_offset -= input_len
    span_starts_offset = span_starts + span_offset.unsqueeze(1)
    span_ends_offset = span_ends + span_offset.unsqueeze(1)
    span_starts_offset = span_starts_offset.view(-1)
    span_ends_offset = span_ends_offset.view(-1)
    span_width = span_ends_offset - span_starts_offset
    max_span_width = torch.max(span_width)
    
    batch_size = hidden_states.size(0)
    seq_length = hidden_states.size(1)
    flat_emb = hidden_states.reshape(batch_size*seq_length, -1)
    flat_emb_mask = attention_mask.reshape(batch_size * seq_length)
    flat_hidden_states = flat_emb[flat_emb_mask.nonzero().squeeze(), :]
    
    flat_length = flat_hidden_states.size(0)
    span_indices = torch.arange(max_span_width).unsqueeze(0).to(hidden_states.device) + span_starts_offset.unsqueeze(1)
    span_indices = torch.min(span_indices, (flat_length - 1) * torch.ones_like(span_indices))  
    span_vectors = flat_hidden_states[span_indices, :]  
    span_mask = torch.arange(max_span_width).to(hidden_states.device)
    span_mask = span_mask < span_width.unsqueeze(-1)  

    expanded_span_mask = span_mask.unsqueeze(2)  
    masked_span_vectors = span_vectors * expanded_span_mask  
    avg_span_vectors = torch.sum(masked_span_vectors, dim=1) / span_width.unsqueeze(1)  
    avg_span_vectors = avg_span_vectors.view(N, M, -1)
    return avg_span_vectors

def mask_position_for_fusion(max_sent_num, real_sent_num, max_rel_num, rel_sent_ids):
    import numpy as np
    expand_sent_mask = np.zeros(max_sent_num+max_rel_num, dtype=np.int32)
    expand_sent_mask[:real_sent_num] = 1
    sent_mask = np.zeros(max_sent_num, dtype=np.int32)
    sent_mask[:real_sent_num] = 1

    real_rel_num = len(rel_sent_ids)
    if len(rel_sent_ids) > max_rel_num:
        rel_sent_ids = rel_sent_ids[:max_rel_num]
        real_rel_num = max_rel_num
    rel_ids = np.zeros(max_rel_num, dtype=np.int32)
    sent_sent = np.expand_dims(sent_mask, axis=0).repeat(max_sent_num, axis=0)
    rel_mask = np.zeros(max_rel_num, dtype=np.int32)
    rel_mask[:real_rel_num] = 1
    rel_rel = np.expand_dims(rel_mask, axis=0).repeat(max_rel_num, axis=0)
    sent_rel = np.zeros((max_sent_num, max_rel_num), dtype=np.int32)
    rel_sent = np.zeros((max_rel_num, max_sent_num), dtype=np.int32)

    for idx, item in enumerate(rel_sent_ids):
        rel_ids[idx] = item[0]
        start_sent_id = item[1]
        end_sent_id = item[2]
        if end_sent_id >= max_sent_num:
            continue
        sent_rel[start_sent_id][idx] = 1
        sent_rel[end_sent_id][idx] = 1
        rel_sent[idx][start_sent_id] = 1
        rel_sent[idx][end_sent_id] = 1
    fusion_sent_mask = np.concatenate((sent_sent, sent_rel), axis=1) 
    fusion_rel_mask = np.concatenate((rel_sent, rel_rel), axis=1) 
    sent_rel_mask = np.concatenate((fusion_sent_mask, fusion_rel_mask), axis=0) 

    sent_pos = np.arange(0, max_sent_num)
    rel_start_pos = np.arange(0, max_rel_num)
    rel_end_pos = np.arange(0, max_rel_num)
    for idx, item in enumerate(rel_sent_ids):
        start_sent_id = item[1]
        end_sent_id = item[2]
        rel_start_pos[idx] = start_sent_id
        rel_end_pos[idx] = end_sent_id

    merged_start_pos = np.concatenate((sent_pos, rel_start_pos), axis=0)
    merged_end_pos = np.concatenate((sent_pos, rel_end_pos), axis=0)
    return expand_sent_mask, sent_rel_mask, rel_ids, (merged_start_pos, merged_end_pos)

class CSATInferenceModel:
    def __init__(self, checkpoint_path=None):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Initializing CSAT Inference Model on {self.device}...")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_dir, "data")
        
        # Load RoBERTa-large Backbone
        self.model_name = "roberta-large"
        self.tokenizer = RobertaTokenizer.from_pretrained(self.model_name)
        self.encoder = RobertaModel.from_pretrained(self.model_name)
        self.encoder.to(self.device)
        self.encoder.eval()
        
        # Load Zero-Shot Parser
        from transformers import pipeline
        import warnings
        warnings.filterwarnings("ignore")
        import transformers
        transformers.logging.set_verbosity_error()
        self.parser = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0 if torch.cuda.is_available() else -1)
        
        # Checkpoint 로드 (rel_list를 checkpoint에서 먼저 가져오려고 시도)
        ckpt = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"Loading checkpoint: {checkpoint_path}")
            try:
                ckpt = torch.load(checkpoint_path, map_location=self.device)
            except Exception as e:
                print(f"  [ERROR] Failed to load checkpoint: {e}")
                ckpt = None

        # rel_list: 체크포인트에 있으면 우선 사용, 없으면 data/ 폴더에서 수집
        if ckpt is not None and "rel_list" in ckpt:
            self.rel_list = ckpt["rel_list"]
            print(f"  ✅ rel_list restored from checkpoint ({len(self.rel_list)} rels)")
        else:
            self.rel_list = get_rel_list(data_dir)
            print(f"  ℹ️  rel_list loaded from data dir ({len(self.rel_list)} rels)")
        
        # Initialize Fusion Model
        class Args: pass
        self.args = Args()
        self.args.input_size = self.encoder.config.hidden_size
        self.args.hidden_size = 256
        self.args.embed_dim = 300
        self.args.max_sent_num = 10
        self.args.max_rel_num = 10
        self.args.dropout = 0.1
        self.args.rel_list = self.rel_list
        
        self.fusion_model = FusionClassifier(self.args)
        
        if ckpt is not None:
            if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
                self.fusion_model.load_state_dict(ckpt['model_state_dict'])
                print(f"  ✅ FusionClassifier weights restored! (epoch={ckpt.get('epoch', '?')})")
                if 'encoder_state_dict' in ckpt:
                    self.encoder.load_state_dict(ckpt['encoder_state_dict'])
                    print("  ✅ Encoder fine-tuned weights restored!")
                else:
                    print("  ℹ️  No encoder_state_dict — using pretrained RoBERTa")
            else:
                # 아주 구 버전: plain state_dict
                self.fusion_model.load_state_dict(ckpt)
                print("  ✅ FusionClassifier weights restored (plain state_dict format)")
        else:
            print("  ⚠️  No checkpoint loaded. Using untrained weights.")
            
        self.fusion_model.to(self.device)
        self.fusion_model.eval()

    def _prepare_inputs(self, chunk1, chunk2):
        import numpy as np
        text_input = f"{chunk1} {chunk2}"
        candidate_labels = ["Expansion", "Contingency", "Comparison", "Temporal"]
        try:
            result = self.parser(text_input, candidate_labels)
            rel_label = result["labels"][0].lower().strip()
        except Exception:
            rel_label = "entity"
            
        if rel_label not in self.rel_list:
            if "expansion" in rel_label: rel_label = "expansion"
            else: rel_label = "entity"

        sents = [chunk1, chunk2]
        sent_res = get_sent_boundary(sents, self.tokenizer)
        text = sent_res[0]
        sent_start_ids, sent_end_ids = sent_res[1], sent_res[2]
        
        doc_res = self.tokenizer(text=text, padding="max_length", truncation=True, max_length=256, return_tensors="pt")
        input_ids = doc_res.input_ids.to(self.device)
        attention_mask = doc_res.attention_mask.to(self.device)
        
        np_sent_start_ids = np.zeros(self.args.max_sent_num, dtype=np.int32)
        np_sent_end_ids = np.ones(self.args.max_sent_num, dtype=np.int32)
        sent_mask = np.zeros(self.args.max_sent_num, dtype=np.int32)
        
        sent_mask[:2] = 1
        np_sent_start_ids[:2] = sent_start_ids
        np_sent_end_ids[:2] = sent_end_ids
        
        rel_sent_ids = [(self.rel_list.index(rel_label), 0, 1)]
        expand_sent_mask, sent_rel_mask, rel_ids, positions = mask_position_for_fusion(
            self.args.max_sent_num, 2, self.args.max_rel_num, rel_sent_ids
        )
        return input_ids, attention_mask, np_sent_start_ids, np_sent_end_ids, expand_sent_mask, sent_rel_mask, rel_ids, positions

    def get_pairwise_score(self, chunk1, chunk2):
        ''' Given two chunks, calculate the coherence score (0.0 to 1.0) '''
        input_ids, attention_mask, np_sent_start_ids, np_sent_end_ids, expand_sent_mask, sent_rel_mask, rel_ids, positions = self._prepare_inputs(chunk1, chunk2)
        
        with torch.no_grad():
            doc_outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            seq_doc_outputs = doc_outputs.last_hidden_state
            
            t_sent_start = torch.tensor(np_sent_start_ids).unsqueeze(0).to(self.device)
            t_sent_end = torch.tensor(np_sent_end_ids).unsqueeze(0).to(self.device)
            
            sent_vectors = get_span_representation(
                span_starts=t_sent_start,
                span_ends=t_sent_end,
                hidden_states=seq_doc_outputs,
                attention_mask=attention_mask
            )
            
            inputs = {
                "sent_vectors": sent_vectors,
                "sent_mask": torch.tensor(expand_sent_mask).unsqueeze(0).to(self.device),
                "rel_ids": torch.tensor(rel_ids).unsqueeze(0).to(self.device),
                "pos_start": torch.tensor(positions[0]).unsqueeze(0).to(self.device),
                "pos_end": torch.tensor(positions[1]).unsqueeze(0).to(self.device),
                "sent_rel_mask": torch.tensor(sent_rel_mask).unsqueeze(0).to(self.device),
                "flag": "Eval"
            }
            
            outputs = self.fusion_model(**inputs)
            score = torch.sigmoid(outputs[0]).item() # Sigmoid to constrain 0-1
        
        return score

    def solve_csat(self, start_chunk, a_chunk, b_chunk, c_chunk, verbose=True):
        if verbose:
            print("\\nSolving Full CSAT Sequence...")
        chunk_map = {"A": a_chunk, "B": b_chunk, "C": c_chunk}
        permutations = list(itertools.permutations(["A", "B", "C"]))
        
        best_score = -1
        best_order = None
        results = []
        
        for perm in permutations:
            # e.g., ['B', 'A', 'C'] -> (Start->B), (B->A), (A->C)
            if verbose:
                print(f"Scoring Sequence: Start -> {' -> '.join(perm)}")
            
            # Start -> 1st
            s1 = self.get_pairwise_score(start_chunk, chunk_map[perm[0]])
            # 1st -> 2nd
            s2 = self.get_pairwise_score(chunk_map[perm[0]], chunk_map[perm[1]])
            # 2nd -> 3rd
            s3 = self.get_pairwise_score(chunk_map[perm[1]], chunk_map[perm[2]])
            
            total_score = s1 + s2 + s3
            if verbose:
                print(f"  Score: {s1:.3f} + {s2:.3f} + {s3:.3f} = {total_score:.3f}")
            
            results.append({"order": "-".join(perm), "score": total_score})
            
            if total_score > best_score:
                best_score = total_score
                best_order = "-".join(perm)
                
        if verbose:
            print(f"\\n✅ Predicted Answer: {best_order} (Cumulative Confidence: {best_score:.3f})")
        return best_order, results

    def compute_grad_cam_importance(self, chunk1, chunk2):
        input_ids, attention_mask, np_sent_start_ids, np_sent_end_ids, expand_sent_mask, sent_rel_mask, rel_ids, positions = self._prepare_inputs(chunk1, chunk2)
        
        self.encoder.eval()
        self.fusion_model.eval()

        embeddings = self.encoder.get_input_embeddings()
        embed_out = [None]
        def hook_fn(module, inp, out):
            embed_out[0] = out
            out.retain_grad()
        
        handle = embeddings.register_forward_hook(hook_fn)

        self.encoder.zero_grad()
        self.fusion_model.zero_grad()

        doc_outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, output_attentions=True)
        seq_doc_outputs = doc_outputs.last_hidden_state
        roberta_attentions = doc_outputs.attentions # tuple of layer attentions
        
        t_sent_start = torch.tensor(np_sent_start_ids).unsqueeze(0).to(self.device)
        t_sent_end = torch.tensor(np_sent_end_ids).unsqueeze(0).to(self.device)
        
        sent_vectors = get_span_representation(
            span_starts=t_sent_start,
            span_ends=t_sent_end,
            hidden_states=seq_doc_outputs,
            attention_mask=attention_mask
        )
        
        inputs_dict = {
            "sent_vectors": sent_vectors,
            "sent_mask": torch.tensor(expand_sent_mask).unsqueeze(0).to(self.device),
            "rel_ids": torch.tensor(rel_ids).unsqueeze(0).to(self.device),
            "pos_start": torch.tensor(positions[0]).unsqueeze(0).to(self.device),
            "pos_end": torch.tensor(positions[1]).unsqueeze(0).to(self.device),
            "sent_rel_mask": torch.tensor(sent_rel_mask).unsqueeze(0).to(self.device),
            "flag": "Eval"
        }
        
        outputs = self.fusion_model(**inputs_dict)
        logits = outputs[0]

        score = logits[0]
        score.backward()
        handle.remove()

        import numpy as np
        if embed_out[0] is not None and embed_out[0].grad is not None:
            grad = embed_out[0].grad[0]
            g = grad.norm(dim=-1)[attention_mask[0].bool()].detach().cpu().numpy()
            g = g / (g.sum() + 1e-9)
        else:
            seq_len = int(attention_mask[0].sum().item())
            g = np.ones(seq_len) / seq_len

        # Attention: hook이 있는 forward에서 attentions이 None이 될 수 있으므로
        # 별도 clean forward pass로 attention만 추출
        if roberta_attentions is not None:
            last_layer_attn = roberta_attentions[-1][0]  # [num_heads, seq_len, seq_len]
        else:
            with torch.no_grad():
                clean_out = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_attentions=True
                )
                last_layer_attn = clean_out.attentions[-1][0] if clean_out.attentions is not None else None

        if last_layer_attn is not None and roberta_attentions is not None:
            # 마지링 6개 레이어 평균: 단일 마지링 레이어는 균등해지는 경향이 있음
            layer_attns = []
            for la in roberta_attentions[-6:]:
                layer_attns.append(la[0].mean(dim=0))   # mean over heads [seq_len, seq_len]
            mean_attn = torch.stack(layer_attns).mean(dim=0)  # [seq_len, seq_len]
            col_max = mean_attn.max(dim=0)[0]              # max attention received per token
            mask = attention_mask[0].bool().cpu().numpy()
            attn = col_max[mask].detach().cpu().numpy()
            attn = attn / (attn.sum() + 1e-9)
        elif last_layer_attn is not None:
            # fallback: 단일 레이어 max-pool
            max_head = last_layer_attn.max(dim=0)[0]
            received = max_head.max(dim=0)[0]
            mask = attention_mask[0].bool().cpu().numpy()
            attn = received[mask].detach().cpu().numpy()
            attn = attn / (attn.sum() + 1e-9)
        else:
            seq_len = int(attention_mask[0].sum().item())
            attn = np.ones(seq_len) / seq_len

        return g, attn, input_ids, attention_mask

    def visualize_xai_scores(self, chunk1, chunk2, title="XAI Comparison", top_k=15):
        import matplotlib.pyplot as plt
        import numpy as np
        import os

        grad, attn, input_ids, attention_mask = self.compute_grad_cam_importance(chunk1, chunk2)
        
        ig_scores = None
        try:
            from captum.attr import LayerIntegratedGradients
            input_ids, attention_mask, np_sent_start_ids, np_sent_end_ids, expand_sent_mask, sent_rel_mask, rel_ids, positions = self._prepare_inputs(chunk1, chunk2)
            
            def lig_forward(ids):
                # Captum batches n_steps copies of input_ids: ids is [n_steps, seq_len]
                batch_size = ids.size(0)
                exp_mask = attention_mask.expand(batch_size, -1).contiguous()  # must be contiguous for .view()
                doc_out = self.encoder(input_ids=ids, attention_mask=exp_mask)
                seq_out = doc_out.last_hidden_state
                t_ss = torch.tensor(np_sent_start_ids).unsqueeze(0).expand(batch_size, -1).contiguous().to(self.device)
                t_se = torch.tensor(np_sent_end_ids).unsqueeze(0).expand(batch_size, -1).contiguous().to(self.device)
                sv = get_span_representation(span_starts=t_ss, span_ends=t_se,
                                             hidden_states=seq_out, attention_mask=exp_mask)
                d = {
                    "sent_vectors": sv,
                    "sent_mask": torch.tensor(expand_sent_mask).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    "rel_ids": torch.tensor(rel_ids).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    "pos_start": torch.tensor(positions[0]).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    "pos_end": torch.tensor(positions[1]).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    "sent_rel_mask": torch.tensor(sent_rel_mask).unsqueeze(0).expand(batch_size, -1, -1).to(self.device),
                    "flag": "Eval"
                }
                return self.fusion_model(**d)[0]

            torch.cuda.empty_cache()
            lig = LayerIntegratedGradients(lig_forward, self.encoder.embeddings.word_embeddings)
            attributions, delta = lig.attribute(inputs=input_ids, n_steps=10, return_convergence_delta=True)
            torch.cuda.empty_cache()
            attr = attributions.sum(dim=-1).squeeze(0)
            ig_scores = attr[attention_mask[0].bool()].detach().cpu().numpy()
            ig_scores = np.abs(ig_scores)
            ig_scores = ig_scores / (ig_scores.sum() + 1e-9)
        except ImportError:
            print("Captum not installed, skipping IG.")

        
        raw_tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0][attention_mask[0].bool()].tolist())
        
        # Clean tokens to remove special tokens, 'Ġ', and punctuation
        valid_indices = []
        clean_tokens = []
        import string
        
        for i, t in enumerate(raw_tokens):
            if t in self.tokenizer.all_special_tokens:
                continue
                
            stripped = t.replace("Ġ", "")
            # Skip if empty or comprises entirely of punctuation
            if not stripped or all(c in string.punctuation for c in stripped):
                continue
                
            valid_indices.append(i)
            clean_tokens.append(stripped)
            
        # Apply filter
        attn = attn[valid_indices]
        grad = grad[valid_indices]
        if ig_scores is not None:
            ig_scores = ig_scores[valid_indices]
            
        k = min(top_k, len(clean_tokens))

        # IG fallback: captum 없으면 uniform
        if ig_scores is None:
            ig_scores = np.ones(len(clean_tokens)) / max(len(clean_tokens), 1)

        # Attention 순위 기준으로 모든 패널 정렬 (y인덱스 코리나 읽으서 비교 용이)
        attn_idx = np.argsort(attn)[-k:][::-1]

        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        plots = [
            (axes[0], attn_idx, attn[attn_idx],         "steelblue",   f"Attention Top-{k}"),
            (axes[1], attn_idx, grad[attn_idx],          "darkorange",  f"Grad-CAM (L2) Top-{k}"),
            (axes[2], attn_idx, ig_scores[attn_idx],     "forestgreen", f"Integrated Gradients Top-{k}"),
        ]

        for ax, idx, vals, color, label in plots:
            ax.barh(range(k), vals, color=color, alpha=0.8)
            ax.set_yticks(range(k))
            ax.set_yticklabels([clean_tokens[i] for i in idx], fontsize=9)
            ax.set_title(label, fontsize=11)
            ax.set_xlabel("Score")
            ax.invert_yaxis()
            ax.grid(axis='x', alpha=0.3)

        plt.suptitle(title, fontsize=14, y=1.02)
        plt.tight_layout()
        save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xai_comparison.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f"✅ XAI Visualization saved to {save_path}")

    def print_ig_top_tokens(self, chunk1, chunk2, top_k=10, title=None):
        """
        chunk1 → chunk2 전환에서 IG 기반 top-k 단어 순위를 텍스트로 출력.
        captum 설치 필요: pip install captum
        """
        import string
        import numpy as np

        input_ids, attention_mask, np_sent_start_ids, np_sent_end_ids, \
            expand_sent_mask, sent_rel_mask, rel_ids, positions = self._prepare_inputs(chunk1, chunk2)

        try:
            from captum.attr import LayerIntegratedGradients

            def lig_forward(ids):
                batch_size = ids.size(0)
                exp_mask = attention_mask.expand(batch_size, -1).contiguous()
                doc_out = self.encoder(input_ids=ids, attention_mask=exp_mask)
                sv = get_span_representation(
                    span_starts=torch.tensor(np_sent_start_ids).unsqueeze(0).expand(batch_size, -1).contiguous().to(self.device),
                    span_ends=torch.tensor(np_sent_end_ids).unsqueeze(0).expand(batch_size, -1).contiguous().to(self.device),
                    hidden_states=doc_out.last_hidden_state,
                    attention_mask=exp_mask,
                )
                return self.fusion_model(
                    sent_vectors=sv,
                    sent_mask=torch.tensor(expand_sent_mask).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    rel_ids=torch.tensor(rel_ids).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    pos_start=torch.tensor(positions[0]).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    pos_end=torch.tensor(positions[1]).unsqueeze(0).expand(batch_size, -1).to(self.device),
                    sent_rel_mask=torch.tensor(sent_rel_mask).unsqueeze(0).expand(batch_size, -1, -1).to(self.device),
                    flag="Eval",
                )[0]

            torch.cuda.empty_cache()
            lig = LayerIntegratedGradients(lig_forward, self.encoder.embeddings.word_embeddings)
            attributions, _ = lig.attribute(inputs=input_ids, n_steps=20, return_convergence_delta=True)
            torch.cuda.empty_cache()

            attr = attributions.sum(dim=-1).squeeze(0)
            ig_raw = attr[attention_mask[0].bool()].detach().cpu().numpy()
            ig_scores = np.abs(ig_raw)
            ig_scores = ig_scores / (ig_scores.sum() + 1e-9)

        except ImportError:
            print("⚠️  captum 미설치: pip install captum")
            return

        # 토큰 → 단어 (특수토큰·구두점 제거)
        raw_tokens = self.tokenizer.convert_ids_to_tokens(
            input_ids[0][attention_mask[0].bool()].tolist()
        )
        valid_idx, clean_tokens, clean_scores = [], [], []
        for i, (t, s) in enumerate(zip(raw_tokens, ig_scores)):
            if t in self.tokenizer.all_special_tokens:
                continue
            stripped = t.replace("Ġ", "").replace("▁", "")
            if not stripped or all(c in string.punctuation for c in stripped):
                continue
            valid_idx.append(i)
            clean_tokens.append(stripped)
            clean_scores.append(s)

        clean_scores = np.array(clean_scores)
        top_indices = np.argsort(clean_scores)[::-1][:top_k]

        header = title or f"IG Top-{top_k}: [{chunk1[:30]}...] → [{chunk2[:30]}...]"
        print(f"\n{'─'*55}")
        print(f"🔍 {header}")
        print(f"{'─'*55}")
        for rank, idx in enumerate(top_indices, 1):
            bar = "█" * int(clean_scores[idx] / clean_scores[top_indices[0]] * 20)
            print(f"  {rank:2d}위  {clean_tokens[idx]:<18s}  {clean_scores[idx]:.4f}  {bar}")
        print(f"{'─'*55}\n")

    def compute_ig_token_scores(self, chunk1, chunk2, n_steps=20):
        """
        chunk1 → chunk2 에 대한 IG 점수를 '단어 단위'로 반환.
        반환: (tokens: list[str], scores: np.ndarray)

        정책:
        - 특수토큰 제거
        - 구두점/따옴표/괄호 등 punctuation-only 토큰 제거
        - 하이픈(-)은 단어 내부 연결자로 취급하여 one-in-ten-million 같은 형태 유지
        - Ġ / ▁ 기반 공백 정보는 내부 병합에만 사용하고 최종 반환에서는 제거
        - 최종 점수는 '정제 후 토큰들' 기준으로 다시 정규화
        """
        import re
        import numpy as np
        from captum.attr import LayerIntegratedGradients

        input_ids, attention_mask, np_ss, np_se, esm, srm, rids, pos = \
            self._prepare_inputs(chunk1, chunk2)

        def _fwd(ids):
            bs = ids.size(0)
            em = attention_mask.expand(bs, -1).contiguous()

            sv = get_span_representation(
                span_starts=torch.tensor(np_ss).unsqueeze(0).expand(bs, -1).contiguous().to(self.device),
                span_ends=torch.tensor(np_se).unsqueeze(0).expand(bs, -1).contiguous().to(self.device),
                hidden_states=self.encoder(input_ids=ids, attention_mask=em).last_hidden_state,
                attention_mask=em,
            )

            return self.fusion_model(
                sent_vectors=sv,
                sent_mask=torch.tensor(esm).unsqueeze(0).expand(bs, -1).to(self.device),
                rel_ids=torch.tensor(rids).unsqueeze(0).expand(bs, -1).to(self.device),
                pos_start=torch.tensor(pos[0]).unsqueeze(0).expand(bs, -1).to(self.device),
                pos_end=torch.tensor(pos[1]).unsqueeze(0).expand(bs, -1).to(self.device),
                sent_rel_mask=torch.tensor(srm).unsqueeze(0).expand(bs, -1, -1).to(self.device),
                flag="Eval",
            )[0]

        torch.cuda.empty_cache()
        lig = LayerIntegratedGradients(_fwd, self.encoder.embeddings.word_embeddings)
        attr, _ = lig.attribute(inputs=input_ids, n_steps=n_steps, return_convergence_delta=True)
        torch.cuda.empty_cache()

        ig_raw = attr.sum(dim=-1).squeeze(0)
        mask = attention_mask[0].bool()
        ig_arr = np.abs(ig_raw[mask].detach().cpu().numpy())

        raw_tokens = self.tokenizer.convert_ids_to_tokens(input_ids[0][mask].tolist())

        # punctuation-only 토큰 판별
        punct_only = re.compile(r"""^[\.\,\!\?\;\:\(\)\[\]\{\}"'“”‘’]+$|^\.\.\.$""")

        merged_tokens = []
        merged_scores = []

        for t, s in zip(raw_tokens, ig_arr):
            if t in self.tokenizer.all_special_tokens:
                continue

            # RoBERTa 공백 표시 제거 전 원형
            has_leading_space = t.startswith("Ġ") or t.startswith("▁")
            piece = t.replace("Ġ", "").replace("▁", "")

            if piece == "":
                continue

            # punctuation-only는 최종 반환에서 제거
            # 단, 하이픈은 제외 (단어 내부 연결자로 살릴 예정)
            if piece != "-" and punct_only.fullmatch(piece):
                continue

            # 첫 토큰
            if len(merged_tokens) == 0:
                merged_tokens.append(piece)
                merged_scores.append(float(s))
                continue

            # 하이픈은 직전 단어에 붙임
            if piece == "-":
                merged_tokens[-1] += "-"
                merged_scores[-1] = max(merged_scores[-1], float(s))
                continue

            # Ġ/▁가 있으면 새 단어 시작
            if has_leading_space:
                merged_tokens.append(piece)
                merged_scores.append(float(s))
                continue

            # 공백 없는 continuation subword는 이전 단어에 이어붙임
            merged_tokens[-1] += piece
            merged_scores[-1] = max(merged_scores[-1], float(s))

        # 후처리: 하이픈만 남은 토큰 제거, 빈 토큰 제거
        clean_tokens = []
        clean_scores = []
        for tok, sc in zip(merged_tokens, merged_scores):
            tok = tok.strip()
            if tok == "" or tok == "-":
                continue
            clean_tokens.append(tok)
            clean_scores.append(float(sc))

        clean_scores = np.array(clean_scores, dtype=float)
        total = clean_scores.sum()
        if total > 0:
            clean_scores = clean_scores / total

        return clean_tokens, clean_scores

    def visualize_ig_heatmap(self, chunk1, chunk2, title="IG Token Heatmap",
                              save_path=None, cmap_name="YlOrRd"):
        """
        chunk1 → chunk2 전환의 IG 점수를 텍스트 히트맵으로 시각화.
        점수가 높을수록 더 진한 색으로 표시.
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.colors as mcolors
        import textwrap, os

        try:
            tokens, scores = self.compute_ig_token_scores(chunk1, chunk2)
        except ImportError:
            print("⚠️  captum 미설치: pip install captum")
            return

        # 정규화 점수 0~1
        vmin, vmax = scores.min(), scores.max()
        norm_scores = (scores - vmin) / (vmax - vmin + 1e-9)

        cmap = plt.get_cmap(cmap_name)
        fig, ax = plt.subplots(figsize=(16, max(3, len(tokens) // 8)))
        ax.axis("off")

        # ─── 토큰을 한 줄에 words_per_line 개씩 배치 ───────────
        words_per_line = 12
        lines = [tokens[i:i+words_per_line] for i in range(0, len(tokens), words_per_line)]
        line_scores = [norm_scores[i:i+words_per_line] for i in range(0, len(norm_scores), words_per_line)]

        y = 1.0
        line_h = 1.0 / max(len(lines) + 1, 1)

        for line_words, line_sc in zip(lines, line_scores):
            x = 0.0
            for word, sc in zip(line_words, line_sc):
                color = cmap(sc)   # RGBA
                # 배경 직사각형
                bbox = dict(boxstyle="round,pad=0.2", facecolor=color,
                            edgecolor="none", alpha=0.85)
                # 텍스트 색: 진한 배경이면 흰색, 연한 배경이면 검정
                txt_color = "white" if sc > 0.6 else "black"
                ax.text(x, y, word, fontsize=10, color=txt_color,
                        bbox=bbox, transform=ax.transAxes,
                        verticalalignment="top", horizontalalignment="left")
                x += len(word) * 0.012 + 0.018   # 간격
                if x > 0.95:
                    break
            y -= line_h

        ax.set_title(title, fontsize=12, pad=8)

        # 컬러바
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, orientation="horizontal",
                            fraction=0.035, pad=0.02)
        cbar.set_label("IG Score (relative)", fontsize=9)

        plt.tight_layout()
        if save_path is None:
            base = os.path.dirname(os.path.abspath(__file__))
            safe = title.replace(" ", "_").replace("→", "to").replace("/", "_")[:40]
            save_path = os.path.join(base, f"ig_heatmap_{safe}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"✅ Heatmap saved: {save_path}")
        return save_path

    def visualize_full_heatmap(self, start, chunks_dict, pred_order,
                                q_id="", is_correct=None, save_path=None):
        """
        수능 지문 전체를 예측 순서대로 펼쳐서 형광펜 시각화.

        Args:
            start (str): 도입부 텍스트
            chunks_dict (dict): {"A": textA, "B": textB, "C": textC}
            pred_order (str): 예측 순서 "B-C-A" 형태
            q_id (str): 문제 식별자 (제목용)
            is_correct (bool|None): 정오 표시
            save_path (str|None): 저장 경로
        """
        import numpy as np
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import os, string

        # 1. 전체 지문 구성
        order = pred_order.split("-")          # e.g. ["B","C","A"]
        # 1. IG 계산은 예측 순서 전환에 대해 수행
        ig_sections = [("START", start)] + [(lbl, chunks_dict[lbl]) for lbl in order]

        # 2. 각 연속 전환에 대해 IG 계산 → 단어별 점수 누적
        word_scores = {}   # word → max score

        try:
            for i in range(len(ig_sections) - 1):
                _, c1 = ig_sections[i]
                _, c2 = ig_sections[i + 1]
                tokens, scores = self.compute_ig_token_scores(c1, c2)
                for tok, sc in zip(tokens, scores):
                    w = tok.lower()
                    word_scores[w] = max(word_scores.get(w, 0.0), float(sc))
        except ImportError:
            print("⚠️  captum 미설치: pip install captum")
            return

        # 3. 표시 순서: 학생이 받는 원본 순서 START → A → B → C
        sections = [
            ("START", start),
            ("A",     chunks_dict["A"]),
            ("B",     chunks_dict["B"]),
            ("C",     chunks_dict["C"]),
        ]

        # 3. 전체 점수 정규화 (0~1)
        if word_scores:
            max_sc = max(word_scores.values()) + 1e-9
            word_scores = {k: v / max_sc for k, v in word_scores.items()}

        # 4. 섹션별 토큰화 (원본 텍스트 단어 분리)
        def tokenize_text(text):
            """단어 단위 토큰화 (구두점 분리)"""
            import re
            return re.findall(r"\w+(?:'\w+)?|[.,!?;:]", text)

        SECTION_COLORS = {
            "START": "#4a90d9", "A": "#e67e22", "B": "#27ae60", "C": "#8e44ad"
        }

        # 5. 그리기
        all_words = []   # (word, score, section_label)
        for lbl, text in sections:
            all_words.append((f"[{lbl}]", 1.5, lbl))   # 섹션 헤더 (특수 마커)
            for w in tokenize_text(text):
                sc = word_scores.get(w.lower(), 0.0)
                all_words.append((w, sc, lbl))

        # 캔버스 설정
        WORDS_PER_LINE = 10
        n_lines = sum(1 for w, _, _ in all_words if w.startswith("[")) + \
                  (len(all_words) // WORDS_PER_LINE) + 5
        fig_h = max(6, n_lines * 0.55)
        fig, ax = plt.subplots(figsize=(18, fig_h))
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        cmap = plt.get_cmap("YlOrRd")
        x, y = 0.01, 0.97
        line_h = 0.045
        word_gap = 0.006
        char_w  = 0.011   # 글자 하나 너비 추정

        def get_word_width(word):
            return len(word) * char_w + word_gap

        current_section_color = "#333333"

        for word, score, sect in all_words:
            # 섹션 헤더
            if word.startswith("["):
                x = 0.01
                y -= line_h * 0.3
                label_text = f"  ─── {sect} ───"
                c = SECTION_COLORS.get(sect, "#333333")
                ax.text(x, y, label_text, fontsize=11, fontweight="bold",
                        color=c, transform=ax.transAxes, va="top")
                current_section_color = c
                y -= line_h * 1.1
                x = 0.01
                continue

            w = get_word_width(word)
            if x + w > 0.97:    # 줄 바꿈
                x = 0.01
                y -= line_h
                if y < 0.02:
                    break

            # 형광펜 색상: score에 따라 연한 노랑 → 진한 주황/빨강
            if score > 0.05:
                rgba = cmap(min(score, 1.0))
                fc = (*rgba[:3], 0.75)
                tc = "black" if score < 0.7 else "white"
            else:
                fc = (1, 1, 1, 0)   # 투명 (형광펜 없음)
                tc = "black"

            bbox = dict(boxstyle="round,pad=0.15", facecolor=fc,
                        edgecolor="none") if score > 0.05 else None
            ax.text(x, y, word, fontsize=9.5, color=tc,
                    bbox=bbox, transform=ax.transAxes,
                    va="top", ha="left")
            x += w

        # 제목
        correct_str = ""
        if is_correct is not None:
            correct_str = "  ✅ CORRECT" if is_correct else "  ❌ WRONG"
        title = f"{q_id}  |  Predicted: {pred_order}{correct_str}  (IG Highlight)"
        fig.suptitle(title, fontsize=12, y=1.01)

        # 범례
        legend_items = [mpatches.Patch(color=c, label=lbl)
                        for lbl, c in SECTION_COLORS.items()]
        ax.legend(handles=legend_items, loc="upper right",
                  fontsize=9, framealpha=0.6)

        plt.tight_layout()
        if save_path is None:
            base = os.path.dirname(os.path.abspath(__file__))
            safe = (q_id or "passage").replace(" ", "_")[:40]
            save_path = os.path.join(base, f"ig_full_{safe}.png")
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"✅ Full passage heatmap saved: {save_path}")
        return save_path



        print("\\n=== XAI: Pairwise Transition Analysis ===")
        score_start_a = self.get_pairwise_score(start_chunk, a_chunk)
        score_start_b = self.get_pairwise_score(start_chunk, b_chunk)
        score_start_c = self.get_pairwise_score(start_chunk, c_chunk)
        print(f"Intro Connections:")
        print(f"  Start -> A: {score_start_a:.4f}")
        print(f"  Start -> B: {score_start_b:.4f}")
        print(f"  Start -> C: {score_start_c:.4f}")
        
        print(f"\\nInternal Flow:")
        print(f"  A -> B: {self.get_pairwise_score(a_chunk, b_chunk):.4f} | B -> A: {self.get_pairwise_score(b_chunk, a_chunk):.4f}")
        print(f"  B -> C: {self.get_pairwise_score(b_chunk, c_chunk):.4f} | C -> B: {self.get_pairwise_score(c_chunk, b_chunk):.4f}")
        print(f"  C -> A: {self.get_pairwise_score(c_chunk, a_chunk):.4f} | A -> C: {self.get_pairwise_score(a_chunk, c_chunk):.4f}")
        print("=========================================\\n")

    def evaluate_dataset(self, test_file_path, num_samples=100):
        import json
        from collections import defaultdict
        
        print(f"\\nEvaluating Inference Accuracy on {num_samples} samples from {test_file_path}...")
        
        # Group chunks by doc_id to reconstruct the 4-part documents
        doc_chunks = defaultdict(dict)
        
        if not os.path.exists(test_file_path):
            print(f"Error: {test_file_path} not found.")
            return
            
        with open(test_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            print("\nBuilding lightweight dynamic cache... this may take 5-10 minutes for 100k papers.")
            from tqdm import tqdm
            for line in tqdm(lines, desc="Processing dataset lines"):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                doc_id_full = data.get('id', '')
                if "_pos_" in doc_id_full:
                    # Parse out the base ID and the position (0, 1, or 2)
                    base_id, pos_idx = doc_id_full.rsplit('_pos_', 1)
                    doc_chunks[base_id][pos_idx] = data['sents']
                    
        # Filter docs that have successfully generated all 3 adjacent parts (pos_0, pos_1, pos_2)
        valid_docs = [bid for bid, poses in doc_chunks.items() if '0' in poses and '1' in poses and '2' in poses]
        
        import random
        random.seed(42)  # For reproducibility during testing
        random.shuffle(valid_docs)
        
        test_docs = valid_docs[:num_samples]
        
        correct = 0
        total = len(test_docs)
        
        if total == 0:
            print("No valid documents found for sequence evaluation.")
            return 0
            
        for base_id in tqdm(test_docs, desc="Evaluating Sequence Accuracy"):
            poses = doc_chunks[base_id]
            # Reconstruct the original text in correct chronological order
            start_chunk = poses['0'][0]
            a_chunk = poses['0'][1]
            b_chunk = poses['1'][1]
            c_chunk = poses['2'][1]
            
            # The exact correct sequence order in our variables is A -> B -> C
            best_order, _ = self.solve_csat(start_chunk, a_chunk, b_chunk, c_chunk, verbose=False)
            
            if best_order == "A-B-C":
                correct += 1
                
        accuracy = correct / total
        print(f"\\n=========================================")
        print(f"🏆 Sequence Inference Accuracy: {accuracy * 100:.2f}% ({correct}/{total})")
        print(f"=========================================\\n")
        return accuracy

    def get_topk_token_set(self, chunk1, chunk2, k=5):
        _, attn, _, _ = self.compute_grad_cam_importance(chunk1, chunk2)
        import numpy as np
        return set(np.argsort(attn)[-k:].tolist())

    def compute_jaccard_overlap(self, test_file_path, k=5, num_samples=50):
        print(f"\\nCalculating Top-{k} Jaccard Overlap Matrix...")
        import json
        import os
        
        if not os.path.exists(test_file_path):
            print(f"Error: {test_file_path} not found.")
            return

        samples = []
        with open(test_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if len(samples) >= num_samples:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    if "_pos_" in data.get('id', ''):
                        samples.append(data['sents'])
                except json.JSONDecodeError:
                    continue
                    
        import numpy as np
        import matplotlib.pyplot as plt
        import os
        
        model_names = ["Attention", "Grad-CAM", "IG"]
        n = len(model_names)
        matrix = np.zeros((n, n))
        
        pair_results = {(i, j): [] for i in range(n) for j in range(n) if i != j}

        for sents in samples:
            if len(sents) < 2:
                continue
            chunk1, chunk2 = sents[0], sents[1]
            try:
                grad, attn, input_ids, attention_mask = self.compute_grad_cam_importance(chunk1, chunk2)
                set_attn = set(np.argsort(attn)[-k:].tolist())
                set_grad = set(np.argsort(grad)[-k:].tolist())
                
                # Try to compute IG scores
                ig_scores = None
                try:
                    from captum.attr import LayerIntegratedGradients
                    _, _, np_sent_start_ids, np_sent_end_ids, expand_sent_mask, sent_rel_mask, rel_ids, positions = self._prepare_inputs(chunk1, chunk2)
                    def _lig_forward(ids):
                        bs = ids.size(0)
                        em = attention_mask.expand(bs, -1).contiguous()
                        out = self.encoder(input_ids=ids, attention_mask=em)
                        sv = get_span_representation(
                            span_starts=torch.tensor(np_sent_start_ids).unsqueeze(0).expand(bs,-1).contiguous().to(self.device),
                            span_ends=torch.tensor(np_sent_end_ids).unsqueeze(0).expand(bs,-1).contiguous().to(self.device),
                            hidden_states=out.last_hidden_state, attention_mask=em)
                        d = {"sent_vectors": sv,
                             "sent_mask": torch.tensor(expand_sent_mask).unsqueeze(0).expand(bs,-1).to(self.device),
                             "rel_ids": torch.tensor(rel_ids).unsqueeze(0).expand(bs,-1).to(self.device),
                             "pos_start": torch.tensor(positions[0]).unsqueeze(0).expand(bs,-1).to(self.device),
                             "pos_end": torch.tensor(positions[1]).unsqueeze(0).expand(bs,-1).to(self.device),
                             "sent_rel_mask": torch.tensor(sent_rel_mask).unsqueeze(0).expand(bs,-1,-1).to(self.device),
                             "flag": "Eval"}
                        return self.fusion_model(**d)[0]
                    torch.cuda.empty_cache()
                    lig = LayerIntegratedGradients(_lig_forward, self.encoder.embeddings.word_embeddings)
                    attributions, _ = lig.attribute(inputs=input_ids, n_steps=10, return_convergence_delta=True)
                    torch.cuda.empty_cache()
                    attr = attributions.sum(dim=-1).squeeze(0)
                    ig_raw = attr[attention_mask[0].bool()].detach().cpu().numpy()
                    ig_scores = np.abs(ig_raw) / (np.abs(ig_raw).sum() + 1e-9)
                except Exception:
                    pass
                
                sets = [set_attn, set_grad]
                if ig_scores is not None:
                    set_ig = set(np.argsort(ig_scores)[-k:].tolist())
                    sets = [set_attn, set_grad, set_ig]
                
                active_n = len(sets)
                for i in range(active_n):
                    for j in range(active_n):
                        if i == j:
                            continue
                        union = sets[i] | sets[j]
                        if union:
                            pair_results[(i, j)].append(len(sets[i] & sets[j]) / len(union))
            except Exception:
                pass
                
        for i in range(n):
            matrix[i][i] = 1.0
            for j in range(n):
                if i == j:
                    continue
                vals = pair_results.get((i, j), [])
                matrix[i][j] = np.mean(vals) if vals else 0.0

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(matrix, vmin=0, vmax=1, cmap='Blues')
        ax.set_xticks(range(n))
        ax.set_xticklabels(model_names)
        ax.set_yticks(range(n))
        ax.set_yticklabels(model_names)
        
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha='center', va='center', fontsize=12,
                        color='white' if matrix[i,j] > 0.6 else 'black')
                
        plt.colorbar(im, ax=ax)
        ax.set_title(f"XAI Method Top-{k} Jaccard Overlap")
        plt.tight_layout()
        save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jaccard_overlap.png")
        plt.savefig(save_path, dpi=150)
        print(f"✅ Jaccard Matrix saved to {save_path}")
        return matrix


if __name__ == "__main__":
    import re as _re
    import argparse as _argparse

    _parser = _argparse.ArgumentParser()
    _parser.add_argument("--checkpoint", type=str, default=None,
                         help="체크포인트 경로 직접 지정. 예: checkpoints/coherence_model_finetune1_best.pk")
    _cli = _parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    checkpoint_dir = os.path.join(base_dir, "checkpoints")

    # ── 체크포인트 탐색 ───────────────────────────────────────────────────
    # --checkpoint 로 직접 지정하면 그걸 우선 사용
    latest_ckpt = None
    if _cli.checkpoint:
        latest_ckpt = _cli.checkpoint
        print(f"Using specified checkpoint: {latest_ckpt}")
    elif os.path.exists(checkpoint_dir):
        all_files = os.listdir(checkpoint_dir)

        # 1순위: finetune1_best.pk / finetune1.pk
        for fname in ["coherence_model_finetune1_best.pk",
                      "coherence_model_finetune2_best.pk",
                      "coherence_model_finetune1.pk"]:
            p = os.path.join(checkpoint_dir, fname)
            if os.path.exists(p):
                latest_ckpt = p
                print(f"Using finetune checkpoint: {latest_ckpt}")
                break

        # 2순위: epoch_N.pk (train_epoch_save.py 포맷)
        if latest_ckpt is None:
            pk_epoch_files = []
            for f in all_files:
                m = _re.match(r"coherence_model_epoch_(\d+)\.pk$", f)
                if m:
                    pk_epoch_files.append((int(m.group(1)), os.path.join(checkpoint_dir, f)))
            if pk_epoch_files:
                pk_epoch_files.sort(key=lambda x: x[0], reverse=True)
                latest_ckpt = pk_epoch_files[0][1]
                print(f"Using .pk checkpoint: {latest_ckpt}")

        # 3순위: best/latest .pk
        if latest_ckpt is None:
            for fname in ["coherence_model_best.pk", "coherence_model_latest.pk"]:
                p = os.path.join(checkpoint_dir, fname)
                if os.path.exists(p):
                    latest_ckpt = p
                    print(f"Using .pk checkpoint: {latest_ckpt}")
                    break

        # 4순위: .pt 파일들 (구 포맷 fallback)
        if latest_ckpt is None:
            pt_files = sorted([f for f in all_files if f.endswith(".pt")])
            if pt_files:
                if "coherence_model_best.pt" in pt_files:
                    latest_ckpt = os.path.join(checkpoint_dir, "coherence_model_best.pt")
                elif "coherence_model_latest.pt" in pt_files:
                    latest_ckpt = os.path.join(checkpoint_dir, "coherence_model_latest.pt")
                else:
                    latest_ckpt = os.path.join(checkpoint_dir, pt_files[-1])
                print(f"Using .pt checkpoint (fallback): {latest_ckpt}")


    # Mock Example CSAT Question
    start = "Recent studies show that artificial intelligence has rapidly transformed various sectors of the modern economy."
    A = "However, despite these remarkable achievements, there remain significant ethical concerns regarding algorithmic bias."
    B = "Specifically, autonomous systems driven by AI have revolutionized the manufacturing and transportation industries."
    C = "For instance, self-driving cars and automated assembly lines have increased efficiency by over forty percent."

    # Expected Order: Start -> B -> C -> A
    print("\\n--- Running Mock Example ---")
    model = CSATInferenceModel(checkpoint_path=latest_ckpt)
    best_order, _ = model.solve_csat(start, A, B, C, verbose=True)

    # XAI 시각화 (1x3 패널)
    model.explain_transition_scores(start, A, B, C)
    model.visualize_xai_scores(B, C, title="XAI: Specifically, -> For instance,")

    # IG Top-10 단어 순위 (예측 순서의 각 전환에 대해 텍스트 출력)
    chunk_map = {"A": A, "B": B, "C": C}
    transitions = best_order.split("-")        # e.g. ["B", "C", "A"]
    segs = [start] + [chunk_map[t] for t in transitions]
    for i in range(len(segs) - 1):
        src_label = "Start" if i == 0 else transitions[i - 1]
        tgt_label = transitions[i]
        model.print_ig_top_tokens(
            segs[i], segs[i + 1],
            top_k=10,
            title=f"IG Top-10: {src_label} -> {tgt_label}"
        )

    print("\nDone.")
