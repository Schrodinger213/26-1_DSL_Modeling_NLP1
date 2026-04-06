import os
import json
import torch
import warnings
from tqdm import tqdm

warnings.filterwarnings("ignore")
import transformers
transformers.logging.set_verbosity_error()

# 명시적 연결어를 4대 PDTB 클래스로 매핑하는 딕셔너리
CONN_TO_REL = {
    # Comparison (역접, 대조)
    "however": "Comparison", "but": "Comparison", "nevertheless": "Comparison",
    "nonetheless": "Comparison", "yet": "Comparison", "on the other hand": "Comparison",
    "in contrast": "Comparison", "on the contrary": "Comparison", "although": "Comparison",
    "even though": "Comparison", "though": "Comparison", "still": "Comparison",
    "alternatively": "Comparison", "instead": "Comparison",
    
    # Contingency (인과, 조건)
    "therefore": "Contingency", "thus": "Contingency", "consequently": "Contingency",
    "as a result": "Contingency", "so": "Contingency", "hence": "Contingency",
    "because": "Contingency", "since": "Contingency", "if": "Contingency",
    "unless": "Contingency", "otherwise": "Contingency", "accordingly": "Contingency",
    
    # Temporal (시간, 순서)
    "then": "Temporal", "next": "Temporal", "afterwards": "Temporal",
    "later": "Temporal", "previously": "Temporal", "earlier": "Temporal",
    "meanwhile": "Temporal", "in the meantime": "Temporal", "first": "Temporal",
    "second": "Temporal", "finally": "Temporal", "when": "Temporal",
    "while": "Temporal", "before": "Temporal", "after": "Temporal", "until": "Temporal",

    # Expansion (확장, 부연, 병렬)
    "also": "Expansion", "furthermore": "Expansion", "moreover": "Expansion",
    "in addition": "Expansion", "additionally": "Expansion", "besides": "Expansion",
    "for example": "Expansion", "for instance": "Expansion", "in particular": "Expansion",
    "specifically": "Expansion", "in fact": "Expansion", "indeed": "Expansion",
    "similarly": "Expansion", "likewise": "Expansion", "and": "Expansion",
}

def labels_from_file(label_file):
    label_list = []
    if not os.path.exists(label_file):
        return label_list
    with open(label_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                label_list.append(line.strip().lower())
    return label_list

def is_exp_inter(arg1, arg2, conn_list):
    # arg2가 알려진 연결어로 시작하는지 체크
    arg2_lower = arg2.lower().strip()
    # 단어 길이가 긴 연결어부터 매칭 (예: "on the other hand" 가 "on" 보다 먼저 매칭되도록)
    sorted_conns = sorted(conn_list, key=len, reverse=True)
    
    for conn in sorted_conns:
        if arg2_lower.startswith(conn.lower()):
            return True, conn
    return False, None

def parse_file(in_file, out_file, tokenizer, imp_model, use_imp_model, conn_list, imp_rel_list, device):
    all_data = []
    with open(in_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_data.append(json.loads(line))
                
    parsed_data = []
    for sample in tqdm(all_data, desc=f"Parsing {os.path.basename(in_file)}"):
        sents = sample.get("sents", [])
        
        # We assume pairs of chunks
        if len(sents) != 2:
            parsed_data.append(sample)
            continue
            
        arg1, arg2 = sents[0], sents[1]
        
        # Check Explicit
        has_conn, conn = is_exp_inter(arg1, arg2, conn_list)
        
        rel_label = ""
        if has_conn:
            # 명시적 연결어 매핑
            conn_lower = conn.lower()
            if conn_lower in CONN_TO_REL:
                rel_label = CONN_TO_REL[conn_lower]
            else:
                # 사전에 없는 연결어면 일단 Expansion으로 간주
                rel_label = "Expansion"
        else:
            # 암시적 담화 관계 NLI 분류
            if use_imp_model:
                text_input = f"{arg1} {arg2}"
                candidate_labels = ["Expansion", "Contingency", "Comparison", "Temporal"]
                
                try:
                    result = imp_model(text_input, candidate_labels)
                    rel_label = result["labels"][0] # 최고 확률 클래스
                except Exception:
                    rel_label = "Entity"
            else:
                rel_label = "Entity"
                
        sample["rels"] = [rel_label]
        sample["spans"] = [[0, 1]]
        parsed_data.append(sample)
        
    with open(out_file, "w", encoding="utf-8") as f:
        for p in parsed_data:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            
def main():
    import torch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser_dir = os.path.join(base_dir, "pdtb3")
    
    # HuggingFace Zero-Shot Model setup
    print("Loading HuggingFace Zero-Shot Discourse Parser (NLI-based)...")
    try:
        from transformers import pipeline
        imp_model = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0 if torch.cuda.is_available() else -1)
        use_imp_model = True
        print("Successfully loaded HuggingFace Parser!")
    except Exception as e:
        print(f"Warning: Failed to load HuggingFace pipeline. Reason: {e}")
        imp_model = None
        use_imp_model = False
            
    # Connectives list for explicit bypass
    exp_dir = os.path.join(parser_dir, "exp", "l1")
    conn_list_file = os.path.join(exp_dir, "conn_list.txt")
    conn_list = labels_from_file(conn_list_file)
    
    # conn_list.txt 가 파일이 없거나 비어있는 경우 코드 내장 딕셔너리로 대체
    if not conn_list:
        conn_list = list(CONN_TO_REL.keys())
    
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(os.path.join(data_dir, "parsed"), exist_ok=True)
    
    for split in ["train", "dev", "test"]:
        in_file = os.path.join(data_dir, f"{split}.json")
        out_file = os.path.join(data_dir, "parsed", f"parsed_{split}.json")
        if os.path.exists(in_file):
            if not os.path.exists(out_file):
                parse_file(in_file, out_file, None, imp_model, use_imp_model, conn_list, None, device)
            else:
                print(f"Parsed file {out_file} already exists. Skipping.")
        else:
            print(f"Warning: {in_file} not found.")

if __name__ == "__main__":
    main()
