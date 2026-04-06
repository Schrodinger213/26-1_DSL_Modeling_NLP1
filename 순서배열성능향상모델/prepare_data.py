import os
import json
import random
from datetime import datetime
import numpy as np
from sklearn.model_selection import train_test_split
import nltk
from nltk.tokenize import sent_tokenize

import torch

# 재현성 확보 시드
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# NLTK 초기화
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab')

def split_logic3(text):
    sentences = sent_tokenize(text)

    # 문장이 최소 4개는 있어야 4덩어리가 나옴
    if len(sentences) < 4:
        return [sentences] # 혹은 sentences 반환

    # 논리 마커 정의 (기존 리스트 활용)
    addition = ['additionally', 'furthermore', 'moreover', 'besides', 'likewise', 'similarly']
    contrast = ['in contrast', 'on the contrary', 'on the other hand', 'conversely', 'however', 'nevertheless', 'nonetheless']
    result = ['accordingly', 'consequently', 'therefore', 'thus', 'hence', 'as a result']
    sequence = ['initially', 'after that', 'meanwhile', 'subsequently', 'finally']
    demonstratives = ['this', 'that', 'these', 'those', 'such', 'the former', 'the latter']
    all_markers = addition + contrast + result + sequence + demonstratives

    # 1. 첫 번째 문장은 무조건 '제시문' (Index 0)
    # 수능 포맷: [제시문] / [A] / [B] / [C]
    # 자를 지점(Split Points) 후보를 찾습니다 (문장 사이의 경계)
    potential_split_points = []
    
    for i in range(1, len(sentences)):
        lower_sentence = sentences[i].lower().strip()
        # 해당 문장이 마커로 시작하면 '자를 가치'가 높음 (가중치 부여)
        is_marker_start = any(lower_sentence.startswith(marker) for marker in all_markers)
        
        # 가중치 계산: 마커가 있으면 높은 점수, 없으면 기본 점수(랜덤성 부여)
        score = 10.0 if is_marker_start else random.uniform(0, 15)
        potential_split_points.append({'index': i, 'score': score})

    other_candidates = [p for p in potential_split_points]

    # 점수 순으로 정렬하여 가장 적절한 절단 지점 3개 선택
    other_candidates.sort(key=lambda x: x['score'], reverse=True)
    selected_points = [p['index'] for p in other_candidates[:3]]
    selected_points.sort()

    # 3. 선택된 지점을 바탕으로 4개 덩어리 생성
    chunks = []
    start_idx = 0
    for cut_idx in selected_points:
        chunks.append(" ".join(sentences[start_idx:cut_idx]))
        start_idx = cut_idx
    chunks.append(" ".join(sentences[start_idx:])) # 마지막 덩어리

    return chunks

# 정답 라벨링: 정답1, 오답0
def generate_pairwise_samples(docs, output_file, max_samples=None):
    pairs = []
    if max_samples:
        docs = docs[:max_samples]

    for idx, doc in enumerate(docs):
        text = doc['abstract']
        chunks = split_logic3(text)
        
        # We need at least 2 chunks to make pairs
        if len(chunks) < 2:
            continue
            
        # 1. Generate Positive Pairs (adjacent)
        for i in range(len(chunks) - 1):
            sents = [chunks[i], chunks[i+1]]
            sample = {
                "id": f"{doc['id']}_pos_{i}",
                "sents": sents,
                "score": "1",
                "spans": [[0, 1]], # sentence 0 relates to sentence 1
                "rels": ["entity"] # default fallback relation
            }
            pairs.append(sample)
            
        # 2. Generate Negative Pairs (non-adjacent or reversed)
        num_chunks = len(chunks)
        for i in range(num_chunks):
            for j in range(num_chunks):
                if j == i + 1 or i == j: 
                    continue # Skip naturally adjacent or same chunk
                
                sents = [chunks[i], chunks[j]]
                sample = {
                    "id": f"{doc['id']}_neg_{i}_{j}",
                    "sents": sents,
                    "score": "0",
                    "spans": [[0, 1]],
                    "rels": ["entity"]
                }
                pairs.append(sample)
                
    random.shuffle(pairs)
    
    with open(output_file, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
            
    print(f"Generated {len(pairs)} pairwise samples and saved to {output_file}")


def main():
    set_seed(42)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    train_file = os.path.join(data_dir, "train.json")
    dev_file = os.path.join(data_dir, "dev.json")
    test_file = os.path.join(data_dir, "test.json")
    
    # 방어 로직: 이미 3개 파일이 모두 잘 존재하면 다시 쪼개지 않음
    if os.path.exists(train_file) and os.path.exists(dev_file) and os.path.exists(test_file):
        print(f"Data files already exist in {data_dir}. Skipping data generation.")
        return
        
    print("Data files not found. Starting data generation from raw json...")
    
    # 원본 파일 경로
    raw_file_path = os.path.join(os.path.dirname(base_dir), 'arxiv-metadata-oai-snapshot.json')
    if not os.path.exists(raw_file_path):
        # 구글 드라이브 경로 대신 현재 폴더 상위를 기본으로 함 (에러 방지 안내)
        print(f"Error: Raw data file not found at {raw_file_path}")
        print("Please place 'arxiv-metadata-oai-snapshot.json' in your Modeling directory.")
        return


    papers_data = []

    print("Reading raw metadata file...")
    with open(raw_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                doc = json.loads(line)
            except json.JSONDecodeError:
                continue
                
            date_str = doc.get('update_date')
            if date_str:
                try:
                    paper_date = datetime.strptime(date_str, "%Y-%m-%d")
                    papers_data.append({
                        'id': doc.get('id', ''),
                        'abstract': doc.get('abstract', '').strip().replace('\\n', ' '), 
                        'categories': doc.get('categories', ''),
                        'date': paper_date
                    })
                except ValueError:
                    continue

    print("Sorting papers by date to get the most recent ones...")
    # Sort papers in descending order of their update_date
    papers_data.sort(key=lambda x: x['date'], reverse=True)
    
    print(f"총 {len(papers_data)}개의 논문확보")

    n_data = 125000 # Scaling up to 125k papers to guarantee exactly 100k for Train
    current_data = papers_data[:min(len(papers_data), n_data)]

    print(f"Using {len(current_data)} logic samples for splitting...")

    # 학습, 임시 분리 (8:2)
    train_docs, temp_docs = train_test_split(current_data, test_size=0.2, random_state=42)
    # 검증, 테스트 분리 (5:5)
    val_docs, test_docs = train_test_split(temp_docs, test_size=0.5, random_state=42)

    print(f"train docs: {len(train_docs)}")
    print(f"val docs: {len(val_docs)}")
    print(f"test docs: {len(test_docs)}")

    print("Generating validation pairs...")
    generate_pairwise_samples(val_docs, dev_file)
    
    print("Generating testing pairs...")
    generate_pairwise_samples(test_docs, test_file)

    print("Generating training pairs...")
    generate_pairwise_samples(train_docs, train_file)
    
    print("Done!")

if __name__ == "__main__":
    main()
