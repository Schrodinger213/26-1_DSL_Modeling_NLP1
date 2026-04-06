"""
evaluate_csat.py
──────────────────────────────────────────────────────────
학습된 coherence 모델로 실제 수능 36/37번 문제를 풀어보는 평가 스크립트.

데이터 형식:
  {
    "year_month": "17_03",
    "questions": {
      "36": {
        "number": 36,
        "question_text": "Intro... (A) ...text... (B) ...text... (C) ...text...",
        "answer": 2       ← 1~5 정수
      },
      "37": { ... }
    }
  }

정답 매핑 (1~5):
  1 → A-C-B
  2 → B-A-C
  3 → B-C-A
  4 → C-A-B
  5 → C-B-A

실행:
  python evaluate_csat.py
  python evaluate_csat.py --data_dir /custom/path
  python evaluate_csat.py --checkpoint checkpoints/coherence_model_finetune1_best.pk
  python evaluate_csat.py --verbose      ← 문제별 상세 출력
  python evaluate_csat.py --xai          ← IG 히트맵 + 순위 출력 (느림)
  python evaluate_csat.py --xai --xai_dir /path/to/out  ← 저장 폴더 지정
──────────────────────────────────────────────────────────
"""

import argparse
import json
import os
import re
import sys

# ──────────────────────────────────────────────────────────────
# 정답 번호 → 순서 문자열 매핑
# ──────────────────────────────────────────────────────────────
ANSWER_MAP = {
    1: "A-C-B",
    2: "B-A-C",
    3: "B-C-A",
    4: "C-A-B",
    5: "C-B-A",
}

# 소스 폴더 default (Colab 경로)
DEFAULT_DATA_DIRS = [
    "/content/drive/MyDrive/26모델링/수능영어json_찌인찐최종",
    "/content/drive/MyDrive/26모델링/순서배열/Datasets/수능영어json_new",
    "/content/drive/MyDrive/26모델링/순서배열/Datasets",
]

# ━━━ / choice table 제거
SEPARATOR_RE   = re.compile(r"[━\-─=]{5,}.*$", re.DOTALL)
CHUNK_SPLIT_RE = re.compile(r"\s*[\(\uff08]([ABC])[\)\uff09]\s+")


def parse_question_text(text: str, q_id: str):
    """
    question_text 에서 도입부 + (A)/(B)/(C) 파싱.
    반환: {"id", "start", "A", "B", "C"} or None
    """
    text = SEPARATOR_RE.sub("", text).strip()
    parts = CHUNK_SPLIT_RE.split(text)
    # parts = [도입부, "A", textA, "B", textB, "C", textC]
    if len(parts) < 7:
        return None
    intro = parts[0].strip()
    chunks = {}
    for lbl, chunk in zip(parts[1::2], parts[2::2]):
        chunks[lbl.upper()] = chunk.strip()
    if not all(k in chunks for k in ("A", "B", "C")):
        return None
    if not intro or any(not v for v in chunks.values()):
        return None
    return {"id": q_id, "start": intro, "A": chunks["A"], "B": chunks["B"], "C": chunks["C"]}


def find_checkpoint(checkpoint_arg, base_dir):
    """체크포인트 자동 탐색."""
    if checkpoint_arg and os.path.exists(checkpoint_arg):
        return checkpoint_arg
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    # finetune 우선
    for fname in ["coherence_model_finetune1_best.pk",
                  "coherence_model_finetune2_best.pk",
                  "coherence_model_finetune1.pk"]:
        p = os.path.join(ckpt_dir, fname)
        if os.path.exists(p):
            return p
    # epoch_N.pk
    best_ep, best_p = -1, None
    if os.path.exists(ckpt_dir):
        for fname in os.listdir(ckpt_dir):
            m = re.match(r"coherence_model_epoch_(\d+)\.pk$", fname)
            if m:
                ep = int(m.group(1))
                if ep > best_ep:
                    best_ep, best_p = ep, os.path.join(ckpt_dir, fname)
    return best_p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",   type=str, default=None,
                        help="수능 JSON 파일 폴더 경로")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="체크포인트 .pk 파일 경로")
    parser.add_argument("--verbose",    action="store_true",
                        help="문제별 상세 출력")
    parser.add_argument("--xai",        action="store_true",
                        help="IG 히트맵 & 토큰 순위 출력 (문제당 ~1분 소요)")
    parser.add_argument("--xai_dir",    type=str, default=None,
                        help="히트맵 PNG 저장 폴더 (기본: ./xai_outputs/)")
    args = parser.parse_args()

    # ── 데이터 폴더 탐색 ─────────────────────────────────────────
    data_dir = args.data_dir
    if not data_dir:
        for d in DEFAULT_DATA_DIRS:
            if os.path.exists(d):
                data_dir = d
                break
    if not data_dir or not os.path.exists(data_dir):
        print("[ERROR] 데이터 폴더를 찾을 수 없습니다.")
        print("  --data_dir 옵션으로 직접 지정하거나 DEFAULT_DATA_DIRS를 수정하세요.")
        sys.exit(1)

    # ── 체크포인트 탐색 ──────────────────────────────────────────
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_path = find_checkpoint(args.checkpoint, base_dir)
    if not ckpt_path:
        print("[ERROR] 체크포인트 파일을 찾을 수 없습니다.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"CSAT Evaluation")
    print(f"  Data  : {data_dir}")
    print(f"  Model : {ckpt_path}")
    print(f"{'='*60}\n")

    # ── 모델 로드 ────────────────────────────────────────────────
    sys.path.insert(0, base_dir)
    from inference import CSATInferenceModel
    model = CSATInferenceModel(checkpoint_path=ckpt_path)

    # XAI 출력 폴더
    if args.xai:
        xai_dir = args.xai_dir or os.path.join(base_dir, "xai_outputs")
        os.makedirs(xai_dir, exist_ok=True)
        print(f"XAI 히트맵 저장 폴더: {xai_dir}")

    # ── JSON 파일 목록 ───────────────────────────────────────────
    json_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".json")])
    print(f"총 {len(json_files)}개 파일 탐색\n")

    # ── 평가 루프 ────────────────────────────────────────────────
    total, correct = 0, 0
    errors = []

    per_q = {36: {"total": 0, "correct": 0},
             37: {"total": 0, "correct": 0}}

    for fname in json_files:
        fpath = os.path.join(data_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"  [SKIP] {fname}: {e}")
            continue

        year_month = data.get("year_month", os.path.splitext(fname)[0])
        questions  = data.get("questions", {})

        for q_num_str in ["36", "37"]:
            q = questions.get(q_num_str)
            if not q:
                continue

            q_num   = int(q_num_str)
            q_text  = q.get("question_text", "").strip()
            answer  = q.get("answer")

            if not q_text or answer not in ANSWER_MAP:
                print(f"  [WARN] {fname} Q{q_num}: answer={answer} 범위 밖 또는 텍스트 없음")
                continue

            q_id     = f"{year_month}_q{q_num}"
            parsed   = parse_question_text(q_text, q_id)
            if parsed is None:
                print(f"  [WARN] {fname} Q{q_num}: (A)(B)(C) 파싱 실패")
                continue

            correct_order = ANSWER_MAP[answer]   # e.g. "B-A-C"

            try:
                pred_order, results = model.solve_csat(
                    parsed["start"], parsed["A"], parsed["B"], parsed["C"],
                    verbose=False
                )
            except Exception as e:
                errors.append(f"{q_id}: {e}")
                continue

            is_correct = (pred_order == correct_order)
            total   += 1
            per_q[q_num]["total"]   += 1
            if is_correct:
                correct += 1
                per_q[q_num]["correct"] += 1

            marker = "✅" if is_correct else "❌"
            if args.verbose or not is_correct:
                order_scores = {r["order"]: r["score"] for r in results}
                sorted_orders = sorted(order_scores.items(), key=lambda x: -x[1])
                score_str = " | ".join(f"{o}:{s:.3f}" for o, s in sorted_orders[:3])
                print(f"{marker} [{year_month} Q{q_num}]  "
                      f"정답: {correct_order}  예측: {pred_order}   "
                      f"({score_str})")
            else:
                print(f"✅ [{year_month} Q{q_num}]  {correct_order} == {pred_order}")

            # ── XAI: IG 형광펜 시각화 ──────────────────────────────────
            if args.xai:
                chunk_map = {"A": parsed["A"], "B": parsed["B"], "C": parsed["C"]}
                q_label   = f"{year_month}_Q{q_num}"

                # IG Top-10 텍스트 출력 (Start → 첫 번째 섹션만)
                first_seg = chunk_map[pred_order.split("-")[0]]
                model.print_ig_top_tokens(parsed["start"], first_seg, top_k=10,
                                          title=f"IG Top-10: Start → {pred_order.split('-')[0]}")

                # 전체 지문 형광펜 하이라이트 (1장짜리 PNG)
                full_path = os.path.join(xai_dir, f"{q_label}_full_heatmap.png")
                model.visualize_full_heatmap(
                    start      = parsed["start"],
                    chunks_dict= chunk_map,
                    pred_order = pred_order,
                    q_id       = f"{q_label}  정답:{correct_order}",
                    is_correct = is_correct,
                    save_path  = full_path,
                )


    # ── 최종 결과 ────────────────────────────────────────────────
    acc = correct / total * 100 if total > 0 else 0.0
    print(f"\n{'='*60}")
    print(f"✅ 전체 정답률: {acc:.1f}%  ({correct}/{total})")

    for qn in [36, 37]:
        t = per_q[qn]["total"]
        c = per_q[qn]["correct"]
        a = c / t * 100 if t > 0 else 0.0
        print(f"   Q{qn}: {a:.1f}%  ({c}/{t})")

    if errors:
        print(f"\n[오류 {len(errors)}건]")
        for e in errors[:5]:
            print(f"  {e}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
