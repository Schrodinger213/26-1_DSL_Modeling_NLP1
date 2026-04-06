## 파일
- `prepare_data.py` : 원본 `arxiv-metadata-oai-snapshot.json`에서 `data/train.json`, `data/dev.json`, `data/test.json`을 생성. 문서를 여러 chunk로 나눈 뒤 인접 chunk는 positive, 그 외 조합은 negative pair로 만듦.
- `parser.py` : `train/dev/test.json`을 읽어 각 pair에 discourse relation을 붙이고 `data/parsed/parsed_train.json`, `parsed_dev.json`, `parsed_test.json`을 생성.
- `train_pipeline.py` : `parsed_train.json`과 `parsed_dev.json`으로 `roberta-large` encoder와 `FusionClassifier`를 학습하고 `checkpoints/coherence_model_latest.pk`, `coherence_model_best.pk`를 저장.
- `finetune1_pipeline.py` : `data/parsed/parsed_finetune1_train.json`, `parsed_finetune1_dev.json`이 준비되어 있으면 base checkpoint를 불러와 추가 파인튜닝 수행.
- `inference.py` : 학습된 checkpoint를 로드해 두 chunk의 coherence score를 계산하고, CSAT `(A)(B)(C)` 순서를 모두 시도해 가장 점수가 높은 순서를 고름
- `evaluate_csat.py` : 실제 수능 JSON을 읽어 정답률을 평가. 보통 `--data_dir`로 CSAT JSON 폴더를 지정해야 하며, `checkpoints` 폴더에서 finetune/epoch checkpoint를 우선 탐색.
- `dataset.py`: sentence boundary, span representation 등 feature 생성
- `model.py`: FusionClassifier
- `module.py`: fusion transformer 관련 레이어
- `utils.py`: mask 생성과 기타 공통 유틸

## 실행 순서
python prepare_data.py
python parser.py
python train_pipeline.py
python finetune1_pipeline.py
python evaluate_csat.py --data_dir /path/to/csat_json_dir
