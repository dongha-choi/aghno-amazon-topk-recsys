# Amazon Top-K 추천 — 최종 모델 E128 재현 코드 (팀 aghno)

유저별 추천 상품 20개(Top-20)를 예측한다. 평가지표는 Recall@20 (micro).

## 0. 개요

1. **후보 생성** (유저당 수백 개, 소스 합집합)
   - CF: iALS, EASE, ItemKNN, RP3beta, UserKNN
   - Content-based: 리뷰 TF-IDF, item_meta 텍스트 임베딩(bge) kNN, 이미지 임베딩(CLIP) kNN
   - 인기: 전체·최근·카테고리 인기
   - 파일 이웃(Ordering Artifact): `train_reviews.jsonl`에서 가까이 등장한 유저들의 아이템
2. **재랭킹**: LightGBM LambdaRank 6모델 + DIN(Deep Interest Network) 15망
3. **결합**: 유저별 z-점수로 LGB : DIN = **1 : 2** 가중합 (`score = z(LGB) + 2.0 × z(DIN)`) → Top-20

## 1. 최종 결과

| 항목 | 값 |
|---|---|
| 최종 제출 | **E128, 리더보드 0.08904** |
| 재현 확인 (E133) | 저장된 피처에서 모델 학습을 다시 실행 → 원본 제출과 **Top-20 98% 일치**, **LB 0.08892** |

- 재현본이 비트 단위로 같지는 않다(GPU 학습과 LightGBM 다중 스레드 합산의 비결정성). 같은 레시피 재학습의 LB 흔들림은 약 ±0.0001이다.
- LGB 라운드는 고정값(325 / 525)을 써야 한다. 원래 절차처럼 inner 곡선으로 라운드를 고르면 비결정성 때문에 값이 바뀔 수 있다.

## 2. 환경

- Python 3.11, Linux x86_64(WSL2 Ubuntu), GPU 1장(개발: RTX 3080 12GB, CUDA 12.8), RAM 25GB 이상 권장(LGB 8-store 학습에 약 16~17GB).
- 패키지는 `requirements.txt`에 버전이 고정되어 있다.
  ```bash
  uv venv -p 3.11 .venv && source .venv/bin/activate
  uv pip install -r requirements.txt      # 또는 python -m venv .venv && pip install -r requirements.txt
  export OPENBLAS_NUM_THREADS=1
  ```
- **경로 주의**: `experiments/*.sh`는 `cd ~/kaggle/amazon-topk`로 시작하고 `.venv/bin/python`을 부른다. 다른 위치에 풀었다면 각 .sh의 `cd` 줄을 그 위치로 고친다. `.py` 스크립트는 저장소 루트에서 실행한다고 가정한다.

## 3. 데이터 (포함하지 않음)

데이터는 이 압축본에 들어 있지 않다. 대회 데이터를 직접 내려받아 `data/raw/`에 둔다.

```bash
kaggle competitions download -c ssu-data-science-amazon-top-k-recommendation -p data/raw
unzip -o data/raw/ssu-data-science-amazon-top-k-recommendation.zip -d data/raw
```
필요한 파일: `train.csv, train_reviews.jsonl, item_meta.jsonl, test.csv, sample_submission.csv`.
외부 데이터셋은 사용하지 않았다.

## 4. 사전학습 모델 (Kaggle Rules 4항)

| 모델 | 라이선스 | 적용 대상 |
|---|---|---|
| `BAAI/bge-base-en-v1.5` | MIT | item_meta 텍스트 |
| `sentence-transformers/clip-ViT-B-32` (OpenAI CLIP ViT-B/32) | MIT | item_meta `images` 필드의 이미지 |

- 두 모델 모두 **item_meta의 텍스트와 이미지에만** 적용했다. 리뷰 텍스트에는 사전학습 모델을 쓰지 않았다(리뷰는 TF-IDF만).
- 쓰인 곳: 후보(bge 이력 kNN, CLIP 이미지 kNN), LGB·DIN 피처(유사도, 내용 prior, 유저 프로필 등), DIN 입력(고정 아이템 표).
- 생성: `python experiments/e013_embed.py embed bge`, `python experiments/e013_embed.py images`.
- 실험에서만 시험하고 최종 모델에는 없는 모델: all-MiniLM-L6-v2, bge-large, Qwen3-Embedding-0.6B, CLIP ViT-L/14.

## 5. 재현 순서

### 재현 범위

- **검증한 범위: 피처 캐시 → 모델 학습 → 결합 → 제출 파일** (5-2). 실험 E133에서 실제로 다시 돌려 위의 98% 일치, LB 0.08892를 확인했다.
- **원본 데이터 → 피처 캐시** 전 과정(5-1)은 실행 순서만 안내한다. 이 단계는 처음부터 한 번에 다시 돌려 검증하지 않았고 소요 시간도 재지 않았다.

### 5-1. 피처 캐시 생성 (순서 안내)

캐시는 `data/processed/`에 만들어진다. 학습 store 8개(`r101~r104` = 0.1 분할, `s42`·`s7` = 0.2 분할, `n101`·`n102` = 중첩 분할)와 서빙 store `full`마다 만든다. 각 스크립트 머리말(docstring)에 실행법이 있다.

1. `python tools/build_cache.py` — raw 파일 SHA-256 검사, parquet·iALS 캐시
2. 임베딩: `experiments/e013_embed.py` (4절)
3. 후보·기본 피처 store: `e009_rerank.py` → `e015_full.py` → `e016_full.py` → `e017_full.py`(0.1 분할) → `e026_full.py`(누수 수정 `e026_fix_<store>`) → `e030_eval.py`(중첩 store `e030_n10x`)
4. 추가 피처: `e063_simfeat.py`(DIN용) → `e101_feats.py`(cEASE) → `e102_feats.py`(CF) → `e104_feats.py` → `e106_feats.py` → `e108_feats.py`(DIN용)
   예: `python experiments/e101_feats.py r101 r102 r103 r104 s42 s7 n101 n102 full`
5. 최종 피처가 읽는 튜닝 파라미터: `experiments/e101/best.json`(e101_feats), `experiments/e102/best_*.json`(e102_feats), `experiments/e104_best.json`(e104_feats), `experiments/e009/e009_final_config.json`(e009_rerank). `e103_best.json`, `e115_best.json`은 최종 모델에 쓰이지 않은 실험의 결과다.

모든 피처는 각 store의 학습 이력만으로 만든다(홀드아웃 정답 미사용).

### 5-2. 모델 학습과 결합 (검증됨)

먼저 로그·제출 폴더를 만든다.
```bash
mkdir -p experiments/e133_logs submissions
```
결합 단계는 비교용으로 원본 제출 파일 `submissions/20261202_e128_lgb6_dins4ema_w2.csv`를 읽어 "유저당 다른 개수"를 기록한다. 이 파일은 압축본에 없으므로, 없으면 형식이 같은 아무 파일을 그 이름으로 두면 된다(비교값만 의미가 없어진다).
```bash
cp data/raw/sample_submission.csv submissions/20261202_e128_lgb6_dins4ema_w2.csv
```

| 단계 | 명령 | 소요(RTX 3080, 16 스레드) |
|---|---|---|
| 1. LGB 6-store (CPU, 325라운드) | `e133_repro2.sh` 1번째 명령 | 약 23분 |
| 1. LGB 8-store (CPU, 525라운드) | `e133_repro2.sh` 2번째 명령 | 약 41분 |
| 2. DIN 15망 (GPU) | `python experiments/e128_final.py e133_repro_din 4 15 0` | 약 43분 |
| 3. 결합 (z-점수, w 2.0) | `e133_repro2.sh` 3번째 명령 | 1분 미만 |
| **합계** | | **약 2시간** |

`e133_repro2.sh`는 LGB 두 개와 결합을 이어서 실행하므로, **DIN을 먼저 돌린 뒤** 스크립트를 한 번에 실행하면 된다.
```bash
python experiments/e128_final.py e133_repro_din 4 15 0   # -> data/processed/scores/e133_repro_din.parquet
bash experiments/e133_repro2.sh                           # LGB 6 + LGB 8 + 결합 -> submissions/YYYYMMDD_e133_repro_e128.csv
```
결합은 `experiments/e037_final.py submit --lgb-scores e133_repro_lgb6r.parquet,e133_repro_lgb8r.parquet --nn-scores e133_repro_din.parquet --w 2.0`이다. 제출 형식(열 이름, 유저 수, 유저별 20개, 중복 없음)은 `src/submission.py`가 자동 검사한다.

## 6. Ordering Artifact

- **사용함.** 대회 공지로 허용된 `train_reviews.jsonl` 행 순서의 이웃 신호를 후보(파일 이웃 아이템), LGB 피처(`art_*` 등), DIN 이웃 가지(`--nb 3`)에 쓴다.
- **끄는 방법**: `--no-artifact` 옵션 (`experiments/e037_final.py`(LGB), `experiments/e064_din.py`(DIN, `--nb 0`과 함께), `experiments/e030_eval.py`(로컬 평가)). artifact 피처 열과 artifact로만 들어온 후보를 함께 제거한다. 실행 예: `experiments/ablation_artifact/run_lgb_final.sh`, `run_din.sh`, `run_lgb_v2.sh`.
- 최종 DIN 스크립트 `e128_final.py`에는 끄는 옵션이 없다. 사용/미사용 비교는 최종 구성 축소판(LGB 6 + DIN 15망)으로 따로 측정했다: LB 켬 0.08646 / 끔 0.07597, artifact 기여 약 +0.0105.

## 7. 폴더

- `src/`: 데이터 로딩, 검증 분할(`split.py:random_split`), 평가지표(`metrics.py`), 후보·피처 store(`rerank_v*.py`), 랭커·NN 공통 코드, 제출 파일 검사
- `experiments/`: 실험별 스크립트(E001~E133)와 최종 피처가 읽는 튜닝 파라미터 json. 최종 경로는 `e037_final.py`(LGB·결합), `e064_din.py`·`e127_sched.py`·`e128_final.py`(DIN), `e133_repro2.sh`
- `tools/build_cache.py`: 캐시 생성
- `tests/test_metrics.py`: 평가지표 손계산 테스트 (`python tests/test_metrics.py`)
- `requirements.txt`: 패키지 버전 고정
