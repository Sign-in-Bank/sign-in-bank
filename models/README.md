# 모델 저장 규칙

학습한 모델을 어디에 어떻게 저장하고, 무엇을 GitHub에 올리는지 정한다.

## 폴더

**폴더 하나에 모델 하나**를 담는다. 학습 코드가 폴더를 만든다.

| 위치 | 내용 | GitHub |
|---|---|---|
| `models/{이름}_s{seed}/` | 우리 단어로 학습한 인식 모델 | **최종본만** 올림 |
| `checkpoints/pretrain_{인코더}_s{seed}/` | AI Hub 사전학습 모델 | 올리지 않음 (`.gitignore`에 있음) |
| `models/context/bigram_v1.json` | 맥락 표 (`src/extract/build_bigram.py`가 만듦) | 올림 |

- 폴더 이름의 자동 값은 `{인코더}_{날짜}_{조건}_s{seed}`, 기준 모델은 `baseline_{rf|xgb}_{날짜}_s{seed}`이다.
- `--name`이 `pretrain`으로 시작하면 `checkpoints/`에 저장된다.
- **같은 이름으로 다시 학습하면 폴더를 덮어쓴다.** 같은 날 같은 조건을 다시 돌릴 때는 `--name`을 바꾼다.
- 기준 모델에는 `--name`이 없다. 같은 날 같은 `seed`로 다시 돌리기 전에 남길 폴더를 다른 이름으로 바꾼다.

## 폴더 안의 파일

| 파일 | 내용 | 만드는 코드 | `predict`에 필요 | 최종본에 올림 |
|---|---|---|---|---|
| `model.pt` | 인코더 모델의 학습한 값 | `train` | 필요 | 올림 |
| `model.joblib` | 기준 모델 | `baseline` | 지원 안 함 | 기준 모델을 채택할 때만 |
| `vocab.json` | 단어 목록. **순서가 모델의 답 번호**라서 바꾸지 않는다 | `train`, `baseline` | 필요 | 올림 |
| `config.json` | 실행 옵션, `seed`, 전처리 설정 (기준 모델은 특징 이름도) | `train`, `baseline` | 필요 | 올림 |
| `calibration.json` | 보정 온도, 확정·거부 기준, 맥락 값 | `calibrate` (일부는 직접 적음) | 필요 | 올림 |
| `val_outputs.npz` | 검증 샘플의 점수와 정답 번호 | `train`, `baseline` | 필요 없음 | 올리지 않음 |
| `test_outputs.npz` | 시험 샘플의 점수와 정답 번호 | `evaluate --split test` | 필요 없음 | 올리지 않음 |

- 사전학습 폴더에는 `val_outputs.npz`가 생기지 않는다.
- `config.json`에는 실행할 때 입력한 경로가 그대로 저장된다. 올리기 전에 개인 컴퓨터의 경로(사용자 이름 등)가 있는지 확인한다. 저장소 기준의 상대 경로로 실행하면 남지 않는다.

### calibration.json

| 칸 | 뜻 | 누가 적나 |
|---|---|---|
| `temperature` | 확신도를 맞추려고 점수를 나누는 값 | `calibrate` |
| `threshold` | 이 확률 이상이면 임시 확정. `null`이면 자동 확정하지 않음 | `calibrate` |
| `reject_threshold` | 이 확률보다 낮으면 미인식. `null`이면 쓰지 않음 | 거부 시험을 보고 직접 |
| `lambda`, `mix` | 맥락 반영 세기, 상담 데이터 표의 비율 | `context_eval --use tune` 결과를 보고 직접 |
| `context` | 맥락으로 볼 단어 범위. `previous`는 앞 단어 하나, `all`은 같은 순서의 다른 단어 모두. 후보 첫 칸은 항상 모델 1등이고 맥락은 나머지 2개를 고를 때만 쓴다 | 같은 결과를 보고 직접 |

**`calibrate`를 다시 실행하면 직접 적은 값이 비워진다.** 보정을 먼저 끝낸 뒤 나머지를 적는다.

## GitHub에 올리기

`models/`는 `.gitignore`에 없어서 `git add .`이나 `git add models`를 쓰면 **실험 모델까지 모두 담긴다.**
최종본은 파일을 하나씩 지정한다. `{폴더}`는 채택한 모델 폴더 이름이다.

```powershell
git add models/{폴더}/model.pt models/{폴더}/vocab.json models/{폴더}/config.json models/{폴더}/calibration.json
```

- 올리기 전에 `git status`로 담긴 파일을 확인한다.
- 100MB를 넘는 파일은 GitHub에 올라가지 않는다. 팀 공유 드라이브에 두고 이 문서에 위치를 적는다.
- 말뭉치로 학습한 모델과 결과를 GitHub에 올려도 되는지는 올리기 전에 팀 기준을 확인한다.

## 결과 기록

- 결과 수치는 `results/`에 **모델 폴더 이름과 함께** 남는다.
- 정식 실험 전에는 코드를 커밋한다. 결과표에는 커밋 번호만 남아서, 커밋하지 않은 수정은 알 수 없다.
- 라이브러리 버전은 `requirements.txt`를 따른다.

## 모델 불러오기

- 서버는 `predict(..., model_dir="models/{폴더}")`처럼 폴더를 직접 넘긴다.
- `model.joblib`처럼 파이썬 객체를 저장한 파일은 불러올 때 코드가 실행될 수 있다. **팀이 만든 파일만** 불러온다.

## 지금 채택한 모델

**`transformer_pre_s42`** (2026-12-20 단계 9에서 채택). GitHub에는 v2 모델과 구분하려고 `models/v1transformer_pre_s42/` 이름으로 model.pt, vocab.json, config.json, calibration.json 4개를 올렸다(내용은 로컬 `transformer_pre_s42`와 같고, val_outputs.npz, test_outputs.npz는 올리지 않음). 서버는 `model_dir="models/v1transformer_pre_s42"`로 읽는다.

| 항목 | 내용 |
|---|---|
| 조건 | Transformer, AI Hub 사전학습 있음(seed 42 사전학습, 전체 학습), 불균형 조정·증강 없음 |
| 단어 목록 | `assets/train_words.txt` 61단어 (`vocab.json`) |
| 분할 | `data/splits/split_v1.csv` (AI Hub 학습/검증/시험 11/3/4명, 말뭉치 학습 3/검증 1/시험 2명) |
| 전처리 | seq_len 32, margin 0.2초, 어깨 기준 정규화 |
| 보정과 기준값 | 온도 2.201, 확정 0.8, 미인식 0.3, 맥락 lambda 0.25 / mix 1 / previous |
| 코드 커밋 | `4605498` (시험 평가 시점) |
| 시험 점수 | macro-F1 0.818(seed 42), seed 3개 평균 0.812(표준편차 0.006). AI Hub와 말뭉치 시험 합친 값 |

고른 이유: 단계 6에서 검증 macro-F1 평균이 가장 높고 흔들림이 작은 조건이었고, 단계 7과 8의 값이 모두 이 모델로 정해졌다. seed 42는 시험을 보기 전에 정했고, 시험 점수로 seed를 고르지 않았다.

한계:
- 사전학습 인코더는 seed 42 하나를 seed 43, 44 학습에서도 썼다. 표준편차에 사전학습의 흔들림은 들어 있지 않다.
- 점수는 저장된 좌표로 잰 값이고 서비스 정확도가 아니다. 시험 사람은 AI Hub 4명(전부 정답), 말뭉치 2명이라 점수의 대부분(96%)이 말뭉치 두 사람에서 나온다.
- 시연(팀 촬영) 결과는 이 점수에 들어 있지 않다.

GitHub에 올릴 때 말뭉치로 학습한 모델을 올려도 되는지 팀 기준을 확인하지 못한 채 올렸다. 팀이 불가로 정하면 PR을 닫거나 파일을 지운다. 서버는 `model_dir`를 직접 넘기거나 `models/current`를 쓴다.
