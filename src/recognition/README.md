# 인식 결과 형식 (predict)

서버는 단어 한 구간의 좌표를 넘기고, 아래 형식의 결과를 받는다.
**백엔드와 합의하기 전의 초안이다.** 바꾸면 이 문서도 함께 고친다.

## 부르는 방법

모델이 완성되기 전에는 `fake_predict`를 부른다. 인자가 같아서 나중에 함수 이름만 `predict`로 바꾼다.

```python
from src.recognition.predict import fake_predict

result = fake_predict(keypoints, prev_word=None)

# 화면 시험용: 세 상태를 골라 받을 수 있다 (predict에는 없는 인자)
fake_predict(status="confirmed")
fake_predict(status="candidates")
fake_predict(status="unknown")
```

`fake_predict`의 단어와 숫자는 가짜 값이다.

## 입력

| 인자 | 뜻 |
|---|---|
| `keypoints` | 단어 한 구간의 공통 관절 좌표 (T, 48, 2), 픽셀 좌표, 정규화 전. 못 찾은 점은 NaN |
| `prev_word` | 바로 앞에 확정된 단어. 첫 단어면 `None` |
| `model_dir` | 모델 폴더 경로 |
| `bigram`, `cooc` | 맥락 표(읽어 둔 dict). 없으면 맥락 없이 동작 |
| `context_words` | 함께 인식한 다른 단어 목록. 확정됐거나 고객이 고른 단어만 넣는다. `cooc` 표가 이 단어들을 모두 본다. 안 주면 `prev_word` 하나만 본다 |

웹캠에서 얻은 MediaPipe 좌표 (T, 75, 3)은 `src/extract/to_common.py`의
`mediapipe_to_common(raw, width, height)`로 바꿔서 넘긴다. 정규화는 `predict` 안에서 하므로 서버에서 하지 않는다.

## 결과

```json
{
  "status": "candidates",
  "word": null,
  "candidates": [{"word": "잃어버리다", "prob": 0.46, "score": 0.46}],
  "top5": [{"word": "잃어버리다", "prob": 0.46}],
  "context_used": false,
  "threshold": 0.8,
  "model_version": "fake",
  "latency_ms": 0
}
```

위 예시는 줄여 적은 것이다. 실제로는 `candidates`가 3개, `top5`가 5개다.

| 칸 | 뜻 |
|---|---|
| `status` | `confirmed`(임시 확정), `candidates`(후보 보여 주기), `unknown`(미인식) |
| `word` | `confirmed`일 때만 단어, 나머지는 `null` |
| `candidates` | 화면에 보여 줄 후보 3개. 첫 칸은 항상 모델 1등(지금 단어), 나머지 2개는 상위 5개 중 `score` 순. 어떤 `status`에서도 채워져 있다 |
| `prob` | 모델의 확률(보정 후) |
| `score` | 맥락까지 반영한 점수. 맥락을 안 쓰면 `prob`와 같다 |
| `top5` | 모델 확률 상위 5개 |
| `context_used` | 후보 순서에 맥락을 썼는지 |
| `threshold` | 임시 확정 기준값. 정해지지 않았으면 `null`이고 자동 확정하지 않는다 |

- `unknown`이어도 `candidates`는 채워져 있다. 화면은 `status`를 먼저 보고, `unknown`이면 후보를 확정된 것처럼 보여 주지 않는다.
- 임시 확정도 고객이 마지막 확인에서 고칠 수 있다.
- 확정 여부는 모델의 1등 확률로만 정한다. 맥락은 나머지 후보 2개를 고를 때만 쓴다.
- 맥락을 쓰려면 `cooc`(`data/context/cooc_v1.json`)를 읽어 넘기고, `calibration.json`의 `lambda`(반영 강도)와 `mix`(상담 데이터만 쓰면 1)를 정해야 한다.
- 뒤에 단어가 더 인식되면 저장해 둔 `top5`로 `decide`를 다시 불러 후보를 새로 고를 수 있다.

## 오류

서버는 아래 경우를 잡아서 화면에 "다시 해 주세요" 같은 안내를 보낸다.

| 상황 | 나는 오류 |
|---|---|
| 좌표 모양이 (T, 48, 2)가 아님 | `ValueError` |
| 두 어깨가 함께 보이는 프레임이 하나도 없음 | `ValueError` |
| 모델 폴더나 파일이 없음 | `FileNotFoundError` |

## 모델 폴더

`predict`는 `model.pt`, `vocab.json`, `config.json`, `calibration.json`이 있는 폴더를 읽는다.
처음 부를 때는 모델을 읽느라 느리므로, 서버를 시작할 때 한 번 미리 부른다.
실제 `predict`는 학습 코드(`encoders.py`)와 학습한 모델이 있어야 동작한다.
