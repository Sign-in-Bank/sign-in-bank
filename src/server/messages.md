# 서버 메시지 약속 (초안 v0.4)

> v0.5: `no_body`(몸이 안 잡힘 알림) 추가, 스트림 중 연결이 끊기면 하던 단어만 버림 (단어 목록은 유지)
> v0.4: 실시간 자르기(stream_start / stream_frames / stream_end, motion) 추가, LLM summarize 연결. **단어 자르기는 서버에서 하기로 결정**
> v0.3: 인식 모델 v2 (`predict_ensemble`, `context_words`, 후보 다시 고르기) 반영
> v0.2: 인식 결과를 `src/recognition/README.md`의 `predict` 형식에 맞춤 (미인식 `unknown`, `prob`, `top5` 등)

고객 패널, 직원 패널, 서버가 주고받는 메시지 형식입니다.
**메시지 이름이나 필드를 바꿀 때는 먼저 공유하고, 이 문서와 연결 코드·예시를 함께 고칩니다.**

## 연결

| 패널 | WebSocket 주소 |
|---|---|
| 고객 패널 | `ws://localhost:8000/ws/customer` |
| 직원 패널 | `ws://localhost:8000/ws/staff` |

- 한 시연 페이지가 두 주소에 각각 연결합니다. 서버는 **어느 주소로 들어왔는지**로 패널을 구분합니다.
- 모든 메시지는 JSON이고 `type`으로 종류를 구분합니다.
- 연결하면 서버가 먼저 `state`를 보냅니다 (끊겼다 다시 연결해도 현재 상태를 받음).
- 웹캠 영상은 보내지 않습니다. 고객 브라우저에서 뽑은 관절 좌표와 영상 크기만 보냅니다.

## 대화 단계 (`state`)

```
WAITING(대기) → INPUT(입력 중) → REVIEW(마지막 확인) → SENT(문장 전달) ⇄ CARD(카드 응답 대기)
                                                         └→ 다시 word_segment 하면 새 회차 INPUT
어느 단계에서든 handoff → HANDOFF(넘김)
```

## 메시지 목록

| type | 방향 | 언제 |
|---|---|---|
| `word_segment` | 고객 → 서버 | 단어 하나를 수어로 함 |
| `word_result` | 서버 → 고객 | 인식 결과 |
| `stream_start` | 고객 → 서버 | 웹캠 프레임을 계속 보내기 시작 (서버가 단어를 자름) |
| `stream_frames` | 고객 → 서버 | 프레임 한 장 또는 여러 장 |
| `stream_end` | 고객 → 서버 | 보내기 끝 (하던 단어가 있으면 마무리) |
| `motion` | 서버 → 고객 | 손을 들어 단어를 하는 중인지 (바뀔 때만) |
| `no_body` | 서버 → 고객 | 몸(두 어깨)이 2초 넘게 안 잡히는지 (바뀔 때만) |
| `word_pick` | 고객 → 서버 | 후보 중 하나 고름 |
| `word_edit` | 고객 → 서버 | 기존 단어를 후보로 교체·삭제 |
| `done` | 고객 → 서버 | 다 말했어요 → 마지막 확인으로 |
| `review` | 서버 → 고객 | 마지막 확인할 단어 목록 |
| `send` | 고객 → 서버 | 확인 끝, 직원에게 보내기 (이때 문장 정리) |
| `sent` | 서버 → 고객 | 직원에게 보냈어요 |
| `summary` | 서버 → 직원 | 원래 단어 + 검사 결과 (+ 통과 시 문장) |
| `card` | 직원 → 서버 → 고객 | 직원이 고른 카드 |
| `card_answer` | 고객 → 서버 → 직원 | 고객이 고른 답 |
| `card_list` | 서버 → 직원 | 보낼 수 있는 카드 목록 (연결 시) |
| `handoff` | 고객/직원 → 서버 → 두 패널 | 수어 상담사 연결 요청 |
| `status` | 서버 → 패널 | 처리 중 표시 켜기/끄기 |
| `state` | 서버 → 두 패널 | 현재 단계와 단어 목록 (바뀔 때마다) |
| `error` | 서버 → 보낸 패널 | 오류 |

나중에 추가 예정: `staff_response`(직원 텍스트 응답), `term_open`(사전 용어)

## 예시

### word_segment → word_result

```json
{"type": "word_segment",
 "frames": [[[0.51, 0.32, -0.1], [null, null, null], "..."], "..."],
 "fps": 30, "width": 1280, "height": 720,
 "insert_index": null, "edit_index": null}
```

- `frames`: (T, 75, 3) = 프레임마다 MediaPipe 몸 33 + 왼손 21 + 오른손 21점의 x, y, z. **못 찾은 점은 `null`** (서버에서 NaN으로 복원)
- `insert_index`: 이 위치에 새로 끼워 넣기 / `edit_index`: 이 칸을 새 수어로 바꾸기 / 둘 다 없으면 맨 뒤에 추가
- (임시) 웹캠 연결 전에는 `"test": "confirmed" | "candidates" | "unknown"`, `"test_word": "카드"`로 가짜 인식(`fake_predict(status=...)`)을 부릅니다. 실제 연결 후 제거합니다.

```json
{"type": "word_result", "index": 0,
 "status": "candidates", "word": null,
 "candidates": [{"word": "잃어버리다", "prob": 0.46, "score": 0.46},
                {"word": "멈추다", "prob": 0.21, "score": 0.21},
                {"word": "카드", "prob": 0.10, "score": 0.10}],
 "top5": [{"word": "잃어버리다", "prob": 0.46}, "..."],
 "context_used": false, "threshold": 0.8,
 "model_version": "fake", "latency_ms": 0}
```

- `index` 말고는 **`predict` 결과를 그대로** 전달합니다 (`src/recognition/README.md`).
- `status`: `confirmed`(임시 확정) / `candidates`(애매, 후보에서 고르기) / `unknown`(미인식)
- `word`: `confirmed`일 때만 단어, 나머지는 null
- `candidates`: 후보 3개. **`unknown`이어도 채워져 있습니다.** 화면은 `status`를 먼저 보고, `unknown`이면 후보를 확정된 것처럼 보여 주지 않습니다.
- `prob`: 모델 확률, `score`: 맥락까지 반영한 점수 (후보 순서는 `score`)

### 실시간 자르기: stream_start → stream_frames … → stream_end

**결정: 단어 자르기는 서버에서 합니다.** GUI는 웹캠 프레임을 계속 보내기만 하고, 서버가 단어 하나씩 잘라 인식합니다.
`word_segment`(GUI가 자른 단어 하나를 보내는 방식)는 시연 페이지의 테스트 버튼과 시험용으로만 남겨 둡니다.
자르는 규칙은 `src/recognition/segment.py`의 `StreamSegmenter`(학습 데이터와 같은 규칙)를 씁니다. 손목이 올라가면 시작, 내려가거나 손을 놓친 채 약 0.7초가 지나면 끝입니다.

```json
{"type": "stream_start", "fps": 20, "width": 1280, "height": 720,
 "insert_index": null, "edit_index": null}
```
- `fps`: 실제 웹캠 속도 (기준값이 초 단위라 프레임 수 변환에 씀). 웹캠은 보통 18~21
- `insert_index` / `edit_index`: **첫 단어만** 그 칸에, 그다음 단어부터는 맨 뒤에

```json
{"type": "stream_frames", "frames": [[[0.51, 0.32, -0.1], [null, null, null], "... 75점"]]}
```
- 한 번에 한 장이어도, 여러 장이어도 됩니다. 각 장은 MediaPipe 75점 x (x, y, z), 못 찾은 점은 `null`
- 단어가 끝날 때마다 서버가 인식해서 `word_result`를 보냅니다. 이때 `segment`가 함께 옵니다
- 단어가 끝나지 않은 프레임에는 `state`를 보내지 않습니다 (프레임마다 보내면 너무 많아서)

```json
{"type": "motion", "in_motion": true}
{"type": "word_result", "index": 0, "status": "candidates", "...": "...",
 "segment": {"first": 6, "last": 29, "frames": 24}}
```
- `motion`: 화면에 "손동작 보는 중" 같은 표시를 켜고 끄는 데 쓰세요

```json
{"type": "no_body", "lost": true}
```
- `no_body`: 두 어깨가 **2초 넘게 계속** 안 잡히면 `lost: true`, 다시 잡히면 `lost: false`가 옵니다 (바뀔 때만).
  `true`일 때 화면에 "몸이 잘 안 보여요. 어깨와 두 손이 화면에 들어오게 서 주세요" 같은 안내를 띄우세요
- 손을 내리고 쉬는 것은 해당 없습니다 (어깨만 보이면 `false`)
- `segment.first`, `last`: stream_start부터 센 프레임 번호 (앞뒤 여유 포함)

```json
{"type": "stream_end"}
```
- 손을 든 채로 끝내도 그 단어를 마무리해서 인식합니다
- 스트림 도중 연결이 끊기면(새로고침 등) 서버가 하던 단어만 버립니다. 이미 인식된 단어 목록과 단계는 그대로이고, 다시 접속하면 `state`로 받습니다. 다시 시작할 때는 `stream_start`부터 보내세요

### word_pick, word_edit

```json
{"type": "word_pick", "index": 1, "word": "통장"}
{"type": "word_edit", "op": "replace", "index": 1, "word": "통장"}
{"type": "word_edit", "op": "delete", "index": 2}
```

- 고를 수 있는 단어는 그 칸의 후보 중 하나입니다 (임시 확정·미인식 칸도 후보에서 고칠 수 있음). 고른 칸의 `status`는 `picked`가 됩니다.
- 서버는 바뀐 단어 목록을 `state`로 보냅니다.
- 새로 수어를 해서 바꾸거나 끼워 넣는 것은 `word_edit`이 아니라 `word_segment`(`edit_index`/`insert_index`)로 합니다.

### done → review

```json
{"type": "done"}
```
```json
{"type": "review",
 "words": [{"index": 0, "word": "카드", "status": "confirmed", "candidates": []},
           {"index": 1, "word": null, "status": "unknown", "candidates": [{"word": "돈", "prob": 0.2, "score": 0.2}]}]}
```

### send → sent (고객) + summary (직원)

```json
{"type": "send"}
```
```json
{"type": "sent", "guard": "pass"}
```
```json
{"type": "summary", "round": 1,
 "words": ["카드", "잃어버리다"], "unknown": [],
 "guard": "pass", "sentence": "카드를 잃어버렸어요.", "source": "llm", "gen_ms": 1840}
```

- `words`: 고객이 확인한 원래 단어 (미인식 칸은 null, 순서 보존)
- `unknown`: 미인식인 채로 보낸 칸 번호 (후보를 고른 칸은 미인식이 아님)
- `guard`: `pass`(검사 통과) / `blocked`(검사에서 막힘) / `fail`(생성 실패) / `error`(함수 오류·시간 초과)
- **`sentence`는 `guard`가 `pass`일 때만** 들어갑니다. 그 밖에는 null이고 직원은 원래 단어만 봅니다.

### card → card_answer

직원 → 서버
```json
{"type": "card", "card_id": "D-card-stop"}
```
서버 → 고객
```json
{"type": "card",
 "card": {"id": "D-card-stop", "kind": "decision", "question": "지금 카드를 멈출까요?",
          "options": [{"value": "yes", "text": "예"}, {"value": "no", "text": "아니요"}]}}
```
고객 → 서버
```json
{"type": "card_answer", "card_id": "D-card-stop", "answer": "yes"}
```
서버 → 직원
```json
{"type": "card_answer", "card_id": "D-card-stop", "answer": "yes", "text": "예"}
```

- 카드에 `options`가 없으면 `decision`은 예/아니오, `response`는 알겠어요/모르겠어요가 기본 선택지입니다.
- 지금 기다리는 카드가 아니거나 없는 선택지면 `error`를 돌려줍니다.

### handoff

```json
{"type": "handoff"}
```
→ 두 패널에 `{"type": "handoff", "by": "customer"}`

### status, state

```json
{"type": "status", "busy": true, "stage": "recognize"}
{"type": "status", "busy": false, "stage": "recognize"}
```
`stage`: `recognize`(인식) / `summary`(문장 정리)

```json
{"type": "state", "state": "INPUT", "label": "입력 중", "round": 1,
 "words": [{"index": 0, "word": "카드", "status": "confirmed", "candidates": []}],
 "pending_card": null}
```

### error

```json
{"type": "error", "code": "bad_state", "message": "지금 단계(마지막 확인)에서는 할 수 없어요", "retry": false}
```

| code | 뜻 | retry |
|---|---|---|
| `bad_json` | JSON이 아님 | false |
| `unknown_type` | 없는 메시지 종류 | false |
| `not_allowed` | 그 패널이 보낼 수 없는 메시지 | false |
| `bad_state` | 지금 단계에서 할 수 없음 | false |
| `bad_input` | 필수 값이 없거나 번호·선택지가 틀림 | false |
| `already_sent` | 이미 보냈거나 보내는 중 | false |
| `no_words` | 단어가 하나도 없음 | false |
| `recognize_failed` | 좌표 문제(`ValueError`: 모양이 틀림, 두 어깨가 안 보임)·인식 실패·시간 초과 | true |
| `model_missing` | 모델 폴더나 파일이 없음 (`FileNotFoundError`) | false |
| `stream_unavailable` | 실시간 자르기를 쓸 수 없음 (segment.py를 못 읽음) | false |
| `unknown_card` | 없는 카드 | false |

## handlers.py 함수 약속

`app.py`는 `src/server/handlers.py`의 함수를 쓰고, 파일이 없거나 읽다가 오류가 나면 가짜 함수를 씁니다.
시연 페이지의 테스트 버튼(`"test"`가 있는 word_segment)은 항상 가짜 인식을 씁니다.

```python
def warmup() -> None:
    """서버 시작 때 한 번. 맥락 표(cooc_v2.json)와 모델 묶음(v2_ensemble.json)을 미리 읽음"""

def recognize(segment: dict, prev_word: str | None, context_words: list[str]) -> dict:
    """segment: word_segment 메시지 그대로 (frames, fps, width, height ...)
    할 일: frames의 null -> NaN, mediapipe_to_common(raw, width, height)로 (T, 48, 2),
           predict_ensemble(keypoints, prev_word, recipe, bigram, cooc, context_words) 호출
           (정규화는 predict 안에서 하므로 여기서 안 함)
    반환: predict 결과 그대로 (src/recognition/README.md)
    오류: 좌표 문제는 ValueError, 모델 없음은 FileNotFoundError를 그대로 올림"""

def recognize_keypoints(keypoints, prev_word, context_words) -> dict:
    """공통 좌표 (T, 48, 2)로 인식 (실시간 자르기에서 씀)"""

def frame_to_common(landmarks, width, height):   # (75, 3) -> (48, 2)
def new_segmenter(fps):                           # StreamSegmenter

def rerank(top5: list[dict], prev_word: str | None, context_words: list[str]) -> dict:
    """저장해 둔 top5로 decide를 다시 불러 후보만 새로 고름 (모델은 안 돌림)"""

def summarize(words: list[str | None]) -> dict:          # src/llm/service.py의 summarize를 그대로 부름
    """words: 고객이 확인한 단어 (미인식은 None, 순서 보존)
    반환: {"guard": "pass"|"blocked"|"fail", "sentence": str | None,
           "source": "llm"|"template"|"none", "gen_ms": int}
    guard가 pass가 아니면 sentence는 None"""

def get_cards() -> list[dict]:                          # 카드 담당 (아직 없음)
    """카드 목록 (cards.json 형식)"""
```

- 서버는 이 함수들을 별도 스레드에서 부르고 시간 제한을 둡니다 (인식 10초, 문장 정리 35초).
- `src/llm/service.py`를 읽지 못하면(예: `kiwipiepy` 없음) `summarize`를 만들지 않고, 서버는 가짜 문장을 씁니다. `SIB_FAKE_LLM=1`로 일부러 끌 수도 있습니다.
- 함수가 예외를 내거나 시간이 넘으면: 인식은 `error(recognize_failed / model_missing)`, 문장 정리는 `guard: "error"`로 **원래 단어만** 직원에게 보냅니다.

## 맥락 (인식 모델 v2)

서버가 인식할 때 함께 넘기는 것:

| 이름 | 무엇 | 서버가 만드는 방법 |
|---|---|---|
| `prev_word` | 바로 앞 칸의 단어 | 앞 칸이 `confirmed`나 `picked`일 때만. 아니면 `None` |
| `context_words` | 다른 칸의 단어들 | `confirmed`, `picked`인 칸만 (아직 안 고른 `candidates`, `unknown`은 넣지 않음). 지금 다시 인식하는 칸은 뺌 |
| `cooc` | 동시출현 표 | 서버 시작 때 `cooc_v2.json`을 읽어 둔 것 |
| `lambda`, `mix`, 기준값 | 맥락 반영 강도 등 | 서버가 정하지 않음. `v2_ensemble.json`에 있고 `predict_ensemble`이 읽음 |

후보 다시 고르기:
- 서버는 칸마다 인식 결과의 `top5`를 저장합니다.
- 고객이 단어를 새로 넣거나, 고르거나, 지우면 **다른 칸들의 후보를** `decide`로 다시 고르고 `state`로 보냅니다.
- 후보 1번은 항상 모델 1등이라 바뀌지 않고, 2·3번만 바뀔 수 있습니다. **고객이 이미 고른 단어와 상태는 바꾸지 않습니다.**

## 파일 위치 (GitHub에 올리지 않음)

| 파일 | 기본 위치 | 받는 곳 | 바꾸려면 |
|---|---|---|---|
| 모델 묶음 설정과 모델들 | `models/v2_ensemble.json` (+ 그 안에 적힌 모델 폴더) | 팀 드라이브 `09_모델` | 환경 변수 `SIB_RECIPE` |
| 동시출현 표 | `data/context/cooc_v2.json` | 팀 드라이브 `08_맥락` | 환경 변수 `SIB_COOC` |

- `cooc_v2.json`이 없으면 맥락 없이 동작합니다 (후보는 모델 확률 순).
- 모델 없이 GUI 좌표만 먼저 연결해 볼 때는 `SIB_FAKE_PREDICT=1`로 켜면 실제 좌표를 변환한 뒤 `fake_predict`를 부릅니다.

## 아직 정할 것

- 임시 확정 기준값(`threshold`), 미인식 기준값(`reject_threshold`) 실제 값 (`v2_ensemble.json`)
- `bigram`(앞 단어 표)도 쓸지 (지금은 `cooc`만)
- `model_version`, `latency_ms`를 화면에 보여 줄지 (지금은 그대로 전달만)
