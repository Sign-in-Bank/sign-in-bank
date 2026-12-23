# 서버 메시지 약속 (초안 v0.6.1)

> v0.6.1: **카메라 켜고 끄기**(`state.camera`, `stream_stop`)와 수어로 답하는 카드(`reply_to`)는 코드에도 반영
> v0.6: 기획서 반영 (시연 S1·S3·S5). 카드에 **답하는 방법**(`answer`: 안내만 / 버튼 / 입력 칸 / 수어로 답하기) 추가, 키패드·목록 값(`card_answer.values`), 시나리오 선택(`scenario`), 수어 통역 요청(`interpreter`), 가상 고객 데이터와 체험판 개인정보 규칙. **카드 부분 코드는 아직이고, 이 문서를 먼저 맞춘 뒤 고칩니다.**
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
WAITING(대기) → INPUT(입력 중) → REVIEW(마지막 확인) → SENT(문장 전달) ⇄ CARD(카드 답 기다림)
                                                         └→ 다시 수어를 하면 새 회차 INPUT
CARD에서 "수어로 답하기"가 되는 카드면 → 수어를 하는 순간 새 회차 INPUT (그 회차는 카드에 대한 답)
어느 단계에서든 handoff → HANDOFF(넘김) → 필요하면 interpreter(수어 통역 요청)
```

- 처음 화면의 **공통-0 "어떤 일로 오셨어요?"**는 고객 화면이 기본으로 보여 줍니다 (서버 메시지 없음).
- 직원은 **첫 문장을 받은 뒤(SENT)부터** 카드를 보낼 수 있습니다.
- **안내만 하는 카드**(공통-1 신분증, S3-7 전달 안내 등)는 답을 기다리지 않아서 단계가 SENT로 남습니다. 고객 화면에는 다음 카드가 올 때까지 떠 있습니다.

### 상담 흐름 예시 (S3 이체한도)

| 단계 | 고객 | 직원 | 서버 메시지 |
|---|---|---|---|
| 1 | 수어 "오늘 돈 보내다 / 막히다" | 문장을 봄 | `stream_*` → `word_result` … `send` → `summary` |
| | | 시나리오 S3 고름 | `scenario` → `card_list` |
| 2 | 앱 화면을 보여 줌 | S3-2 보냄 | `card` (안내만) |
| 3 | 수어 "오늘 여기 돈 보내다 원하다" 또는 [앱 한도 안내] | S3-3 보냄 | `card` → 수어로 답하면 새 회차 (`summary.reply_to = "S3-3"`) |
| 4 | 신분증을 직원에게 보여 줌 | 공통-1 보냄 | `card` (안내만) |
| 5 | 통장·은행 고르고 계좌번호·금액 입력 | S3-5 보냄 | `card` → `card_answer` (`values`) |
| 6 | [네, 맞아요] | S3-6 보냄 (입력값이 카드에 들어감) | `card` (`values`) → `card_answer` |
| 7 | 기다림 | S3-7 보냄 | `card` (안내만) |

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
| `stream_stop` | 서버 → 고객 | 화면이 바뀌어서 서버가 자르기를 멈춤 → 프레임 보내기 멈추기 **(새로, 코드 반영됨)** |
| `word_pick` | 고객 → 서버 | 후보 중 하나 고름 |
| `word_edit` | 고객 → 서버 | 기존 단어를 후보로 교체·삭제 |
| `done` | 고객 → 서버 | 다 말했어요 → 마지막 확인으로 |
| `review` | 서버 → 고객 | 마지막 확인할 단어 목록 |
| `send` | 고객 → 서버 | 확인 끝, 직원에게 보내기 (이때 문장 정리) |
| `sent` | 서버 → 고객 | 직원에게 보냈어요 |
| `summary` | 서버 → 직원 | 원래 단어 + 검사 결과 (+ 통과 시 문장, 카드에 대한 답이면 `reply_to`) |
| `scenario` | 직원 → 서버 | 시나리오 고르기 (S1 / S3 / S5) → 추천 카드가 바뀜 **(v0.6 새로)** |
| `card_list` | 서버 → 직원 | 공통 카드 + 고른 시나리오의 추천 카드 (연결 시, 시나리오를 고를 때) |
| `card` | 직원 → 서버 → 고객 | 직원이 고른 카드 (서버가 목록·입력값을 채워서 보냄) |
| `card_answer` | 고객 → 서버 → 직원 | 고객이 누른 버튼 또는 입력한 값(`values`) |
| `handoff` | 고객/직원 → 서버 → 두 패널 | 담당 직원 연결 (직원은 이유도 보냄) |
| `interpreter` | 고객 → 서버 → 두 패널 | 연결 화면에서 수어 통역 요청 **(v0.6 새로)** |
| `status` | 서버 → 패널 | 처리 중 표시 켜기/끄기 |
| `state` | 서버 → 두 패널 | 현재 단계와 단어 목록 (바뀔 때마다) |
| `error` | 서버 → 보낸 패널 | 오류 |

서버를 거치지 않는 것: 카드의 **어려운 용어 누르기 → 용어 사전**(`assets/terms.json`), 단어 카드의 **▶ 기준 수어 영상**은 고객 화면이 직접 보여 줍니다.
나중에 추가할 수도 있음: `staff_response`(직원이 직접 쓰는 글)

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
  `true`일 때 화면에 "몸이 잘 안 보여요. 어깨와 두 손이 화면에 들어오게 해 주세요" 같은 안내를 띄우세요
- 손을 내리고 쉬는 것은 해당 없습니다 (어깨만 보이면 `false`)
- `segment.first`, `last`: stream_start부터 센 프레임 번호 (앞뒤 여유 포함)

```json
{"type": "stream_end"}
```
- 손을 든 채로 끝내도 그 단어를 마무리해서 인식합니다
- 스트림 도중 연결이 끊기면(새로고침 등) 서버가 하던 단어만 버립니다. 이미 인식한 단어 목록과 단계는 그대로이고, 다시 접속하면 `state`로 받습니다. 다시 시작할 때는 `stream_start`부터 보내세요

### 카메라 켜고 끄기 (`state.camera`, `stream_stop`) — 코드 반영됨

버튼을 누르는 손이 수어로 잘못 인식되지 않게, **수어 화면에서만** 프레임을 보내고 받습니다. 서버가 `state.camera`로 알려 줍니다.

| `camera` | 언제 | 고객 화면이 할 일 | 서버 |
|---|---|---|---|
| `on` | 처음 화면(WAITING), 입력 중(INPUT), **수어로 답하는 카드** | 카메라 켜고 `stream_start` → 프레임 보내기 | 받음 |
| `button` | 마지막 확인(REVIEW), 직원 답 기다림(SENT) | 카메라 꺼 둠. 고객이 `[+ 다시 촬영]`·`[수어로 말하기]`를 누를 때만 켜고 `stream_start` | 직접 시작하면 받음 |
| `off` | **버튼·입력 카드**(CARD), 보내는 중, 넘김(HANDOFF) | 카메라 끄기, 프레임 보내지 않기 | `stream_start`·`word_segment`는 `bad_state` |

화면이 바뀌면 서버가 하던 자르기를 멈추고 알려 줍니다.
```json
{"type": "stream_stop", "reason": "card"}
```
- `reason`: `done`(다 말했어요) / `send`(보내기) / `card`(새 카드가 뜸) / `card_answer`(버튼으로 답함) / `handoff` / `off`
- **손을 들고 있던 단어는 인식하지 않고 버립니다** (버튼을 누르려고 손을 든 것일 수 있어서)
- 멈춘 뒤에 늦게 도착한 `stream_frames`, `stream_end`는 **오류 없이 버립니다** (다음 `stream_start`나 새로 접속하기 전까지)
- 처음부터 `stream_start` 없이 보낸 `stream_frames`, `stream_end`는 그대로 `bad_state`입니다
- `stream_stop`을 받으면 화면의 "손동작 보는 중"(`motion`), "몸이 잘 안 보여요"(`no_body`) 안내도 끄세요
- 새 카드가 수어로 답하는 카드면 `camera`가 다시 `on`이 되니, 고객 화면이 `stream_start`를 새로 보내면 됩니다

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
{"type": "summary", "round": 1, "reply_to": null,
 "words": ["카드", "잃어버리다"], "unknown": [],
 "guard": "pass", "sentence": "카드를 잃어버렸어요.", "source": "llm", "gen_ms": 1840}
```

- `reply_to`: 이 회차가 카드에 대한 수어 답이면 그 카드 id (예: S1-5 "새 카드도 필요하세요?"에 `[새롭다] [카드] [만들다] [원하다]`로 답함 → `"S1-5"`). 처음 용건이면 null

- `words`: 고객이 확인한 원래 단어 (미인식 칸은 null, 순서 보존)
- `unknown`: 미인식인 채로 보낸 칸 번호 (후보를 고른 칸은 미인식이 아님)
- `guard`: `pass`(검사 통과) / `blocked`(검사에서 막힘) / `fail`(생성 실패) / `error`(함수 오류·시간 초과)
- **`sentence`는 `guard`가 `pass`일 때만** 들어갑니다. 그 밖에는 null이고 직원은 원래 단어만 봅니다.

### scenario → card_list

직원 화면에는 **공통 카드가 항상** 있고, 고객의 첫 마디를 보고 직원이 시나리오를 고르면 **그 시나리오의 추천 카드**가 함께 뜹니다.

직원 → 서버
```json
{"type": "scenario", "scenario": "S1"}
```
서버 → 직원
```json
{"type": "card_list", "scenario": "S1", "next": "S1-3",
 "common": [{"id": "C-0", "...": "..."}, {"id": "C-1"}, {"id": "C-2"}, {"id": "C-3"}],
 "cards": [{"id": "S1-3", "...": "..."}, {"id": "S1-4"}, {"id": "S1-5"}, {"id": "S1-6"}]}
```
- 연결했을 때와 시나리오가 바뀔 때 보냅니다. 처음에는 `scenario: null`, `cards: []`
- `next`: 이 시나리오에서 **마지막으로 보낸 카드의 다음 카드** (직원 화면에서 강조용). 처음에는 그 시나리오의 첫 카드
- `scenario`: 시연은 `S1`, `S3`, `S5` (기획서의 S2·S4·S6은 카드 파일에 있으면 같은 방식으로 동작)

### 카드 형식 (cards.json)

> ⚠ 카드 파일(`cards.json`)은 카드 담당이 만듭니다. 아래는 서버가 읽을 수 있게 **제안하는 형식**이라, 카드 담당과 맞춘 뒤 확정합니다.

```json
{"id": "S1-4", "group": "S1", "step": 4, "title": "사용 정지 확인",
 "text": "이 카드를 못 쓰게 멈춰 드릴까요?",
 "image": "선택한 카드와 정지 표시",
 "signs": ["카드", "정지", "맞다"],
 "terms": ["사용 정지"],
 "show": ["card"],
 "answer": {"type": "choice",
            "options": [{"value": "yes", "text": "네, 이 카드를 멈춰 주세요"},
                        {"value": "no", "text": "아니요, 다시 고를게요"}]}}
```

| 필드 | 뜻 |
|---|---|
| `id` | 공통은 `C-0` ~ `C-3`, 시나리오는 `S1-3`처럼 기획서 번호 |
| `group` | `common` 또는 `S1`/`S3`/`S5` … |
| `step` | 기획서 단계 번호 (`next` 계산에 씀) |
| `text` | 쉬운 글 |
| `image` | 그림 파일 이름 또는 설명 (화면이 그림으로 바꿈) |
| `signs` | 핵심 수어 1~3개 (화면이 수어 영상으로 보여 줌) |
| `terms` | 누르면 사전으로 가는 용어 |
| `show` | 카드에 함께 보여 줄 **앞에서 고른·입력한 값** (아래 `values`) |
| `answer` | 고객이 답하는 방법 (아래 표). 없으면 안내만 |

**답하는 방법 (`answer.type`)**

| type | 고객 화면 | 예 | 서버 단계 |
|---|---|---|---|
| `none` (또는 `answer` 없음) | 안내만, 버튼 없음 | 공통-1 신분증, S1-6, S3-2, S3-7 | SENT 유지 |
| `choice` | 버튼 중 하나 | S1-4, S3-6, S5-4, 공통-3 | CARD |
| `choice` + `source` | 가상 고객 데이터 목록에서 하나 고르기 | S1-3 카드 목록 (`"source": "cards"`) | CARD |
| `form` | 목록 고르기 + 키패드 칸 여러 개 | S3-5 이체 정보, S5-3 적금·금액 | CARD |

- `"sign": true`를 붙이면 **수어로도 답할 수 있습니다.** (S1-5 `[멈추기만 할래요]` 버튼 또는 수어, S3-3 `[앱 한도 안내]` 버튼 또는 수어) 고객이 수어를 시작하면 버튼은 사라지고 새 회차가 되며, 그 회차의 `summary.reply_to`에 카드 id가 들어갑니다.

**form 칸 (`answer.fields`)**

```json
{"id": "S3-5", "group": "S3", "step": 5, "text": "보낼 통장과 받는 은행을 골라 주세요. 받는 분 계좌번호와 금액을 입력해 주세요.",
 "answer": {"type": "form", "fields": [
   {"name": "from_account", "label": "보낼 통장", "kind": "select", "source": "accounts"},
   {"name": "bank",         "label": "받는 은행", "kind": "select", "source": "banks"},
   {"name": "account_no",   "label": "받는 분 계좌번호", "kind": "keypad", "format": "account"},
   {"name": "amount",       "label": "금액", "kind": "keypad", "format": "amount"}]}}
```

| kind | 값 | 서버 확인 |
|---|---|---|
| `select` | 목록의 `value` 하나 | `source`(가상 고객 데이터)나 `options`에 있는 값인지 |
| `keypad` + `format: "account"` | 숫자만 문자열 (`"11012345678"`) | 숫자 10~14자리 |
| `keypad` + `format: "amount"` | 정수 (원) | 1원 이상, 가상 고객 데이터의 한도 이하 |

### card → card_answer

직원 → 서버 (카드 id만)
```json
{"type": "card", "card_id": "S1-3"}
```

서버 → 고객 (서버가 목록과 앞에서 입력한 값을 채워서 보냄)
```json
{"type": "card",
 "card": {"id": "S1-3", "text": "잃어버린 카드를 골라 주세요.", "signs": ["카드", "고르다"], "terms": ["분실신고"],
          "answer": {"type": "choice", "source": "cards",
                     "options": [{"value": "c1", "text": "체크카드 (끝자리 1234)"},
                                 {"value": "c2", "text": "신용카드 (끝자리 5678)"}]},
          "values": {}},
 "waiting": true}
```
- `source`가 있으면 서버가 가상 고객 데이터로 `options`를 채웁니다
- `values`: 카드의 `show`에 적힌 값 (예: S3-6은 `{"recipient_name": "김하늘", "amount": 1500000, ...}`)
- `waiting`: 고객의 답을 기다리는 카드인지 (`none`이면 false)

고객 → 서버 (버튼)
```json
{"type": "card_answer", "card_id": "S1-4", "answer": "yes"}
```
고객 → 서버 (입력 칸)
```json
{"type": "card_answer", "card_id": "S3-5",
 "values": {"from_account": "a1", "bank": "shinhan", "account_no": "11012345678", "amount": 1500000}}
```

서버 → 직원 (화면에 그대로 보여 줄 글을 같이 보냄)
```json
{"type": "card_answer", "card_id": "S3-5", "answer": null,
 "values": {"from_account": "a1", "bank": "shinhan", "account_no": "11012345678", "amount": 1500000},
 "display": [{"label": "보낼 통장", "text": "입출금 통장 (끝자리 4821)"},
             {"label": "받는 은행", "text": "신한은행"},
             {"label": "받는 분 계좌번호", "text": "110-123-45678"},
             {"label": "금액", "text": "1,500,000원"}]}
```
- 버튼 답이면 `answer`와 `text`(버튼 글), 입력 칸이면 `values`와 `display`
- 서버는 답을 회차 기록에 저장하고, 다음 카드의 `show`에 쓸 수 있게 둡니다 (S1-3에서 고른 카드 → S1-4에 표시, S3-5 입력값 → S3-6에 표시)
- S3-6의 **받는 분 이름**은 가상 고객 데이터에서 찾습니다 (실제 조회 없음)
- S5-5의 **예상 수령액**도 가상 고객 데이터에서 계산합니다
- 지금 기다리는 카드가 아니거나, 없는 선택지, 형식이 틀린 값이면 `error`를 돌려줍니다

### handoff, interpreter

고객 → 서버 (어느 단계에서든 `[직원 연결]`)
```json
{"type": "handoff"}
```
직원 → 서버 (직원이 판단해서 연결)
```json
{"type": "handoff", "reason": "fraud"}
```
- `reason`: `fraud`(사기 의심) / `personal`(개인별 조건 설명) / `unclear`(용건이 불분명) / `other`
→ 두 패널에 `{"type": "handoff", "by": "staff", "reason": "fraud"}` (고객이 누르면 `"by": "customer"`, `reason` 없음)

고객 → 서버 (연결 화면에서 `[수어 통역 요청]`)
```json
{"type": "interpreter"}
```
→ 두 패널에 `{"type": "interpreter", "by": "customer"}`. HANDOFF 단계에서만 보낼 수 있습니다.

- 공통-3(용건 확인)에서 `[둘 다 아니에요]`를 골라도 서버가 자동으로 넘기지 않습니다. 직원이 보고 `handoff`를 보냅니다.

### status, state

```json
{"type": "status", "busy": true, "stage": "recognize"}
{"type": "status", "busy": false, "stage": "recognize"}
```
`stage`: `recognize`(인식) / `summary`(문장 정리)

```json
{"type": "state", "state": "CARD", "label": "카드 답 기다림", "round": 1,
 "words": [{"index": 0, "word": "카드", "status": "confirmed", "candidates": []}],
 "camera": "off", "reply_to": null,
 "scenario": "S1",
 "card": {"id": "S1-4", "...": "..."}, "waiting": true,
 "inputs": [{"card_id": "S1-3", "label": "잃어버린 카드", "text": "체크카드 (끝자리 1234)"}]}
```
- 지금 코드는 `camera`, `reply_to`까지 반영됨: `{"type": "state", ..., "pending_card": {...}, "camera": "on", "reply_to": null}`. 위 예시의 `scenario`, `card`, `waiting`, `inputs`는 v0.6 카드 작업 때 바뀝니다
- `camera`: `on` / `button` / `off` (위 "카메라 켜고 끄기")
- `reply_to`: 이번 회차가 수어로 답한 카드 id (없으면 null)
- `card`: 지금 고객 화면에 떠 있는 카드 (없으면 null), `waiting`: 그 카드의 답을 기다리는지
- `inputs`: 이번 상담에서 고객이 버튼·키패드로 넣은 값 (직원 화면의 "입력한 값"). 다시 연결해도 이걸로 화면을 되살립니다
- v0.4의 `pending_card`는 `card` + `waiting`으로 바뀝니다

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
| `bad_value` | 키패드·목록 값이 형식에 안 맞음 (예: 계좌번호 자릿수, 금액 0원). `field`에 칸 이름 | false |
| `unknown_scenario` | 없는 시나리오 | false |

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

def get_cards() -> list[dict]:                          # 카드 담당
    """카드 목록 (cards.json 형식). 없으면 서버가 cards/cards.json을 직접 읽음"""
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

## 가상 고객 데이터 (체험판)

기획서대로 **본인 인증과 실제 거래는 하지 않고, 가상 시나리오로** 시연합니다. 카드 목록, 통장, 적금, 받는 분 이름, 예상 수령액은 모두 가상 고객 데이터에서 가져옵니다.

제안 파일: `assets/demo_customer.json` (가상이라 GitHub에 올려도 됨)
```json
{"name": "가상 고객",
 "cards":    [{"value": "c1", "text": "체크카드", "last4": "1234"}],
 "accounts": [{"value": "a1", "text": "입출금 통장", "last4": "4821", "daily_limit": 5000000}],
 "banks":    [{"value": "shinhan", "text": "신한은행"}],
 "recipients": {"default": "김하늘"},
 "savings":  [{"value": "s1", "text": "청년 적금", "balance": 3000000, "early_payout": 3012000}]}
```

## 개인정보 규칙 (체험판·공개 배포)

- **신분증은 직원에게 보여 주기만 합니다.** 신분증 사진 올리기, 주민등록번호 입력 메시지는 **만들지 않습니다.**
- 고객이 키패드로 넣은 계좌번호·금액은 **서버 메모리에만** 두고, 처음부터(`/reset`)나 서버를 끄면 지웁니다. 파일·DB에 저장하지 않습니다.
- 로그에는 좌표, 문장 원문, 이름, **키패드 값**을 남기지 않습니다. (`card_answer` 로그는 `S3-5 입력함`처럼 카드 id만)
- 고객 화면에 "체험용 가상 시나리오입니다. 실제 정보를 넣지 마세요" 안내를 띄웁니다.

## 아직 정할 것

- **카드 파일 형식**: 위 제안(`answer`, `show`, `source`)을 카드 담당의 `cards.json`과 맞추기
- **가상 고객 데이터** 값 (카드·통장·적금 개수, 받는 분 이름, 예상 수령액) — 리나가 시연용으로 만듦
- 시나리오를 **직원이 고르기만** 할지, 서버가 첫 마디 단어로 **추천**도 할지 (지금 문서는 직원이 고름)
- S3-6 "받는 분 이름" 표시를 S3-5 바로 뒤에 서버가 자동으로 채울지 (지금은 직원이 S3-6을 보내면 채움)
- `model_version`, `latency_ms`를 화면에 보여 줄지 (지금은 그대로 전달만)

## 정해진 것 (예전 "아직 정할 것")

- 기준값: `threshold` 0.72, `reject_threshold` 0.34, `lambda` 0.25, `mix` 1 (`v2_ensemble.json`, 서영 확인)
- 맥락은 `cooc`만 씀 (`bigram`은 안 씀)
- `summarize` 반환 형식은 지금 그대로
