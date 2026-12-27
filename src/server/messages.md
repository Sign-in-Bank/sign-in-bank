# 서버 메시지 약속 (초안 v0.16)

> v0.16: `reset` 메시지 추가 (고객·직원 → 서버). `POST /reset`과 같지만 웹소켓 순서대로 처리돼서, 처음으로 돌아가는 사이 늦게 인식된 단어까지 지워짐
> v0.15: 방이 꽉 차면 10분을 기다리던 빈 방부터 바로 지움. 빈 방 때문에 새 사람이 거절되지 않게
> v0.14: **상담방(room)**. 여러 사람이 동시에 체험할 수 있게, 화면이 탭마다 방 번호를 만들어 `/ws/customer?room=…`, `/ws/staff?room=…`, `POST /reset?room=…`에 붙임. 번호가 같은 화면끼리만 상담을 함께 씀. 오류 `bad_room`, `busy`, `too_big` 추가, `GET /rooms` 추가
> v0.13: 시연 화면 변경(PR #86~#88) 반영. `공통-2`·`S5-6` 카드 없어짐, S1-5 버튼 3개(`a` 같은 카드 재발급 / `c` 다른 카드 → `handoff` / `b` 아니오), S1-6은 카드 종류별 2장(`S1-6-check`, `S1-6-credit`), 마지막 카드(S1-6, S1-7, S3-7) 버튼은 [처음으로 돌아가기](`ok`) 하나, 착오송금 분류의 추천은 `"connect"`(수어 상담사 연결). 수어 상담사 연결은 카드가 아니라 화면 맨 아래 버튼 → `handoff`
> v0.12: 카드 정리(PR #80) 반영. 공통 최종 확인·S5-4 카드 없어짐, S1-7·S3-한도 추가, S5-5 버튼 값 `d`/`a`/`b`, `handoff`는 "수어 상담사 연결". 지금은 `option_terms`를 쓰는 카드가 없음
> v0.11: **수어 영상**(`/card-resources`의 `videos`, `GET /sign-videos/…`). CSV + API로 미리 찾은 것, 받아 둔 영상은 서버가 직접 내보냄
> v0.10: **고객 문의 자동 분류**(`summary.classification`, `sent.classification`) 문서화, 새 시연 화면 주소 `/ui`
> v0.9: **연달아 3번 알아듣지 못하면 그림 버튼 화면** (프론트 기획). `done`이 `retry`/`fallback`을 돌려줄 수 있음, `intent`(그림 버튼으로 고른 용건), `state.fails`·`fallback`
> v0.8: 시연용 가상 고객 데이터(`assets/demo_customer.json`)를 카드에 예시 글(`example`)로 붙임 (S1-3, S1-4 카드 끝자리 / S3-6 받는 분·금액 / S5-5 받을 돈)
> v0.7: 실제 `cards.json`(#58)과 지금 코드에 맞춤. 기획에서 **버튼·키패드로 값 받기 화면이 빠져서** 키패드·입력 칸·가상 고객 데이터·`scenario`·`interpreter` 제안을 뺌. 수어 통역 요청은 공통-2 카드의 버튼으로
> v0.6: 기획서 반영(시연 S1·S3·S5), **카메라 켜고 끄기**(`state.camera`, `stream_stop`), 수어로 답하는 카드(`sign`, `reply_to`)
> v0.5: `no_body`(몸이 안 잡힘 알림) 추가, 스트림 중 연결이 끊기면 하던 단어만 버림 (단어 목록은 유지)
> v0.4: 실시간 자르기(stream_start / stream_frames / stream_end, motion) 추가, LLM summarize 연결. **단어 자르기는 서버에서 하기로 결정**
> v0.3: 인식 모델 v2 (`predict_ensemble`, `context_words`, 후보 다시 고르기) 반영
> v0.2: 인식 결과를 `src/recognition/README.md`의 `predict` 형식에 맞춤 (미인식 `unknown`, `prob`, `top5` 등)

고객 패널, 직원 패널, 서버가 주고받는 메시지 형식입니다.
**메시지 이름이나 필드를 바꿀 때는 먼저 공유하고, 이 문서와 연결 코드·예시를 함께 고칩니다.**

## 연결

| 패널 | WebSocket 주소 |
|---|---|
| 고객 패널 | `ws://localhost:8000/ws/customer?room={방 번호}` |
| 직원 패널 | `ws://localhost:8000/ws/staff?room={방 번호}` |

- 한 시연 페이지가 두 주소에 각각 연결합니다. 서버는 **어느 주소로 들어왔는지**로 패널을 구분합니다.

### 상담방 (`room`)

- 화면이 **탭마다 방 번호를 하나** 만들어서 고객·직원 주소와 `/reset`에 똑같이 붙입니다. 번호가 같은 화면끼리만 상담 하나를 함께 씁니다. 그래서 발표장 사람들이 각자 폰으로 들어와도 상담이 섞이지 않습니다.
- 번호 만들기: `crypto.randomUUID()` (영문·숫자·`-`·`_` 8~64자). 남이 맞힐 수 없어야 해서 직접 짓지 말고 무작위로 만듭니다.
- **새로고침해도 같은 번호**를 써야 단어 목록이 남습니다. 그래서 `sessionStorage`에 넣어 둡니다 (탭을 닫으면 사라짐).
- 새로고침하면 화면은 시작 화면(01)으로 돌아오지만 서버 방은 앞 상담 상태로 남아 있습니다. 그래서 화면은 **새 상담을 시작할 때**(01이나 마무리 화면 → 02) 서버 방이 처음 상태가 아니면 `/reset`을 보냅니다. 안 보내면 서버가 앞 상태대로 `camera: off`를 보내 웹캠이 안 켜집니다.
- `/reset` 뒤에 늦게 끝난 인식·문장 결과는 서버가 버립니다 (새 상담에 섞이지 않음).
- 화면은 처음으로 돌아갈 때 웹소켓으로 `{"type": "reset"}`을 먼저 보내고, 연결이 끊겼을 때를 위해 `POST /reset`도 보냅니다. 두 번 지워도 괜찮습니다.

```js
let room = sessionStorage.getItem("sib_room");
if (!room) { room = crypto.randomUUID(); sessionStorage.setItem("sib_room", room); }
const q = `?room=${encodeURIComponent(room)}`;
new WebSocket(`${WS_BASE}/ws/customer${q}`); new WebSocket(`${WS_BASE}/ws/staff${q}`);
fetch(`${HTTP_BASE}/reset${q}`, {method: "POST"});
```

- 번호를 안 붙이면 `default` 방 하나를 씁니다 (예전과 같음. 혼자 시험할 때). 공개 배포(서버 `SIB_PUBLIC=1`)에서는 번호가 꼭 있어야 합니다.
- 방이 너무 많으면(`SIB_MAX_ROOMS`, 기본 30) 서버가 먼저 **아무 화면도 안 붙은 빈 방**을 오래된 순서로 지워 자리를 만듭니다 (10분을 다 기다리지 않음). 화면이 붙어 있는 방은 지우지 않습니다.
- 그래도 자리가 없으면 새 방은 `busy` 오류를 받고 연결이 닫힙니다. 화면은 "지금 체험하는 분이 많아요" 안내를 보여 주고, 잠시 뒤 다시 접속하면 됩니다.
- 아무 화면도 안 붙은 지 10분(`SIB_ROOM_IDLE_SEC`)이 지난 방은 지웁니다. 상담 내용도 같이 사라집니다.
- 한 방, 한 패널에 붙을 수 있는 탭은 4개까지(`SIB_MAX_TABS`)입니다.
- 연결이 거절될 때는 서버가 `error`(`bad_room` 또는 `busy`)를 먼저 보내고 닫습니다.
- 모든 메시지는 JSON이고 `type`으로 종류를 구분합니다.
- 연결하면 서버가 먼저 `state`를 보냅니다 (끊겼다 다시 연결해도 현재 상태를 받음).
- 웹캠 영상은 보내지 않습니다. 고객 브라우저에서 뽑은 관절 좌표와 영상 크기만 보냅니다.

WebSocket 말고 HTTP로 가져오는 것

| 주소 | 무엇 |
|---|---|
| `GET /` | 임시 시연 페이지 (`static/demo.html`, 서버 시험용) |
| `GET /ui`, `GET /index.html` | 시연 화면 (`static/index.html`, 프론트) |
| `POST /reset?room={방 번호}` | 그 상담방만 처음부터 ([처음으로 돌아가기], 테스트) |
| `GET /rooms` | 지금 열린 상담 수만 (`rooms`, `active`, `max`). 내용은 안 보여 줌 |
| `GET /card-images/{파일}` | 카드 그림 (`cards/images/`) |
| `GET /card-resources` | 용어 사전(`assets/terms.json`) + 수어 사전 링크 + **수어 영상 주소**(`videos`, 아래 "수어 영상") |
| `GET /sign-videos/{파일}` | 미리 받아 둔 수어 영상 (`data/sign_videos/`, 받은 그대로) |

## 대화 단계 (`state`)

```
WAITING(대기) → INPUT(입력 중) → REVIEW(마지막 확인) → SENT(문장 전달) ⇄ CARD(카드 답 기다림)
                                                         └→ 다시 수어를 하면 새 회차 INPUT
CARD에서 수어로도 답하는 카드(`"sign": true`)면 → 수어를 하는 순간 새 회차 INPUT (그 회차는 카드에 대한 답)
어느 단계에서든 handoff → HANDOFF(넘김)
```

- 처음 화면의 **공통-0 "어떤 일로 오셨어요?"**는 고객 화면이 기본으로 보여 줍니다.
- 직원은 **첫 문장을 받은 뒤(SENT)부터** 카드를 보낼 수 있습니다.
- 카드에는 모두 버튼이 있어서, 직원이 카드를 보내면 고객이 버튼을 누를 때까지 CARD(카메라 꺼짐)입니다. 그래서 공통-1 신분증을 보여 주는 동안 손이 수어로 잡히지 않습니다.
- 고객은 **수어와 카드 버튼으로만** 답합니다 (버튼·키패드로 값을 받는 화면은 기획에서 빠짐).

### 상담 흐름 예시 (S1 카드 분실)

| 단계 | 고객 | 직원 | 서버 메시지 |
|---|---|---|---|
| 1 | 수어 "카드 / 잃어버리다" | 문장을 봄 | `stream_*` → `word_result` … `send` → `summary` |
| 2 | 신분증을 직원에게 보여 주고 [알겠어요] | `공통-1` 보냄 | `card` → `card_answer` |
| 3 | 잃어버린 카드를 직원에게 알려 주고 [알겠어요] | `S1-3` 보냄 | `card` → `card_answer` |
| 4 | [네, 이 카드를 멈춰 주세요] | `decision_confirmation`(S1-4) 보냄 | `card` → `card_answer` |
| 5 | [같은 카드 재발급](`a`) / [다른 카드 새로 발급](`c`) / [아니오](`b`), 또는 수어로 답 | `S1-5` 보냄 | 버튼이면 `card_answer`, 수어면 새 회차 (`summary.reply_to = "S1-5"`, 카드에 `sign: true`가 있을 때) |
| 6 | `a`였으면 재발급 안내를 보고 [처음으로 돌아가기] | 잃어버린 카드에 맞춰 `S1-6-check`(체크카드) 또는 `S1-6-credit`(신용카드) 보냄 | `card` → `card_answer`(`ok`) |
| 6 | `c`였으면 카드 없이 | [수어 상담사 연결] | `handoff` |
| 6 | `b`였으면 마무리 인사를 보고 [처음으로 돌아가기] | `S1-7` 보냄 | `card` → `card_answer`(`ok`) |

- 마지막 카드(`S1-6-check`, `S1-6-credit`, `S1-7`, `S3-7`)의 버튼은 [처음으로 돌아가기](`ok`) 하나예요. 화면의 [수어 상담사 연결]은 버튼 값이 아니라 `handoff`로 갑니다.
- 재고 없음, 다른 카드 고르기 같은 복잡한 경우는 수어 상담사가 이어서 도와요 (시연은 재고가 있다고 보고 진행).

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
| `stream_stop` | 서버 → 고객 | 화면이 바뀌어서 서버가 자르기를 멈춤 → 프레임 보내기 멈추기 |
| `word_pick` | 고객 → 서버 | 후보 중 하나 고름 |
| `word_edit` | 고객 → 서버 | 기존 단어를 후보로 교체·삭제 |
| `done` | 고객 → 서버 | 다 말했어요 → 마지막 확인으로 (알아들은 게 없으면 `retry`/`fallback`) |
| `review` | 서버 → 고객 | 마지막 확인할 단어 목록 |
| `retry` | 서버 → 두 패널 | 알아들은 게 없어서 다시 하기 (몇 번째인지) |
| `fallback` | 서버 → 두 패널 | 연달아 3번 실패 → 그림 버튼 화면으로 |
| `intent` | 고객 → 서버 | 그림 버튼 화면에서 고른 용건 → 직원에게 `summary` |
| `send` | 고객 → 서버 | 확인 끝, 직원에게 보내기 (이때 문장 정리) |
| `sent` | 서버 → 고객 | 직원에게 보냈어요 |
| `summary` | 서버 → 직원 | 원래 단어 + 검사 결과 (+ 통과 시 문장, 카드에 대한 답이면 `reply_to`, 자동 분류 `classification`) |
| `card_list` | 서버 → 직원 | 보낼 수 있는 카드 전체 (`cards.json`, 연결 시) |
| `card` | 직원 → 서버 → 고객 | 직원이 고른 카드 |
| `card_answer` | 고객 → 서버 → 직원 | 고객이 누른 버튼 |
| `handoff` | 고객/직원 → 서버 → 두 패널 | 수어 상담사 연결 |
| `reset` | 고객/직원 → 서버 | 이 상담방을 처음으로. 앞에 보낸 메시지를 다 처리한 뒤 지우고, 두 패널에 새 `state`(WAITING) |
| `status` | 서버 → 패널 | 처리 중 표시 켜기/끄기 |
| `state` | 서버 → 두 패널 | 현재 단계와 단어 목록 (바뀔 때마다) |
| `error` | 서버 → 보낸 패널 | 오류 |

서버를 거치지 않는 것: 카드의 **어려운 용어 누르기 → 용어 사전**, 답 버튼을 누른 뒤 용어 풀이(`option_terms`, 지금은 쓰는 카드 없음), 단어 카드의 **▶ 기준 수어 영상**은 고객 화면이 `GET /card-resources`로 받아 직접 보여 줍니다.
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

### 카메라 켜고 끄기 (`state.camera`, `stream_stop`)

버튼을 누르는 손이 수어로 잘못 인식되지 않게, **수어 화면에서만** 프레임을 보내고 받습니다. 서버가 `state.camera`로 알려 줍니다.

| `camera` | 언제 | 고객 화면이 할 일 | 서버 |
|---|---|---|---|
| `on` | 처음 화면(WAITING), 입력 중(INPUT), **수어로도 답하는 카드**(`sign: true`) | 카메라 켜고 `stream_start` → 프레임 보내기 | 받음 |
| `button` | 마지막 확인(REVIEW), 직원 답 기다림(SENT) | 카메라 꺼 둠. 고객이 `[+ 다시 촬영]`·`[수어로 말하기]`를 누를 때만 켜고 `stream_start` | 직접 시작하면 받음 |
| `off` | **버튼 카드**(CARD), 보내는 중, 넘김(HANDOFF), **그림 버튼 화면**(`fallback`) | 카메라 끄기, 프레임 보내지 않기 | `stream_start`·`word_segment`는 `bad_state` |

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
- 애매한 칸(`candidates`)을 고르지 않고 [다 맞아요 (보내기)]나 [그대로 보내기]를 누르면, 화면이 1등 후보로 `word_pick`을 먼저 보내고 `send`를 보냅니다 (PR #86). 그래서 LLM은 1등 후보로 문장을 짓습니다. 고르지 않은 칸은 그대로 보내면 서버가 빈칸으로 다루고, 빈칸이 있으면 문장을 만들지 않기 때문입니다.
- 직원 화면의 "잃어버리다(애매)" 표시는 화면이 기억해서 붙입니다. 서버의 `summary`에는 이 정보가 없어서, 직원 화면을 다른 기기로 띄우게 되면 서버가 "고객이 안 고른 칸"을 알려 주는 값을 더해야 합니다 (아직 안 함).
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

### 알아듣지 못했을 때: retry → fallback → intent (프론트 기획)

**실패 1번**: [다 말했어요](`done`)를 눌렀는데 이번 답변에서 **인식된 단어가 하나도 없거나, 전부 미인식(`unknown`)**일 때
- 세지 않는 것: 일부만 미인식, 후보(`candidates`)를 아직 안 고름, 문장 생성 실패 (모두 인계 대상 아님)
- **연달아** 셉니다. 단어가 하나라도 인식된 채로 [다 말했어요]를 누르면 **0으로** 돌아갑니다
- 화면은 단어가 없어도 [다 말했어요]를 누를 수 있게 해 주세요 (몸이 안 보여 인식 자체가 안 된 경우도 이렇게 셈)
- 횟수 기준은 3 (환경 변수 `SIB_FAIL_LIMIT`로 바꿀 수 있음. 정확도가 낮으면 2로)

1·2번째 실패 → 두 패널
```json
{"type": "retry", "fails": 1, "fail_limit": 3, "reason": "all_unknown"}
```
- `reason`: `no_words`(인식된 단어 없음) / `all_unknown`(전부 미인식)
- 서버는 미인식 칸을 비우고 입력 중(INPUT, 카메라 켜짐)으로 둡니다
- 화면 안내 (프론트 기획): 1번째 "알아듣지 못했어요. 한 번 더 해 주세요", 2번째 "아직 알아듣지 못했어요. 조금 더 천천히, 팔 길이만큼 떨어져서 해 주세요"

3번째 실패 → 두 패널
```json
{"type": "fallback", "mode": "buttons", "fails": 3, "reason": "no_words"}
```
- `state.fallback = "buttons"`, 카메라 꺼짐. 이 동안 수어(`stream_start`, `word_segment`)와 `done`은 `bad_state`

그림 버튼으로 용건을 고르면 고객 → 서버
```json
{"type": "intent", "value": "카드 분실", "text": "카드를 잃어버렸어요"}
```
→ 직원에게 (단어 없이 용건만)
```json
{"type": "summary", "round": 2, "reply_to": null, "words": [], "unknown": [],
 "guard": "none", "sentence": null, "source": "button", "gen_ms": null,
 "intent": {"value": "카드 분실", "text": "카드를 잃어버렸어요"}}
```
→ 고객에게 `{"type": "sent", "guard": "none"}`. 단계는 SENT(직원이 카드를 보냄), 실패 횟수 0, 그림 버튼 화면 끝
- `value`: 그림 버튼의 용건 이름 (화면이 정함, 50자 이내), `text`: 직원 화면에 보일 글 (없으면 `value`)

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

### 고객 문의 자동 분류 (`classification`)

[직원에게 보내기](`send`) 때 서버가 **문장 만들기와 동시에** 고객 단어로 용건을 분류해서, 직원 화면이 추천 카드를 미리 띄울 수 있게 합니다 (LLM 담당).
- 분류 모델: Ollama `qwen2.5:3b` (문장 만들기 모델과 따로). 시연 PC에 이 모델도 받아 두어야 합니다
- **확정·고른 단어만** 씁니다. 미인식 칸(`null`)이 하나라도 있으면 모델을 부르지 않고 `status: "incomplete"`
- 분류가 끝날 때까지 기다렸다가 `summary`를 보냅니다 (최대 30초). 실패해도 `summary`는 그대로 가고, `status: "error"`로 옵니다
- 그림 버튼으로 고른 용건(`intent`)의 `summary`에는 `classification`이 없습니다 (고객이 직접 고른 것이라서)

`summary`와 고객의 `sent`에 함께 들어갑니다
```json
{"type": "summary", "round": 1, "words": ["카드", "잃어버리다"], "guard": "pass", "...": "...",
 "classification": {"key": "S1", "recommend": "공통-1", "category": "S1",
                    "source": "ollama", "model": "qwen2.5:3b", "status": "ok",
                    "todo": "고객 문의 내용을 직원이 확인해 주세요."}}
{"type": "sent", "guard": "pass", "classification": {"...": "같은 내용"}}
```

| `category` | 뜻 | `key` (시나리오) | `recommend` (추천 카드) |
|---|---|---|---|
| `S1` | 카드 분실·정지 | `S1` | `공통-1` |
| `S3` | 송금 실패·이체 한도 | `S3` | `S3-2` |
| `S5` | 적금 해지 | `S5` | `공통-1` |
| `transfer` | 단순 송금 | null | `공통-3` |
| `mistake` | 잘못 보낸 돈(착오송금) | null | `"connect"` (카드 대신 화면 맨 아래 [수어 상담사 연결]에 추천 표시) |
| `unknown` | 불명확, 여러 용건 | null | null |

| `status` | 뜻 | `source` |
|---|---|---|
| `ok` | 분류함 | `ollama` |
| `incomplete` | 미인식 칸이 있거나 단어가 없어서 분류 안 함 | `none` |
| `error` | Ollama 연결 실패·시간 초과·이상한 답 | `none` |

- `ok`가 아니면 `key`, `recommend`는 null이고, 직원 화면은 `todo` 글("직원이 확인해 주세요")을 보여 주면 됩니다
- 추천은 **추천일 뿐**이라 직원은 다른 카드를 보내도 됩니다
- 코드 위치: `src/llm/classify.py`의 `classify_inquiry` (LLM 담당)

### card_list

서버 → 직원 (연결할 때)
```json
{"type": "card_list", "cards": [{"id": "공통-0", "...": "..."}, {"id": "decision_confirmation", "...": "..."}]}
```
- `cards.json`의 카드 **전체**(지금 32장)를 보냅니다. 직원 화면이 `scenario`(공통, 카드 분실, 이체한도 초과, 적금 해지 …)로 묶어 보여 주면 됩니다.

### 카드 형식 (`src/server/cards/cards.json`, 카드 담당)

```json
{"id": "decision_confirmation", "step": "S1-4", "kind": "decision", "scenario": "카드 분실",
 "question": "이 카드를 못 쓰게 멈춰 드릴까요?",
 "image": "images/S1-4.svg", "image_hint": "선택한 카드와 정지 표시",
 "signs": ["카드", "정지", "맞다"], "terms": ["사용 정지"],
 "options": [{"value": "yes", "text": "네, 이 카드를 멈춰 주세요"},
             {"value": "no", "text": "아니요, 다시 고를게요"}]}
```

| 필드 | 뜻 |
|---|---|
| `id` | 카드 id. 대부분 기획서 번호(`S1-3`, `공통-1`), 확인 카드는 `decision_confirmation`처럼 이름 |
| `step` | 기획서 단계 번호 (`S1-4`, `공통-1`) |
| `kind` | `decision`(처리 전 확인) / `meaning`(뜻 확인) / `response`(안내·질문) |
| `scenario` | `공통`, `카드 분실`, `착오송금`, `이체한도 초과`, `환전`, `적금 해지`, `새 통장 개설` |
| `text` 또는 `question` | 쉬운 글 |
| `image`, `image_hint` | 그림 파일(`cards/images/`)과 그림 설명 |
| `signs` | 핵심 수어 (화면이 수어 사전 링크로 보여 줌) |
| `terms` | 누르면 사전으로 가는 용어 |
| `options` | 고객이 누르는 버튼 (`value`, `text`). **모든 카드에 있음** |
| `option_terms` | 어떤 버튼을 누르면 보여 줄 용어 (지금은 쓰는 카드 없음. 있으면 화면이 그대로 보여 줌) |
| `terms_by_previous_answer` | 바로 앞 카드의 답에 따라 서버가 `terms`를 바꿔 보냄 (지금은 쓰는 카드 없음. S5-6이 없어짐. 있으면 서버가 바로 앞 카드의 답을 보고 `terms`를 바꿔 보냄) |
| `sign_components`, `sign_variants`, `picture_only`, `review_required`, `show_after` | 수어 영상 조합, 다른 영상, 그림으로만 보여 줄 말, 숙련자 검수 필요, 직원이 처리한 뒤에 보낼 카드 |
| `sign` | `true`면 **수어로도 답할 수 있는 카드** (서버가 카메라를 켬, 아래 참고) |

- 검사 도구: `src/tools/check_cards.py`, 테스트: `tests/test_cards_catalog.py`

### card → card_answer

직원 → 서버
```json
{"type": "card", "card_id": "decision_confirmation"}
```
서버 → 고객 (카드 그대로 + 가상 데이터 예시 글 `example`. `terms_by_previous_answer`가 있으면 `terms`만 바꿔서)
```json
{"type": "card", "card": {"id": "decision_confirmation", "question": "이 카드를 못 쓰게 멈춰 드릴까요?", "...": "...",
                          "example": ["체크카드 · 끝자리 1234", "신용카드 · 끝자리 5678"],
                          "options": [{"value": "yes", "text": "네, 이 카드를 멈춰 주세요"}, {"value": "no", "text": "아니요, 다시 고를게요"}]}}
```
- `example`: 화면에 카드와 함께 보여 줄 **가상 정보** 글 몇 줄 (아래 "가상 고객 데이터"). 해당 카드가 아니면 없음
- 직원 화면은 `state.pending_card`로 같은 카드와 `example`을 봅니다
고객 → 서버
```json
{"type": "card_answer", "card_id": "decision_confirmation", "answer": "yes"}
```
서버 → 직원
```json
{"type": "card_answer", "card_id": "decision_confirmation", "answer": "yes", "text": "네, 이 카드를 멈춰 주세요"}
```

- 지금 기다리는 카드가 아니거나 없는 선택지면 `error`(`bad_input`)를 돌려줍니다.
- 카드에 `options`가 없으면 `decision`은 예/아니요, 그 밖에는 알겠어요/모르겠어요가 기본입니다 (지금 카드는 모두 `options`가 있음).
- **수어로도 답하는 카드**(`"sign": true`)에서는 버튼 대신 수어를 해도 됩니다. 수어를 시작하면 버튼은 사라지고 새 회차가 되며, 그 회차의 `summary.reply_to`에 카드 id가 들어갑니다.
- **수어 상담사 연결**은 카드 버튼이 아니라 고객·직원 화면 맨 아래 [수어 상담사 연결] 버튼 → `handoff`로 받습니다 (공통-2 카드는 없어짐).

### handoff

```json
{"type": "handoff"}
```
→ 두 패널에 `{"type": "handoff", "by": "customer"}` (직원이 누르면 `"by": "staff"`)

- 공통-3(용건 확인)에서 `[둘 다 아니에요]`를 골라도 서버가 자동으로 넘기지 않습니다. 직원이 보고 판단합니다.

### status, state

```json
{"type": "status", "busy": true, "stage": "recognize"}
{"type": "status", "busy": false, "stage": "recognize"}
```
`stage`: `recognize`(인식) / `summary`(문장 정리)

```json
{"type": "state", "state": "CARD", "label": "카드 응답 대기", "round": 1,
 "words": [{"index": 0, "word": "카드", "status": "confirmed", "candidates": []}],
 "pending_card": {"id": "decision_confirmation", "...": "..."},
 "camera": "off", "reply_to": null, "fails": 0, "fail_limit": 3, "fallback": null}
```
- `pending_card`: 고객의 답을 기다리는 카드 (없으면 null)
- `camera`: `on` / `button` / `off` (위 "카메라 켜고 끄기")
- `reply_to`: 이번 회차가 수어로 답한 카드 id (없으면 null)
- `fails`, `fail_limit`: 연달아 실패한 횟수와 기준(3), `fallback`: `"buttons"`면 그림 버튼 화면 (아니면 null)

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
| `no_words` | 보낼 단어가 하나도 없음 (`send`). `done`은 이제 오류 대신 `retry`를 돌려줌 | false |
| `recognize_failed` | 좌표 문제(`ValueError`: 모양이 틀림, 두 어깨가 안 보임)·인식 실패·시간 초과 | true |
| `model_missing` | 모델 폴더나 파일이 없음 (`FileNotFoundError`) | false |
| `stream_unavailable` | 실시간 자르기를 쓸 수 없음 (segment.py를 못 읽음) | false |
| `unknown_card` | 없는 카드 | false |
| `bad_room` | 방 번호가 없거나(공개 배포) 형식이 틀림. 연결이 닫힘 | false |
| `busy` | 열린 상담이 너무 많음, 또는 같은 방에 탭이 너무 많음. 연결이 닫힘 | true |
| `too_big` | 메시지 하나가 너무 큼 (`SIB_MAX_MSG_CHARS`, 기본 200만 글자) | false |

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
| 모델 묶음 설정과 모델들 | `models/demo500b_ensemble.json`이 있으면 그것, 없으면 `models/v2_ensemble.json` (+ 그 안에 적힌 모델 폴더) | 팀 드라이브 (`demo500b_model.zip`, `09_모델`) | 환경 변수 `SIB_RECIPE` |
| 동시출현 표 | `data/context/cooc_v2.json` | 팀 드라이브 `08_맥락` | 환경 변수 `SIB_COOC` |

- `cooc_v2.json`이 없으면 맥락 없이 동작합니다 (후보는 모델 확률 순).
- 모델 없이 GUI 좌표만 먼저 연결해 볼 때는 `SIB_FAKE_PREDICT=1`로 켜면 실제 좌표를 변환한 뒤 `fake_predict`를 부릅니다.

## 수어 영상 (`/card-resources`의 `videos`)

단어 칩·카드·용어 풀이에 보여 줄 수어 영상 주소입니다. 출처는 **국립국어원 한국수어사전**(CC BY-NC-ND 2.0 KR)입니다.

```json
{"terms": {"...": "..."}, "links": {"...": "..."},
 "videos": {
   "카드": {"카드": {"url": "/sign-videos/MOV000257612_700X466.mp4", "local": true,
                    "source": "국립국어원 한국수어사전",
                    "page": "https://sldict.korean.go.kr/front/sign/signContentsView.do?top_category=CTE&origin_no=9962",
                    "license": "CC BY-NC-ND 2.0 KR"}},
   "decision_confirmation": {"카드": {"...": "..."}, "정지": {"...": "..."}, "맞다": {"...": "..."}},
   "사용 정지": {"정지": {"...": "..."}}},
 "video_notice": "수어 영상 출처: 국립국어원 한국수어사전 (CC BY-NC-ND 2.0 KR, 비영리·변경 금지)"}
```

- 모양: `videos[id][수어 단어]`. `links`와 같은 열쇠예요
  - 단어 칩: id와 수어 단어가 같음 → `videos["카드"]["카드"]`
  - 카드: 카드 id → `videos["decision_confirmation"]["정지"]` (`sign_components`로 나뉜 단어도 각각 있음)
  - 용어 풀이: 용어 이름 → `videos["사용 정지"]["정지"]`
- `url`: `local`이 true면 서버가 미리 받아 둔 파일(인터넷이 없어도 재생), false면 국립국어원 원래 주소(인터넷 필요)
- 영상이 없는 단어는 `videos`에 없습니다 (`picture_only` 같은 그림 풀이 단어 등). 화면은 지금처럼 "영상 없음"이나 그림으로
- **화면이 지킬 것 (저작권 조건)**
  - 영상 가까이에 **출처**(`source`)를 보여 주고, `page`(원래 사전 페이지)로 가는 링크를 두기. 화면 아래에 `video_notice`를 한 번 띄워도 됨
  - 영상을 **바꾸지 않기**: 자르기·글자 넣기·다시 저장 X. 재생·멈춤·반복·속도 조절은 괜찮음
  - 비영리로만 쓰기

준비 방법 (시연 전, 서버 담당)
- `python -m src.tools.sign_videos --find`: CSV(`assets/sign_sources.csv`)에 영상이 없는 단어를 API로 찾아 `data/sign_api_found.csv`에 저장. 키는 `.env`의 `SIB_CULTURE_API_KEY`
- `python -m src.tools.sign_videos --download`: 시연(공통·카드 분실·이체한도·적금) 영상을 `data/sign_videos/`에 받기 (`--all`이면 전부)
- 서버는 이 두 파일만 읽고, **시연 중에는 API를 부르지 않습니다** (빠르고, 인터넷·키 문제와 상관없음)
- 문제가 생기면 `SIB_SIGN_VIDEOS=0`으로 서버를 켜면 영상을 하나도 내보내지 않습니다 (`videos`가 빈 `{}`)
- `data/`와 `*.mp4`는 GitHub에 올라가지 않습니다

## 가상 고객 데이터 (`assets/demo_customer.json`)

본인 인증·실제 거래가 없는 시연이라, 화면에 보여 줄 카드 끝자리·받는 분 이름·금액은 **가상 데이터**에서 가져옵니다. 서버(`src/server/demo_data.py`)가 카드를 보낼 때 아래 카드에만 `example`로 붙입니다. 계산·선택 기능은 없습니다.

```json
{
  "cards": [{"text": "체크카드", "last4": "1234"}, {"text": "신용카드", "last4": "5678"}],
  "transfer": {"recipient": "김하늘", "amount": 500000},
  "savings": {"text": "청년 적금", "early_payout": 3012000}
}
```

| 카드 (`step`) | 쓰는 값 | 화면 글 |
|---|---|---|
| S1-3, S1-4 | `cards` | 체크카드 · 끝자리 1234 |
| S3-6 | `transfer` | 받는 분: 김하늘 / 보낼 금액: 500,000원 |
| S5-5 | `savings` | 청년 적금 · 지금 깨면 받는 돈: 3,012,000원 |

- 카드번호는 **끝자리 4개만**, 이름은 누가 봐도 예시인 이름만 씁니다. 실제 계좌번호는 넣지 않습니다.
- 금액은 원 단위 정수 (쉼표 없이)
- 파일이 없거나 형식이 틀리면 서버는 예시 글 없이 카드만 보냅니다 (서버 시작 때 안내 출력). 위치를 바꾸려면 환경 변수 `SIB_DEMO`

## 개인정보 규칙 (체험판·공개 배포)

- 기획서대로 **본인 인증과 실제 거래는 하지 않고 가상 시나리오로** 시연합니다.
- **신분증은 직원에게 보여 주기만 합니다.** 신분증 사진 올리기, 주민등록번호·계좌번호 입력 메시지는 **만들지 않습니다.**
- 로그(`logs/server_{날짜}.jsonl`, `event_log.py`)에는 좌표와 문장 원문을 남기지 않습니다.
- 고객 화면에 "체험용 가상 시나리오입니다. 실제 정보를 말하지 마세요" 안내를 띄웁니다.

## 아직 정할 것

- 수어로도 답하는 카드: 기획서상 **S1-5, S3-3**에 `"sign": true` 넣기 (카드 담당)
- 분류 모델과 문장 모델이 동시에 돌 때 시연 PC 속도 (`python -m src.tools.server_bench --only C`로 다시 재기)
- 로그의 `summary`에 고객 단어 목록을 남기는데, 팀 규칙("문장 원문은 안 남김")에 괜찮은지
- `model_version`, `latency_ms`를 화면에 보여 줄지 (지금은 그대로 전달만)

## 정해진 것 (예전 "아직 정할 것")

- 기준값: `threshold` 0.72, `reject_threshold` 0.34, `lambda` 0.25, `mix` 1 (`v2_ensemble.json`, 서영 확인)
- 맥락은 `cooc`만 씀 (`bigram`은 안 씀)
- `summarize` 반환 형식은 지금 그대로
- 시나리오 추천은 LLM 자동 분류(`classification`)로 함
