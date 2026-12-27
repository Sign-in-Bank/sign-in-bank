# 시연 서버 (src/server)

한 시연 페이지에 **고객 패널과 직원 패널**을 띄우고, 두 패널이 서버(WebSocket)를 통해 메시지를 주고받습니다.
`handlers.py`가 진짜 인식 모델과 LLM을 부르고(준비가 안 되면 가짜 함수), 시연 화면(`/ui`)과 버튼으로 서버를 시험하는 예전 페이지(`/`)가 들어 있어요.

## 실행

`sign-in-bank` 폴더에서:

```bash
pip install -r requirements.txt
uvicorn src.server.app:app --reload
```

브라우저에서 **http://localhost:8000/ui** 를 엽니다. 종료는 터미널에서 `Ctrl + C`.
`http://localhost:8000`은 서버 시험용 예전 페이지입니다.

- 처음부터 다시: 예전 페이지는 위쪽 **처음부터** 버튼 (`POST /reset`)
- 시연 노트북 한 대에서 브라우저로 여는 구성입니다 (`localhost`)

## 파일

| 파일 | 내용 | 담당 |
|---|---|---|
| `app.py` | 서버, WebSocket 연결, 메시지 처리 순서, 가짜 함수 | 서버 담당 |
| `session.py` | 상담 한 건의 단계와 단어 목록 관리 (입출력 없음) | 서버 담당 |
| `messages.md` | **메시지 약속** (형식을 바꿀 때 먼저 공유) | 서버 담당 |
| `static/index.html` | 시연 화면 (`/ui`). 고객 화면과 직원 화면 | 서버 담당 |
| `static/demo.html` | 서버 시험용 예전 페이지 (`/`) | 서버 담당 |
| `handlers.py` | 인식 연결 (좌표 변환 → `predict_ensemble`, 후보 다시 고르기), 실시간 자르기, LLM `summarize` 연결. 카드는 아직 없음 | 연결 담당 |
| `cards/cards.json`, `cards/images/` | 카드 32장과 그림 (검사: `src/tools/check_cards.py`) | 카드 담당 |
| `demo_data.py` + `assets/demo_customer.json` | 카드에 붙일 시연용 가상 정보 (카드 끝자리, 받는 분, 받을 돈) | 리나 |

## 인식 모델 연결 준비 (처음 한 번)

1. 팀 드라이브에서 시연용 모델 `demo500b_model.zip`을 받아 `models/` 안에 풉니다 (`demo500b_ensemble.json` + 모델 폴더 2개). 없으면 서버는 `09_모델`의 `v2_ensemble.json`을 씁니다
2. 팀 드라이브 `08_맥락`에서 `cooc_v2.json`을 받아 `data/context/`에 둡니다
3. 서버를 켜면 터미널에 `[handlers] 모델 묶음 demo500b_ensemble.json, 모델 2개, 단어 500개, 맥락 표 있음 …`이 나오면 준비 끝 (`SIB_RECIPE`를 따로 넣지 않아도 됨)

4. LLM 문장 정리는 `src/llm/service.py`를 씁니다. `kiwipiepy`와 LLM 실행 환경이 필요해서, 없으면 터미널에
   `[handlers] LLM을 쓰지 못해서 가짜 문장으로 동작해요`가 나오고 가짜 문장으로 돌아갑니다. (`pip install -r requirements.txt`)

⚠️ `models/`는 `.gitignore`에 막혀 있지 않습니다. **모델 파일과 json은 커밋하지 마세요** (`git add .` 금지, `models/README.md`만).

경로를 바꾸려면 PowerShell에서 서버를 켜기 전에:

```powershell
$env:SIB_RECIPE = "models/v2_ensemble.json"   # 시연용(demo500b) 대신 예전 모델로 켤 때
$env:SIB_COOC = "data/context/cooc_v2.json"
$env:SIB_FAKE_PREDICT = "1"   # 모델 없이 GUI 좌표만 먼저 연결해 볼 때
$env:SIB_FAKE_LLM = "1"       # LLM 없이 가짜 문장으로
```

## 연결 구조

```
브라우저(고객 패널) ─ ws://localhost:8000/ws/customer ─┐
                                                      ├─ app.py ─ session.py (지금 단계 확인)
브라우저(직원 패널) ─ ws://localhost:8000/ws/staff ────┘     └─ handlers.py (인식·문장·카드)
```

- `handlers.py`에 `recognize`, `summarize`, `get_cards`가 있으면 그 함수를 쓰고, 없으면 가짜 함수를 씁니다.
  가짜 인식은 레포의 `src.recognition.predict.fake_predict(status=...)`를 부르므로 결과 형식이 인식 담당과 같습니다.
- `handlers.warmup()`이 있으면 서버를 시작할 때 한 번 불러 모델을 미리 읽습니다.
  함수 모양은 `messages.md`의 "handlers.py 함수 약속"을 보세요.
- `cards/cards.json`이 있으면 그 카드를, 없으면 가짜 카드 2장을 씁니다.
- 인식은 10초, 문장 정리는 35초가 넘으면 실패로 처리하고 화면의 "처리 중"을 끝냅니다.

## 여러 사람이 동시에 (상담방)

화면이 탭마다 방 번호를 만들어 `?room=번호`로 접속하면, 번호가 같은 고객·직원 화면끼리만 상담을 함께 씁니다 (`messages.md`의 "상담방").
번호 없이 접속하면 예전처럼 `default` 방 하나를 씁니다.

공개 주소로 열 때(발표장 체험) 서버를 켜기 전에:

```powershell
$env:SIB_PUBLIC = "1"            # 방 번호 없는 접속 거절
$env:SIB_MAX_ROOMS = "30"        # 동시에 열 수 있는 상담 수 (LLM은 한 번에 한 문장이라 많으면 기다림이 길어짐)
$env:SIB_CORS_ORIGINS = "https://우리-주소"   # 화면을 다른 주소에서 열 때만. 서버가 화면도 내보내면(/ui) 필요 없음
```

- `GET /rooms`: 지금 열린 상담 수 (내용은 안 보여 줌)
- 아무도 안 붙은 지 10분이 지난 방은 지웁니다 (`SIB_ROOM_IDLE_SEC`)
- 자리가 꽉 차면 빈 방(탭이 다 닫힌 방)은 10분을 기다리지 않고 오래된 것부터 바로 지웁니다

## 알아듣지 못했을 때 (연달아 3번 → 그림 버튼)

[다 말했어요] 때 인식된 단어가 없거나 전부 미인식이면 실패 1번. 1·2번째는 `retry`, 3번째는 `fallback`(그림 버튼 화면, 카메라 꺼짐)이고, 고른 용건(`intent`)은 직원에게 갑니다. 단어가 하나라도 인식되면 0으로. 기준은 `SIB_FAIL_LIMIT`(기본 3). 자세한 건 `messages.md`.

## 수어 영상

`GET /card-resources`의 `videos`에 단어·카드·용어별 수어 영상 주소가 들어갑니다 (국립국어원 한국수어사전, CC BY-NC-ND 2.0 KR).
시연 전에 한 번:
```powershell
python -m src.tools.sign_videos --find       # CSV에 없는 단어를 API로 찾기 (.env의 SIB_CULTURE_API_KEY)
python -m src.tools.sign_videos --download   # 시연 영상 받기 → data/sign_videos/ (GitHub에 안 올라감)
```
받아 둔 영상은 서버가 `/sign-videos/…`로 직접 내보내서 인터넷이 없어도 됩니다. 끄려면 `SIB_SIGN_VIDEOS=0`.

## 카메라 켜고 끄기

버튼을 누르는 손이 수어로 잘못 인식되지 않게, 서버가 `state.camera`로 지금 수어를 받는 화면인지 알려 줍니다.

| `camera` | 화면 | 프레임 |
|---|---|---|
| `on` | 처음 화면, 입력 중, 수어로 답하는 카드(`"sign": true`) | 받음 |
| `button` | 마지막 확인, 직원 답 기다림 | 고객이 직접 켜면 받음 |
| `off` | 버튼 카드, 보내는 중, 넘김 | 받지 않음 (`bad_state`) |

- 화면이 바뀌면(다 말했어요, 새 카드, 버튼 답, 넘김) 서버가 `stream_stop`을 보내고, **하던 동작은 인식하지 않고 버립니다**
- 멈춘 뒤 늦게 온 프레임은 오류 없이 버리고, 처음부터 `stream_start` 없이 온 프레임은 `bad_state`
- 시연 페이지에 지금 카메라 상태가 표시되고, `off`일 때는 테스트 버튼과 가짜 웹캠 버튼이 꺼집니다
- 자세한 규칙은 `messages.md`의 "카메라 켜고 끄기"

## 가짜 함수의 동작 (임시)

| 버튼 | 결과 |
|---|---|
| 카드, 잃어버리다, 어제, 멈추다 | 임시 확정 |
| 애매한 수어 (후보) | 후보 3개 (단어는 `fake_predict`가 정한 가짜 값) |
| 못 알아보는 수어 (미인식) | 미인식 (`unknown`, 후보 3개는 채워져 있음) |
| 보내기 (미인식 없음) | 검사 통과 + 임시 문장 |
| 보내기 (미인식 있음) | 검사에서 막힘 → 직원에게 **원래 단어만** |
| 가짜 웹캠으로 수어 2개 | 가짜 프레임을 1초에 20장 보냄 → 서버가 단어 2개로 잘라 인식 (실시간 자르기 시험) |

## 테스트

```bash
python -m pytest tests/test_session.py tests/test_handlers.py tests/test_stream_cleanup.py tests/test_camera_stream.py -q
```

정상 순서, 중복 보내기, 단어 끼워 넣기·바꾸기·지우기, 후보 고르기, 카드 왕복, 다음 회차, 상담사 연결, 카메라 켜고 끄기, 수어로 카드에 답하기를 확인합니다.

## 확인한 경로

- **정상**: 임시 인식 → 다 말했어요 → 보내기 → 직원에게 문장 + 원래 단어 → 직원 카드 → 고객 답 → 직원에게 답
- **실패**: 미인식 포함 → 다 말했어요 → 보내기 → 검사 막힘 → 직원에게 원래 단어와 미인식 표시 → "처리 중" 종료

## 아직 안 한 것

- 실제 웹캠 좌표로 끝까지 시험 (GUI 완성 후)
- 실제 웹캠에서 실시간 자르기 시험 (GUI 완성 후, 기준값은 segment.py의 DEFAULTS가 임시값)
- 수어로도 답하는 카드(S1-5, S3-3)에 `"sign": true` 넣기 (카드 담당과 함께)
