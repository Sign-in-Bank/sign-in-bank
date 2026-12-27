# Sign-in Bank

**수어를 모르는 은행 직원과 농인 고객을 연결하는 AI 은행 창구 서비스**

고객이 웹캠 앞에서 수어로 용건을 말하면 AI가 단어를 인식하고, 고객이 확인한 단어를 문장으로 정리해 직원에게 전달합니다. 통역을 대신하는 서비스가 아니라 의사 확인을 돕는 보조 서비스입니다.

![서비스 흐름](docs/images/service_flow.png)

| 웹캠 단어 인식 | 확정한 단어의 정확도 | 문장 전달 성공률 |
|:---:|:---:|:---:|
| **82%** | **98%** | **72.5%** |
| 500단어 중 1등 정답, 영상 314개 | 확신도 0.7 이상 198개 | 평가 문항 80개 |

측정 조건은 [모델과 성능](#모델과-성능)에 있습니다.

## 개발 배경

![은행 수어 지원 현황과 한계](docs/images/limits.png)

은행이 고객에게 안내하는 수단은 늘었지만, 고객이 수어로 한 말을 은행이 알아듣는 수단은 부족합니다. Sign-in Bank는 이 반대 방향을 다룹니다.

## 서비스 흐름

![서비스 로직](docs/images/service_logic.png)

- **고객 확인 우선**: 인식한 단어를 고객이 직접 수정, 삭제, 추가
- **원래 단어 함께 전달**: AI 문장이 틀려도 직원이 단어로 확인 가능
- **상담사 연결**: 상담 중 언제든 수어 상담사에게 인계

시연 시나리오: 카드 분실, 이체 한도, 적금 해지

## 시스템 구조

![전체 아키텍처](docs/images/architecture.png)

웹캠 영상은 서버로 보내지 않고 브라우저에서 뽑은 관절 좌표만 보냅니다. 인식 모델과 LLM은 외부 API 없이 자체 서버에서 실행합니다.

| 구분 | 기술 |
|---|---|
| 화면 | HTML, JavaScript, MediaPipe |
| 서버 | FastAPI, WebSocket |
| 수어 인식 | PyTorch, Transformer + GRU 앙상블 |
| 문장 생성 | Midm 2.0 mini + LoRA (`d5a`), Ollama |
| 문장 검사 | Kiwi 형태소 분석 기반 규칙 |
| 문의 분류 | qwen2.5:3b, Ollama |

## 실행 방법

### 설치

Python 3.11, Windows PowerShell 기준입니다.

```powershell
git clone https://github.com/Sign-in-Bank/sign-in-bank.git
cd sign-in-bank
conda create -n signbank python=3.11 -y
conda activate signbank
pip install -r requirements.txt
```

### 화면 체험 (모델 파일 불필요)

가짜 인식 결과와 가짜 문장으로 화면을 확인하는 방법입니다.

```powershell
$env:SIB_FAKE_PREDICT = "1"
$env:SIB_FAKE_LLM = "1"
uvicorn src.server.app:app
```

브라우저에서 <http://localhost:8000/ui> 접속, 종료는 `Ctrl + C`

### 전체 기능 실행

모델 파일은 레포에 없으며 팀 드라이브 권한이 필요합니다.

| 팀 드라이브 파일 | 둘 위치 |
|---|---|
| `09_모델/demo500b_model.zip` | `models/`에 압축 풀기 |
| `08_맥락/cooc_v2.json` | `data/context/` |
| `06_LLM/모델/d5a.gguf` | 원하는 폴더 |

1. [Ollama](https://ollama.com) 설치 후 문의 분류 모델 받기

   ```powershell
   ollama pull qwen2.5:3b
   ```

2. `d5a.gguf`가 있는 폴더에 `Modelfile`을 만들어 `FROM ./d5a.gguf` 한 줄을 적고, 그 폴더에서 등록

   ```powershell
   ollama create d5a -f Modelfile
   ```

3. 새 터미널의 레포 폴더에서 서버 실행 후 <http://localhost:8000/ui> 접속

   ```powershell
   conda activate signbank
   uvicorn src.server.app:app
   ```

터미널에 `모델 묶음 demo500b_ensemble.json`이 나오면 인식 모델 준비가 끝난 상태입니다. 화면이 MediaPipe를 인터넷에서 받아오므로 인터넷 연결이 필요합니다.

수어 영상, 환경변수, 공개 배포 설정: [서버 README](src/server/README.md)

### 테스트

```powershell
python -m pytest -q
```

## 데이터

| 출처 | 사용한 데이터 |
|---|---|
| 국립국어원 말뭉치 (금융) | 문장 8,563개에서 53단어, 35,387개 구간 |
| 국립국어원 말뭉치 (사고 신고) | 문장 4,035개에서 57단어, 16,998개 구간 |
| AI Hub 한국수어 영상 | 2,999단어, 269,945개 파일 |
| 팀 촬영 | 61단어, 영상 1,209개 |
| 국립국어원 한국수어사전 | 단어별 기준 영상 |

영상에서 상체와 양손 관절 48개의 좌표를 뽑아 어깨 기준으로 맞추고, 빈 좌표를 채운 뒤 32프레임으로 통일했습니다.

원본 영상과 전처리 데이터는 레포에 포함하지 않습니다. 화면에 나오는 수어 영상의 출처는 국립국어원 한국수어사전(CC BY-NC-ND 2.0 KR)입니다.

## 모델과 성능

### 수어 인식

![인식 모델 구조](docs/images/recognition_model.png)

AI Hub 2,999단어로 사전학습한 뒤 500단어로 미세조정했고, 웹캠에서 떨어진 성능은 팀 촬영 영상으로 추가 학습해 개선했습니다.

![웹캠 최종 성능](docs/images/webcam_result.png)

시험 영상 314개는 학습에 쓰지 않았지만, 같은 촬영자의 다른 영상 일부는 학습에 포함됐습니다. 처음 보는 사람에 대한 1등 정답률은 **68%** (아래 교차 검증 결과)입니다.

![처음 보는 사람에 대한 성능](docs/images/new_user_result.png)

### 문장 생성

![문장 생성 과정](docs/images/sentence_generation.png)

![문장 생성 성능](docs/images/sentence_result.png)

- **전달 성공률**: 의도에 맞는 문장이 검사를 통과해 직원에게 전달된 비율
- **오전달률**: 의도와 다른 문장이 검사를 통과해 전달된 비율
- **비교 조건**: 그림의 80문항 결과는 학습 전후 모두 짧은 지시문 사용. 긴 지시문을 쓴 학습 전 모델은 전달 성공률 53.8%, 오전달률 2.5%
- **평가 방식**: 80문항은 AI가 작성하고 AI 두 개가 채점

## 한계와 확장 방향

| 현재 | 확장 방향 |
|---|---|
| 손동작 중심 인식 | 표정, 시선, 고개 등 비수지 신호 통합 |
| 단어를 하나씩 인식 | 연속 수어(문장) 인식 |
| 핵심 금융 업무 중심 | 금융 단어와 업무 범위 확대 |
| 표현의 다양성 부족 | 농인, 수어통역사와 용어 정립 |

## 폴더 구조

```text
sign-in-bank/
├─ src/
│  ├─ server/        서버, 시연 화면, 안내 카드
│  ├─ recognition/   인식 모델 학습, 평가, 예측
│  ├─ llm/           문장 생성, 검사, 문의 분류
│  ├─ extract/       좌표 추출, 데이터 정리
│  ├─ preprocess/    좌표 전처리
│  ├─ record/        팀 영상 촬영
│  ├─ experiments/   실험 코드
│  └─ tools/         보조 도구
├─ assets/           단어 목록, 시나리오, 학습 예문
├─ configs/          전처리 설정
├─ docs/             작업 문서, README 그림
├─ models/           모델 저장 규칙
├─ results/          실험 결과
└─ tests/            테스트
```

상세 문서: [서버](src/server/README.md) · [수어 인식](src/recognition/README.md) · [LLM 학습](src/llm/finetune/README.md) · [모델 저장 규칙](models/README.md) · [협업 규칙](CONTRIBUTING.md)

## 팀원

| 이름 | 역할 | 주요 작업 |
|---|---|---|
| 방서영 (팀장) | 수어 인식 모델, 문장 생성 LLM | 데이터 전처리 공통 코드, 인식 모델 학습·평가, 웹캠 추가 학습, LLM 미세조정, 가드레일 |
| 정리나 | 백엔드, 프론트엔드 | FastAPI 서버와 WebSocket 통신, 인식 모델·LLM 연결, 상담방, 수어 영상 제공, 시연 페이지 초안, AI Hub 데이터 전처리 |
| 고혜원 | 서비스 기획, 프론트엔드 | 상담 시나리오 기획, 고객·직원 화면, 웹캠 좌표 전송, 화면 디자인 |
| 이소연 | 서비스 기획, 문장 생성 LLM, 백엔드 | 상담 시나리오 기획, 초기 LLM 설정, 문의 자동 분류, 상담 카드와 금융 용어 사전 |

수어 영상 촬영은 팀원 4명이 함께 참여했습니다.
