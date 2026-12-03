# 전처리 코드: 기획 확정 후 고칠 곳과 남은 일

2026-11-25 기준. 기준 문서는 노션 "데이터 전처리 가이드라인"이다.

## 1. 기획이 확정되면 고칠 곳

| 파일 | 지금 상태 | 할 일 |
|---|---|---|
| `assets/words_candidates.csv` | 기획 인식 후보표 71개(후보 상태) | 확정되면 status를 확정/제외로 바꾸기. 결과 검사와 개수 보고서에 쓰임 |
| `assets/cooc_rules.csv` | **임시 단어와 표현** | 확정 단어로 바꾸기. word는 우리 단어, expressions는 같은 뜻 표현(띄어쓰기로 구분, 동사는 '~다' 기본형) |
| `assets/scenarios/sequences.csv` | 제목 줄만 있음 | 시나리오의 단어 순서 적기. 열: scenario, seq_id, words(띄어쓰기로 구분), use(context, tune, eval 중 하나) |
| 녹화 명령의 `--words` | 실행할 때 입력 | 촬영할 단어 적기 |

`cooc_rules.csv`를 고칠 때 주의:

- 한 표현은 한 단어에만 넣는다 (겹치면 오류가 난다).
- word가 `-`인 줄은 **세지 않을 표현**이다. `자동이체`는 `보내다`로 잡히지 않게 제외했다. 처음 실행에서 `보내다`로 잡힌 질문의 상당수가 이 말 때문에만 잡혔다. 이 판단도 기획과 함께 확인한다.
- `적금 = 저축 = 예금`, `해지 = 해약`, `분실 = 잃어버리다`는 KSL-LEX 기준으로 묶은 것이다. **사전 영상으로 확인**한 뒤 확정한다.
- `바꾸다 = 변경`, `만들다 = 개설`, `보내다 = 송금, 이체`, `도난 = 훔치다`는 임시로 묶은 것이다.
- `돈`, `확인`, `다시`처럼 흔한 말은 상담 문장에서 뜻이 다를 수 있다. 결과를 보고 뺄지 정한다.
- 단어 이름은 인식 모델의 단어 이름(`vocab`)과 **같아야** 후보 순서에 쓸 수 있다.

시나리오 순서를 적을 때 주의:

- context는 맥락 표를 만들 때, tune은 맥락 값(λ, 섞는 비율)을 고를 때, eval은 최종 평가에만 쓴다. 맥락 표에는 context만 센다.
- 같은 순서를 두 가지 use에 함께 적을 수 없다 (오류가 난다).
- 시나리오마다 다르게 말하는 순서를 3개 이상 적어 context, tune, eval에 1개 이상씩 두는 것을 권한다.

## 2. 실행 방법 (저장소 폴더에서, signbank 환경)

### 설치 (모델 담당 컴퓨터에는 Kiwi까지 설치함)

```powershell
C:\miniconda3\envs\signbank\python.exe -m pip install -r requirements.txt
```

Kiwi 설치 파일은 약 2.6MB, 언어 모델은 약 88MB다 (PyPI 기준, 함께 설치되는 라이브러리는 별도).

### 동시출현 표 (상담 데이터)

`<zip 경로>`는 본인 컴퓨터의 상담 데이터 zip 경로로 바꾼다. zip은 풀거나 저장소에 복사하지 않는다.

```powershell
C:\miniconda3\envs\signbank\python.exe -m src.extract.build_cooc --zip "<zip 경로>"
```

- 확인: 단어마다 같이 나온 상위 5개가 말이 되는지 본다. 검증 데이터는 `--split VL`로 따로 만든다.
- Kiwi 확인(2026-11-25): 직접 만든 예문 20개에서 단어가 모두 의도대로 잡혔다. 상담 데이터 TL 40,000개, VL 5,000개 질문 실행도 마쳤다. **실제 상담 문장에서 얼마나 정확히 잡히는지(정확도)는 재지 않았다.** 지금 결과는 임시 단어 목록 기준이라, 기획 확정 후 다시 만든다.
- 분실, 도난 상황은 상담 데이터에 사례가 적어 이 표만으로는 근거가 약하다. 시나리오 맥락 표가 필요하다. (수치는 결과 파일로 확인)
- 결과 `data/context/cooc_v1.json`은 이용 조건 확인 전이라 GitHub에 올리지 않는다.

### 맥락 표 (시나리오)

```powershell
C:\miniconda3\envs\signbank\python.exe -m src.extract.build_bigram --words assets/words_candidates.csv
```

- 결과 `models/context/bigram_v1.json`.
- 두 표를 섞는 비율은 모델 담당이 검증 데이터로 정한다.

## 3. AI Hub, 말뭉치 읽기

담당, 파일, 읽기 코드 요구사항은 [팀 전처리 안내](team_preprocessing.md)로 옮겼다.

## 4. 정해야 할 설정 (`configs/preprocess.yaml`)

| 항목 | 지금 값 | 정할 것 |
|---|---|---|
| `split.ratio`, `split.counts` | 70/15/15 (20명이면 검증 3, 시험 3) | AI Hub 시험을 4명으로 할지. 가이드라인 안의 두 안이 서로 다름 |
| `split.sources` | corpus, aihub | 팀 촬영을 학습에 넣을지. 넣는다면 웹캠 평가 대상과 겹치지 않게 |
| `normalize.shoulder_ref` | sequence | 어깨 기준을 동작 전체 대표값으로 할지 |
| `normalize.missing_fill` | 0.0 | 안 보이는 손의 처리. **지금은 한 프레임만 잡혀도 그 위치가 동작 전체에 채워짐** |
| `seq_len`, `margin_sec` | 32, 0.2 | 실험으로 조정 |

손 21점의 순서가 MediaPipe와 OpenPose에서 같은지도 실제 파일의 그림으로 확인해야 한다.
