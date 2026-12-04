# 팀 전처리 안내 (4명 분업)

2026-11-29 갱신. 처리 방법의 기준 문서는 노션
[데이터 전처리 가이드라인](https://app.notion.com/p/42309d8976be818c8571df961ad0d2fe)이다.
다운로드 목록과 담당은 가이드라인 3-7과 같다. 바꿀 때는 두 곳을 함께 고친다.

## 1. 좌표 모으기

- 원본에서 뽑은 좌표와 목록(`data/keypoints/`)은 **팀 공유 드라이브(팀원만)** 로 모은다.
- 원본과 좌표는 **GitHub에 올리지 않는다.** GitHub에는 코드와 문서만 올린다.

## 2. 담당과 파일

`MR`은 우선 받지 않고(보류), 보험 `FI_IS`는 제외한다. 부족한 단어는 교수님께 영상을 요청해 보고,
어려우면 `MR`이나 일상생활 말뭉치를 다시 검토한다.

| 담당 | 이름 | 받을 파일 | 원본 용량 | 추가 작업 |
|---|---|---|---|---|
| A |  | 말뭉치 `FI_IN` | 69.0GB | B의 코드로 처리. 파일의 실제 분야 확인 |
| B |  | 말뭉치 `FI_BP`, 이어서 `FI_MB` | 73.8 + 38.0GB | **말뭉치 읽기·영상 구간 추출 코드 작성** |
| C |  | AI Hub 단어 키포인트 학습 01~08 | 87GB | D의 코드로 **맡은 파일의 전체 단어** 처리. 첫 파일 구조를 D에게 알려주기 |
| D |  | AI Hub 라벨 3개 + 단어 키포인트 학습 09~16, 검증 09 | 약 0.2GB + 108GB | **AI Hub 읽기 코드 작성**, 맡은 파일의 **전체 단어** 처리. 전체 단어 목록부터 |

키포인트는 **`39600` 하나를 먼저 확인**한 뒤 몇 개를 받을지 정한다. 용량은 조사한 공개 파일 목록 기준이다.

### 말뭉치 파일 (국립국어원 모두의 말뭉치)

- `NIKL_Sign Language Parallel Corpus_2024_FI_IN.zip` (A)
- `NIKL_Sign Language Parallel Corpus_2024_FI_BP.zip` (B, 먼저)
- `NIKL_Sign Language Parallel Corpus_2024_FI_MB.zip` (B, 다음)

### AI Hub 수어 영상 (datasetkey 103)

이름이 같은 파일이 있으므로 **filekey로 구분**한다.

| 담당 | filekey | 파일명 | 용량 |
|---|---|---|---|
| D | 39601 | `01_real_word_morpheme.zip` (학습 단어 라벨) | 110MB |
| D | 39478 | `01_real_word_morpheme.zip` (검증 단어 라벨) | 14MB |
| D | 39584 | `01_real_sen_morpheme.zip` (문장 라벨) | 81MB |
| C | 39600 | `01_real_word_keypoint.zip` (**첫 확인용**) | 11GB |
| C | 39602, 39603, 39604 | `02`~`04_real_word_keypoint.zip` | 9, 11, 14GB |
| C | 39605, 39606, 39607, 39608 | `05`~`08_real_word_keypoint.zip` | 10, 11, 10, 11GB |
| D | 39609, 39610, 39611, 39612 | `09`~`12_real_word_keypoint.zip` | 11, 11, 11, 10GB |
| D | 39613, 39614, 39615, 39616 | `13`~`16_real_word_keypoint.zip` | 11, 12, 11, 10GB |
| D | 39479 | `09_real_word_keypoint.zip` (**검증**) | 21GB |

`231204_add` 폴더의 `01_real_sen_morpheme.zip`(494853, 10MB)은 수정 라벨인지 확인하지 않았다. D가 설명을 확인한다.

```bash
# Colab 또는 리눅스 (윈도우는 WSL 필요)
curl -o aihubshell https://api.aihub.or.kr/api/aihubshell.do
chmod +x aihubshell
export AIHUB_APIKEY="본인 API 키"   # 코드나 GitHub에 남기지 않기
./aihubshell -mode l -datasetkey 103                    # 파일 목록 확인
./aihubshell -mode d -datasetkey 103 -filekey 39601     # 받기. -filekey를 빼면 전체(약 2.9TB)를 받는다
```

Colab에서 받을 때는 본인만 보는 저장 공간을 쓰고, 클라우드 이용이 되는지 위 문의 결과를 확인한다.

## 3. 설치 (Windows PowerShell)

전처리 코드는 `develop`에 있다(AI Hub 키포인트 읽기 코드는 아직 없음). 비공개 레포라 접근 권한이 필요하다. 한 줄씩 실행한다.

```powershell
git clone https://github.com/Sign-in-Bank/sign-in-bank.git
cd sign-in-bank
git switch develop
conda create -n signbank python=3.11 -y
conda activate signbank
python -m pip install -r requirements.txt
python -m pytest
```

마지막 명령에서 테스트가 모두 통과해야 한다.

MediaPipe 모델 파일 (영상에서 좌표를 뽑는 사람과 녹화하는 사람. **모두 같은 파일**을 쓴다):

```powershell
New-Item -ItemType Directory -Force data/mediapipe
curl.exe -L -o data/mediapipe/holistic_landmarker.task https://huggingface.co/litert-community/MediaPipe-HolisticLandmarker/resolve/main/holistic_landmarker.task
Get-FileHash data/mediapipe/holistic_landmarker.task
```

크기 13,683,609바이트, SHA-256 `E2DAB61191E2DCD0A15F943D8E3ED1DCE13C82DFA597B9DD39F562975A50C3F8`.

## 4. 모두 지킬 것

1. 담당 데이터의 이용 승인을 본인이 받는다. 시작 전에 저장 공간(가장 큰 zip + 작업 공간)을 확인한다.
2. 원본은 `data/raw/` 아래에만 둔다. `data/`는 GitHub에 올라가지 않는다.
3. 같은 코드 버전(커밋 번호)과 `configs/preprocess.yaml`을 쓴다. 설정을 바꿔야 하면 팀에 먼저 알린다.
4. 파일 일부로 먼저 시험한 뒤 전체를 처리한다.
5. 처리할 단어 범위는 데이터마다 다르다.
   - **AI Hub(C, D): 맡은 키포인트 파일의 전체 단어**를 처리한다. 사전학습(많은 단어로 먼저 학습)에 쓴다.
   - **말뭉치(A, B): 후보 단어를 넉넉히** 처리한다 (`assets/words_candidates.csv`의 71개, 2026-11-29 작업은 아래 `words_plan.csv`).
     말뭉치는 후보 단어가 있는 **문장 전체의 좌표**를 남긴다 (나중에 구간 여유를 바꿀 수 있게).
6. 원본은 **검사 코드, 관절 그림, 영상 몇 개 비교**까지 마친 뒤에 지운다. 추출 방식이 바뀌면 다시 받아야 한다.
7. 사람 단위 학습·시험 분할은 **각자 하지 않는다.** 좌표를 합친 뒤 한 번만 한다.

## 5. 결과 형식

| 항목 | 규칙 |
|---|---|
| 좌표 파일 | `data/keypoints/{corpus,aihub}/{sample_id}.npz`: `kp` (T, 48, 2) float32, **정규화 전 픽셀 좌표**, 못 찾은 점은 NaN. `fps` |
| 목록 | `data/keypoints/index.csv`: sample_id, source, person_id, word, view, n_frames, path (utf-8-sig) |
| sample_id | 네 명의 결과를 합쳐도 겹치지 않게 원본 파일 이름과 구간 번호를 넣는다 |
| person_id | `corpus_`, `aihub_` + 원본의 수어 제공자 번호 (이름은 적지 않음) |
| path | 저장소 폴더 기준 상대 경로 (`data/keypoints/...`) |
| word | 우리 단어는 단어 파일의 `word` 값과 똑같이. 우리 단어로 확인하지 않은 AI Hub 단어는 `aihub_` + 단어 번호 (예: `aihub_WORD0001`) |

### AI Hub 단어 이름

- 영상이나 사전으로 **우리 단어와 같은 수어인지 확인한 것만** 우리 단어 이름을 쓴다.
- 나머지는 라벨 이름이 우리 단어와 같아도 `aihub_WORD0001`처럼 적는다. 같은 이름의 다른 수어가 섞이지 않게 하기 위해서다.
- 대조가 끝나기 전에도 전체를 처리할 수 있다. 나중에 확인한 단어는 `index.csv`의 `word`만 바꾼다.

### 단어 파일

- **2026-11-29:** 말뭉치는 새 기획을 반영한 작업 목록 `words_plan.csv`(81개, 기획 확정 전)를 썼다. GitHub에 없으므로 B에게 받는다.
  `word`는 이 목록의 이름을 따른다: 멈추다 -> 정지, 돌려받다 -> 반환, 필요하다 -> 필요, 새로 -> 새롭다.
  새 단어: 막히다, 한도, 아니다, 신용카드, 보증금, 신청, 출금, 가다, 부탁, 가능.
- `assets/words_candidates.csv`: 2026-12-04에 확정 기획을 반영함(90줄). `status`가 `확정`(기획 인식 단어 26개)과 `확장`(추가 35개)인 61개가 학습 대상이다. 이름이 같아도 영상으로 같은 수어인지 확인하기 전이고, `잃어버리다`, `통장`, `여기`는 말뭉치와 AI Hub에 같은 이름의 데이터가 없다.
  `plan_label`은 기획표에 적힌 이름이다. `숫자`는 금액을 받지 않는 설계라 `확인필요`로 표시했다.
- `assets/gloss_map.csv` (열: gloss, word): 원본의 수어 이름 -> 우리 단어. 처음에는 비어 있다.
  - 영상이나 사전으로 **같은 수어인지 확인한 것만** 넣는다. 이름이 같아도 동작이 다를 수 있다(카드1, 카드2).
  - 각자 후보를 모으고 **파일 하나로 합친다**(PR). 같은 gloss가 두 단어에 들어가면 안 된다.
  - 말뭉치와 AI Hub에서 같은 이름이 다른 수어일 수 있다. 그런 경우를 발견하면 합치기 전에 알린다.

## 6. 담당별 할 일

### B: 말뭉치 읽기 코드 (`src/extract/read_corpus.py`)

실행 방법은 `read_corpus.py`, `extract_corpus.py`, `check_segments.py` 맨 위 설명을 본다. A는 `docs/corpus_guide.md`를 따른다.

1. zip을 풀지 않고 JSON만 읽어 폴더 구조와 3방향 영상 파일 이름 규칙을 확인한다.
2. 전체 글로스 표 `data/corpus/glosses.csv` -> 후보 글로스를 `gloss_map.csv`에 정리 -> 구간표 `data/corpus/segments.csv` (열은 가이드라인 4-4).
3. 구간표로 개수 보고서를 먼저 만든다 (아래 명령의 `--source corpus`).
4. 가운데 영상만 꺼내 MediaPipe로 좌표를 뽑는다.
   - `src/extract/mp_extract.py`의 `create_landmarker`, `extract_frame` -> `to_common.mediapipe_to_common(raw, width, height)`
   - MediaPipe는 앞 장면을 참고하므로 **영상마다 landmarker를 새로** 만든다.
5. 단어-번역 짝 `data/corpus/pairs.jsonl` (가이드라인 5-3). 영상은 필요 없다.
6. 일부로 시험해 **처리 시간을 재고**, PR로 올린 뒤 A에게 알린다.

### D: AI Hub 읽기 코드 (`src/extract/read_aihub.py`, 아직 없음)

1. 라벨 zip에서 전체 단어 이름과 단어별 사람 수를 뽑아 **먼저 팀에 알린다** (기획팀이 단어를 고르는 근거).
   - 학습(39601)과 검증(39478) 라벨은 원래 파일 이름이 같다. #5의 `aihub_labels.py`는 `data/raw/aihub/`의
     `*word_morpheme*.zip` 중 이름에 **`validation`(대소문자 무관)이 있으면 검증, 없으면 학습**으로 본다.
     검증 파일은 `validation_01_real_word_morpheme.zip`처럼 저장한다. 이 말이 없으면 **오류 없이 학습으로 분류**한다.
   - 실행 뒤 `data/aihub/word_list.csv`의 `n_val_people`이 검증 데이터가 있는 단어에서 0이 아닌지 확인한다.
2. `39600`의 구조를 확인한다: 파일 이름 규칙, 사람 번호, 촬영 각도, JSON 키, `people` 모양, 좌표 범위.
3. `src/extract/to_common.py`의 `aihub_to_common(frames)`로 48관절을 만든다. **실제 파일로 시험하지 않은 함수라** 구조가 다르면 고친다.
4. 라벨의 시간 구간과 프레임 번호가 맞는지 확인한다 (안내 페이지에는 30fps로 나눈 이미지라고 적혀 있음).
   구간을 자를 때는 말뭉치처럼 **앞뒤에 `margin_sec`(0.2초)를 둔다.** 영상 시작과 끝을 넘으면 거기까지만 자른다.
5. **C와 D는 맡은 키포인트 파일의 전체 단어를 전처리한다.** 우리 단어만 거르지 않는다.
   - 단어 이름은 5절의 "AI Hub 단어 이름"을 따른다.
   - 구간이 없는 라벨(`usable` = N)은 뺀다. `label_issues.csv`의 (단어 번호, 사람) 조합은 다른 단어로 적힌 것이라
     빼고, 뺀 개수를 모델 담당(B)에게 알린다.
   - 원본 zip을 지우기 전에는 B에게 먼저 알린다.
6. 손 21점 순서가 MediaPipe와 같은지 관절 그림으로 확인한다 (**미확인**).

안내 페이지에서 확인한 것: 라벨에 `start`, `end`(예시는 문자열), `attributes[].name`이 있고,
손 좌표 키는 `hand_left_keypoints_2d`, `hand_right_keypoints_2d`다.

### A, C

- 승인과 다운로드를 먼저 하고, B(A에게)·D(C에게)의 코드가 합쳐지면 같은 명령으로 처리한다.
- C도 맡은 파일의 **전체 단어**를 처리한다.
- C는 `39600`의 폴더·파일 이름 구조를 D에게 알려준다 (**좌표 내용은 보내지 않는다**).

### 아직 담당이 없는 것

우리 단어를 MediaPipe로 다시 뽑기 위한 AI Hub **영상** 다운로드와 추출. 라벨에서 우리 단어를 확인한 뒤 나눈다.

## 7. 검사와 보고

`A_FI_IN` 부분은 본인 담당과 파일 이름으로 바꾼다.

```powershell
python -m src.extract.check_outputs --split data/splits/none.csv
python -m src.extract.joint_figure --out results/figures/joint_check_A_FI_IN.png
python -m src.extract.coverage_report --out results/coverage_A_FI_IN.csv
```

- 검사: **오류 0개**여야 한다. 분할 파일 경고는 아직 분할 전이라 정상이다.
- 관절 그림: 파란색(왼손)이 왼팔 끝, 주황색(오른손)이 오른팔 끝에 붙어 있는지, 사람 모양과 비율이 자연스러운지 본다.
- 좌표를 뽑기 전 구간표로 셀 때:
  `python -m src.extract.coverage_report --input data/corpus/segments.csv --source corpus --out results/coverage_B_FI_BP_labels.csv`
- 원본 zip 하나를 처리할 때마다 보고서를 남긴다. 여러 zip의 결과가 index.csv에 쌓이면 그 시점까지의 합계가 된다.

### 돌려줄 것

| 무엇 | 어디로 |
|---|---|
| 코드 | GitHub PR |
| 처리한 원본 파일 이름, 커밋 번호, 오류 메시지, 걸린 시간, 파일 구조(폴더·키 이름) | 팀원에게 |
| 개수 보고서(단어별 개수만), 점과 선만 있는 관절 그림, 빠진 단어·합친 단어 목록 | 팀원에게 |
| `data/keypoints/`의 npz와 index.csv | 팀 공유 드라이브 |

- 말뭉치에서 만든 보고서와 그림을 GitHub에 올려도 되는지는 약관을 확인한다. 확인 전에는 팀원에게만 알린다.
- **파일별 서로 다른 사람 수는 더하지 않는다.** 같은 사람이 겹칠 수 있다. 전체 수는 목록을 합친 뒤 다시 센다.
- 원문 문장, 영상 장면, 좌표 내용, API 키는 보내지 않는다.

## 8. 일정

| 날짜 | 할 일 |
|---|---|
| 바로 | 승인 신청·확인, 저장 공간 확인. D는 라벨부터. C, D는 AI Hub 전체 단어 처리 |
| 11/28 | 전처리 1차 (말뭉치는 받는 대로) |
| 12/1 | 단어별 개수를 모아 인식 단어 확정. 부족한 단어 정리 |
| 12/5 | 모델 학습 완료 목표. 좌표는 이보다 먼저 모여야 함 |

## 9. 아직 없는 것

- AI Hub 키포인트 읽기(D), AI Hub 영상 재추출
- 여러 사람의 좌표 목록을 합치는 코드 (모델 담당)
