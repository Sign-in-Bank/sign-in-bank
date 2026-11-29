# 말뭉치 전처리 작업 안내 (A 담당: FI_IN)

B 담당이 `FI_BP`, `FI_MB`를 처리하며 만든 코드로 `FI_IN`을 처리하는 순서다.
각 단계의 "확인"이 맞아야 다음으로 넘어간다. 막히면 **실행한 명령과 오류 메시지**를 B에게 보낸다.

## 전체 흐름

| 단계 | 하는 일 | 사람이 할 일 |
|---|---|---|
| 0 | 준비 (설치, 파일 놓기) | 있음 |
| 1 | 라벨 읽기 | 없음 |
| 2 | 단어에 맞는 수어 이름(글로스) 확인 | **영상 보고 판정** |
| 3 | 구간표 만들기 (어느 영상의 몇 초가 어떤 단어인지) | 없음 |
| 4 | 문장 전체 좌표 추출 | 켜 두기 (오래 걸림) |
| 5 | 단어 구간으로 자르기 | 없음 |
| 6 | 검사 | **관절 그림, 영상 10구간 확인** |
| 7 | 결과 전달 | 있음 |

글로스는 말뭉치 라벨에 적힌 수어 이름이다 (예: `카드1`). 우리 단어와 이름이 달라도 같은 뜻일 수 있고,
이름이 같아도 동작이 다를 수 있어 사람이 확인한다.

## 지킬 것

- 말뭉치 이용 승인은 본인이 받는다.
- **`data/`는 GitHub에 올리지 않는다.** `results/`도 커밋하지 않는다.
- 원본 영상, 영상 장면(캡처, 녹화), 원문 문장은 메신저나 GitHub, AI 도구에 보내지 않는다.
- `configs/preprocess.yaml`은 바꾸지 않는다. 바꿔야 하면 팀에 먼저 알린다.
- 원본 zip은 6단계 검사가 끝나고 단어가 확정될 때까지 지우지 않는다.

## 0. 준비

1. 설치와 MediaPipe 모델 파일: `docs/team_preprocessing.md` 3절. 모델 파일의 SHA-256까지 같아야 한다.
2. 이 코드가 병합된 뒤의 `develop`을 받는다. 커밋 번호를 적어 둔다.

   ```powershell
   git switch develop
   git pull
   git log -1 --oneline
   python -m pytest
   ```

3. 저장 공간: zip 69.0GB(조사한 목록 기준)에 좌표 공간 몇 GB를 더한 여유. zip은 풀지 않는다.
   참고로 B의 8,562문장 좌표는 약 0.8GB, 자른 좌표는 약 0.2GB였다. `FI_IN`의 문장 수는 모른다.
4. zip을 `data/raw/corpus/`에 놓는다.
5. B에게 받은 **파일 2개**를 `data/corpus/`에 놓는다.

   | 파일 | 내용 |
   |---|---|
   | `gloss_candidates.csv` | B의 판정 (같음, 다름, 애매) |
   | `words_plan.csv` | 단어 목록과 우선순위 (**기획 확정 전**) |

6. PowerShell에서 저장소 폴더로 이동한 뒤, 창을 열 때마다 한 번 실행한다. 아래 명령은 모두 저장소 폴더에서 실행한다.

   ```powershell
   conda activate signbank
   $env:PYTHONIOENCODING='utf-8'
   $zip = "data/raw/corpus/NIKL_Sign Language Parallel Corpus_2024_FI_IN.zip"
   ```

## 1. 라벨 읽기

```powershell
python -m src.extract.read_corpus labels --zip $zip
```

확인: "이번에 읽은 문장 N개"가 나온다. 결과는 `data/corpus/glosses.csv`.

`가운데 영상이 없음` 같은 오류가 나면 `FI_IN`의 파일 구조가 BP, MB와 다를 수 있다. B에게 알린다.
BP, MB는 문장마다 JSON 1개와 영상 3개(접미사 없음, L, R)였고, 접미사 없는 영상을 가운데로 보고 썼다.
`FI_IN`의 실제 분야(라벨의 `realm`)도 확인해 팀에 알린다.

## 2. 글로스 확인

### 2-1. 대조 목록 만들기

판정하기 전에 B의 파일을 복사해 둔다. 그다음 목록을 다시 만든다.

```powershell
Copy-Item data/corpus/gloss_candidates.csv data/corpus/gloss_candidates_from_B.csv
python -m src.extract.read_corpus candidates --words data/corpus/words_plan.csv
```

- **`--words data/corpus/words_plan.csv`를 빼면 안 된다.** 빼면 옛 단어 목록으로 다시 만들어 판정이 빠질 수 있다.
- B의 판정은 남고, 횟수와 사람 수는 `FI_IN` 기준으로 바뀐다. `FI_IN`에 없는 글로스는 0회로 보인다.
- `FI_IN`에서 새로 찾은 글로스는 판정이 비어 있다. **이것만 확인하면 된다.**

### 2-2. 영상 보고 판정

```powershell
python -m src.extract.view_gloss --zip $zip --words data/corpus/words_plan.csv --max-priority 2 --min-count 3
```

- `--max-priority 2`: 우선순위 1(기획 시나리오 단어)과 2(새 인식표의 나머지 단어)만 본다.
- `--min-count 3`: 3회 이상 나온 글로스만 본다.
- "볼 글로스가 없음"이면 3단계로 간다.
- 영상 창을 클릭하고 **영어 입력 상태**에서 누른다.
- 예시를 3개(더 적으면 전부) 본 뒤에 저장된다.

| 키 | 뜻 |
|---|---|
| y | 본 예시가 모두 사전의 그 단어와 같은 동작 |
| d | 모두 다른 동작 |
| u | 섞였거나 확신이 없음 |
| n / z / s / q | 다음 예시 / 느리게 / 건너뜀 / 끝 |

- **판정은 본 예시 하나가 아니라 그 글로스의 모든 구간에 적용된다.** `y`만 데이터에 들어간다.
- 사전: https://sldict.korean.go.kr
- 글로스 하나는 단어 하나에만 `y`를 줄 수 있다. B는 `오늘1`을 "오늘"로 정했다 ("지금"에는 넣지 않음).
- B의 판정은 비전문가 1명의 확인이다. 이상하면 혼자 고치지 말고 B에게 알린다.
- 이름이 전혀 다른 대체 글로스는 자동으로 찾지 못할 수 있다. B는 일부를 목록에 직접 추가했다.

## 3. 구간표 만들기

```powershell
python -m src.extract.read_corpus map --words data/corpus/words_plan.csv --out data/corpus/gloss_map_working.csv
python -m src.extract.read_corpus segments --map data/corpus/gloss_map_working.csv
python -m src.extract.coverage_report --input data/corpus/segments.csv --source corpus --words data/corpus/words_plan.csv --out results/coverage_A_FI_IN_labels.csv
```

확인: "구간 N개, 문장 N개, 단어 N개 (여유 0.2초)"가 나온다. **단어별 개수를 팀에 먼저 알린다.**

- `strong` 글로스만 쓴다. 구간 앞뒤에 0.2초를 더한다.
- `assets/gloss_map.csv`는 아직 비워 둔다 (단어 확정 뒤에 합친다). 그래서 `--out`, `--map`을 적는다.

## 4. 문장 전체 좌표 추출

먼저 6개로 시험한다.

```powershell
python -m src.extract.extract_corpus sentences --zip $zip --limit 6 --workers 6
```

문제가 없으면 전체를 돌린다.

```powershell
python -m src.extract.extract_corpus sentences --zip $zip --workers 6
```

- `--workers`는 동시에 처리할 영상 수다. B의 PC(논리 프로세서 18개)에서는 6개일 때 1개보다 약 3배 빨랐고,
  시험한 16개 영상의 좌표가 같았다. 코어가 적은 PC는 2~4로 줄인다.
- 시간 참고: B는 8,557문장에 약 15.5시간 걸렸다 (중간에 약 1시간 늘어난 구간 포함). PC마다 다르다.
- 충전기를 꽂고, 절전으로 넘어가지 않게 설정한다. 절전 중에는 추출이 멈출 수 있다.
- **멈춰도 같은 명령을 다시 실행하면 이어서 한다.** 저장된 문장은 건너뛴다.
  멈출 때는 Ctrl+C를 쓴다 (실제 추출 중 Ctrl+C는 B가 시험하지 않았다).
  컴퓨터가 갑자기 꺼졌다면 좌표 파일이 깨졌을 수 있다. 아래 파일 검사로 확인한다.
- 실패 목록은 `data/corpus/extract_errors.csv`. 다시 실행해도 같은 오류면 반복하지 말고 B에게 알린다.
  B는 zip 속 영상 1개가 손상되어 그 문장을 빼고, 문장 ID와 빠진 구간 수를 기록했다.
- 모든 문장의 좌표를 뽑는다. 나중에 단어나 구간 여유가 바뀌면 3, 5단계만 다시 하면 된다.

### 저장한 파일 검사 (추출이 끝난 뒤 꼭 실행)

```powershell
python -m src.extract.check_sentences
```

저장한 문장 좌표를 **전부** 열어 본다. 5단계의 `cut`은 우리 단어가 있는 문장만 열어서 이 검사를 대신하지 못한다.

확인: "깨짐/형식 오류 0개". "좌표가 없는 구간"은 4단계에서 실패한 문장의 것만 있어야 한다.

- `[깨짐]`으로 나온 파일은 `data/corpus/sentences/`에서 그 npz만 지우고 4단계 명령을 다시 실행한 뒤 다시 검사한다.
  같은 문장이 또 문제면 B에게 알린다.
- "모든 점이 비어 있음"은 파일 손상이 아니라 영상에서 사람을 전혀 못 찾은 경우일 수도 있다. 다시 뽑아도 같으면 B에게 알린다.
- fps별 파일 수도 적어 둔다 (7단계에서 전달).
- 이 검사로 좌표가 영상과 맞는지는 알 수 없다 (6단계에서 확인).

## 5. 단어 구간으로 자르기

```powershell
python -m src.extract.extract_corpus cut
```

확인: "자르지 못한 구간 0개". "문장 좌표가 아직 없는 구간"은 4단계에서 실패한 문장의 구간만 남아야 한다.
결과는 `data/keypoints/corpus/*.npz`와 `data/keypoints/index.csv`.

자른 결과로 개수 보고서를 한 번 더 만든다.

```powershell
python -m src.extract.coverage_report --input data/keypoints/index.csv --words data/corpus/words_plan.csv --out results/coverage_A_FI_IN_keypoints.csv
```

확인: 3단계의 `results/coverage_A_FI_IN_labels.csv`와 비교한다. 단어별 개수의 차이는 **좌표가 없거나 자르지 못한 구간 수**와
같아야 한다. 실패가 없으면 두 보고서의 개수가 같다. 다른 차이가 있으면 B에게 알린다.
(B는 실패한 문장 1개의 구간 3개만큼 세 단어가 1개씩 줄었다.)

## 6. 검사

### 6-1. 형식 검사

```powershell
python -m src.extract.check_outputs --words data/corpus/words_plan.csv --split data/splits/none.csv
```

**오류 0개**여야 한다. "분할 파일이 없어" 경고는 정상이다 (분할은 좌표를 합친 뒤 한 번만 한다).

### 6-2. 관절 그림

```powershell
python -m src.extract.joint_figure --out results/figures/joint_check_A_FI_IN.png
```

사람 모양과 비율이 자연스러운지, 파란색(왼손)이 L 쪽 팔 끝에, 주황색(오른손)이 R 쪽 팔 끝에 붙어 있는지 본다.

### 6-3. 영상 10구간 확인

```powershell
python -m src.extract.check_segments --zip $zip --per-file 10
```

| 테두리 | 뜻 |
|---|---|
| 초록 | 라벨의 단어 시간 |
| 노랑 | 함께 저장한 앞뒤 여유 |
| 없음 | 저장하지 않은 부분 |

- 볼 것: 초록 근처에서 그 단어의 수어를 하는가, 점과 선이 팔과 손을 따라가는가.
- 키: y 맞음, t 시간/수어 이상, k 좌표 이상, b 둘 다 이상, u 애매, z 느리게, o 좌표 끄기, 스페이스 멈춤(`.` 한 프레임), s 건너뜀, q 끝
- 짧은 수어는 초록이 2프레임 정도일 수 있다. 노랑에 앞뒤 동작이 조금 보이는 것만으로는 이상이 아니다.
  핵심 동작이 잘렸거나 다른 수어면 `t`.
- fps가 30 안팎이 아닌 영상이 있으면 하나 이상 자동으로 들어간다.
  (B의 영상에는 29.97, 30 외에 59.94와 50fps가 있었다. 라벨에는 30으로 적혀 있었다.)

## 7. 결과 전달

| 보낼 것 | 어디로 |
|---|---|
| 커밋 번호, 처리한 zip 이름, 걸린 시간, 문장·구간·단어 수, 실패한 문장 ID와 이유, 파일 검사 결과(깨진 파일 수, fps별 파일 수), 형식 검사와 영상 확인 결과(오류·경고 수, 10구간 판정) | B (모델 담당) |
| 새로 판정한 `gloss_candidates.csv`, 단어별 개수 보고서 | B (GitHub에 올리지 않음) |
| 좌표와 목록: `data/keypoints/corpus/`, `data/keypoints/index.csv` | 팀이 정한 데이터 공유 위치 (GitHub 아님) |

좌표를 보낼 때는 B의 파일과 덮어쓰지 않게 이름을 바꾼다: `keypoints_A_FI_IN.zip`, `index_A_FI_IN.csv`.

### B의 결과와 다른 점으로 알릴 것

좌표는 **문장 영상 전체**에서 MediaPipe를 실행한 뒤 자른다. 노션 가이드라인의 "구간마다 새로 시작"과 다르다.
B가 100구간을 비교했을 때 차이의 중앙값은 어깨너비 대비 손 0.003, 팔 0.018이었고 검출률은 비슷했다.
일부 프레임은 차이가 컸으며, 어느 쪽이 정확한지와 학습 성능은 비교하지 않았다.

## 참고: BP, MB의 파일 구조

B가 2026-11-29에 zip을 다시 확인한 것이다. `FI_IN`이 같은지는 확인하지 않았다. 다르면 B에게 알린다.

- zip 안 경로: `최상위 폴더/하위 폴더/문장ID.*`. 최상위 폴더 이름은 파일 코드(`FI_BP`, `FI_MB`)로 끝난다.
- 문장마다 라벨 `문장ID.json` 1개와 영상 3개: `문장ID.mp4`, `문장IDL.mp4`, `문장IDR.mp4`.
  모든 JSON에서 파일 이름이 JSON의 `id`와 같았고 영상 3개가 있었다. 접미사 없는 영상을 가운데로 보고 썼다.

| zip | json | mp4 | txt | pdf |
|---|---|---|---|---|
| FI_BP | 5727 | 17181 | 6 | 2 |
| FI_MB | 2836 | 8508 | 6 | 2 |

JSON 키 (BP, MB가 같았다):

| 위치 | 키 |
|---|---|
| 맨 위 | `id`, `krlgg_sntenc`, `license`, `nms_script`, `opertor`, `potogrf`, `sign_script`, `vido_file_nm` |
| `krlgg_sntenc` | `category`, `detailThema`, `koreanText`, `realm`, `thema` |
| `sign_script` | `sentence_loc`, `sign_gestures_strong`, `sign_gestures_weak` |
| 글로스 항목 (`sign_gestures_strong`, `sign_gestures_weak` 안) | `gloss_id`, `start`, `end`, `express`, `direction`, `sentence_loc` |
| `nms_script` | `Ci`, `EBf`, `Ebu`, `Hno`, `Hs`, `Mctr`, `Mmo`, `Mo1` |
| `potogrf` 중 참고한 것 | `sl_speaker_id`, `sl_speaker_hand`, `fps`, `width`, `height` |

- 코드가 읽는 것: `id`, `krlgg_sntenc`의 `koreanText`·`realm`, `potogrf.sl_speaker_id`,
  `sign_script`의 strong·weak 항목(`gloss_id`, `start`, `end`), `nms_script`의 `Hs`·`Ebu`.
- 라벨의 fps는 30이었지만 실제 영상에는 29.97, 30, 50, 59.94fps가 있었다.

## A가 지금 하지 않는 것

- `read_corpus pairs` (단어-번역 짝): 처리할 zip 전부를 **한 번에** 넣어야 겹치는 문장을 같은 쪽(예시용, 평가용)으로 묶는다.
  `FI_IN`만 따로 돌려 B의 결과에 이어 붙이면 안 된다. 합치는 방법은 아직 정하지 않았다.
- 사람 단위 학습·시험 분할 (`make_split`): 좌표를 합친 뒤 한 번만 한다.
- 여러 사람의 `index.csv` 합치기: 합치는 코드는 아직 없다.
