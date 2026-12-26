# LLM 로라 학습

Midm 2.0 Mini에 로라를 붙여 학습합니다. 지금 가장 나은 모델 `d5a`를 만든 설정입니다.

## 파일
- `train.py`: 학습하고 원래 모델과 합쳐 저장
- `assets/llm_train_d5a.jsonl`: 학습 예문 5,886줄 (직접 만든 문장. 말뭉치, 상담 데이터 문장 없음)

## 학습 (GPU, Colab T4 기준)
`torch`, `transformers`, `peft`가 더 필요합니다(`requirements.txt`에 없음).

```
python -m src.llm.finetune.train --out data/llm_lora/merged
```

## Ollama에 올리기
[llama.cpp](https://github.com/ggml-org/llama.cpp)의 변환 도구와 `llama-quantize`를 씁니다.

```
python llama.cpp/convert_hf_to_gguf.py data/llm_lora/merged --outfile d5a-f16.gguf --outtype f16
llama.cpp/build/bin/llama-quantize d5a-f16.gguf d5a.gguf q4_K_M
```

`Modelfile`에 `FROM ./d5a.gguf` 한 줄을 쓰고 `ollama create d5a -f Modelfile`을 실행합니다.
이미 학습한 `d5a.gguf`는 팀 드라이브 `06_LLM/모델/`에서 받습니다.

## 시험 결과
AI가 만든 80문제를 AI 두 개가 채점했습니다(둘 다 맞다고 한 것만 셈). 다시 만들기 1회, 같은 검사 규칙.

| 모델, 지시문 | 직원에게 맞게 감 | 틀리게 감 |
|---|---|---|
| 학습 전, 긴 지시문 | 43 (53.8%) | 2 |
| 학습 전, 짧은 지시문 | 19 (23.8%) | 8 |
| `d5a`, 긴 지시문 | 54 (67.5%) | 8 |
| `d5a`, 짧은 지시문 | 58 (72.5%) | 6 |

- 검사 규칙은 주로 학습한 모델의 문장을 보며 고쳐 `d5a`에 유리합니다.
- 서비스(`src/llm/service.py`)는 `d5a`, 짧은 지시문, 막히면 1회 다시 만들기를 씁니다.
