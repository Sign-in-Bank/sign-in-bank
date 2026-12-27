"""우리 시나리오 단어 조합을 실제 모델에 넣고 문장과 검사 결과를 본다. 말뭉치는 쓰지 않는다.

실행: python -m src.llm.try_inputs --model <모델 이름> --shots 0
"""
import argparse
from functools import partial

from src.llm.generate import MODEL, call_ollama, make_sentence
from src.llm.guardrail import check
from src.llm.prompt import load_pairs

# 확정 기획의 인식표(시나리오와 메모)를 보고 만든 조합. 4-2 시나리오 원문과 맞춰 고친다
INPUTS = [
    ["카드", "잃어버리다"],
    ["카드", "정지", "원하다"],
    ["새롭다", "카드", "만들다", "원하다"],
    ["돈", "잘못", "보내다"],
    ["다르다", "사람", "보내다"],
    ["돈", "다시", "받다", "원하다"],
    ["오늘", "보내다", "막히다"],
    ["일본", "돈", "바꾸다", "원하다"],
    ["급하다", "돈", "필요"],
    ["적금", "해지", "원하다"],
    ["새롭다", "통장", "만들다", "원하다"],
    ["회사", "월급", "받다", "통장"],
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--shots", type=int, default=0)
    args = parser.parse_args(argv)
    examples = load_pairs("fewshot", args.shots) if args.shots else []
    call = partial(call_ollama, model=args.model, timeout=600)
    call([{"role": "user", "content": "카드"}])  # 예열
    passed = 0
    for words in INPUTS:
        made = make_sentence(words, examples, call=call)
        verdict = check(words, made["sentence"])
        passed += verdict["passed"]
        print(" / ".join(words))
        print(f"  문장: {made['sentence'] or '(생성 실패)'}  [{made['gen_ms']}ms]")
        print(f"  검사: {'통과' if verdict['passed'] else '차단 - ' + verdict['reason']}")
    print(f"통과 {passed}/{len(INPUTS)}")


if __name__ == "__main__":
    main()
