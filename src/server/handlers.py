"""Recognition, sentence generation, and card lookup for the demo."""

import json
from pathlib import Path
from time import perf_counter

from src.extract.to_common import mediapipe_to_common
from src.llm.generate import make_sentence
from src.recognition.predict import fake_predict, predict

CARDS_PATH = Path(__file__).with_name("cards") / "cards.json"
RECOGNITION_STATUSES = ("confirmed", "candidates", "unknown")
GENERATION_OUTCOMES = ("passed", "failed", "blocked")
S1_WORDS = ("어제", "카드", "잃어버리다")
S1_SENTENCE = "어제 카드를 잃어버렸어요."


def recognize_word(status="confirmed", prev_word=None, *, demo_word=None):
    """Return a demo word_result using the recognition module's result fields."""
    if status not in RECOGNITION_STATUSES:
        raise ValueError("Unsupported demo recognition status")
    result = fake_predict(prev_word=prev_word, status=status)
    if demo_word is not None:
        if status != "confirmed" or not isinstance(demo_word, str) or not demo_word:
            raise ValueError("A demo word must be a non-empty confirmed word")
        # Swap labels so the confirmed word and both rankings stay consistent.
        top_word = result["word"]
        labels = {top_word: demo_word, demo_word: top_word}
        result["word"] = demo_word
        for ranking in ("candidates", "top5"):
            for entry in result[ranking]:
                entry["word"] = labels.get(entry["word"], entry["word"])
    return {"type": "word_result", **result}


def recognize(segment, prev_word):
    """Handle demo buttons or convert a real MediaPipe segment for prediction."""
    if "test" in segment and segment["frames"] == []:
        result = recognize_word(segment["test"], prev_word, demo_word=segment.get("test_word"))
        del result["type"]
        return result

    # The converter's float32 coercion restores JSON null coordinates as NaN.
    try:
        keypoints = mediapipe_to_common(segment["frames"], segment["width"], segment["height"])
    except TypeError as exc:
        raise ValueError("Invalid MediaPipe coordinates or frame dimensions") from exc
    return predict(keypoints, prev_word=prev_word)


def generate_demo_sentence(words, outcome="passed"):
    """Preserve word positions (None marks unknown) through all demo outcomes."""
    if outcome not in GENERATION_OUTCOMES:
        raise ValueError("Unsupported demo generation outcome")

    original_words = list(words)
    confirmed_words = [word for word in original_words if word is not None]

    def demo_call(_messages):
        if outcome == "failed" or not confirmed_words:
            raise RuntimeError("Demo generation failure")
        sentence = " ".join(confirmed_words) + "."
        if tuple(original_words) == S1_WORDS:
            sentence = S1_SENTENCE
        return json.dumps({"sentence": sentence}), None, None

    start = perf_counter()
    result = make_sentence(confirmed_words, call=demo_call)
    if result["source"] == "failed":
        guardrail = "not_run"
    elif outcome == "blocked":
        guardrail = "blocked"
    else:
        guardrail = "passed"

    return {
        "sentence": result["sentence"] if guardrail == "passed" else "",
        "source": "demo" if result["source"] == "llm" else result["source"],
        "gen_ms": round((perf_counter() - start) * 1000),
        "guardrail": guardrail,
        "status": result["source"] if guardrail == "not_run" else guardrail,
        "words": original_words,
        "unknown_indices": [index for index, word in enumerate(original_words) if word is None],
    }


def summarize(words):
    """Use the demo template and block summaries with unrecognized words."""
    start = perf_counter()
    if not words or any(word is None for word in words):
        return {"guard": "blocked" if words else "fail", "sentence": None, "source": "none",
                "gen_ms": round((perf_counter() - start) * 1000)}

    result = generate_demo_sentence(words)
    passed = result["guardrail"] == "passed"
    return {"guard": "pass" if passed else "fail",
            "sentence": result["sentence"] if passed else None,
            "source": "template" if passed else "none", "gen_ms": result["gen_ms"]}


def get_cards():
    """Load the cards in the WebSocket message format."""
    return json.loads(CARDS_PATH.read_text(encoding="utf-8"))


class CardError(ValueError):
    """A card lookup or answer validation error with a code for the server."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def get_card(card_id):
    """Look up a card by its stable ID."""
    for card in get_cards():
        if card["id"] == card_id:
            return card
    raise CardError("unknown_card", "카드를 찾을 수 없어요.")


def validate_card_answer(card_id, choice_id):
    """Return the selected choice for a valid card answer."""
    for option in get_card(card_id)["options"]:
        if option["value"] == choice_id:
            return {"id": option["value"], "label": option["text"]}
    raise CardError("unknown_choice", "카드에 있는 선택지를 골라 주세요.")
