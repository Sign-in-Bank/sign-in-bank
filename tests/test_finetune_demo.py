from src.recognition.finetune_demo import context_settings


def test_context_settings_follow_base_recipe():
    spec = {"temperature": 1.25, "lambda": 0.25, "mix": 1, "context": "previous",
            "context_table": "08_맥락/cooc_v2.json"}
    assert context_settings(spec) == {"lambda": 0.25, "mix": 1, "context": "previous",
                                      "context_table": "08_맥락/cooc_v2.json"}


def test_context_settings_off_when_base_has_none():
    assert context_settings({"temperature": 1.0}) == {"lambda": 0, "mix": 0}
