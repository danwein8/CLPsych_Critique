"""Unit tests for extract_final() in scripts/judge_gptoss120b.py.

Runnable without pytest: `python tests/test_extract_final.py`.
"""
import importlib.util
import os
import sys

_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "scripts", "judge_gptoss120b.py")
_spec = importlib.util.spec_from_file_location("judge_gptoss120b", _SCRIPT)
judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(judge)
extract_final = judge.extract_final

PAYLOAD = '{"q1_overall_quality": 4}'


def test_raw_channel_markers():
    text = ("<|channel|>analysis<|message|>let me think<|end|>"
            "<|start|>assistant<|channel|>final<|message|>" + PAYLOAD +
            "<|return|>")
    assert extract_final(text) == PAYLOAD


def test_channel_marker_then_system():
    # harmony output continues after the final channel (commentary), no end
    # marker — take after last final marker
    text = "analysis text<|end|><|start|>assistant<|channel|>final<|message|>" + PAYLOAD
    assert extract_final(text) == PAYLOAD


def test_legacy_decoded_markers():
    text = "assistantanalysisI should reason...assistantfinal" + PAYLOAD
    assert extract_final(text) == PAYLOAD


def test_vllm_already_stripped():
    text = "Here is the answer: " + PAYLOAD
    assert extract_final(text) == text.strip()


def test_empty_input():
    assert extract_final("") == ""
    assert extract_final(None) == ""


def test_truncated_analysis_only():
    # generation stopped inside the reasoning channel: no final answer
    text = "<|channel|>analysis<|message|>partial reasoning that never"
    assert extract_final(text) == ""


def test_final_channel_empty():
    text = "assistantanalysisthinking<|end|>assistantfinal"
    assert extract_final(text) == ""


def test_takes_last_final_channel():
    text = ("<|channel|>analysis<|message|>a<|end|>"
            "<|start|>assistant<|channel|>final<|message|>first draft<|end|>"
            "<|start|>assistant<|channel|>final<|message|>" + PAYLOAD + "<|end|>")
    assert extract_final(text) == PAYLOAD


def _run_all():
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    _run_all()
    print("all tests passed")
