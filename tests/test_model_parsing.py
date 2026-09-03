import json
import os

from tokenleak.models.parsing import extract_json_object, parse_model_response

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "model")


def _read(name):
    with open(os.path.join(FIXTURES, name)) as f:
        return f.read()


def _parse(raw):
    return parse_model_response(
        raw, system_name="base_local_model", runtime="ollama", model="gemma3:4b", prompt_version="v1", latency_ms=12.5
    )


def test_valid_json_response():
    raw = _read("valid_response.json")
    prediction = _parse(raw)
    assert prediction.valid is True
    assert prediction.label == "retry_storm"
    assert prediction.confidence == 0.91
    assert prediction.reason
    assert prediction.error is None
    assert prediction.latency_ms == 12.5


def test_fenced_json_response():
    raw = _read("fenced_response.txt")
    prediction = _parse(raw)
    assert prediction.valid is True
    assert prediction.label == "duplicate_tool_call"
    assert prediction.confidence == 0.75


def test_malformed_response_marked_invalid_not_raising():
    raw = _read("malformed_response.txt")
    prediction = _parse(raw)
    assert prediction.valid is False
    assert prediction.error == "unparseable_response"
    assert prediction.label is None


def test_unsupported_label_not_coerced():
    raw = _read("unsupported_label.json")
    prediction = _parse(raw)
    assert prediction.valid is False
    assert prediction.error == "unsupported_label"
    assert prediction.label is None  # never silently mapped to a real label


def test_missing_label_field():
    prediction = _parse(json.dumps({"confidence": 0.5, "reason": "no label here"}))
    assert prediction.valid is False
    assert prediction.error == "missing_label"


def test_invalid_confidence_out_of_range():
    prediction = _parse(json.dumps({"label": "normal", "confidence": 1.7, "reason": "too confident"}))
    assert prediction.valid is False
    assert prediction.error == "invalid_confidence"
    assert prediction.label == "normal"  # label itself was fine


def test_invalid_confidence_wrong_type():
    prediction = _parse(json.dumps({"label": "normal", "confidence": "high", "reason": "not a number"}))
    assert prediction.valid is False
    assert prediction.error == "invalid_confidence"


def test_confidence_omitted_is_valid():
    prediction = _parse(json.dumps({"label": "normal", "reason": "no confidence given"}))
    assert prediction.valid is True
    assert prediction.confidence is None


def test_empty_response():
    prediction = _parse("")
    assert prediction.valid is False
    assert prediction.error == "empty_response"


def test_none_response():
    prediction = _parse(None)
    assert prediction.valid is False
    assert prediction.error == "empty_response"


def test_whitespace_only_response():
    prediction = _parse("   \n\t  ")
    assert prediction.valid is False
    assert prediction.error == "empty_response"


def test_extra_surrounding_text_recoverable():
    raw = 'Here is the answer:\n{"label": "context_bloat", "confidence": 0.8, "reason": "context grew"}\nThanks!'
    prediction = _parse(raw)
    assert prediction.valid is True
    assert prediction.label == "context_bloat"


def test_extract_json_object_returns_none_for_garbage():
    assert extract_json_object("not json at all, just words") is None


def test_extract_json_object_handles_plain_json():
    assert extract_json_object('{"a": 1}') == {"a": 1}


def test_extract_json_object_rejects_non_object_json():
    # A bare JSON array or string is not a usable prediction object.
    assert extract_json_object("[1, 2, 3]") is None
    assert extract_json_object('"just a string"') is None


def test_boolean_confidence_rejected():
    # bool is technically an int subclass in Python; must not be accepted as
    # a valid confidence value.
    prediction = _parse(json.dumps({"label": "normal", "confidence": True}))
    assert prediction.valid is False
    assert prediction.error == "invalid_confidence"


def test_raw_response_preserved_for_debugging():
    raw = _read("valid_response.json")
    prediction = _parse(raw)
    assert prediction.raw_response == raw
