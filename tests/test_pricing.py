import json
import pytest
from tokenleak.pricing import load_pricing, get_cost


def test_bundled_pricing_has_meta_and_models():
    p = load_pricing()
    assert p["_meta"]["unit"] == "usd_per_1m_tokens"
    assert "claude-opus-4-8" in p["models"]


def test_known_model_cost_per_million():
    p = load_pricing()
    cost, estimated = get_cost("claude-opus-4-8", 1_000_000, 1_000_000, p)
    assert cost == pytest.approx(30.0)  # 5 in + 25 out
    assert estimated is False


def test_prefix_match_on_model_string():
    p = load_pricing()
    cost, estimated = get_cost("claude-opus-4-8-20260101", 1_000_000, 0, p)
    assert cost == pytest.approx(5.0)
    assert estimated is False


def test_longest_key_wins_over_shorter_prefix():
    # "gpt-5" must NOT shadow "gpt-5.5" ($5/1M), or the model is mispriced.
    p = load_pricing()
    cost, estimated = get_cost("gpt-5.5", 1_000_000, 0, p)
    assert cost == pytest.approx(5.0)
    assert estimated is False
    # and plain gpt-5 still resolves to its own rate
    cost2, _ = get_cost("gpt-5", 1_000_000, 0, p)
    assert cost2 == pytest.approx(1.25)


def test_unknown_model_flags_estimated():
    p = load_pricing()
    cost, estimated = get_cost("totally-made-up-model", 1_000_000, 0, p)
    assert estimated is True
    assert cost == pytest.approx(p["fallback"]["input"])


def test_user_override_merges(tmp_path):
    override = tmp_path / "custom.json"
    override.write_text(json.dumps({"models": {"my-model": {"input": 1.0, "output": 2.0}}}))
    p = load_pricing(str(override))
    assert "my-model" in p["models"]
    assert "claude-opus-4-8" in p["models"]  # bundled still present
    cost, estimated = get_cost("my-model", 1_000_000, 1_000_000, p)
    assert cost == pytest.approx(3.0)
    assert estimated is False


def test_malformed_pricing_file_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json")
    with pytest.raises(ValueError):
        load_pricing(str(bad))
