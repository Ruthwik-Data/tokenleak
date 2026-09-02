import os

import pytest

from tokenleak.analyzer import analyze, load_csv
from tokenleak.goals.engine import evaluate_goal
from tokenleak.goals.models import GoalStatus

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "goals")


def _load(name, pricing):
    path = os.path.join(FIXTURES, f"{name}.csv")
    records = load_csv(path, pricing)
    return records, analyze(records)


def test_requires_at_least_one_target(pricing):
    records, analysis = _load("normal_usage", pricing)
    with pytest.raises(ValueError):
        evaluate_goal(records, analysis, pricing)


def test_goal_already_met(pricing):
    records, analysis = _load("normal_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=999.0)
    assert result.status == GoalStatus.ALREADY_MET
    assert result.required_reduction == 0.0
    assert result.projected_cost <= result.current_cost


def test_goal_exactly_achievable_at_boundary(pricing):
    # expensive_model_usage detects exactly $0.094 avoidable; setting the
    # target to current - avoidable makes required_reduction == detected
    # avoidable exactly, which must count as achievable (>=), not at-risk.
    records, analysis = _load("expensive_model_usage", pricing)
    current = analysis["total_cost"]
    result = evaluate_goal(records, analysis, pricing, max_cost=current - 0.094)
    assert result.required_reduction == pytest.approx(0.094, abs=1e-6)
    assert result.detected_avoidable_cost == pytest.approx(0.094, abs=1e-6)
    assert result.status == GoalStatus.LIKELY_ACHIEVABLE


def test_goal_likely_achievable(pricing):
    records, analysis = _load("goal_achievable", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.05)
    assert result.status == GoalStatus.LIKELY_ACHIEVABLE
    assert result.detected_avoidable_cost >= result.required_reduction


def test_goal_at_risk(pricing):
    records, analysis = _load("goal_not_achievable", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.005)
    assert result.status == GoalStatus.AT_RISK
    assert result.detected_avoidable_cost < result.required_reduction


def test_at_risk_when_no_leaks_detected(pricing):
    records, analysis = _load("normal_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.01)
    assert result.findings == []
    assert result.detected_avoidable_cost == 0.0
    assert result.status == GoalStatus.AT_RISK


def test_zero_cost_input(pricing):
    records = [
        {
            "model": "claude-sonnet-5",
            "endpoint": "/v1/chat",
            "session_id": "sess_1",
            "tokens_in": "0",
            "tokens_out": "0",
            "cost": "0.0",
        }
    ]
    analysis = analyze(records)
    result = evaluate_goal(records, analysis, pricing, max_cost=1.0)
    assert result.current_cost == 0.0
    assert result.detected_avoidable_cost == 0.0
    assert result.projected_cost == 0.0
    assert result.status == GoalStatus.ALREADY_MET


def test_missing_records_is_insufficient_evidence(pricing):
    result = evaluate_goal([], {}, pricing, max_cost=1.0)
    assert result.status == GoalStatus.INSUFFICIENT_EVIDENCE
    assert result.findings == []


def test_missing_optional_analysis_fields(pricing):
    records, _ = _load("normal_usage", pricing)
    # analysis dict missing "estimated_models" and other optional keys
    result = evaluate_goal(records, {"total_cost": 0.03666}, pricing, max_cost=0.01)
    assert result.current_cost == pytest.approx(0.03666)


def test_context_bloat_detector(pricing):
    records, analysis = _load("context_heavy_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.01)
    types = [f.type for f in result.findings]
    assert types == ["context_bloat"]
    finding = result.findings[0]
    assert finding.estimated_avoidable_tokens == 8000
    assert finding.estimated_avoidable_cost == pytest.approx(0.024)
    assert finding.evidence["affected_requests"] == 2


def test_repeated_requests_detector(pricing):
    records, analysis = _load("repeated_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.001)
    types = [f.type for f in result.findings]
    assert types == ["repeated_requests"]
    finding = result.findings[0]
    assert finding.evidence["repeated_calls"] == 3
    assert finding.evidence["sessions_with_repetition"] == 1


def test_expensive_model_concentration_detector(pricing):
    records, analysis = _load("expensive_model_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.01)
    finding = next(f for f in result.findings if f.type == "expensive_model_concentration")
    assert finding.evidence["expensive_model"] == "gpt-5.5"
    assert finding.evidence["cheaper_model_available"] == "gpt-5-mini"
    assert finding.estimated_avoidable_cost == pytest.approx(0.094)


def test_expensive_model_concentration_skips_when_all_unknown(pricing):
    # Two unknown models share the same fallback rate: no real cheaper
    # alternative exists, so no savings should be fabricated.
    records = []
    for i in range(5):
        records.append(
            {
                "model": "acme-llm-a",
                "endpoint": "/v1/chat",
                "session_id": f"sess_{i}",
                "tokens_in": "3000",
                "tokens_out": "300",
                "cost": "0.06",
            }
        )
    records.append(
        {
            "model": "acme-llm-b",
            "endpoint": "/v1/chat",
            "session_id": "sess_other",
            "tokens_in": "500",
            "tokens_out": "50",
            "cost": "0.0055",
        }
    )
    analysis = analyze(records)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.01)
    assert not any(f.type == "expensive_model_concentration" for f in result.findings)


def test_expensive_model_concentration_uses_known_alternative_only(pricing):
    # Dominant model is unknown (fallback-priced); a known, cheaper model is
    # also present and should still be usable as the comparison point.
    records = []
    for i in range(5):
        records.append(
            {
                "model": "acme-llm",
                "endpoint": "/v1/chat",
                "session_id": f"sess_{i}",
                "tokens_in": "3000",
                "tokens_out": "300",
                "cost": "0.06",  # well above what any real known model would cost here
            }
        )
    records.append(
        {
            "model": "gpt-5-mini",
            "endpoint": "/v1/chat",
            "session_id": "sess_cheap",
            "tokens_in": "500",
            "tokens_out": "50",
            "cost": "0.000225",
        }
    )
    analysis = analyze(records)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.01)
    finding = next(f for f in result.findings if f.type == "expensive_model_concentration")
    assert finding.evidence["cheaper_model_available"] == "gpt-5-mini"


def test_unknown_model_flagged_in_notes(pricing):
    records = [
        {
            "model": "totally-unknown-model",
            "endpoint": "/v1/chat",
            "session_id": "sess_1",
            "tokens_in": "1000",
            "tokens_out": "500",
        }
    ]
    records = load_csv_from_records(records, pricing)
    analysis = analyze(records)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.0001)
    assert any("fallback estimate" in note for note in result.notes)


def load_csv_from_records(rows, pricing):
    # Mirror load_csv's cost-computation step for hand-built record dicts.
    from tokenleak.pricing import get_cost

    out = []
    for row in rows:
        row = dict(row)
        tokens_in = int(row.get("tokens_in", 0) or 0)
        tokens_out = int(row.get("tokens_out", 0) or 0)
        cost, estimated = get_cost(row.get("model", "unknown"), tokens_in, tokens_out, pricing)
        row["cost"] = str(cost)
        row["_cost_estimated"] = estimated
        out.append(row)
    return out


def test_no_double_counting_across_overlapping_findings(pricing):
    records, analysis = _load("goal_achievable", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.001)
    naive_sum = sum(f.estimated_avoidable_cost for f in result.findings)
    # The dataset has overlapping context-bloat/model-concentration/repeated
    # findings; the deduped total must never exceed the naive sum, and must
    # never exceed the actual spend.
    assert result.detected_avoidable_cost <= naive_sum + 1e-9
    assert result.detected_avoidable_cost <= result.current_cost
    assert result.projected_cost >= 0.0


@pytest.mark.parametrize(
    "fixture",
    [
        "normal_usage",
        "expensive_model_usage",
        "context_heavy_usage",
        "repeated_usage",
        "goal_achievable",
        "goal_not_achievable",
    ],
)
def test_savings_never_exceed_current_cost(pricing, fixture):
    records, analysis = _load(fixture, pricing)
    result = evaluate_goal(records, analysis, pricing, target_reduction_pct=90)
    assert result.detected_avoidable_cost <= result.current_cost
    assert result.projected_cost >= 0.0
    for finding in result.findings:
        assert finding.estimated_avoidable_cost <= result.current_cost


def test_target_reduction_percent(pricing):
    records, analysis = _load("expensive_model_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, target_reduction_pct=25)
    assert result.target_cost == pytest.approx(analysis["total_cost"] * 0.75)
    assert result.required_reduction_pct == pytest.approx(25.0)


def test_monthly_budget_treated_as_absolute_ceiling(pricing):
    records, analysis = _load("normal_usage", pricing)
    result = evaluate_goal(records, analysis, pricing, monthly_budget=0.02)
    assert result.target_cost == 0.02


def test_max_cost_takes_precedence_over_other_targets(pricing):
    records, analysis = _load("normal_usage", pricing)
    result = evaluate_goal(
        records, analysis, pricing, max_cost=0.02, monthly_budget=999.0, target_reduction_pct=1.0
    )
    assert result.target_cost == 0.02


def test_to_dict_is_json_serializable(pricing):
    import json

    records, analysis = _load("goal_achievable", pricing)
    result = evaluate_goal(records, analysis, pricing, max_cost=0.05)
    json.dumps(result.to_dict())  # must not raise
