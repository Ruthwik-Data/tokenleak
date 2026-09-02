import json
from importlib import resources


def load_pricing(path: str | None = None) -> dict:
    """Load bundled pricing; if path given, deep-merge its models over the defaults."""
    with resources.files("tokenleak.data").joinpath("pricing.json").open("r") as f:
        pricing = json.load(f)

    if path:
        try:
            with open(path, "r") as f:
                user = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            raise ValueError(f"Could not read pricing file '{path}': {e}")
        pricing.setdefault("models", {}).update(user.get("models", {}))
        if "fallback" in user:
            pricing["fallback"] = user["fallback"]

    return pricing


def model_rate(model: str, pricing: dict) -> dict:
    """Per-1M input/output rate dict for ``model``.

    Model keys are prefix-matched (``key in model``), longest key first so a
    specific version (``gpt-5.5``) is never shadowed by a shorter prefix
    (``gpt-5``). Falls back to ``pricing["fallback"]`` when no key matches.
    """
    model_lower = (model or "").lower()
    for key in sorted(pricing["models"], key=len, reverse=True):
        if key in model_lower:
            return pricing["models"][key]
    return pricing["fallback"]


def is_known_model(model: str, pricing: dict) -> bool:
    """True if ``model`` matches a real pricing-table entry (not the fallback)."""
    model_lower = (model or "").lower()
    return any(key in model_lower for key in pricing["models"])


def get_cost(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> tuple[float, bool]:
    """Return (cost_usd, is_estimated). Rates are per 1M tokens; is_estimated is
    True when ``model`` fell back to ``pricing["fallback"]`` rather than a real
    pricing-table entry."""
    rate = model_rate(model, pricing)
    cost = (tokens_in * rate["input"] + tokens_out * rate["output"]) / 1_000_000
    return cost, not is_known_model(model, pricing)
