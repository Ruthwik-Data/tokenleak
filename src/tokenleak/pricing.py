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


def get_cost(model: str, tokens_in: int, tokens_out: int, pricing: dict) -> tuple[float, bool]:
    """Return (cost_usd, is_estimated). Rates are per 1M tokens.

    Model keys are prefix-matched (``key in model``), longest key first so a
    specific version (``gpt-5.5``) is never shadowed by a shorter prefix
    (``gpt-5``). Falls back to the ``fallback`` rate and flags ``is_estimated``
    when no key matches.
    """
    model_lower = (model or "").lower()
    for key in sorted(pricing["models"], key=len, reverse=True):
        if key in model_lower:
            rates = pricing["models"][key]
            cost = (tokens_in * rates["input"] + tokens_out * rates["output"]) / 1_000_000
            return cost, False
    fb = pricing["fallback"]
    cost = (tokens_in * fb["input"] + tokens_out * fb["output"]) / 1_000_000
    return cost, True
