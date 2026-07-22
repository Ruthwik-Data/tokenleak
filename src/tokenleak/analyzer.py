import csv
from collections import defaultdict

from tokenleak.pricing import get_cost, load_pricing


def validate_csv_columns(headers: list[str]) -> list[str]:
    """Validate CSV has required columns. Returns missing columns or empty list if valid."""
    headers_lower = [h.lower() for h in headers]

    # Check required fields
    required = {
        "model": ["model"],
        "endpoint": ["endpoint"],
        "tokens_in": ["tokens_in", "prompt_tokens", "input_tokens"],
        "tokens_out": ["tokens_out", "completion_tokens", "output_tokens"],
        "session": ["session_id", "trace_id", "request_id"],
    }

    missing = []
    for field, aliases in required.items():
        if not any(alias.lower() in headers_lower for alias in aliases):
            missing.append(field)

    return missing


def normalize_columns(record: dict) -> dict:
    """Normalize column names to internal format.

    A real ``session_id`` always wins; ``trace_id``/``request_id`` only fill
    ``session_id`` when no explicit session column is present. (Otherwise a
    per-row trace id would clobber the session and defeat loop detection.)
    """
    normalized = {}
    trace_fallback = None
    for key, value in record.items():
        key_lower = key.lower()

        # Map alternative column names
        if key_lower in ("prompt_tokens", "input_tokens"):
            normalized["tokens_in"] = value
        elif key_lower in ("completion_tokens", "output_tokens"):
            normalized["tokens_out"] = value
        elif key_lower in ("trace_id", "request_id"):
            trace_fallback = value
        elif key_lower in ("cost_usd", "cost"):
            normalized["cost"] = value
        else:
            normalized[key] = value

    if not normalized.get("session_id") and trace_fallback is not None:
        normalized["session_id"] = trace_fallback

    return normalized


def load_csv(filepath: str, pricing: dict | None = None) -> list[dict]:
    """Load CSV file and return list of records. Validates required columns."""
    if pricing is None:
        pricing = load_pricing()
    records = []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)

        # Validate headers
        if not reader.fieldnames:
            raise ValueError("CSV file is empty")

        missing = validate_csv_columns(reader.fieldnames)
        if missing:
            raise ValueError(
                "Missing required columns: model, endpoint, "
                "prompt_tokens/tokens_in, completion_tokens/tokens_out, "
                "session_id/trace_id"
            )

        for row in reader:
            # Normalize column names
            row = normalize_columns(row)

            # Ensure session_id exists
            if "session_id" not in row or not row.get("session_id"):
                raise ValueError("session_id or trace_id is required for every row")

            # Ensure cost exists
            if "cost" not in row or not row.get("cost"):
                tokens_in = int(row.get("tokens_in", 0) or 0)
                tokens_out = int(row.get("tokens_out", 0) or 0)
                model = row.get("model", "unknown")
                cost, estimated = get_cost(model, tokens_in, tokens_out, pricing)
                row["cost"] = str(cost)
                row["_cost_estimated"] = estimated
            else:
                row["cost"] = str(float(row["cost"]))
                row["_cost_estimated"] = False

            records.append(row)
    return records


def analyze(records: list[dict]) -> dict:
    """Analyze records and return metrics."""
    if not records:
        return {}

    total_cost = sum(float(r.get("cost", 0)) for r in records)
    total_tokens_in = sum(int(r.get("tokens_in", 0) or 0) for r in records)
    total_tokens_out = sum(int(r.get("tokens_out", 0) or 0) for r in records)

    # Group by model
    by_model = defaultdict(float)
    by_endpoint = defaultdict(float)
    by_session = defaultdict(float)
    loop_suspects = defaultdict(int)
    estimated_models = set()

    for record in records:
        cost = float(record.get("cost", 0))
        model = record.get("model", "unknown")
        endpoint = record.get("endpoint", "unknown")
        session_id = record.get("session_id", "unknown")
        tokens_in = int(record.get("tokens_in", 0) or 0)
        tokens_out = int(record.get("tokens_out", 0) or 0)

        by_model[model] += cost
        by_endpoint[endpoint] += cost
        by_session[session_id] += cost

        if record.get("_cost_estimated"):
            estimated_models.add(model)

        # Detect loops: same session, small output (agent looping)
        if tokens_out < 100 and tokens_in > 500:
            loop_suspects[session_id] += 1

    return {
        "total_cost": total_cost,
        "total_tokens_in": total_tokens_in,
        "total_tokens_out": total_tokens_out,
        "record_count": len(records),
        "by_model": dict(sorted(by_model.items(), key=lambda x: x[1], reverse=True)[:10]),
        "by_endpoint": dict(sorted(by_endpoint.items(), key=lambda x: x[1], reverse=True)[:10]),
        "by_session": dict(sorted(by_session.items(), key=lambda x: x[1], reverse=True)[:10]),
        "loop_suspects": dict(sorted(loop_suspects.items(), key=lambda x: x[1], reverse=True)[:5]),
        "estimated_models": sorted(estimated_models),
    }


def compare(current: dict, previous: dict) -> dict:
    """Compare two analysis results."""
    if not previous:
        return {}

    prev_cost = previous.get("total_cost", 0)
    curr_cost = current.get("total_cost", 0)
    spike = curr_cost - prev_cost
    spike_pct = (spike / prev_cost * 100) if prev_cost > 0 else 0

    return {
        "cost_delta": spike,
        "cost_delta_pct": spike_pct,
        "prev_cost": prev_cost,
        "curr_cost": curr_cost,
    }


def get_recommendations(current: dict) -> list[str]:
    """Generate simple recommendations."""
    recs = []
    total_cost = current.get("total_cost", 0)
    tokens_out = current.get("total_tokens_out", 0)

    # Check for expensive models
    by_model = current.get("by_model", {})
    if by_model:
        top_model = list(by_model.items())[0]
        if "gpt-4" in top_model[0].lower() and total_cost > 10:
            recs.append("Consider switching from GPT-4 to GPT-3.5-turbo for cost savings")

    # Check for high output tokens
    if tokens_out > 100000 and total_cost > 1:
        recs.append("High output tokens detected. Check for verbose or looping responses")

    # Check for loop suspects
    loops = current.get("loop_suspects", {})
    if loops:
        recs.append(f"Possible agent loops detected in {len(loops)} session(s). Check control flow.")

    if total_cost > 50:
        recs.append("Cost is high. Review top endpoints and sessions for optimization")

    return recs if recs else ["No major issues detected"]


def detect_csv_format(headers: list[str]) -> str:
    """Detect CSV format type. Returns 'native', 'openai', 'generic', or 'unknown'."""
    headers_lower = [h.lower() for h in headers]

    # Check for TokenLeak native format
    if all(h in headers_lower for h in ["model", "endpoint", "session_id"]):
        return "native"

    # Check for OpenAI-style (timestamp, model, input_tokens, output_tokens, cost_usd)
    if any(h in headers_lower for h in ["input_tokens", "output_tokens"]):
        return "openai"

    # Check for generic app logs (timestamp, model, route, user, session, prompt_tokens)
    if any(h in headers_lower for h in ["route", "prompt_tokens", "completion_tokens"]):
        return "generic"

    return "unknown"


def normalize_csv(input_path: str, output_path: str) -> None:
    """Normalize any CSV format to TokenLeak native format."""
    records = []
    format_type = None

    with open(input_path, "r") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames
        format_type = detect_csv_format(headers)

        for i, row in enumerate(reader):
            normalized = {}

            # Common fields
            normalized["timestamp"] = row.get("timestamp", "")
            normalized["provider"] = row.get("provider", "openai")
            normalized["model"] = row.get("model", "unknown")
            normalized["user_id"] = row.get("user_id", row.get("user", ""))
            normalized["status"] = row.get("status", "success")

            # Format-specific mappings
            if format_type == "native":
                # Already in correct format, just copy
                normalized.update(normalize_columns(row))
            elif format_type == "openai":
                # OpenAI: timestamp, model, input_tokens, output_tokens, num_requests, cost_usd
                normalized["endpoint"] = "/v1/chat/completions"
                normalized["session_id"] = f"sess_{i}"
                normalized["trace_id"] = row.get("trace_id", f"trace_{i}")
                normalized["tokens_in"] = int(row.get("input_tokens", 0) or 0)
                normalized["tokens_out"] = int(row.get("output_tokens", 0) or 0)
                normalized["cost"] = row.get("cost_usd", row.get("cost", ""))
                normalized["latency_ms"] = row.get("latency_ms", "")
            elif format_type == "generic":
                # Generic: timestamp, model, route, user, session, prompt_tokens, completion_tokens
                normalized["endpoint"] = row.get("route", "/v1/chat/completions")
                normalized["session_id"] = row.get("session", f"sess_{i}")
                normalized["trace_id"] = row.get("trace_id", f"trace_{i}")
                normalized["tokens_in"] = int(row.get("prompt_tokens", 0) or 0)
                normalized["tokens_out"] = int(row.get("completion_tokens", 0) or 0)
                normalized["cost"] = row.get("cost_usd", row.get("cost", ""))
                normalized["latency_ms"] = row.get("latency_ms", "")
            else:
                raise ValueError(f"Unknown CSV format. Could not detect format from headers: {headers}")

            records.append(normalized)

    # Write normalized CSV
    if records:
        fieldnames = [
            "timestamp",
            "provider",
            "model",
            "endpoint",
            "user_id",
            "session_id",
            "trace_id",
            "tokens_in",
            "tokens_out",
            "cost",
            "latency_ms",
            "status",
        ]
        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
