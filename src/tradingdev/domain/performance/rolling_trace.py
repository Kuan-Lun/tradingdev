"""One storable form of the rolling provenance a strategy declares.

The performance metadata and the saved trade cases must describe the same
record: the cases bind a digest of the trace, so the trace they name has to be
the trace that was actually saved. Datetimes are written as ISO-8601, which is
storable and still parses as a window bound.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

from pydantic import JsonValue, TypeAdapter

from tradingdev.shared.utils.json_values import normalize_json_object

_TRACE_JSON = TypeAdapter(dict[str, JsonValue])


def storable_trace(trace: Any) -> tuple[dict[str, JsonValue] | None, str | None]:
    """Return the trace as it will be saved, and the digest of that saved form.

    A trace that is not a mapping, or that still cannot be stored after date
    normalization, returns ``(None, None)``: callers must not claim provenance
    they cannot show.
    """
    if trace is None:
        return None, None
    try:
        prepared = _iso_ready(trace)
        if not isinstance(prepared, dict):
            return None, None
        normalized = normalize_json_object(prepared)
        payload = json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode(
            "utf-8"
        )
        # Check integer and nesting limits at the deepest publication site.
        # Fold summaries embed each test scope's metadata a second time.
        summary = {"fold_metadata": {"test": {"rolling_trace": normalized}}}
        scopes = {"test_summary": {"metadata": summary}}
        _TRACE_JSON.validate_json(
            json.dumps({"performance": {"scopes": scopes}}, ensure_ascii=False),
            strict=True,
        )
    except TypeError, ValueError, RecursionError:
        return None, None
    return normalized, hashlib.sha256(payload).hexdigest()


def _iso_ready(value: Any) -> Any:
    """Copy the trace with dates as ISO-8601 strings, leaving everything else."""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, dict):
        return {key: _iso_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_iso_ready(item) for item in value]
    return value
