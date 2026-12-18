"""The offline table and its downloadable data share the safely embedded audit."""

from __future__ import annotations

import html
import json
import math
from typing import Any

from tradingdev.adapters.reporting.paired import render_paired_comparison_html


def test_full_paired_evidence_is_readable_as_data_with_script_disabled() -> None:
    note = "<aside>待確認 & 已保存</aside>"
    payload: dict[str, Any] = {
        "algorithm_version": "v1",
        "mode": "descriptive",
        "claim_scope": "in_sample_or_unknown",
        "statistic": "mean",
        "difference_direction": "a_minus_b",
        "alignment": {
            "original_lengths": {"a": 3, "b": 2},
            "overlap": 2,
            "valid_observations": 2,
            "common_period": ["2024-01-02", "2024-01-03"],
            "excluded_counts": {"not_in_b:b": 1},
            "cadence": "daily",
            "cadence_complete": False,
        },
        "sources": [{"label": note, "source_hash": "saved-a"}, {"label": "B"}],
        "limitations": [note],
        "audit": {
            "valid_mask": [True, True],
            "excluded": [
                {"timestamp": "2024-01-01", "absent_from": "b", "reason": "not_in_b"}
            ],
            "paired_observations": [
                {
                    "timestamp": "2024-01-02T00:00:00.000000001+00:00",
                    "a": 0.12345678901234568,
                    "b": -0.0,
                    "difference": 0.12345678901234568,
                },
                {
                    "timestamp": "2024-01-03T00:00:00+00:00",
                    "a": 1.0000000000000001e18,
                    "b": 0.0,
                    "difference": 1.0000000000000001e18,
                },
            ],
        },
    }
    document = render_paired_comparison_html(payload)
    evidence = document.split('<pre id="paired-analysis">', 1)[1].split("</pre>")[0]
    before, remainder = evidence.split('<span id="paired-observation-data">')
    rows_text, after = remainder.split("</span>")
    assert json.loads(html.unescape(before + rows_text + after)) == payload
    exported = json.loads(html.unescape(rows_text))
    assert exported == payload["audit"]["paired_observations"]
    assert math.copysign(1, exported[0]["b"]) < 0
    assert type(exported[1]["a"]) is float
    assert note not in document
    assert "&lt;aside&gt;待確認 &amp; 已保存&lt;/aside&gt;" in document
    assert "<noscript>" in document
