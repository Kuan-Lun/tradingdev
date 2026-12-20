"""Offline paired analysis with an inspectable, exportable observation table."""

from __future__ import annotations

import html
from decimal import Decimal
from typing import Any

from tradingdev.adapters.presentation.html import (
    escape,
    json_text,
    pairs_html,
    render_html_document,
)

_STYLE = """
main {overflow-wrap:anywhere}
#paired-observations th:not(:first-child), #paired-observations td:not(:first-child) {
    text-align:right; font-variant-numeric:tabular-nums
}
#paired-observations th button {font:inherit;font-weight:600;border:0;background:none}
th[aria-sort=ascending] button::after {content:" ↑"}
th[aria-sort=descending] button::after {content:" ↓"}
[hidden]{display:none!important}
"""

_OBSERVATIONS = """
<section id="paired-observations" aria-labelledby="paired-title">
<h2 id="paired-title">逐筆配對明細</h2>
<p>每列為一個共同有效的 UTC 時間點。數值以完整精度呈現，差額為 A 減 B。</p>
<noscript>啟用 JavaScript 即可操作表格。完整分析 JSON 可直接展開閱讀。</noscript>
<div id="paired-interactive" hidden>
<div class="controls">
<label>UTC 日期 <input id="paired-date" type="date"></label>
<button type="button" id="paired-clear">顯示全部日期</button>
<button type="button" id="paired-export">匯出全部配對明細（JSON）</button>
</div>
<div class="scroll"><table aria-labelledby="paired-title"><thead><tr>
<th scope="col"><button type="button" data-sort="timestamp">UTC 時間</button></th>
<th scope="col"><button type="button" data-sort="a">A</button></th>
<th scope="col"><button type="button" data-sort="b">B</button></th>
<th scope="col"><button type="button" data-sort="difference">差額（A − B）</button></th>
</tr></thead><tbody id="paired-rows"></tbody></table></div>
<div class="controls">
<button type="button" id="paired-previous">上一頁</button>
<button type="button" id="paired-next">下一頁</button>
<span id="paired-status" role="status"></span>
</div></div></section>
"""

_SCRIPT = """
'use strict';
(() => {
    const savedRows = document.getElementById('paired-observation-data').textContent;
    const original = JSON.parse(savedRows);
    const date = document.getElementById('paired-date');
    const tableBody = document.getElementById('paired-rows');
    const headers = document.querySelectorAll('#paired-observations [data-sort]');
    const previous = document.getElementById('paired-previous');
    const next = document.getElementById('paired-next');
    const status = document.getElementById('paired-status');
    const pageSize = 50;
    let sortKey = 'timestamp';
    let ascending = true;
    let selected = original;
    let page = 0;

    function asText(value) {
        if (Object.is(value, -0)) return '-0.0';
        if (Number.isInteger(value) && !Number.isSafeInteger(value)) {
            return value.toExponential();
        }
        return String(value);
    }

    function showPage() {
        const start = page * pageSize;
        const end = Math.min(start + pageSize, selected.length);
        const fragment = document.createDocumentFragment();
        for (const item of selected.slice(start, end)) {
            const tr = document.createElement('tr');
            for (const key of ['timestamp', 'a', 'b', 'difference']) {
                const cell = tr.insertCell();
                cell.textContent = item[key] === null
                    ? '差額超出數值範圍' : asText(item[key]);
            }
            fragment.append(tr);
        }
        tableBody.replaceChildren(fragment);
        previous.disabled = page === 0;
        next.disabled = end === selected.length;
        const count = `全部 ${original.length} 筆`;
        status.textContent = selected.length
            ? `第 ${start + 1}–${end} 筆，共 ${selected.length} 筆（${count}）`
            : `沒有符合日期的配對資料（${count}）`;
    }

    function selectRows() {
        const day = date.value;
        selected = original.filter(row => !day || row.timestamp.startsWith(day + 'T'));
        if (sortKey === 'timestamp') {
            // Keep exact UTC order even when timestamps differ below a millisecond.
            if (!ascending) selected.reverse();
        } else {
            selected.sort((left, right) => {
                const a = left[sortKey], b = right[sortKey];
                if (a === b) return 0;
                if (a === null) return 1;
                if (b === null) return -1;
                return ascending ? a - b : b - a;
            });
        }
        for (const button of headers) {
            const th = button.closest('th');
            if (button.dataset.sort === sortKey) {
                th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
            } else {
                th.removeAttribute('aria-sort');
            }
        }
        page = 0;
        showPage();
    }

    for (const button of headers) {
        button.addEventListener('click', () => {
            const key = button.dataset.sort;
            ascending = key === sortKey ? !ascending : key === 'timestamp';
            sortKey = key;
            selectRows();
        });
    }
    date.addEventListener('input', selectRows);
    document.getElementById('paired-clear').addEventListener('click', () => {
        date.value = '';
        selectRows();
    });
    previous.addEventListener('click', () => { page -= 1; showPage(); });
    next.addEventListener('click', () => { page += 1; showPage(); });
    document.getElementById('paired-export').addEventListener('click', () => {
        const blob = new Blob([savedRows], {type: 'application/json'});
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = 'paired-observations.json';
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    selectRows();
    document.getElementById('paired-interactive').hidden = false;
})();
"""


def _evidence_html(payload: dict[str, Any]) -> str:
    """Mark the original JSON array for direct export inside the complete evidence."""

    def encoded(value: object) -> str:
        return html.escape(json_text(value), quote=False)

    def object_with_child(mapping: dict[str, Any], key: str, child_html: str) -> str:
        fields = (
            f"  {encoded(name)}: {child_html if name == key else encoded(value)}"
            for name, value in sorted(mapping.items())
        )
        return "{\n" + ",\n".join(fields) + "\n}"

    audit = payload.get("audit")
    if not audit or "paired_observations" not in audit:
        return encoded(payload)
    observations = encoded(audit["paired_observations"])
    marked = f'<span id="paired-observation-data">{observations}</span>'
    return object_with_child(
        payload, "audit", object_with_child(audit, "paired_observations", marked)
    )


def render_paired_comparison_html(payload: dict[str, Any]) -> str:
    """Render the saved analysis; read table rows from its embedded audit."""
    summary = {
        "演算法版本": payload["algorithm_version"],
        "模式": payload["mode"],
        "資格範圍": payload["claim_scope"],
        "統計量 / 方向": f"{payload['statistic']} / {payload['difference_direction']}",
    }
    if result := payload.get("result"):
        confidence = Decimal(str(result["confidence"]))
        summary.update(
            {
                "A 平均值": result["estimate_a"],
                "B 平均值": result["estimate_b"],
                "估計差額（A − B）": result["estimate"],
                f"{confidence:%} 區間": f"{result['lower']} … {result['upper']}",
                "p 值": f"{result['p_value']} ({result['p_value_interpretation']})",
                "confidence / reps / valid_reps": (
                    "{confidence} / {reps} / {valid_reps}".format(**result)
                ),
                "seed / block size": f"{result['seed']} / {result['block_size']}",
                "相關性": result["correlation"],
            }
        )
    alignment = payload["alignment"]
    counts = {
        "原始長度": alignment["original_lengths"],
        "共同時間 / 有效觀察": (
            "未計算"
            if alignment["overlap"] is None
            else f"{alignment['overlap']} / {alignment['valid_observations']}"
        ),
        "共同期間": alignment["common_period"],
        "排除原因與筆數": alignment["excluded_counts"],
        "日曆 / 完整性": f"{alignment['cadence']} / {alignment['cadence_complete']}",
    }
    sources = "".join(
        f"<h3>{side} · {escape(source['label'])}</h3>"
        + pairs_html({key: value for key, value in source.items() if key != "label"})
        for side, source in zip(("A", "B"), payload["sources"], strict=False)
    )
    limits = "".join(f"<li>{escape(item)}</li>" for item in payload["limitations"])
    interactive = "paired_observations" in (payload.get("audit") or {})
    evidence = _evidence_html(payload)
    body = (
        "<header><h1>TradingDev 配對比較</h1>"
        "<p>使用兩側保存的序列，依共同有效的 UTC 時間點比較。</p></header>"
        f"<section><h2>結果</h2>{pairs_html(summary)}</section>"
        f"<section><h2>對齊與排除</h2>{pairs_html(counts)}</section>"
        + (_OBSERVATIONS if interactive else "")
        + f"<section><h2>來源身分</h2>{sources}</section>"
        f"<section><h2>限制</h2><ul>{limits}</ul></section>"
        "<section><details><summary>完整分析 JSON（含完整對齊證據）</summary>"
        f'<pre id="paired-analysis">{evidence}</pre></details></section>'
    )
    return render_html_document(
        title="TradingDev 配對比較",
        body=body,
        style=_STYLE,
        script=_SCRIPT if interactive else "",
    )
