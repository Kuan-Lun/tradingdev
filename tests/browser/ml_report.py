"""Explicit offline browser suite. Run with pytest -qs tests/browser/ml_report.py."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import psutil
import pytest
from tooling.presentations import _toolchain
from tooling.process_guard import (
    ProcessCleanupError,
    process_workspace,
    report_cleanup_failure,
    run_captured,
)

from tradingdev.adapters.presentation.html import json_text
from tradingdev.adapters.storage.filesystem import WorkspacePaths
from tradingdev.app.report_service import ReportService
from tradingdev.domain.ml.leaderboard import (
    EvaluationContext,
    LeaderboardEntry,
    ProducerSource,
)
from tradingdev.domain.ml.registry import LeaderboardStore

_ROOT = Path(__file__).resolve().parents[2]


def _render(root: Path) -> str:
    workspace = WorkspacePaths(root / "data")
    board = LeaderboardStore(workspace.ml_leaderboard)
    first = LeaderboardEntry(
        entry_id="model-a",
        label="模型甲",
        context=EvaluationContext(
            "BTC/USDT", "1h", "2025-01-01", "2025-03-01", 1, window=20
        ),
        producer_source=ProducerSource.BACKEND_MODEL,
        metrics={"ic_mean": 0.1234567890123456, "beta": 0.0},
        n_observations=240,
        model_id="model",
        dataset_id="evaluation",
        parameters={"候選編號": 9007199254740993},
    )
    board.record(first)
    board.record(
        replace(
            first,
            entry_id="array-b",
            label="陣列乙",
            producer_source=ProducerSource.CALLER_ARRAY,
            metrics={"ic_mean": None},
        )
    )
    result = ReportService(workspace=workspace).generate_report(
        ml_entry_ids=["model-a", "array-b"]
    )
    assert result["success"], result
    html = Path(result["path"])
    manifest = json.loads(html.with_name("manifest.json").read_bytes())
    assert manifest["sections"] == ["ml"]
    expected = json_text(manifest["ml"]).encode("utf-8")
    assert "候選編號".encode() in expected and b"9007199254740993" in expected
    (root / "expected.json").write_bytes(expected)
    return html.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("case", "script", "reason"),
    [
        ("published", "", ""),
        ("script", "<script>throw Error('bad handler')</script>", "bad handler"),
        ("resource", '<img src="https://example.invalid/missing">', "resource"),
        ("precision", "", "Download bytes differ"),
        ("timeout", "<script>while(true){}</script>", "timeout"),
    ],
)
def test_offline_ml_report(case: str, script: str, reason: str) -> None:
    """Faults apply to an isolated HTML copy, never the published artifact."""
    if shutil.which("node") is None:
        pytest.fail(
            "Install Node.js and run scripts/presentations.sh setup followed "
            "by node tooling/report_browser.mjs setup"
        )
    _toolchain(_ROOT)
    try:
        _exercise(case, script, reason)
    except ProcessCleanupError as error:
        pytest.exit(
            "Browser cleanup unverified", returncode=report_cleanup_failure(error)
        )


def _exercise(case: str, script: str, reason: str) -> None:
    with process_workspace(prefix="ml-browser-", label="ML report browser") as root:
        html = _render(root)
        if case == "precision":
            html, replacements = re.subn(
                r"data-ml-download data-json='[^']+'",
                "data-ml-download data-json='AA=='",
                html,
            )
            assert replacements == 1
        (root / "report.html").write_text(html + script, encoding="utf-8")
        command = ["node", "tooling/report_browser.mjs", "check", str(root)]
        output = os.environ.get("TRADINGDEV_REPORT_DIAGNOSTICS")
        diagnostics = Path(output).resolve() if output and case == "published" else None
        if diagnostics is not None:
            diagnostics.mkdir(parents=True, exist_ok=False)
            command.append(str(diagnostics))
        env = {**os.environ, **dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(root))}
        try:
            result = run_captured(
                command, cwd=_ROOT, env=env, timeout=6 if case == "timeout" else 45
            )
        except subprocess.TimeoutExpired as exc:
            print(case, exc, flush=True)
            if diagnostics is not None:
                (diagnostics / "browser.log").write_bytes(
                    (exc.output or b"") + (exc.stderr or b"") + str(exc).encode()
                )
            if case != "timeout":
                raise
        else:
            if diagnostics is not None:
                (diagnostics / "browser.log").write_text(
                    result.stdout + result.stderr, encoding="utf-8"
                )
            print(case, result.stdout, flush=True)
            if case == "timeout":
                pytest.fail("Browser was expected to time out")
            if reason:
                assert result.returncode != 0 and reason in result.stderr, result.stderr
            else:
                assert result.returncode == 0, result.stderr
                assert "Verified ML navigation" in result.stdout
        pid = int((root / "browser.pid").read_text())
        if psutil.pid_exists(pid):
            raise ProcessCleanupError(f"Browser PID {pid} is still present")
    assert not root.exists()


def test_missing_browser_requires_explicit_setup() -> None:
    with process_workspace(prefix="ml-runtime-", label="Browser preflight") as root:
        result = run_captured(
            ["node", "tooling/report_browser.mjs", "path"],
            cwd=_ROOT,
            env={**os.environ, "TRADINGDEV_REPORT_BROWSER_CACHE": str(root)},
            timeout=15,
        )
        assert result.returncode != 0
        assert "node tooling/report_browser.mjs setup" in result.stderr
        assert not any(root.iterdir())
