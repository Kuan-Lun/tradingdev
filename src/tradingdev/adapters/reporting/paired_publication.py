"""Publish fixed, independently verifiable files for a saved paired analysis."""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any

import pandas as pd

from tradingdev.adapters.reporting.paired import render_paired_comparison_html

if TYPE_CHECKING:
    from tradingdev.adapters.storage.filesystem import WorkspacePaths
    from tradingdev.adapters.storage.sqlite import SQLiteStore
    from tradingdev.domain.statistics.alignment import MaskedPairAlignment


@dataclass(frozen=True)
class _PublicationFile:
    path: Path
    content: bytes
    sha256: str
    artifact_id: str
    artifact_type: str
    metadata: dict[str, str]

    @classmethod
    def prepare(
        cls,
        directory: Path,
        document: str,
        *,
        media_type: str,
        artifact_type: str,
        prefix: str,
        suffix: str,
        metadata: dict[str, str],
    ) -> _PublicationFile:
        content = document.encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        return cls(
            path=directory / f"{digest[:16]}{suffix}",
            content=content,
            sha256=digest,
            artifact_id=f"{prefix}:{digest[:16]}",
            artifact_type=artifact_type,
            metadata=metadata | {"media_type": media_type},
        )

    def check_file(self) -> None:
        if self.path.is_symlink() or (
            self.path.exists()
            and (not self.path.is_file() or self.path.read_bytes() != self.content)
        ):
            raise ValueError("existing comparison artifact differs")

    def check_registration(self, store: SQLiteStore) -> None:
        record = store.get_artifact(self.artifact_id)
        if record is not None and (
            record["run_id"] is not None
            or record["artifact_type"] != self.artifact_type
            or record["sha256"] != self.sha256
            or record["path"] != str(self.path)
            or record["metadata"] != self.metadata
        ):
            raise ValueError("registered comparison artifact identity differs")

    def publish(self, store: SQLiteStore) -> dict[str, str]:
        if not self.path.exists():
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(dir=self.path.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    stream.write(self.content)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temporary, self.path)
                except FileExistsError:
                    self.check_file()
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        else:
            self.check_file()
        store.create_artifact(
            artifact_id=self.artifact_id,
            artifact_type=self.artifact_type,
            run_id=None,
            path=self.path,
            sha256=self.sha256,
            metadata=self.metadata,
            require_match=True,
        )
        return {
            "artifact_id": self.artifact_id,
            "sha256": self.sha256,
            "media_type": self.metadata["media_type"],
        }


def publish_paired_analysis(
    workspace: WorkspacePaths,
    store: SQLiteStore,
    result: dict[str, Any],
    *,
    sources: list[dict[str, Any]],
    aligned: MaskedPairAlignment,
) -> tuple[dict[str, str], dict[str, str]]:
    """Check both targets before writing. A retry can finish a partial publication."""
    evidence = result | {"sources": sources, "audit": _publication_audit(aligned)}
    directory = workspace.root / "paired_comparisons"
    if directory.is_symlink() or not directory.resolve().is_relative_to(workspace.root):
        raise ValueError("comparison publication directory leaves the workspace")
    metadata = {
        key: evidence[key]
        for key in ("algorithm_version", "mode", "claim_scope", "status")
    }
    markdown = _PublicationFile.prepare(
        directory,
        _render_markdown(evidence),
        media_type="text/markdown",
        artifact_type="paired_comparison",
        prefix="paired-comparison",
        suffix=".md",
        metadata=metadata,
    )
    html = _PublicationFile.prepare(
        directory,
        render_paired_comparison_html(evidence),
        media_type="text/html",
        artifact_type="paired_comparison_html",
        prefix="paired-comparison-html",
        suffix=".html",
        metadata=metadata,
    )
    for target in (markdown, html):
        target.check_file()
        target.check_registration(store)
    directory.mkdir(parents=True, exist_ok=True)
    return markdown.publish(store), html.publish(store)


def _render_markdown(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
    )
    return (
        "# TradingDev paired comparison\n\n"
        f"Algorithm: `{payload['algorithm_version']}`. "
        "This is a derived, immutable analysis of two already saved series. "
        "It does not rerun a strategy, train a model, download data, or alter "
        "either source artifact or any older report.\n\n"
        f"Mode: `{payload['mode']}`. "
        f"Claim scope: `{payload['claim_scope']}`. "
        "Statistic: mean(a) - mean(b) on the shared valid index.\n\n"
        "## Limits\n\n"
        + "\n".join(f"- {line}" for line in payload["limitations"])
        + "\n\n## Result\n\n```json\n"
        + encoded
        + "\n```\n"
    )


def _publication_audit(aligned: MaskedPairAlignment) -> dict[str, Any]:
    rows = []
    for timestamp, a, b in zip(
        pd.DatetimeIndex(aligned.paired.index),
        aligned.paired["a"],
        aligned.paired["b"],
        strict=True,
    ):
        delta = a - b
        rows.append(
            {
                "timestamp": timestamp.isoformat(),
                "a": a,
                "b": b,
                "difference": delta if math.isfinite(delta) else None,
            }
        )
    return {
        "valid_mask": list(aligned.valid_mask),
        "paired_observations": rows,
        "excluded": [
            {
                "timestamp": item.timestamp,
                "absent_from": item.absent_from,
                "reason": item.reason,
            }
            for item in aligned.excluded
        ],
        "missing_timestamps": list(aligned.missing_timestamps),
    }
