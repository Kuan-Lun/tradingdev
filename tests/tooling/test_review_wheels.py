"""Verify the exact locked source delivered to a tool-free specialist."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from tooling.review_docs import prepare_review
from tooling.review_evidence import ReviewError
from tooling.review_options import (
    ReviewQuestion,
    WheelMember,
    add_review_arguments,
    review_arguments,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

MEMBER = "sample/engine.py"
SOURCE = "raise AssertionError('原文不可執行')\r\n".encode()


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def change() -> Iterator[tuple[Path, str, Path]]:
    with tempfile.TemporaryDirectory() as root:
        repo = Path(root) / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        (repo / "engine.py").write_text("DEFAULT = 1\n")
        _git(repo, "add", ".")
        base = _git(repo, "write-tree")
        (repo / "engine.py").write_text("DEFAULT = 2\n")
        yield repo, base, Path(root) / "sample-1.0-py3-none-any.whl"


def _lock(repo: Path, wheel: Path) -> str:
    data = wheel.read_bytes()
    (repo / "uv.lock").write_text(
        '[[package]]\nname = "sample"\nversion = "1.0"\n'
        f'wheels = [{{ url = "https://example.invalid/{wheel.name}", '
        f'hash = "sha256:{hashlib.sha256(data).hexdigest()}", size = {len(data)} }}]\n'
    )
    _git(repo, "add", ".")
    return _git(repo, "write-tree")


def _question(wheel: Path, member: str = MEMBER) -> ReviewQuestion:
    parser = argparse.ArgumentParser()
    add_review_arguments(parser)
    value = json.dumps(
        {
            "question": "How does the new default affect fills?",
            "paths": ["engine.py"],
            "changes": ["engine.py"],
            "wheels": [{"archive": str(wheel), "member": member}],
        }
    )
    args = parser.parse_args(["--review-question", value])
    question: ReviewQuestion = args.review_question[0]
    forwarded = parser.parse_args(review_arguments(review_questions=(question,)))
    assert forwarded.review_question == [question]
    return question


def test_locked_member_bound_to_question_candidate_and_budgets(
    change: tuple[Path, str, Path],
) -> None:
    repo, base, wheel = change
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(MEMBER, SOURCE)
        z.writestr("sample/other.py", "UNREQUESTED_TEXT")
    tree = _lock(repo, wheel)
    (repo / "uv.lock").write_text("dirty worktree")
    selected = _question(wheel)
    plain = ReviewQuestion(selected.question, selected.paths, selected.changes)
    without = prepare_review(base, tree, repo=repo, review_questions=(plain,))
    plan = prepare_review(base, tree, repo=repo, review_questions=(selected,))
    assert plan.manifest["evidence_utf8_bytes"] == (
        without.manifest["evidence_utf8_bytes"] + len(SOURCE)
    )
    assert str(wheel.parent) not in json.dumps(plan.manifest)
    assert all(
        str(wheel.parent) not in p and "UNREQUESTED_TEXT" not in p for p in plan.prompts
    )
    assert all(
        "wheel_sources" not in plan.batch_content(i)
        for i in range(len(plan.prompts) - 1)
    )
    (source,) = plan.batch_content(-1)["wheel_sources"]
    assert source["text"].encode() == SOURCE
    assert source["member_sha256"] == hashlib.sha256(SOURCE).hexdigest()
    assert source["archive_sha256"] == hashlib.sha256(wheel.read_bytes()).hexdigest()
    assert source["lock_blob"] == _git(repo, "rev-parse", tree + ":uv.lock")
    assert (source["package"], source["version"]) == ("sample", "1.0")
    assert "text" not in plan.manifest["batches"][-1]["wheel_sources"][0]
    with pytest.raises(ReviewError, match="exceeding"):
        prepare_review(
            base,
            tree,
            repo=repo,
            review_questions=(selected,),
            max_evidence_bytes=plan.manifest["evidence_utf8_bytes"] - 1,
        )
    data = wheel.read_bytes()
    wheel.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    plan.verify()  # A prepared plan never rereads the external path.
    with pytest.raises(ReviewError, match="SHA-256"):
        prepare_review(base, tree, repo=repo, review_questions=(selected,))


def test_wheel_provenance_and_repeated_members(
    change: tuple[Path, str, Path],
) -> None:
    repo, base, wheel = change
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(MEMBER, SOURCE)
    tree = _lock(repo, wheel)
    selected = _question(wheel)
    one = prepare_review(base, tree, repo=repo, review_questions=(selected,))
    duplicate = replace(selected, question="Does the caller observe this default?")
    both = prepare_review(base, tree, repo=repo, review_questions=(selected, duplicate))
    assert both.manifest["evidence_utf8_bytes"] == one.manifest["evidence_utf8_bytes"]
    assert (
        both.batch_content(-1)["wheel_sources"]
        == both.batch_content(-2)["wheel_sources"]
    )
    with pytest.raises(ReviewError, match="wheel"):
        replace(both, wheel_sources=()).verify()
    relocated = repo / wheel.name
    wheel.rename(relocated)
    moved = prepare_review(
        base, tree, repo=repo, review_questions=(_question(relocated),)
    )
    assert moved.prompts == one.prompts and moved.scope_keys() == one.scope_keys()
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(MEMBER, SOURCE + b"# revised")
    relocated.unlink()
    updated = prepare_review(
        base, _lock(repo, wheel), repo=repo, review_questions=(selected,)
    )
    assert {k for k in one.scope_keys() if k}.isdisjoint(updated.scope_keys())
    with pytest.raises(ReviewError, match="uv.lock"):
        prepare_review(base, base, repo=repo, review_questions=(selected,))


def test_wheel_package_name_is_not_a_git_runtime_directory(
    change: tuple[Path, str, Path],
) -> None:
    repo, base, wheel = change
    member = "workspace/engine.py"
    with zipfile.ZipFile(wheel, "w") as z:
        z.writestr(member, SOURCE)
    question = _question(wheel, member)
    plan = prepare_review(
        base, _lock(repo, wheel), repo=repo, review_questions=(question,)
    )
    assert plan.batch_content(-1)["wheel_sources"][0]["text"].encode() == SOURCE
    with pytest.raises(ValueError, match="non-runtime"):
        ReviewQuestion("Check this Git source", (member,))
    for invalid in ("../engine.py", "/tmp/engine.py", "workspace//engine.py"):
        with pytest.raises(ValueError):
            WheelMember(str(wheel), invalid)


@pytest.mark.parametrize("bad", ["missing", "duplicate", "link", "binary", "encoding"])
def test_reject_incomplete_wheel_evidence(
    change: tuple[Path, str, Path], bad: str
) -> None:
    repo, base, wheel = change
    with zipfile.ZipFile(wheel, "w") as z:
        info = zipfile.ZipInfo("other.py" if bad == "missing" else MEMBER)
        if bad == "link":
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(info, {"binary": b"\0", "encoding": b"\xff"}.get(bad, SOURCE))
        if bad == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate name"):
                z.writestr(MEMBER, SOURCE)
    tree = _lock(repo, wheel)
    with pytest.raises(ReviewError, match="wheel"):
        prepare_review(base, tree, repo=repo, review_questions=(_question(wheel),))
