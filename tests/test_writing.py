"""The rules of context/writing.md that a script can check."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Third-party texts, kept byte for byte.
VERBATIM = (
    "src/mjswan/license/templates/",
    "src/mjswan/template/licenses/",
    "tests/blob_vectors/",
)
CODE = {
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".toml",
    ".yml",
    ".yaml",
    ".sh",
    ".cfg",
}
EM_DASH = "\u2014"
# Em dashes the maintainer keeps on purpose: a file, and the text around each one.
# Only the maintainer adds here.
KEEP: dict[str, tuple[str, ...]] = {}
DIVIDER = re.compile(r"^\s*(#|//)\s*(?!-\*-)([-=_*~#+]{3,}|[─-╿]{2,})")
ISSUE_REF = re.compile(r"\b(issue|pr|pull request) #\d+|\(#\d+\)", re.IGNORECASE)


def tracked_text():
    """Yield (path, text) for every tracked UTF-8 text file outside VERBATIM."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    for rel in out.decode().split("\0"):
        path = ROOT / rel
        if not rel or rel.startswith(VERBATIM) or not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\0" in raw:
            continue
        try:
            yield rel, raw.decode("utf-8")
        except UnicodeDecodeError:
            continue


def code_lines():
    """Yield (path, line number, line) for every line of a tracked code file."""
    for rel, text in tracked_text():
        if Path(rel).suffix in CODE:
            for n, line in enumerate(text.splitlines(), 1):
                yield rel, n, line


def test_no_em_dash():
    hits, used = [], set()
    for rel, text in tracked_text():
        for n, line in enumerate(text.splitlines(), 1):
            if EM_DASH not in line:
                continue
            for excerpt in KEEP.get(rel, ()):
                if excerpt in line:
                    used.add((rel, excerpt))
                    line = line.replace(excerpt, "")
            if EM_DASH in line:
                hits.append(f"{rel}:{n}")
    assert not hits, (
        f"{len(hits)} lines with an em dash (write a comma, a colon, parentheses or "
        "a period; see context/writing.md):\n" + "\n".join(hits[:50])
    )
    stale = [f"{r}: {x!r}" for r, xs in KEEP.items() for x in xs if (r, x) not in used]
    assert not stale, "KEEP entries that match no line:\n" + "\n".join(stale)


def test_no_divider_comments():
    hits = [
        f"{rel}:{n}: {line.strip()[:60]}"
        for rel, n, line in code_lines()
        if DIVIDER.match(line)
    ]
    assert not hits, (
        f"{len(hits)} divider comments (drop the rule; a title that says something "
        "stays as a plain comment):\n" + "\n".join(hits[:50])
    )


def test_code_names_no_issue_numbers():
    hits = [f"{rel}:{n}" for rel, n, line in code_lines() if ISSUE_REF.search(line)]
    assert not hits, (
        f"{len(hits)} issue or PR numbers in code (say the reason itself):\n"
        + "\n".join(hits)
    )
