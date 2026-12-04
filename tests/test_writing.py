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


# A CHANGELOG entry's trailing links: ([#1](.../pull/1), [#2](.../issues/2)).
LINKS = re.compile(
    r" \((?:\[#(\d+)\]\(https://github\.com/ttktjmt/mjswan/(?:pull|issues)/\1\)(?:, )?)+\)$"
)
PR_LINK = re.compile(
    r" \((?:\[#(\d+)\]\(https://github\.com/ttktjmt/mjswan/pull/\1\)(?:, )?)+\)$"
)
# Entries up to this release came before the PR link rule.
LAST_UNLINKED = (0, 14, 0)


def changelog_entries():
    """Yield (version, line number, lines) for every entry of CHANGELOG.md."""
    version, entry = None, None
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for n, line in enumerate(text.splitlines(), 1):
        if entry and line.startswith("  ") and line.strip():
            entry[2].append(line)
            continue
        if entry:
            yield entry
            entry = None
        if line.startswith("## "):
            version = line[3:].split(" ")[0].strip("[]")
        elif version and line.startswith("- "):
            entry = (version, n, [line])
    if entry:
        yield entry


def test_changelog_entries_are_two_lines():
    long = []
    for version, n, lines in changelog_entries():
        text = LINKS.sub("", " ".join(x.strip() for x in lines))
        if len(lines) > 2 or len(text) > 250:
            long.append(
                f"CHANGELOG.md:{n} ({version}): {len(lines)} lines, {len(text)} characters"
            )
    assert not long, (
        f"{len(long)} entries over two lines or 250 characters before the link "
        "(the detail belongs in the PR and the docs):\n" + "\n".join(long[:50])
    )


def test_changelog_entries_link_their_pr():
    def released_before_rule(version):
        nums = tuple(int(x) for x in re.findall(r"\d+", version)[:3])
        return version != "Unreleased" and nums <= LAST_UNLINKED

    missing = [
        f"CHANGELOG.md:{n} ({version})"
        for version, n, lines in changelog_entries()
        if not released_before_rule(version) and not PR_LINK.search(lines[-1])
    ]
    assert not missing, (
        f"{len(missing)} entries that do not end with their PR, as "
        "([#123](https://github.com/ttktjmt/mjswan/pull/123)):\n" + "\n".join(missing)
    )


ROLE = re.compile(r":(meth|class|func|attr|mod|data|exc|obj|ref):`")


def test_docstrings_have_no_sphinx_roles():
    hits = [
        f"{rel}:{n}"
        for rel, n, line in code_lines()
        if rel.startswith("src/mjswan/") and rel.endswith(".py") and ROLE.search(line)
    ]
    assert not hits, (
        f"{len(hits)} reStructuredText roles, which the API reference prints as raw "
        "text (write [Name][], or the name in backticks):\n" + "\n".join(hits[:50])
    )


SERIALIZERS = ("to_dict", "to_list")


def public_api():
    """Yield (qualified name, object) for each public symbol and public member, via griffe."""
    griffe = pytest.importorskip("griffe")
    pkg = griffe.load(
        "mjswan",
        search_paths=[str(ROOT / "src")],
        docstring_parser="google",
        resolve_aliases=True,
        resolve_external=False,
    )
    init = (ROOT / "src" / "mjswan" / "__init__.py").read_text(encoding="utf-8")
    for name in re.findall(r'"(\w+)"', init[init.index("__all__") :]):
        obj = pkg.members[name]
        obj = obj.final_target if obj.is_alias else obj
        yield name, obj
        if obj.is_class:
            for mname, member in obj.members.items():
                # The page leaves out to_dict and to_list (docs/zensical.toml).
                if mname.startswith("_") or member.is_alias or mname in SERIALIZERS:
                    continue
                yield f"{name}.{mname}", member
            init_fn = obj.members.get("__init__")
            if init_fn is not None and not init_fn.is_alias:
                yield f"{name}.__init__", init_fn


def documented_args(obj):
    if obj is None or not obj.docstring:
        return set()
    kinds = ("parameters", "other parameters", "attributes")
    return {
        p.name
        for section in obj.docstring.parsed
        if section.kind.value in kinds
        for p in section.value
    }


def test_public_api_is_documented():
    missing = []
    for qual, obj in public_api():
        if not qual.endswith(".__init__") and not obj.docstring:
            missing.append(f"{qual}: no docstring, so the API reference leaves it out")
        if not obj.is_function or "property" in obj.labels:
            continue
        owner = obj.parent if qual.endswith(".__init__") else None
        documented = documented_args(obj) | documented_args(owner)
        for p in obj.parameters:
            # A leading underscore marks a parameter callers leave alone.
            if (
                p.name in ("self", "cls")
                or p.name.startswith("_")
                or p.kind.value.startswith("variadic")
            ):
                continue
            field = owner.members.get(p.name) if owner is not None else None
            if p.name not in documented and not (field is not None and field.docstring):
                missing.append(
                    f"{qual}: parameter `{p.name}` has no Args entry or field docstring"
                )
    assert not missing, f"{len(missing)} gaps in the public docstrings:\n" + "\n".join(
        missing[:50]
    )


def test_public_docstrings_are_markdown():
    hits = []
    for qual, obj in public_api():
        if not obj.docstring:
            continue
        for line in obj.docstring.value.splitlines():
            if line.rstrip().endswith("::"):
                hits.append(
                    f"{qual}: {line.strip()[:60]!r} (write a fenced ```python block)"
                )
    assert not hits, f"{len(hits)} reStructuredText literal blocks:\n" + "\n".join(hits)


def test_api_page_is_generated():
    text = (ROOT / "docs" / "docs" / "api" / "core.md").read_text(encoding="utf-8")
    init = (ROOT / "src" / "mjswan" / "__init__.py").read_text(encoding="utf-8")
    public = set(re.findall(r'"(\w+)"', init[init.index("__all__") :]))
    blocks = set(re.findall(r"^::: mjswan\.(\w+)$", text, re.M))
    written = [line for line in text.splitlines() if line.startswith(("|", "```"))]
    assert not written, (
        "api/core.md has a hand-written table or code block; the docstring holds it"
    )
    assert not public - blocks, (
        f"public symbols with no ::: block: {sorted(public - blocks)}"
    )
    assert not blocks - public, (
        f"::: blocks for names not in __all__: {sorted(blocks - public)}"
    )
