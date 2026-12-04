# Writing

How prose is written here: comments, docstrings, Markdown, messages and test names.
[tests/test_writing.py](../tests/test_writing.py) checks every rule here that a script can see.

## Punctuation

- **No em dashes (U+2014)** in any tracked file.
  Write what the dash stood for: commas or parentheses around an aside, a colon before an explanation or a list, a period between two thoughts.
  A spaced hyphen (` - `, ` -- `) in its place is the same dash.
- An em dash the maintainer wants is listed in `KEEP` in [tests/test_writing.py](../tests/test_writing.py), with its file and the text around it.
  Only the maintainer adds to `KEEP`.
- An en dash stays in a range (`10–20 s`) and a name (Box–Muller).
  Verbatim third-party texts (license templates) keep their own punctuation.

## Comments

- **No divider comments.**
  A line of rule characters (`# -----`, `# =====`, `// ── title ──`) says nothing.
  A section title that says something stays as a plain comment, and a file that needs sections is split.
- **No issue or PR numbers in code**, comments and docstrings included.
  Say the reason itself; git keeps the history.

## CHANGELOG

- **An entry is at most two lines, one sentence each,** and at most 250 characters before its link.
  The first says what changed for a user; the second, if needed, why or what to do now.
  The detail belongs in the PR and the docs.
- **An entry ends with its PR:** `([#123](https://github.com/ttktjmt/mjswan/pull/123))`.
  Entries up to 0.14.0 came before this rule and keep the links they have.
- **An entry sits under the version that shipped it.**
  `## [Unreleased]` holds the rest, and a release moves it under its version heading.

## API reference

- **The Python API reference is generated from docstrings** by mkdocstrings.
  [docs/docs/api/core.md](../docs/docs/api/core.md) holds a `::: mjswan.Name` block for each public symbol under a group heading, and nothing hand-written, so a symbol is documented in its docstring and nowhere else.
  The TypeScript engine reference ([engine.md](../docs/docs/api/engine.md)) stays hand-written.
- **Docstrings are Google style, in Markdown:** a one-line summary, then `Args:`, `Returns:` and `Raises:`.
  An example is a fenced Python code block; a reStructuredText role (`:meth:`) or literal block (`Example::`) prints as raw text.
- **Link a documented symbol** as `[Builder.build][]` in a docstring and as `` [`Builder`][mjswan.Builder] `` on a docs page, so the docs build reports a broken one.
  A name the reference does not document (a private helper, a torch function) goes in backticks.
- **Every public symbol and public member has a docstring,** since the reference leaves out one without.
  Every parameter of a public callable has an `Args:` entry or a docstring under its dataclass field; leave the type and the default to the signature.
