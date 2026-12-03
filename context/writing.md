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
