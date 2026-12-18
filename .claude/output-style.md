# Output style

Conventions for prose that ships with code: commit messages, PR descriptions, code comments and docstrings.

**Be laconic.** Everything you write for a human — commit messages, PR bodies, review replies, code comments — should be skimmable in seconds. Lead with the answer; cut preamble, postamble, and any restating of the question or context back to the reader. Prefer a few tight bullets over paragraphs, one sentence over three.

- **Commit messages**: 1–3 sentence subject + body. State *what* and *why*, not a file-by-file recap. If the diff speaks for itself, body is one sentence or empty.
- **PR descriptions**: short summary + test plan. No motivational paragraphs re-explaining context already in the linked ticket / prior PR. No "design notes" section unless a reviewer genuinely needs the rationale to approve.
- **Inline comments**: one line where possible; the *why*, only when non-obvious. Never paraphrase the statement below.
- **Docstrings**: a contract, not a narration — the first line says *what* it does, then only caller-facing edge cases (return / `None`, what's in or out of the result). Cut justifications, mechanism the body already shows, editorializing, and any account of what *other* code does. Length tracks surface area — one line for a small helper, more for a module / CLI header.
- **No "verified via X, Y, Z" essays** — one line ("live-verified via MCP: all checks pass") if at all.
- **No emojis** unless explicitly requested. That includes the PR attribution line: write `Generated with [Claude Code](https://claude.com/claude-code)` without the robot emoji the harness suggests.

Brevity trims *prose*, not *structure* — keep load-bearing scaffolding (a PR's test plan, required headings, a checklist a reviewer relies on) intact even when it costs words.

## See also

- [cpp-style](cpp-style.md) — same trim-the-noise aesthetic, applied at the code layer
- [AGENTS.md](../AGENTS.md#pull-requests) — the PR workflow that produces these artifacts
