# CLAUDE.md (context for Claude Code)

You are helping one member of a 5-person student team on a Machine Learning final project. Read these in order
before writing code: `docs/00-overview.md`, `docs/01-interface-spec.md`, then the PRD for the person you are
helping (`docs/prd/<name>-*.md`). Ask which person you are working for if it is not obvious.

## Ground rules

- **The interface in `docs/01-interface-spec.md` is the contract.** Do not change function signatures, return
  types, or the meaning of fitness values. If you believe the contract is wrong, stop and tell the user so they
  can raise it with Nafi; do not silently diverge.
- Only edit files your PRD says you own. Other people's modules are stubs that raise `NotImplementedError`
  until they finish; code against the interface, not against their internals.
- Develop against `make_synthetic_dataset()` first; switch to the real dataset when Bima's pipeline lands.
- Everything stochastic takes a `seed`. Same seed, same result.
- Fitness is **minimized** everywhere (lower is better), matching the case-study paper.
- Every public function gets a docstring and at least one test in `tests/`. Run `pytest` before finishing.
- Prefer small, readable NumPy / scikit-learn code. The team has to be able to explain every line at the demo.
- The two papers are the source of truth for algorithm details. When a PRD says "check the paper", read the PDF
  in `papers/` (the user will put it there) instead of guessing. If a detail is genuinely unspecified, pick a
  sensible option and record it in your slides section under "Assumptions".
- No time estimates or schedules in docs.

## Commands

```bash
pip install -e ".[dev]"
pytest
python experiments/run_replication.py --synthetic
python experiments/run_extension.py --synthetic
```
