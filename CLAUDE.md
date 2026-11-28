# CLAUDE.md (context for Claude Code)

ML final project: replicate a GA feature-selection paper for HDD failure prediction on Backblaze data, then extend it
with PSO and GWO. Built by Nafi with Claude. Read `README.md`, then `docs/03-how-it-works.md` and `docs/05-findings.md`.

## Ground rules

- `docs/01-interface-spec.md` is the contract between modules; if a signature changes, update it in the same change.
- Fitness is **minimized** everywhere. Masks are bool arrays of length `X.shape[1]`; never hardcode the feature count.
- Everything stochastic takes a `seed`. Same seed, same result.
- The paper PDF in `papers/` is the source of truth for the replication. Anything the paper does not specify is an
  assumption and must be listed in `docs/05-findings.md`.
- Keep `docs/05-findings.md` current with results; the docs must explain the project without reading the code.
- Prefer small, readable NumPy / scikit-learn code: every line has to be explainable at the demo.
- Every public function gets a docstring and a test. Run `pytest` before finishing.
- Nafi does the commits and pushes: show the git command instead of committing.
- No time estimates or schedules in docs.

## Commands

```bash
pip install -e ".[dev,data]"
pytest
python scripts/build_dataset.py                    # needs data/raw/2015/*.csv, see docs/04-data.md
python experiments/run_replication.py [--synthetic] [--raw-fitness] [--optimizer ga|pso|gwo|random]
python experiments/run_extension.py [--synthetic]
```
