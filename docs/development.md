# Development notes

Rules and commands for anyone editing the code (humans and AI assistants). The visitor-facing story is in
[`../README.md`](../README.md); the module contracts are in [`01-interface-spec.md`](01-interface-spec.md).

## Ground rules

- Fitness is **minimized** everywhere.
- A mask is a `bool` array of length `X.shape[1]`. Never hardcode the feature count (24).
- Everything stochastic takes a `seed`. Same seed, same result.
- [`01-interface-spec.md`](01-interface-spec.md) is the contract between modules; update it in the same change as a
  signature.
- The paper is the source of truth for the replication. Anything the paper does not specify is an assumption and
  must be listed in [`05-findings.md`](05-findings.md).
- Keep [`05-findings.md`](05-findings.md) current with results; the docs must explain the project without reading
  the code.
- Prefer small, readable NumPy / scikit-learn code: every line has to be explainable at the demo.
- Every public function gets a docstring and a test. Run `pytest` before finishing.
- Never commit `data/` or the paper PDFs (both gitignored).
- No time estimates or schedules in docs.

## Commands

```bash
pip install -e ".[dev,data]"
pytest
python scripts/build_dataset.py                    # needs data/raw/2015/*.csv, see 04-data.md
python scripts/build_dataset.py --missing median --max-power-on-hours 0 --n-failed 1000 \
    --out data/processed/drives_1000.parquet        # 1,000-failure variant
python experiments/run_replication.py [--synthetic] [--raw-fitness] [--optimizer ga|pso|gwo|random] [--data PATH]
python experiments/run_extension.py [--synthetic] [--data PATH]
python experiments/run_rf_wrapper.py [--synthetic] [--data PATH]  # RF OOB fitness + pairwise_scattered_p3 GA
```

## Workflow

The project owner handles commits and pushes; contributors hand over the diff or the git command.
