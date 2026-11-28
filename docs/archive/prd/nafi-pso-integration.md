# PRD - Nafi: PSO, interface, integration, slides

**Role:** captain. You own the contract, keep the repo glued, and assemble the final deck. Your coding load is intentionally the
smallest: one short optimizer plus the replication script.

## You own

`src/hddfs/optimizers/pso.py`, `src/hddfs/optimizers/base.py` (the interface; changes go through you),
`experiments/run_replication.py`, `tests/test_pso.py`, `tests/test_contract.py`, `docs/slides/nafi.md`, and the final merged deck.

## Deliverables

1. `BinaryPSO` in `optimizers/pso.py`, registered as `"pso"`.
   - Standard PSO, then the binary variant: velocity `v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)`, convert with a sigmoid
     of `v` as the probability that each bit is 1 (Kennedy & Eberhart 1997; verify the reference).
   - Defaults: `n_agents=100`, `n_iters=80`, `w` around 0.7, `c1 = c2` around 1.5. Clamp velocity to avoid saturated sigmoids.
   - Never evaluate an all-False mask (repair by switching on one feature).
2. `experiments/run_replication.py`: the skeleton is there. Make it run end to end once Nabil's and Nazwar's pieces exist.
   It prints a table: all features vs GA vs GA + tier 2, for NB and SVM (accuracy, FPR, FDR).
3. Keep `tests/test_contract.py` green: every registered optimizer must satisfy the protocol (it skips ones that are still stubs).

## Integration duties

- Review and merge PRs. A PR may be merged if `pytest` is green and it only touches files its author owns.
- If someone needs a contract change, decide it, edit `docs/01-interface-spec.md` and `optimizers/base.py` in one PR, and tell everyone.
- Switch the experiments from `--synthetic` to the real dataset once Bima's table is in.
- Collect `docs/slides/*.md` from everyone and merge them into one deck with a single story:
  paper -> our replication -> what changed -> our extension -> honest caveats.

## Acceptance criteria

- PSO passes the contract test and beats `RandomSearch` on the synthetic data at the same budget (fixed seed).
- `python experiments/run_replication.py --synthetic` runs end to end.
- Same seed, same result.

## Slides section (`docs/slides/nafi.md`)

Project overview, the PSO explanation, and the final conclusions slide.
