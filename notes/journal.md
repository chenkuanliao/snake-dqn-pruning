# Experiment journal

## Phase 1

- Established shared seed splits and the raw run format for the uniform-action control.
- Replayed deterministic boards and verified 15 simulator tests. The five policy replicates averaged 0.100 food on validation (sample SD 0.020). Verified the raw held-out records contain all 500 expected games and valid terminal causes. Held-out scores are reserved for final analysis.
- Phase 1 checks passed. Score is extracted from food events; held-out games have separate seeds and zero training interactions. Dense parameter counts, ancestry, budget matching and inference timings become applicable in later phases.

## Phase 2

- Verified deterministic training weights, exact action budgets, checkpoint selection, seed separation, and interrupted-run recovery. A temporary two-run integration check exercised the launcher, replay recorder, held-out writer, and aggregation end to end.
