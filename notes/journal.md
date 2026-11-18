# Experiment journal

## Phase 1

- Established shared seed splits and the raw run format for the uniform-action control.
- Replayed deterministic boards and verified 15 simulator tests. The five policy replicates averaged 0.100 food on validation (sample SD 0.020). Verified the raw held-out records contain all 500 expected games and valid terminal causes. Held-out scores are reserved for final analysis.
- Phase 1 checks passed. Score is extracted from food events; held-out games have separate seeds and zero training interactions. Dense parameter counts, ancestry, budget matching and inference timings become applicable in later phases.

## Phase 2

- Verified deterministic training weights, exact action budgets, checkpoint selection, seed separation, and interrupted-run recovery. A temporary two-run integration check exercised the launcher, replay recorder, held-out writer, and aggregation end to end.
- The three pilot seeds cleared the validation gate at the first checkpoint. At the full pilot horizon, checkpoint scores varied with seed and step even after exploration reached its floor. At 100,000 steps the three values were tightly grouped. Locked the simulator and optimization settings for the five-seed reference and scratch sweep.
- All five reference seeds cleared the gate, averaging 34.484 food on validation (sample SD 1.475). The first three reproduced the pilot weights byte for byte at 100,000 steps. Verified all 150 showcase traces and independently recalculated the reference row in the aggregate.
- The independent review found that the gate could overlook the validation split or wrong selected checkpoint, lineage could be charged without inherited weights, and interrupted baselines could fail to restart. Hardened those checks and verified the real reference records again. The changes affect verification and error handling, so the reference training output remains reproducible from its recorded revision.
- Phase 2 checks passed. Each policy uses the fixed validation set and a dense 2,947-parameter network. Showcase replays were recorded after selection, and no held-out reference scores were produced. Pruning budgets, matching, and latency remain for later phases.

## Phase 3

- Completed all 150 scratch runs with 100,000 interactions each. The 64-32 sweep entries reproduced all five reference final checkpoints and validation logs byte for byte.
- Twenty-one of the 30 architectures reached the descriptive validation line. The smallest was the 8-unit single-layer policy (123 parameters). Its mean of 31.264 just crossed the line of 31.036, with a sample SD of 4.621. This is a validation result and the final threshold is set independently from held-out games.
- Phase 3 checks passed. Every architecture has five completed seeds, a dense count matching its widths, and the same resolved training configuration as the reference apart from width, seed, and experiment ID. No sweep model has a held-out score yet. The figure and passing list regenerate from the run records.
