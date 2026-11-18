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
