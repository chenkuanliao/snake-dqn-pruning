# Experiment journal

## Phase 1 · 2026-11-18

- Established shared seed splits and the raw run format for the uniform-action control.
- Replayed deterministic boards and verified 15 simulator tests. The five policy replicates averaged 0.100 food on validation (sample SD 0.020). Verified the raw held-out records contain all 500 expected games and valid terminal causes. Held-out scores are reserved for final analysis.
- Phase 1 checks passed. Score is extracted from food events; held-out games have separate seeds and zero training interactions. Dense parameter counts, ancestry, budget matching and inference timings become applicable in later phases.

## Phase 2 · 2026-11-18

- Verified deterministic training weights, exact action budgets, checkpoint selection, seed separation, and interrupted-run recovery. A temporary two-run integration check exercised the launcher, replay recorder, held-out writer, and aggregation end to end.
- The three pilot seeds cleared the validation gate at the first checkpoint. At the full pilot horizon, checkpoint scores varied with seed and step even after exploration reached its floor. At 100,000 steps the three values were tightly grouped. Locked the simulator and optimization settings for the five-seed reference and scratch sweep.
- All five reference seeds cleared the gate, averaging 34.484 food on validation (sample SD 1.475). The first three reproduced the pilot weights byte for byte at 100,000 steps. Verified all 150 showcase traces and independently recalculated the reference row in the aggregate.
- The independent review found that the gate could overlook the validation split or wrong selected checkpoint, lineage could be charged without inherited weights, and interrupted baselines could fail to restart. Hardened those checks and verified the real reference records again. The changes affect verification and error handling, so the reference training output remains reproducible from its recorded revision.
- Phase 2 checks passed. Each policy uses the fixed validation set and a dense 2,947-parameter network. Showcase replays were recorded after selection, and no held-out reference scores were produced. Pruning budgets, matching, and latency remain for later phases.

## Phase 3 · 2026-11-18

- Completed all 150 scratch runs with 100,000 interactions each. The 64-32 sweep entries reproduced all five reference final checkpoints and validation logs byte for byte.
- Twenty-one of the 30 architectures reached the descriptive validation line. The smallest was the 8-unit single-layer policy (123 parameters). Its mean of 31.264 just crossed the line of 31.036, with a sample SD of 4.621. This is a validation result and the final threshold is set independently from held-out games.
- Phase 3 checks passed. Every architecture has five completed seeds, a dense count matching its widths, and the same resolved training configuration as the reference apart from width, seed, and experiment ID. No sweep model has a held-out score yet. The figure and passing list regenerate from the run records.

## Phase 4 · 2026-11-18

- Verified exact agreement to float tolerance between each clipped model and the corresponding masked parent on all 2,048 binary input vectors for one trained reference. The automated tests also cover multi-cut original indices, tie-breaking and restart, and the production launcher skipped all 35 completed records when rerun.
- The 32-16 cut reached the validation line after fine-tuning at a 67.3% parameter reduction. Its mean recovered from 7.076 immediately after the cut to 33.200 after tuning. The three most compressed stages had much lower post-tune means. The activation pilot initially disrupted play more than outgoing-weight ranking at the same first cut. Both routes recovered after tuning.
- Phase 4 checks passed. Verified all removal lists against original IDs, dense tensor shapes after each cut, and cumulative budgets covering the reference plus every 15,000-step continuation. All pre/post scores are computed on the fixed validation set and summarize five seeds. No held-out scores were used to choose the cuts.

## Phase 5 · 2026-11-18

- Completed 30 scratch runs with architecture-specific budgets directly derived from the pruning records. Verified all 30 same-width, same-seed pairs against their raw metadata and checked that the scratch budgets exactly equal their pruning lineage totals.
- Phase 5 checks passed. The paired table includes validation scores, comparable parameter counts, checkpoint bytes, step budgets and ancestor-inclusive training times. It will gain held-out values without changing its pairings when final evaluation runs.

## Phase 6 · 2026-11-18

- Verified all 22,500 held-out episodes, including the five baseline policies, against the raw game scores and run summaries. Pilots have no final scores. The 123-parameter scratch policy was the smallest to qualify, while the smallest primary pruned policy had 963 parameters. Scratch achieved a higher held-out mean at all six matched sizes. The largest paired mean difference was at 8-4, where the differences also varied widely by seed.
- Collected both backend timings on all 220 final learned checkpoints, after checking that training and training tests had stopped. The benchmark required one CPU in its affinity mask and used one thread. It confirmed numeric agreement between the two forwards before timing each checkpoint.
- Phase 6 checks passed. The result tables and figures regenerated byte for byte from raw run records. Verified exact lineage budgets, dense counts, food scoring, held-out seed separation, timing protocol and the five-seed spreads.

## Phase 7 · 2026-11-18

- Built the offline presentation while experiments continued. The final export contains 43 representative policies, 56 checkpoints and 280 replays. The JavaScript parity suite verified 118,098 exported actions and all model outputs within tolerance. The 215 final replays also matched the exact corresponding held-out game outcomes.
- Tested all seven views against the production data in a browser with no external asset requests. Verified fresh games, checkpoint changes, scatter selection, cut animation, all six matched comparisons, live features and Q-values, and every failure filter. Recorded and decoded head-to-head, timeline, and pruning WebM backups with the site recorder.

## Phase 8 · 2026-11-18

- Built the final written report from the committed analysis revision and verified its attached data and figures byte for byte. The interactive site serves as the live presentation, with chapter navigation and recorded backups.
- Published the two finished pages and verified both hosted builds. The report served every figure and downloadable table, and the presentation loaded its study data, played a synchronized move, and served all three recordings. The full experiment and presentation scope was completed.
