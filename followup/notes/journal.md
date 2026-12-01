# Follow-up journal

## Phase A · diagnostic controls on feature Snake

- Built `src/followup/` (shared environments, CNN/MLP structured pruning, trainer, job runner) and 13 tests: the grid view agrees with the danger features, the cut equals the masked parent, bias compensation preserves the next layer's mean pre-activation (MLP and CNN), the gradual mask reaches its target, the group-lasso penalty matches a hand computation, the trainer smoke-runs on all three environment kinds, and the trainer is deterministic.
- Ran 250 jobs: 10 references, then 8 conditions × 3 targets × 10 seeds. The new trainer's 64-32 references average 33.94 ± 2.42 held-out food, in line with the original 32.97 ± 2.76.
- **The original gap reproduces.** `iter_l1_orig` trails budget-matched scratch by −4.6 food at 16-8 (95% CI ±2.7, p = 0.004) and −3.0 at 32-16 (±1.2, p < 0.001). At 8-4 it trails by −9.1, with a very wide spread.
- **One cut instead of a chain removes most of the gap.** With the same total budget, one cut followed by N frames of fine-tuning beats the iterative chain by +3.9 (16-8, p = 0.009), +9.4 (8-4, p = 0.010) and +1.2 (32-16, p = 0.085). Against scratch, one-shot pruning with the `hi` recipe is +0.3 at 16-8 (p = 0.74) and +1.1 at 8-4 (p = 0.69), so the two are tied. At 32-16 it is −1.8 (p = 0.023).
- **Which units are cut barely matters.** Outgoing-L1 vs random ranking: −0.1 (16-8), −1.2 (32-16), +2.5 (8-4), none significant.
- **A cut leaves almost no working policy.** Validation food right after a one-shot L1 cut is 1.36 (32-16), 0.44 (16-8) and 1.37 (8-4), compared with about 34 for the parent.
- **The inherited weights still help as a starting point.** At the same small budget N, pruned init beats random init by +1.9 at 16-8 (`hi`, p = 0.07) and by +12.1 at 8-4 (`orig`, p = 0.003). At 32-16 there is no effect.
- Reading: the original result ("scratch beats pruning") is mostly an artifact of the iterative schedule. It spends the budget in 15k slices at intermediate sizes with low exploration. A plain one-shot cut ties scratch at the small sizes. Neither route has an advantage on this task, because scratch at 100k frames already reaches the feature ceiling at 16-8 and above.
