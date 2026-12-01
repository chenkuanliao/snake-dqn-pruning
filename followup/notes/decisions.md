# Follow-up decisions

Each entry records a choice made during the follow-up study and the evidence behind it.

## Shared design

- **Question.** The original study found scratch training beat pruning at every matched size. The follow-up asks whether that gap came from the pruning *method* (Phases A and B) or from the *task* being too easy for network size to matter (Phases C and D).
- **One trainer for every phase.** `src/followup/trainer.py` replaces the original trainer so feature Snake, grid Snake and MinAtar share one code path. Every comparison inside the follow-up uses runs from this trainer, including fresh scratch baselines, so nothing is compared against numbers from the original pipeline. Its defaults equal the original DQN settings (Adam 7e-4, gamma 0.97, 50k buffer, batch 128 every 4 frames, 1k warm-up, target sync every 1k, epsilon 1 to 0.05 over 80k).
- **Selection is validation-only.** Every run evaluates greedily on fixed validation seeds and keeps the best checkpoint for each budget it reports. Held-out seeds are scored only for those selected checkpoints after training. Step 0 (the model straight after a cut) is recorded but never selectable.
- **Finer, uniform checkpoint spacing.** Feature-Snake runs evaluate every 5k frames instead of 20k, for every condition. The original compared fine-tunes evaluated every 5k against scratch evaluated every 20k. The follow-up removes that difference in selection granularity.
- **Ten seeds.** Main runs use seeds 0-9 (the original used 0-4). Paired differences are computed within seed, and the tables report a t-based 95% CI and paired t-test p-value. Pilots use their own seeds (100+, 200+) and never share a seed with a main run.
- **Budget accounting.** As in the original, a pruned model is charged for its reference's training plus every fine-tuning frame. Scratch at a target size gets the same total. Scratch runs also report their best checkpoint at the reference budget (100k), which gives a free "same budget as the reference" comparison.

## Phase A: diagnostic controls (feature Snake)

- **Targets 32-16, 16-8 and 8-4.** These are the sizes where the original lineage had 2, 3 and 4 cuts (N = 30k, 45k and 60k fine-tuning frames). Below 8-4 both routes fail, and above 32-16 there is no gap to explain.
- **Conditions.** `iter_l1_orig` reproduces the original chain (outgoing-L1 cut, 15k fine-tune per cut, lr 3e-4, epsilon 0.2 to 0.05). `oneshot_*` makes one cut from the reference to the target and spends all N frames at the final size. `random` ranking draws a random keep set. `reinit_*` trains the target from random weights for the same N frames with the same recipe and RNG streams, which isolates what inherited weights are worth.
- **Two fine-tune recipes.** `orig` is the original one. `hi` restores the scratch learning rate (7e-4) and starts exploration at 0.5. A cut policy that scores near zero needs more exploration to repair than 0.2 provides. Epsilon decays over 80% of each run in both recipes.
- **Recipe for later phases: `hi`.** Validation means over the one-shot conditions were 32.9 (`hi`) vs 32.1 (`orig`) for L1 ranking and 31.9 vs 29.5 for random ranking. Held-out differences were not significant, so this is a validation-based default, not a finding.

## Phase B: stronger pruning (feature Snake)

- **Group lasso + bias compensation.** The reference trains with a penalty lambda * sum over hidden units of the L2 norm of every weight touching the unit (incoming row, bias, outgoing column). This pushes work into fewer units before the cut. The cut ranks units by that same group norm. Bias compensation folds each removed unit's mean activation (measured on the parent's own greedy validation states) into the next layer's bias.
- **Lambda chosen on pilot seeds 100-102.** Candidates 1e-4, 3e-4, 1e-3 and 3e-3. The pilot cuts each group-lasso reference to 16-8 and fine-tunes with `hi`. The chosen lambda has the best mean validation score after fine-tuning.
- **Gradual structured pruning** (in the spirit of Zhu & Gupta 2017 and Obando-Ceron et al. 2024). A 64-32 network trains from scratch for the matched budget (100k + N). From 20% to 80% of the run it masks the lowest outgoing-L1 units on a cubic schedule every 1k frames until it reaches the target. Only checkpoints already at the target width can be selected. They are physically cut before evaluation.
- **Pilot outcome: lambda 1e-4 primary, 3e-4 secondary.** Mean validation after the 16-8 cut and fine-tune was 36.17 (1e-4), 34.26 (3e-4), 13.59 (1e-3) and 11.87 (3e-3). At 1e-3 and above the reference itself never learned (validation ~0.01). The pre-set rule picks 1e-4. 3e-4 also runs on the main seeds as a labeled secondary arm, because it was the only setting whose cut kept a working policy before fine-tuning (30.4 validation food right after the cut, vs 14.9 for 1e-4 and 0.44 for a plain reference).
- **Phase B reuses Phase A baselines.** Scratch, one-shot L1 (`hi`), reinit and the plain references come from Phase A: same seeds, trainer and evaluation sets. The collector borrows those rows so contrasts stay within seed.
