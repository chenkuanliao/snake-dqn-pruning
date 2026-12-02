# Follow-up findings: when does pruning beat training small from scratch?

The original study found that training a small Snake DQN from scratch beat pruning a larger one at every matched size. This follow-up asks two questions. Was that gap caused by the pruning *method* (Phases A and B)? Or by the *task* being too easy for network size to matter (Phases C and D)? Every comparison is paired by seed and budget-matched: a pruned model is charged for its reference's training plus all fine-tuning, and scratch gets the same total. Checkpoints are selected on validation seeds and scored on separate held-out seeds. Feature Snake uses 10 seeds; the image tasks use 5.

Raw numbers: `results/<phase>/summary.csv` (per condition), `results/<phase>/contrasts.csv` (paired tests), `results/overview.csv` (cross-task). The reasoning behind each choice is in `notes/decisions.md`, and the chronological record, including failures, is in `notes/journal.md`.

![How much each task needs network size](results/figures/overview_capacity.png)

![Pruned minus budget-matched scratch](results/figures/overview_pruned_vs_scratch.png)

## 1. The original gap was mostly the pruning schedule (Phase A)

- The original iterative schedule (cut, fine-tune 15k frames, repeat) reproduces the gap: −4.6 food at 16-8 (p = 0.004), −3.0 at 32-16 (p < 0.001).
- Cutting **once** and spending the same fine-tuning budget at the final size beats the iterative chain by +3.9 (16-8, p = 0.009) and +9.4 (8-4, p = 0.010). It then ties scratch (+0.3 at 16-8, +1.1 at 8-4).
- Which units are cut hardly matters: outgoing-L1 ranking vs random units shows no significant difference at any size.
- A cut leaves almost no working policy (0.4-1.4 food against the reference's ~34), but the inherited weights are still a better starting point than random weights with the same short budget (+1.9 at 16-8, p = 0.07; +12.1 at 8-4 with the original recipe, p = 0.003).

![Phase A](results/figures/phase_a_controls.png)

## 2. Better pruning fixes the starting point, not the end point, on feature Snake (Phase B)

- Group lasso (a penalty that pushes whole neurons toward zero during reference training) makes the cut close to lossless. At 32-16, a lambda = 3e-4 reference keeps its full validation score straight after the cut, with no fine-tuning (held-out 32.5, equal to its reference).
- After budget-matched fine-tuning, no method beats scratch: group lasso, bias compensation and gradual pruning all fall within −2.5 to +3.0 food of it, and only one of 21 tests is nominally significant. With 11 hand-built features, scratch already reaches the score ceiling at 16-8 and above, so there is nothing for pruning to win.

![Phase B](results/figures/phase_b_cut_vs_finetune.png)

## 3. On image inputs, network size matters, and pruning can win at the smallest size (Phase C, grid Snake)

- Seeing the board as a 12x12 grid makes capacity matter: scratch at 1/8 width (2-16) reaches 43% of the reference, compared with 66% for feature Snake at 1/8 width.
- At 2-16, a group-lasso reference cut once and fine-tuned reaches **20.5 food vs 11.4 for scratch** (lambda 3e-4: +9.1, p = 0.001) and 18.4 (lambda 1e-4, the pre-set choice: +7.0, p = 0.018). Plain L1 pruning is not reliable there (+1.7, p = 0.63).
- At 1/2 and 1/4 width all routes tie, or scratch is slightly ahead.
- The win does not come from a preserved policy. Straight after the cut, every 2-16 model scores about 0.2-0.4. It comes from a better starting point: group-lasso cuts beat random init with the same fine-tuning budget by +8.5 to +10.7 food.

![Phase C](results/figures/phase_c_methods.png)

## 4. On MinAtar the answer depends on the game (Phase D)

- **Breakout (easy):** capacity matters a lot (scratch keeps 28% of the reference at 1/8 width), yet every route ties scratch at every size. That holds for plain one-shot and for exploratory group lasso alike (all p ≥ 0.45). Inherited weights beat random init at 8-64 (+6.3 plain, +6.8 group lasso).
- **Space Invaders (hard):** plain one-shot pruning is much worse than scratch: −48.5 at 8-64, −17.1 at 4-32, −9.4 at 2-16 (all p < 0.01). It is even worse than random init with the same fine-tuning budget: the pruned network plateaus early in fine-tuning. Exploratory group lasso recovers most of the loss at 4-32 (tie with scratch) and halves it at 8-64 (−15.4, p = 0.08), but not at 2-16.
- A diagnostic rules out the obvious explanation. Pruned starting networks have few dead units and 5-9x larger weights than random ones, but that is true in every task, including the ones where inherited weights help. Why Space Invaders fine-tuning stalls remains open.

![Breakout](results/figures/breakout_methods.png)

![Space Invaders](results/figures/space_invaders_methods.png)

## The answer to the research question

1. **"Scratch beats pruning" in the original study was largely an artifact of the iterative pruning schedule.** With a one-shot cut and the same budget, pruning ties scratch on feature Snake.
2. **Pruning cannot win when a small network learns the task easily by itself** (feature Snake, and 1/2 width on the image tasks). Better pruning methods improve the starting point there, but scratch reaches the same end point.
3. **Pruning can win when the target is too small to learn the task from scratch**, provided the reference was trained to be prunable (group lasso). Grid Snake at 1/8 width is the clear case: 20.5 vs 11.4 food.
4. **It can also lose badly.** On Space Invaders, inherited weights made fine-tuning stall at every size. Group lasso helps partly, so "prune or train small" depends on the task, not only on size.

## Caveats

- Image tasks use 5 seeds, and several confidence intervals are wide (MinAtar scores vary a lot by seed). The feature-Snake phases use 10.
- The MinAtar group-lasso arm was added after seeing Phase C, against the pre-set lambda rule, and is labeled exploratory. Grid Snake's lambda 3e-4 arm is a labeled secondary arm. The pre-set lambda 1e-4 also wins at 2-16.
- Budgets are modest for MinAtar (references at 2M frames; published DQN runs use 5M+), and the DQN uses batch 128 every 4 frames instead of 32 every frame. Results compare routes under one shared protocol, not against published scores.
- The fine-tuning recipe (`hi`) was chosen on feature-Snake validation and carried over to the image tasks without re-tuning, which may favor or hurt pruning on some games.
- The research question and conclusions concern structured pruning (removing whole neurons and conv channels). Weight-level sparsity, distillation and longer fine-tuning are not tested.

## Reproducing

From the repo root, with `requirements.txt` installed into a Python 3.11 environment:

```bash
PYTHONPATH=src python -m pytest tests/followup
# each phase; finished runs are skipped on relaunch
PYTHON=python scripts/launch_detached.sh phase_a phase_a --workers 14
PYTHON=python scripts/launch_detached.sh phase_b_pilot phase_b_pilot --workers 12
PYTHON=python scripts/launch_detached.sh phase_b phase_b --workers 14
PYTHON=python scripts/launch_detached.sh pilot_cnn pilot_cnn --workers 14 --gpu-slots 3
PYTHON=python scripts/launch_detached.sh gl_pilot_image gl_pilot_image --workers 6 --gpu-slots 1
PYTHON=python scripts/launch_detached.sh phase_c phase_c --workers 10 --gpu-slots 2
PYTHON=python scripts/launch_detached.sh phase_d phase_d_breakout --only breakout_ --workers 11 --gpu-slots 3
PYTHON=python scripts/launch_detached.sh phase_d phase_d_space_invaders --only space_invaders_ --workers 11 --gpu-slots 3
PYTHON=python scripts/launch_detached.sh phase_d_glx phase_d_glx --workers 11 --gpu-slots 3
PYTHONPATH=src python scripts/followup_collect.py phase_a phase_b phase_c phase_d pilot_cnn gl_pilot_image phase_b_pilot
PYTHONPATH=src python scripts/followup_plasticity.py phase_c phase_d
PYTHONPATH=src python scripts/followup_figures.py
```

`launch_detached.sh` runs each phase as a memory-capped `systemd-run --user` service (default cap 14 GB, set `MEMORY_MAX`), and `scripts/watch_phase.sh` watches one. Run one phase at a time: running two together on a 30 GB machine caused the two out-of-memory incidents recorded in the journal. Raw runs (checkpoints) stay in `runs_followup/`, which is not committed. Each run's summary (config, evaluation curve and held-out per-game scores) is in `results/<phase>/summaries/`.
