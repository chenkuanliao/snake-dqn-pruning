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

## Phase B · stronger pruning on feature Snake

- Pilot (seeds 100-102) chose lambda; see decisions. Main run: 200 jobs (20 group-lasso references, 5 pruning arms × 3 targets × 10 seeds, plus gradual), no failures.
- **Group lasso makes the cut close to lossless before fine-tuning.** Validation food right after the cut, with the reference at ~34:

  | target | plain L1 | L1 + BC | GL 1e-4 | GL 1e-4 + BC | GL 3e-4 | GL 3e-4 + BC |
  |---|---|---|---|---|---|---|
  | 32-16 | 1.36 | 9.18 | 22.59 | 20.80 | **34.46** | **34.46** |
  | 16-8 | 0.44 | 0.09 | 2.67 | 1.73 | 15.28 | **26.50** |
  | 8-4 | 1.37 | 0.04 | 0.49 | 0.26 | 0.22 | 0.64 |

  At 32-16, the lambda 3e-4 reference had already concentrated its policy in half the units, so cutting the rest changed nothing (held-out 32.51 before any fine-tuning, equal to its reference). Bias compensation helps the immediate cut at 16-8 under group lasso, and it ruins the plain-reference cut.
- **After budget-matched fine-tuning, no method beats scratch.** Held-out vs scratch at the same total budget: every arm lies between −2.5 and +3.0 food. The only nominally significant positive is group lasso 1e-4 without BC at 16-8 (+2.1, p = 0.039, one of 21 such tests, so it does not survive multiple-comparison correction). Group lasso + BC vs plain one-shot L1: −0.7 / −0.6 / −1.1 (p ≥ 0.44). Gradual pruning vs one-shot: −1.3 / +0.8 / −2.7 (p ≥ 0.06).
- **Bias compensation hurts after fine-tuning** under group lasso: −2.5 at 16-8 (p = 0.003) for 1e-4 and −1.9 (p = 0.048) for 3e-4. It improves the starting point but leaves a worse end point.
- Reading: a better method does fix pruning's *starting point*, since group lasso can make the cut essentially free at 32-16. It cannot fix the *end point*, because on this task scratch already reaches the feature ceiling within the budget. So the pruning method explained the original gap (Phase A), and the task explains why no pruning method can win. That motivates Phases C and D, where network size should matter.
- Choices carried forward to the image tasks: one-shot cuts (iterative lost in A), `hi`-style fine-tuning, plain one-shot L1 as the simple method, and group lasso + group-norm cut without bias compensation as the strong method. Gradual pruning, random ranking and bias compensation are dropped there, since none helped here and the image runs are much more expensive.

## Image-task pilots

- pilot_cnn (seeds 200-201): 30 runs. Network size matters on every image task, unlike feature Snake. Validation best, 16-128 / 4-32 / 2-16 scratch: grid Snake 28.3 / 24.3 / 12.7, Breakout 24.8 / 9.6 / 6.4, Space Invaders 91.4 / 35.4 / 25.2, Asterix 27.8 / 14.7 / 5.7, Seaquest 26.9 / 26.3 / 4.9. The hard-game rule picked Space Invaders (see decisions).
- Several processes on one GPU run slowly (8 runs: about 800 frames/s each). The runner now offers a few GPU slots only to the 16-128 references and trains everything else on CPU.
- Grid-Snake group-lasso pilot: see decisions. Primary lambda 1e-4, secondary 3e-4.
- The first Phase C launch and the MinAtar lambda pilot died when the controlling session ended (`nohup` alone did not detach them). No Phase C run had finished. Both were relaunched with `scripts/launch_detached.sh` (`setsid`). Raw logs stay local; `scripts/snapshot_logs.sh` copies them to `followup/run_logs/` with machine paths removed. Finished runs are skipped on relaunch, and unfinished runs restart from frame 0, so no partial run enters any result.

## Out-of-memory incidents and the fix

- Two out-of-memory kills (18:48 and 20:47 local time). Both times I had launched a second phase on top of a running one (about 20-26 training processes). Each worker holds about 0.6 GB on CPU and 1.2 GB with a GPU context; with the desktop's own usage, RAM and swap ran out. The kernel killed one worker, and because every runner lived in the same systemd scope as the controlling session, systemd then stopped the whole scope: all runners and the session. Before the second kill the machine was swap-thrashing (load ~170), and Phase C finished nothing for 27 minutes.
- No result was damaged. All 23 finished Phase C runs and 45 pilot runs have valid summaries. Unfinished runs restart from frame 0.
- Fix: `scripts/launch_detached.sh` now runs each phase as its own `systemd-run --user` service with a 14 GB memory cap, no swap and `OOMPolicy=continue`. A memory shortfall kills one training worker (logged as FAILED, redone on relaunch) instead of the desktop or the session. A test confirmed that a child killed at the cap leaves its parent running. Only one phase runs at a time, with 10 workers. The runner uses a fresh process per job and logs each job's peak memory, and `scripts/watch_phase.sh` alerts on service memory ≥ 12 GB, free memory < 4 GB, a failed job, or a stopped runner.

## Phase C · grid Snake (CNN, 5 seeds)

- 90 jobs completed under the memory-capped launcher (service peak 5.8 GB, no failures). Workers peaked at about 0.74-0.78 GB on CPU and about 1.7 GB with a GPU context.
- References (16-128, T = 1M): plain 25.65 ± 1.61 held-out food. Group-lasso references: 25.53 (1e-4) and 24.37 (3e-4).
- **Capacity now matters.** Scratch at T: 25.66 (8-64), 21.11 (4-32), 11.12 (2-16). Scratch at the 2-16 width reaches only 43% of the reference, even with 1.5M frames (11.44).
- **At the smallest size, pruning beats scratch.** At 2-16, with the same 1.5M total frames: group lasso 3e-4 + one cut 20.53 vs scratch 11.44 (+9.1, 95% CI ±2.6, p = 0.001). Group lasso 1e-4 (the rule-chosen lambda) 18.39 (+7.0, ±5.0, p = 0.018). Plain one-shot L1 13.11 (+1.7, ±8.8, p = 0.63: three seeds recovered well, two did not).
- At 4-32 all routes tie (22.4-22.6 vs scratch 21.8). At 8-64 scratch is slightly ahead (scratch 25.19; one-shot L1 −0.7, p = 0.27; group lasso 1e-4 −1.6, p = 0.043).
- **The cut never preserves the policy.** Validation right after the cut is 0.1-1.0 at 4-32 and 2-16, for every method. Group lasso 3e-4 keeps 20.8 at 8-64, where it leaves only half the units. So at 2-16 the advantage is not a preserved policy. It comes from a better starting point for fine-tuning: group-lasso cuts beat random init with the same N frames by +8.5 (1e-4, p = 0.022) and +10.7 (3e-4, p < 0.001).
- Reading: when the target is big enough to learn the task from scratch, pruning offers nothing (8-64, 4-32). When it is too small for that (2-16), the large network's weights, especially when trained with group lasso, give the small one a starting point that scratch training does not find with the same experience. This is the first setting in the follow-up where the answer to "prune or train small?" is "prune".

## Phase D · Breakout (easy MinAtar game, 5 seeds)

- 50 jobs in 77 minutes (service peak 7.9 GB, no failures).
- Reference 16-128 (T = 2M): 20.54 ± 2.05 held-out. Scratch at T: 15.15 (8-64), 10.23 (4-32), 5.75 (2-16), so capacity matters strongly (2-16 keeps 28%).
- **Plain one-shot L1 pruning ties budget-matched scratch at every size** (3M frames total): 8-64 17.04 vs 18.07 (−1.0, p = 0.64); 4-32 10.89 vs 11.71 (−0.8, p = 0.56); 2-16 6.05 vs 6.00 (+0.06, p = 0.94).
- Inherited vs random weights with the same N = 1M fine-tuning frames: +6.3 at 8-64 (p = 0.015), +1.1 at 4-32 (p = 0.33), +0.8 at 2-16 (p = 0.11).
- No group-lasso arm ran, by the pre-set pilot rule (see decisions).

## Phase D · Space Invaders (hard MinAtar game, 5 seeds)

- 50 jobs (service peak 8.2 GB, no failures). Reference 87.66 ± 12.20 held-out. Scratch at T: 60.99 (8-64), 34.44 (4-32), 22.59 (2-16).
- **Plain one-shot pruning is far worse than scratch here**, with the same 3M total frames: 8-64 22.01 vs 70.53 (−48.5, p = 0.007); 4-32 18.39 vs 35.48 (−17.1, p = 0.006); 2-16 15.74 vs 25.16 (−9.4, p = 0.004). It is also worse than random init with the same 1M fine-tuning frames (−17.1 / −10.9 / −9.4, p ≤ 0.02).
- The cut itself works (validation 9-14 straight after cutting to 8-64, above random play), but fine-tuning stalls: one seed's 8-64 run stays at 17-19 for the full 1M frames, while random init reaches 32 by 200k. Breakout's pruned fine-tunes improve steadily through the same code path.

## Exploratory group-lasso arm on MinAtar (lambda 1e-4)

- 40 jobs, no failures. Group lasso costs reference quality on both games: Breakout 16.92 vs 20.54 plain, Space Invaders 66.65 vs 87.66.
- Breakout: group lasso ties scratch at every size (−0.4 / +0.6 / +0.5, p ≥ 0.45) and beats random init at 8-64 (+6.8, p = 0.002).
- Space Invaders: group lasso removes most of plain pruning's penalty at 4-32 (35.60 vs plain 18.39, +17.2, p = 0.028; vs scratch +0.1, p = 0.99) and halves it at 8-64 (55.14, −15.4 vs scratch, p = 0.079). At 2-16 it is no better than plain (16.66, −8.5 vs scratch, p = 0.054).

## Why do inherited weights hurt on Space Invaders? (diagnostic)

- `scripts/followup_plasticity.py` compares each one-shot L1 starting network (the cut reference) with a random network of the same shape, on the parent's greedy validation states. It writes `plasticity.csv` for Phases C and D.
- Dead units: almost none in either, for all three tasks (dense layer ≤ 8%; conv 0%). Dense weight RMS: pruned 0.15-0.28 vs random 0.02-0.05, a 5-9x gap in every task. Mean |Q|: pruned 0.3-3.5 vs random 0.05-0.18.
- Neither feature separates Space Invaders (inherited weights hurt) from Breakout and grid Snake (inherited weights help). The usual loss-of-plasticity markers (dead units, large weights) are present to the same degree everywhere, so they do not explain the reversal. The cause is left open. Candidates worth testing are resetting the last layers before fine-tuning (as in Nikishin et al. 2022), shrink-and-perturb initialization (Ash & Adams 2020), and checking whether the cut reference's policy is a local strategy that epsilon 0.5 exploration does not escape.
- The first run of this diagnostic hit the 30-minute background limit during its grid-Snake part (the MinAtar table had already been written). The rerun caches each reference's states across its three targets.
