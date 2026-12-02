# Snake DQN compression

This study compares small Deep Q-Networks trained directly with networks obtained by removing neurons from a trained reference policy and fine-tuning it. The comparison measures food collected, dense parameter count, training interactions, and single-state CPU inference time.

## Setup

Install the dependencies into a Python 3.11 environment.

```bash
python -m pip install -r requirements.txt
PYTHONPATH=src python -m pytest
```

Run commands from the repository root. Raw run records are stored locally under `runs/`. The experiment notes live in `notes/`, and derived tables and figures live in `results/`.

## Simulator and random baseline

```bash
PYTHONPATH=src python scripts/phase1.py benchmark --workers 1
PYTHONPATH=src python scripts/phase1.py benchmark --workers 14
PYTHONPATH=src python scripts/phase1.py baseline
```

The benchmark measures simulator actions per second. The baseline writes separate run records for the five uniform-action policies.

## Training and checkpoint evaluation

```bash
PYTHONPATH=src python -m snake_rl.launch --config configs/pilot.yaml --workers 14
PYTHONPATH=src python scripts/aggregate.py
```

The launcher expands each architecture and training seed in the configuration into a run. It skips completed runs and archives interrupted attempts before retrying them. Checkpoints and CSV logs are written during training. The selected checkpoint (`final.pt`) is the one with the highest validation mean, with ties resolved in favor of the earlier checkpoint.

Use the separate evaluation command to record showcase games or run the final evaluation after model selection.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.evaluate --showcase --run reference_64-32_s0
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.evaluate --heldout --run reference_64-32_s0
```

Run the fixed reference and scratch sweep, then prune the selected reference checkpoints.

```bash
PYTHONPATH=src python -m snake_rl.launch --config configs/reference.yaml --workers 14
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.evaluate --showcase --run reference_64-32_s{0..4}
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/check_reference.py
PYTHONPATH=src python -m snake_rl.launch --config configs/sweep.yaml --workers 14
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.prune --config configs/prune.yaml --workers 14
PYTHONPATH=src python scripts/aggregate.py
PYTHONPATH=src python scripts/figures.py --split validation --pruning
```

## Final analysis

Train the matched models, then evaluate the final learned policies after checkpoint selection. Run the latency benchmark when training has stopped and the machine is idle. Set `TIMING_CPU` to one available logical CPU.

```bash
PYTHONPATH=src python -m snake_rl.launch --config configs/matched.yaml --workers 14
PYTHONPATH=src python scripts/aggregate.py
mapfile -t final_runs < <(awk -F, '$2 ~ /^(reference|sweep|prune|prune_activation|matched)$/ && $16=="done" {print $1}' results/runs.csv)
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.evaluate --heldout --run "${final_runs[@]}"
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src taskset -c "${TIMING_CPU:?Select an idle logical CPU}" python -m snake_rl.latency
PYTHONPATH=src python scripts/aggregate.py
PYTHONPATH=src python scripts/figures.py --split heldout --pruning
PYTHONPATH=src python scripts/analyze.py
```

## Local presentation

Use Node.js 24. Export the verified results and replays, then build and serve the static site. Once built, the site uses only local assets and can run offline.

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/export_site.py --record-missing
npm ci --prefix site
REQUIRE_EXPORTED_DATA=1 node --test site/tests/parity.test.js
npm run build --prefix site
npm run preview --prefix site
```

Backup WebM clips for head-to-head, training and pruning are in [site/public/media](site/public/media/).

## Written report

The standalone report is in [report/index.html](report/index.html). Regenerate it from the committed results or verify that all report assets match their source revision.

```bash
python scripts/build_report.py
python scripts/build_report.py --check
```

## Follow-up study

A follow-up tests whether the scratch-over-pruning result came from the pruning method or from the task. It covers diagnostic controls and stronger pruning on feature Snake, plus grid-view Snake and two MinAtar games, where network size matters. Results, figures and reproduction commands are in [`followup/FINDINGS.md`](followup/FINDINGS.md). The code lives in `src/followup/` and its tests in `tests/followup/`.
