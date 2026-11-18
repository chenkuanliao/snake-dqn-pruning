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
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.evaluate --showcase --all
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python scripts/check_reference.py
PYTHONPATH=src python -m snake_rl.launch --config configs/sweep.yaml --workers 14
CUDA_VISIBLE_DEVICES="" PYTHONPATH=src python -m snake_rl.prune --config configs/prune.yaml --workers 14
PYTHONPATH=src python scripts/aggregate.py
PYTHONPATH=src python scripts/figures.py --split validation --pruning
```
