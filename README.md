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
