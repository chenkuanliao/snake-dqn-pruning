"""Write the shared experiment record format."""

import csv
import json
from pathlib import Path

import yaml


TABLE_FIELDS = {
    "episodes": (
        "episode", "env_step", "score", "length", "train_return", "epsilon",
        "death_cause", "wall_time_s",
    ),
    "updates": (
        "update", "env_step", "loss", "mean_q", "max_q", "td_error_mean",
        "grad_norm", "lr",
    ),
    "evals": (
        "env_step", "checkpoint", "val_mean_score", "val_std_score",
        "val_mean_length", "frac_wall", "frac_self", "frac_timeout",
    ),
    "prune_log": (
        "cut", "widths_before", "widths_after", "params_before", "params_after",
        "removed_neurons", "ranking_method", "val_score_before_ft",
        "val_score_after_ft", "ft_env_steps", "cumulative_env_steps", "checkpoint",
    ),
}


def write_json(path: Path, contents: object) -> None:
    """Replace a JSON file atomically so interrupted writes leave valid records."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(contents, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def initialize_run(path: Path, config: dict, *, pruning: bool = False) -> None:
    path.mkdir(parents=True)
    (path / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (path / "checkpoints").mkdir()
    (path / "replays").mkdir()
    for table, fields in TABLE_FIELDS.items():
        if table != "prune_log" or pruning:
            with (path / f"{table}.csv").open("w", newline="", encoding="utf-8") as output:
                csv.writer(output).writerow(fields)


def archive_attempt(path: Path) -> Path:
    """Preserve the contents of an interrupted run before recreating its ID."""
    archive = path.parent / ".attempts" / path.name
    archive.mkdir(parents=True, exist_ok=True)
    attempt = 1
    destination = archive / f"attempt-{attempt}"
    while destination.exists() or destination.is_symlink():
        attempt += 1
        destination = archive / f"attempt-{attempt}"
    path.rename(destination)
    return destination


def append_row(path: Path, table: str, row: dict) -> None:
    fields = TABLE_FIELDS[table]
    if set(row) != set(fields):
        raise ValueError(f"{table} row has incorrect columns: {set(row) ^ set(fields)}")
    with (path / f"{table}.csv").open("a", newline="", encoding="utf-8") as output:
        csv.DictWriter(output, fieldnames=fields).writerow(row)
