"""Time single-state CPU inference on an idle machine with training stopped."""

import argparse
import json
import os
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns


FINAL_EXPERIMENTS = {"reference", "sweep", "prune", "prune_activation", "matched"}
WARMUP = 1_000
SAMPLES = 10_000


def _select_runs(runs: Path, run_ids: list[str] | None) -> list[Path]:
    if run_ids:
        for run_id in run_ids:
            if Path(run_id).name != run_id or run_id == "..":
                raise ValueError(f"invalid run ID: {run_id!r}")
        paths = [runs / run_id for run_id in dict.fromkeys(run_ids)]
    else:
        paths = sorted(runs.iterdir())

    selected = []
    for path in paths:
        meta_path = path / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("status") == "done" and meta.get("experiment") in FINAL_EXPERIMENTS:
                if not (path / "checkpoints" / "final.pt").is_file():
                    raise ValueError(f"{path.name} is missing checkpoints/final.pt")
                selected.append(path)
                continue
        if run_ids:
            raise ValueError(f"{path.name} is not a completed final experiment run")
    return selected


def _measure(forward, state) -> dict[str, float]:
    for _ in range(WARMUP):
        forward(state)
    durations = []
    for _ in range(SAMPLES):
        start = perf_counter_ns()
        output = forward(state)
        elapsed = perf_counter_ns() - start
        del output
        durations.append(elapsed)
    return {
        "median_us": median(durations) / 1_000,
        "p95_us": quantiles(durations, n=100, method="inclusive")[94] / 1_000,
    }


def _benchmark(model, state) -> dict:
    import numpy as np
    import torch

    layers = tuple((layer.weight.detach().numpy(), layer.bias.detach().numpy()) for layer in model[::2])
    hidden = layers[:-1]
    output_weight, output_bias = layers[-1]
    torch_state = torch.from_numpy(state)

    def numpy_forward(observation):
        for weight, bias in hidden:
            observation = weight @ observation
            observation += bias
            np.maximum(observation, 0, out=observation)
        return output_weight @ observation + output_bias

    with torch.inference_mode():
        np.testing.assert_allclose(
            numpy_forward(state), model(torch_state).numpy(), rtol=1e-5, atol=1e-6, equal_nan=False,
        )
        torch_latency = _measure(model, torch_state)
    return {"torch": torch_latency, "numpy": _measure(numpy_forward, state)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="run directory root")
    parser.add_argument("--run", action="append", help="final experiment run ID, repeatable")
    args = parser.parse_args()

    try:
        affinity_count = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        parser.error("CPU affinity cannot be verified on this platform")
    if affinity_count != 1:
        parser.error(f"expected one logical CPU in affinity, found {affinity_count}; use taskset -c CPU")

    try:
        selected = _select_runs(args.runs, args.run)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not selected:
        parser.error("no completed final experiment runs found")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"

    import torch

    from .env import SnakeEnv
    from .logging import write_json
    from .model import load_checkpoint

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    state = SnakeEnv(seed=0).observe()
    for path in selected:
        model = load_checkpoint(path / "checkpoints" / "final.pt")
        try:
            timings = _benchmark(model, state)
        except AssertionError as error:
            parser.error(f"{path.name}: PyTorch and NumPy outputs disagree: {error}")
        write_json(path / "latency.json", {
            "warmup": WARMUP,
            "samples": SAMPLES,
            "threads": torch.get_num_threads(),
            "affinity_count": affinity_count,
            **timings,
        })
        print(f"{path.name}: wrote latency.json", flush=True)


if __name__ == "__main__":
    main()
