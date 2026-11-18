"""Build or check the offline report from committed experiment results."""

import argparse
import csv
from html import escape
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
TABLES = (
    "retention", "retention_minima", "model_summary", "sweep_heldout", "prune_heldout",
    "prune_validation", "matched_summary", "matched_pairs", "latency_summary", "failure_by_length",
)
FIGURES = {
    "sweep_heldout": (1800, 900), "prune_heldout": (1600, 960), "matched": (1280, 1280),
    "latency": (1600, 960), "failures": (1600, 1896),
}
LABELS = {
    "env_steps": "Interactions per run or cut", "max_steps_without_food": "Moves without food before timeout",
    "food_reward": "Food reward", "collision_reward": "Collision reward",
    "distance_shaping": "Distance shaping coefficient", "eval_every": "Validation interval in interactions",
    "buffer_size": "Replay capacity", "warmup_steps": "Replay warm-up in interactions",
    "update_every": "Interactions per update", "batch_size": "Transitions per batch",
    "target_sync_every": "Interactions per target sync", "gamma": "Discount factor", "lr": "Adam learning rate",
    "epsilon_start": "Initial epsilon", "epsilon_end": "Final epsilon",
    "epsilon_decay_steps": "Linear epsilon decay in interactions",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def number(value, places=3):
    return f"{float(value):,.{places}f}".replace("-", "−")


def integer(value):
    return f"{int(value):,}"


def spread(row, mean, sd, places=3, scale=1):
    if not row[mean]:
        return "Unavailable"
    center = number(float(row[mean]) * scale, places)
    return f"{center} ± {number(float(row[sd]) * scale, places)}" if row[sd] else f"{center} (SD unavailable)"


def metric(row, stem, places=3):
    return spread(row, f"{stem}_mean", f"{stem}_sd", places)


def badge(passes):
    return "Meets line" if passes == "True" else "Below line"


def identity(row):
    return f"{row['route']} · {row['arch']}"


def files(*names):
    return ", ".join(f'<a href="data/{name}.csv" download><code>{name}.csv</code></a>' for name in names)


def chart(name, alt, caption, *sources):
    width, height = FIGURES[name]
    path = f"figures/{name}.png"
    return (f'<figure><a href="{path}" aria-label="Open full-size chart. {escape(alt)}">'
            f'<img src="{path}" width="{width}" height="{height}" alt="{escape(alt)}" loading="lazy"></a>'
            f'<figcaption>{caption} Data from {files(*sources)}.</figcaption></figure>')


def table(caption, headings, rows):
    slug = re.sub(r"[^a-z0-9]+", "-", caption.lower()).strip("-")
    headers = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    body = "\n".join(
        f'<tr><th scope="row">{escape(row[0])}</th>' + "".join(f"<td>{escape(cell)}</td>" for cell in row[1:]) + "</tr>"
        for row in rows
    )
    return (f'<div class="table-wrap" role="region" tabindex="0" aria-labelledby="{slug}">'
            f'<table><caption id="{slug}">{escape(caption)}</caption><thead><tr>{headers}</tr></thead>'
            f'<tbody>\n{body}\n</tbody></table></div>')


def seed_range(seeds):
    return f"{len(seeds):,} seeds ({seeds[0]}–{seeds[-1]})"


def render(methods, data, revision):
    training = methods["reference_training"]
    tuning = methods["pruning_training"]
    timing = methods["latency"]
    sweep = [row for row in data["sweep_heldout"] if row["experiment"] == "sweep"]
    scored = {(row["experiment"], row["arch"]): row for row in data["retention"]}
    minima = {row["experiment"]: row for row in data["retention_minima"]}
    smallest = {route: scored[route, row["architectures"]] for route, row in minima.items()}
    reference = scored["reference", methods["reference_arch"]]
    baseline = scored["baseline", "random"]
    small, pruned = smallest["sweep"], smallest["prune"]
    matched = data["matched_summary"]
    scratch_wins = sum(float(row["pruned_minus_scratch_score_mean"]) < 0 for row in matched)
    sweep_widths = ", ".join(arch for arch in methods["sweep_architectures"] if "-" not in arch)
    cuts = data["prune_heldout"]
    pilot = next(row for row in data["prune_validation"] if row["experiment"] == "prune_activation")
    largest_gap = min(matched, key=lambda row: float(row["pruned_minus_scratch_score_mean"]))
    best_sweep = max(sweep, key=lambda row: float(row["mean_score"]))
    key_models = [(row["experiment"], row["arch"]) for row in (reference, small, pruned)]
    settings = table("DQN and simulator settings", ("Setting", "Reference and scratch", "Per pruning cut"),
                     ((label, str(training[key]), str(tuning[key])) for key, label in LABELS.items()))
    counts = table("Smallest qualifying model by route", ("Route", "Hidden widths", "Parameters", "Food per game ± SD", "Qualifying widths"),
                   ((row["route"], row["arch"], integer(row["param_count"]), spread(row, "mean_score", "sd_score"),
                     minima[route]["n_passing"]) for route, row in smallest.items()))
    sweep_table = table("Held-out scratch sweep by width", ("Hidden widths", "Parameters", "Food per game ± SD", "Retention"),
                        ((row["arch"], integer(row["param_count"]), spread(row, "mean_score", "sd_score"), badge(row["passes"]))
                         for row in sweep))
    prune_table = table("Validation before and after tuning and final held-out score", (
        "Route and widths", "Cut", "Parameters", "Total steps", "Before tuning ± SD", "After tuning ± SD",
        "Held-out ± SD", "Held-out retention", "Decision",
    ), ((identity(row), row["cut"], integer(row["param_count"]), integer(row["env_steps_total"]),
         metric(row, "validation_pre_ft"), metric(row, "validation_post_ft"), spread(row, "heldout_mean", "heldout_sd"),
         f"{number(float(row['retention_fraction']) * 100, 2)}%", badge(row["passes"])) for row in cuts))
    matched_table = table("Matched held-out food per game and paired differences", (
        "Hidden widths", "Parameters", "Steps per route", "Pruned ± SD", "Scratch ± SD", "Pruned minus scratch ± paired SD",
    ), ((row["arch"], integer(row["param_count"]), integer(row["env_steps_total"]), metric(row, "pruned_score"),
         metric(row, "scratch_score"), metric(row, "pruned_minus_scratch_score")) for row in matched))
    time_table = table("Matched training wall time in seconds", (
        "Hidden widths", "Pruned with ancestors ± SD", "Scratch ± SD", "Pruned minus scratch ± paired SD",
    ), ((row["arch"], *(metric(row, stem, 2) for stem in (
        "pruned_train_wall_time_s", "scratch_train_wall_time_s", "pruned_minus_scratch_train_wall_time_s",
    ))) for row in matched))
    models = {(row["experiment"], row["arch"]): row for row in data["model_summary"]}
    profile_headings = (
        "Route and widths", "Steps with ancestors", "Applied actions per game ± SD", "Checkpoint bytes ± SD",
        "Stage seconds ± SD", "Total seconds ± SD",
    )
    profile_rows = {key: (identity(row), integer(row["env_steps_total"]), metric(row, "length_actions", 2),
         metric(row, "checkpoint_bytes", 1), metric(row, "train_wall_time_s", 2),
         metric(row, "total_train_wall_time_s", 2)) for key, row in models.items()}
    profiles = table("Survival, serialized checkpoint size and training cost", profile_headings,
                     (profile_rows[key] for key in [("baseline", "random"), *key_models]))
    all_profiles = table("Survival and cost for all routes", profile_headings, profile_rows.values())
    latency_headings = (
        "Route and widths", "PyTorch median ± SD", "PyTorch p95 ± SD", "NumPy median ± SD", "NumPy p95 ± SD",
    )
    latency_rows = {(row["experiment"], row["arch"]): (identity(row), *(metric(row, f"latency_{backend}_{percentile}_us")
                    for backend in ("torch", "numpy") for percentile in ("median", "p95")))
                    for row in data["latency_summary"]}
    latencies = table("Single-state CPU forward pass in microseconds", latency_headings,
                      (latency_rows[key] for key in key_models))
    all_latencies = table("Forward pass in microseconds for all learned policies", latency_headings, latency_rows.values())
    failures = {(row["experiment"], row["arch"], row["length_bin"], row["death_cause"]): row
                for row in data["failure_by_length"]}
    failure_table = table("Share of all games by termination length and cause in percent", (
        "Route, widths and actions", "Wall ± SD", "Self ± SD", "Timeout ± SD",
    ), ((f"{identity(failures[*key, bucket, 'wall'])} · {bucket}",
         *(spread(failures[*key, bucket, cause], "all_games_share_mean", "all_games_share_sd", 1, 100)
           for cause in ("wall", "self", "timeout")))
        for key in [("baseline", "random"), *key_models] for bucket in ("0–99", "100–299", "300+")))
    assets = "\n".join(f"<li>{files(name)}</li>" for name in TABLES)
    title = (f"{integer(small['param_count'])} parameters, {small['arch']} hidden units, "
             f"{number(small['mean_score'])} held-out food per game")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="A five-seed Snake DQN study of scratch training, structured pruning and CPU inference.">
  <title>How small can a Snake DQN be?</title>
  <link rel="stylesheet" href="report.css">
</head>
<body>
<a class="skip" href="#main">Skip to report</a>
<header class="hero" id="top">
  <div class="wrap">
    <p class="eyebrow">Research report · Reinforcement learning</p>
    <p class="question">How small can a Snake DQN be?</p>
    <h1>{title}</h1>
    <p class="lead">The smallest policy to clear the retention line came from the scratch sweep. The smallest primary pruned policy to clear it had {integer(pruned['param_count'])} parameters. Scratch averaged more food at {scratch_wins} of the {len(matched)} matched sizes.</p>
    <ul class="summary" aria-label="Key results">
      <li><strong>{number(reference['mean_score'])}</strong><span>Reference food per game</span></li>
      <li><strong>{number(reference['threshold'], 4)}</strong><span>Held-out retention line</span></li>
      <li><strong>{scratch_wins} of {len(matched)}</strong><span>Matched means favor scratch</span></li>
    </ul>
  </div>
</header>
<div class="wrap layout">
<nav aria-label="Report contents">
  <p class="eyebrow">Contents</p>
  <ol>
    <li><a href="#question">Question</a></li><li><a href="#methods">Methods</a></li>
    <li><a href="#retention">Retention</a></li><li><a href="#pruning">Pruning</a></li>
    <li><a href="#matched">Matched budgets</a></li><li><a href="#deployment">CPU and footprint</a></li>
    <li><a href="#failures">Failure lengths</a></li><li><a href="#limits">Limitations</a></li>
    <li><a href="#references">References and data</a></li>
  </ol>
</nav>
<main id="main" tabindex="-1">
<section id="question">
  <h2>How much capacity does the policy need?</h2>
  <p>A controller that eats nearly as much food with fewer weights is easier to store and may be cheaper to run. Snake gives us a compact test of two ways to find such a controller. We train small dense networks directly and shrink a reference network by removing whole hidden units. We also compare the two routes at equal final widths and equal interaction budgets.</p>
</section>
<section id="methods">
  <h2>A compact, reproducible control task</h2>
  <h3>Simulator and observation</h3>
  <p>Snake starts at length {methods['initial_snake_length']} near the center of a {methods['grid'][0]} × {methods['grid'][1]} grid, facing right. Coordinates increase rightward and downward. A seeded game generator selects food uniformly from free cells enumerated in row-major order. The {methods['relative_actions']} actions turn left, go straight or turn right relative to heading. Wall and body collisions end the game. Moving into the departing tail is legal. Eating grows the body and resets the starvation counter. Filling the board grants the last food and is recorded in the timeout category. Game length counts applied actions, including the terminal action.</p>
  <p>The policy sees {methods['input_features']} binary float32 features in order. First come immediate danger left, straight and right. Then come food direction and current heading, each encoded left, right, up and down. The network applies fully connected layers with biases and hidden ReLUs, then emits one linear Q-value per action. Dense counts include both weights and biases.</p>
  <h3>Learning reward and evaluation score</h3>
  <p>The learning reward includes {training['food_reward']:+g} for eating, {number(training['collision_reward'], 0)} on collision and, on legal moves, {training['distance_shaping']:g} times the decrease in Manhattan distance to the current food. The reported score counts foods eaten per game. The uniform random baseline samples relative actions. Learned policies take the greedy argmax for evaluation.</p>
  <p>Following the DQN approach of <a href="#mnih">Mnih et al.</a>, epsilon-greedy experience populates replay. The online network learns with Adam and smooth L1 loss against the reward plus discounted maximum target-network Q-value, with the bootstrap removed at termination. A periodically synchronized target network supplies those values.</p>
  {settings}
  <h3>Checkpoint selection and evaluation splits</h3>
  <p>Policy replicates use {seed_range(methods['train_seeds'])}. Each candidate checkpoint plays the same validation games using {seed_range(methods['validation_seeds'])}. The highest validation mean selects the checkpoint per run or cut, with the earlier checkpoint breaking ties. The full interaction budget is charged even if selection chooses an earlier checkpoint. Final policies play {seed_range(methods['heldout_seeds'])} with no checkpoint selection on these games. Methods and exact seed lists are bundled in <a href="data/methods.json" download><code>methods.json</code></a>.</p>
  <p>We first average games within each policy replicate, then average the replicate means. SD means sample standard deviation across replicates. The plotted intervals and table spreads describe seed variability.</p>
</section>
<section id="retention">
  <h2>The scratch sweep found the smallest qualifier</h2>
  <p>The retention criterion is {number(100 * methods['retention_fraction'], 0)}% of the reference mean. The validation diagnostic used its own line of {number(pilot['threshold'], 4)} food per game. For final reporting, the held-out reference score of {spread(reference, 'mean_score', 'sd_score')} sets the held-out line at {number(reference['threshold'], 4)}. This line describes group-mean retention and carries no statistical guarantee. The uniform random baseline averaged {spread(baseline, 'mean_score', 'sd_score')} food per game.</p>
  <p>The sweep trained {len(methods['sweep_architectures'])} architectures from random initialization. It tested single layers and all ordered pairs of widths {sweep_widths}. The reference widths {reference['arch']} also occur in the sweep as a reproducibility check. The {small['param_count']}-parameter model scored {spread(small, 'mean_score', 'sd_score')}. The highest mean in the tested sweep was {spread(best_sweep, 'mean_score', 'sd_score')} at widths {best_sweep['arch']}.</p>
  {counts}
  {chart('sweep_heldout', f"Scatter plot of held-out food per game against dense parameter count. The {small['param_count']}-parameter point clears the retention line.", 'Scratch sweep scores by dense parameter count. Markers distinguish hidden depth and bars show seed SD. The retention table identifies the smallest passing architecture.', 'sweep_heldout', 'retention', 'retention_minima')}
  <details><summary>All scratch sweep scores</summary>{sweep_table}</details>
</section>
<section id="pruning">
  <h2>Fine-tuning recovered much of the early loss</h2>
  <p>Each stage starts from the selected dense parent checkpoint. The primary rule ranks hidden units in each current layer by the sum of absolute outgoing weights. Ties favor the lower original index. Removing a unit removes its incoming and outgoing connections and its bias. The remaining units stay in original order and form a smaller dense network. The successive target widths are {', '.join(methods['pruning_schedule'])}. Each stage gets fresh replay, a fresh optimizer and a deterministic training substream.</p>
  <p>The first-cut ranking pilot uses mean post-ReLU activation over decisions in greedy validation rollouts. It reuses the same initial reference policy, seed and fine-tuning budget as the outgoing-weight cut. The activation rule lost more validation score immediately after cutting, and both rules recovered after tuning. Their held-out scores were close at this width. The table shows the sensitivity result separately from the main pruning chain.</p>
  {prune_table}
  {chart('prune_heldout', 'Validation before and after tuning and final held-out scores for the six primary cuts and the single activation cut.', 'Top panels show validation before and after fine-tuning. Bottom panels show held-out scores with the held-out reference and retention lines. The activation panel covers the first cut only.', 'prune_validation', 'prune_heldout')}
</section>
<section id="matched">
  <h2>Comparing the routes at equal widths and budgets</h2>
  <p>Each scratch model starts from random weights using the reference optimization and exploration settings. Its interaction budget equals the {integer(training['env_steps'])} reference steps plus {integer(tuning['env_steps'])} per cut along the pruned model’s ancestry. Policies are paired by final widths and training seed. We subtract scratch from pruning within each pair before computing the mean and SD.</p>
  {matched_table}
  <p>The largest mean gap occurs at {largest_gap['arch']}, where the paired difference is {metric(largest_gap, 'pruned_minus_scratch_score')} food per game. Seed-level differences can go in either direction. The six group means describe the tested routes. The design leaves the causal effect of pruning alone unresolved.</p>
  {chart('matched', 'Three panels show route scores, paired score differences and paired time differences across all six equal-parameter, equal-step comparisons.', 'The lower panels use pruning minus scratch. Error bars on differences use the spread after pairing. Pruned training times include all ancestors.', 'matched_summary', 'matched_pairs')}
  <details><summary>All matched training times</summary>{time_table}</details>
</section>
<section id="deployment">
  <h2>Parameter counts and measured cost tell different stories</h2>
  <p>These profiles show the reference and the smallest qualifying policies from the scratch sweep and primary pruning. Survival averages applied actions per game, which can include time spent without eating. Serialized checkpoint bytes measure the stored artifact, including its container overhead. Training totals sum elapsed training stages. The paired time differences favor pruning in these runs, but differing job contention limits what they tell us about training speed.</p>
  {profiles}
  <p>The CPU benchmark times one fixed float32 state per checkpoint with {integer(timing['warmup'])} warm-up calls and {integer(timing['samples'])} timed calls per backend. It uses {timing['threads']} thread per backend and pins the process to {timing['affinity_count']} logical CPU. Both backends are prepared before timing. The reported values average each policy’s median and 95th percentile across seeds. Times include ordinary forward-call overhead and exclude the simulator and observation encoding.</p>
  {latencies}
  {chart('latency', 'Four panels show PyTorch and NumPy median and p95 CPU forward times against parameter count by experiment route.', 'Single-state inference on CPU. Bars are seed SDs of per-policy timing percentiles. The smallest passing primary cut remains near the reference in median latency, while the smaller single-layer scratch policy has lower measured medians in both backends.', 'latency_summary')}
  <details><summary>Survival, size and training cost for all models</summary>{all_profiles}</details>
  <details><summary>CPU latency for all learned models</summary>{all_latencies}</details>
  <p>Full precision and all widths are available in {files('model_summary', 'latency_summary')}.</p>
</section>
<section id="failures">
  <h2>Longer runs often end in self-collision</h2>
  <p>Termination length is time in applied actions. The bins are 0–99, 100–299 and 300+. Many random games end at walls in the first band. For the reference and the two smallest qualifying policies highlighted here, the largest joint share is self-collision at 300 or more actions. A long episode can include periods of low food collection.</p>
  {failure_table}
  {chart('failures', 'Heatmap of the share of all games ending at each combination of length band and cause for every route and width.', 'Rows identify policies by route and width. Columns cross applied-action length with wall, self and timeout endings. Cells show the share of all games. The CSV also gives within-band means, SDs and contributing seeds. Conditional shares omit seeds with no games in the band.', 'failure_by_length')}
</section>
<section id="limits">
  <h2>What this experiment can support</h2>
  <p>The minima are the smallest tested qualifiers under this retention definition. The feature design gives policies explicit local danger and direction cues. The conclusions apply to this simulator, reward, feature representation and training recipe. A different observation space, search space or budget might yield different minima.</p>
  <p>{len(methods['train_seeds'])} seeds give a limited view of training variability. Shared game seeds aid comparison, and repeated use of the validation split guides checkpoint selection. The held-out threshold is calibrated from an estimated reference mean. Group means, paired spreads and the ranking pilot are descriptive. The matched routes share width and interactions. They differ in initialization, training schedule and architecture history.</p>
  <p>The CPU measurements cover isolated, single-state forwards. Runtime overhead, network depth, operating conditions and workload shape can all affect latency. Checkpoint files include serialization overhead. The time we report is for the training stages, and a broader search adds its own cost.</p>
  <h3>What we learned during the experiment</h3>
  <p>The simulator throughput check established that game stepping was cheap. Replay sampling, gradient updates and evaluation made training slower. The pilot learned early, and its validation scores fluctuated across later checkpoints. This led to a shared training budget and validation-based selection. The matching-width sweep reproduced the reference checkpoints exactly. When the pruning chain reached narrow layers, losing whole units could nearly erase the learned play before fine-tuning. Recovery brought back much of the score in the wider cuts.</p>
</section>
<section id="references">
  <h2>Peer-reviewed references and data</h2>
  <ol class="references">
    <li id="mnih">V. Mnih et al. (2015). <cite>Human-level control through deep reinforcement learning.</cite> Nature, 518, 529–533. DOI 10.1038/nature14236.</li>
    <li>S. Han, J. Pool, J. Tran and W. Dally (2015). <cite>Learning both weights and connections for efficient neural network.</cite> Advances in Neural Information Processing Systems, 28.</li>
    <li>Z. Liu, M. Sun, T. Zhou, G. Huang and T. Darrell (2019). <cite>Rethinking the value of network pruning.</cite> International Conference on Learning Representations. OpenReview rJlnB3C5Ym.</li>
  </ol>
  <p>Han et al. give background on weight-level compression. The cuts here remove whole units to retain dense layers. Liu et al. motivate comparing pruned architectures with the same architectures trained from scratch. This study makes that comparison for a Snake controller.</p>
  <h3>Download the source tables</h3>
  <p>Tables, methods and figures are exact copies of the committed <code>results/</code> assets from revision <code class="revision">{revision}</code>. Display values are rounded from those files.</p>
  <ul class="downloads">{assets}<li><a href="data/methods.json" download><code>methods.json</code></a></li></ul>
</section>
</main>
</div>
<footer class="wrap"><a href="#top">Back to top ↑</a></footer>
</body>
</html>
"""


class ReportLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            anchor = attributes["id"]
            if anchor in self.ids:
                raise ValueError(f"Duplicate anchor {anchor}")
            self.ids.add(anchor)
        if tag == "img" and not attributes.get("alt", "").strip():
            raise ValueError("Missing figure alternative text")
        for attr in ("href", "src"):
            if attr in attributes:
                self.links.add(attributes[attr])

    def validate(self):
        for link in sorted(self.links):
            if link.startswith("#"):
                if link[1:] not in self.ids:
                    raise ValueError(f"Missing anchor {link}")
                continue
            path = PurePosixPath(link)
            if path.is_absolute() or ":" in link or ".." in path.parts or not (REPORT / path).is_file():
                raise ValueError(f"Invalid local asset {link}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the saved page and assets without writing")
    args = parser.parse_args()
    paths = [*(f"{name}.csv" for name in TABLES), "methods.json", *(f"figures/{name}.png" for name in FIGURES)]
    head = git("rev-parse", "HEAD").decode().strip()
    revision = git("log", "-1", "--format=%H", head, "--", *(f"results/{path}" for path in paths)).decode().strip()
    source = {path: git("show", f"{revision}:results/{path}") for path in paths}
    data = {name: list(csv.DictReader(source[f"{name}.csv"].decode().splitlines())) for name in TABLES}
    html = render(json.loads(source["methods.json"]), data, revision)
    outputs = {path if path.startswith("figures/") else f"data/{path}": content for path, content in source.items()}
    outputs["index.html"] = html.encode()
    for path, content in outputs.items():
        destination = REPORT / path
        if args.check:
            if not destination.is_file() or destination.read_bytes() != content:
                parser.exit(1, f"Missing or stale output: report/{path}\n")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
    links = ReportLinks()
    links.feed(html)
    links.close()
    links.validate()
    print(f"{'Verified' if args.check else 'Built'} report/index.html with {len(source)} committed assets and {len(links.links)} local links.")


if __name__ == "__main__":
    main()
