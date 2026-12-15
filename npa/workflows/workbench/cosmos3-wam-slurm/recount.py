"""Recount LIBERO-10 trial outcomes from a published CSV or a native eight-worker score directory.

Standard library and CPU only: no GPU, simulator, network, or private receipts.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TASK_IDS = tuple(range(10))
TRIALS_PER_TASK = 50
NATIVE_TIMEOUT_STEPS = 520
WORKERS = 8
THRESHOLD = 0.9
THRESHOLD_SUCCESSES = 450
COLUMNS = ("task_id", "initial_state_index", "success", "simulator_steps")
SCORING_SETTINGS = {
    "seed": 42,
    "workers": WORKERS,
    "envs": 1,
    "trials": TRIALS_PER_TASK,
    "torch_compile_disable": True,
    "require_transfer_receipt": True,
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text())


def _check_trial_steps(trial):
    label = f"task {trial['task_id']}, state {trial['initial_state_index']}"
    steps = trial["simulator_steps"]
    _require(
        type(steps) is int and 0 < steps <= NATIVE_TIMEOUT_STEPS,
        f"invalid step count for {label}",
    )
    if not trial["success"]:
        _require(
            steps == NATIVE_TIMEOUT_STEPS, f"failure before native timeout for {label}"
        )


def _parse_success(value):
    _require(value in {"0", "1"}, f"success must be 0 or 1, found {value!r}")
    return value == "1"


def _parse_trial_row(row, line):
    _require(None not in row, f"unexpected extra field on line {line}")
    try:
        trial = {
            "task_id": int(row["task_id"]),
            "initial_state_index": int(row["initial_state_index"]),
            "success": _parse_success(row["success"]),
            "simulator_steps": int(row["simulator_steps"]),
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid trial row {line}: {error}") from error
    return trial


def _validated_trials(trials):
    expected = {(task, state) for task in TASK_IDS for state in range(TRIALS_PER_TASK)}
    seen = set()
    for trial in trials:
        key = (trial["task_id"], trial["initial_state_index"])
        _require(key in expected, f"unexpected trial {key}")
        _require(key not in seen, f"duplicate trial {key}")
        seen.add(key)
        _check_trial_steps(trial)
    _require(
        len(seen) == len(expected),
        f"expected {len(expected)} trials, found {len(seen)}",
    )
    return sorted(
        trials, key=lambda item: (item["task_id"], item["initial_state_index"])
    )


def read_trial_csv(path):
    """Read and validate a published LIBERO-10 trial CSV.

    Args:
        path: CSV path with columns ``task_id``, ``initial_state_index``,
            ``success`` and ``simulator_steps`` covering all ten tasks once
            per native initial state.

    Returns:
        Trials sorted by task and initial state, each a dict with those keys
        and boolean ``success``.

    Raises:
        ValueError: when the header, coverage, values or step counts break the
            published trial contract.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require(
            tuple(reader.fieldnames or ()) == COLUMNS, f"{path}: unexpected header"
        )
        trials = [
            _parse_trial_row(row, line) for line, row in enumerate(reader, start=2)
        ]
    return _validated_trials(trials)


def _check_settings(settings):
    for field, expected in SCORING_SETTINGS.items():
        observed = settings.get(field)
        _require(
            type(observed) is type(expected) and observed == expected,
            f"unexpected scoring setting {field}: {observed!r}",
        )
    step = settings.get("step")
    _require(type(step) is int and step >= 1, f"unexpected scoring step {step!r}")


def _task_aggregate(task):
    return {
        "task_id": task["task_id"],
        "task_description": task.get("task_description"),
        "episodes": task["episodes"],
        "successes": task["successes"],
        "success_rate": task["success_rate"],
        "episode_results": task["episode_results"],
    }


def _task_trials(task):
    task_id = task["task_id"]
    _require(type(task_id) is int, f"invalid task id {task_id!r}")
    episodes = task.get("episode_results") or []
    _require(
        sorted(item.get("episode") for item in episodes)
        == list(range(TRIALS_PER_TASK)),
        f"trial partition broken for task {task_id}",
    )
    trials = []
    for item in episodes:
        _require(
            type(item["episode"]) is int
            and item["error"] is None
            and type(item.get("success")) is bool,
            f"invalid trial on task {task_id}, state {item.get('episode')}",
        )
        trial = {
            "task_id": task_id,
            "initial_state_index": item["episode"],
            "success": item["success"],
            "simulator_steps": item.get("steps"),
        }
        _check_trial_steps(trial)
        trials.append(trial)
    successes = sum(trial["success"] for trial in trials)
    _require(
        task.get("episodes") == TRIALS_PER_TASK
        and task.get("successes") == successes
        and task.get("success_rate") == successes / TRIALS_PER_TASK,
        f"wrong task {task_id} totals",
    )
    return trials, _task_aggregate(task)


def _summary_trials(summary, worker):
    task_ids = list(range(worker, len(TASK_IDS), WORKERS))
    _require(
        summary.get("task_suite") == "libero_10", f"wrong evaluator on worker {worker}"
    )
    _require(
        summary.get("num_trials_per_task") == TRIALS_PER_TASK,
        f"wrong trials per task on worker {worker}",
    )
    _require(
        summary.get("selected_task_ids") == task_ids,
        f"wrong task partition on worker {worker}",
    )
    results = summary.get("task_results") or []
    _require(
        [task.get("task_id") for task in results] == task_ids,
        f"wrong task results on worker {worker}",
    )
    trials, aggregates = [], []
    for task in results:
        task_trials, aggregate = _task_trials(task)
        trials.extend(task_trials)
        aggregates.append(aggregate)
    expected_episodes = TRIALS_PER_TASK * len(task_ids)
    _require(
        summary.get("total_episodes") == expected_episodes
        and summary.get("total_successes") == sum(trial["success"] for trial in trials),
        f"bad native totals for worker {worker}",
    )
    return trials, aggregates


def _worker_trials(directory, step):
    identity, trials, aggregates = None, [], {}
    for worker in range(WORKERS):
        worker_dir = directory / f"worker-{worker}"
        server_info = _read_json(worker_dir / "server-info.json")
        _require(
            Path(server_info.get("checkpoint", "")).parts[-2:]
            == (f"iter_{step:09d}", "model")
            and (
                server_info.get("seed"),
                server_info.get("action_chunk_size"),
                server_info.get("num_steps"),
                server_info.get("guidance"),
                server_info.get("fps"),
            )
            == (42, 16, 30, 1.0, 20),
            f"worker {worker} loaded the wrong checkpoint or policy settings",
        )
        if identity is None:
            identity = server_info
        _require(server_info == identity, f"worker {worker} loaded a different policy")
        summary = _read_json(worker_dir / "rollouts/summary.json")
        worker_trials, worker_aggregates = _summary_trials(summary, worker)
        trials.extend(worker_trials)
        for aggregate in worker_aggregates:
            _require(
                aggregate["task_id"] not in aggregates,
                f"task {aggregate['task_id']} scored more than once",
            )
            aggregates[aggregate["task_id"]] = aggregate
    _require(
        sorted(aggregates) == list(TASK_IDS), "score directory must cover all ten tasks"
    )
    return trials, [aggregates[task] for task in TASK_IDS]


def _check_quality(quality, step, aggregates):
    total = TRIALS_PER_TASK * len(TASK_IDS)
    successes = sum(aggregate["successes"] for aggregate in aggregates)
    _require(quality.get("step") == step, "quality step differs from scoring settings")
    _require(
        quality.get("full_500_trial_evaluation") is True
        and quality.get("trials") == total,
        "not a full 500-trial evaluation",
    )
    _require(
        quality.get("successes") == successes,
        "aggregate successes differ from native episodes",
    )
    _require(
        quality.get("success_rate") == successes / total,
        "aggregate rate differs from native episodes",
    )
    _require(quality.get("threshold") == THRESHOLD, "unexpected benchmark threshold")
    _require(
        quality.get("threshold_met") is (successes >= THRESHOLD_SUCCESSES),
        "threshold verdict differs from native episodes",
    )
    scored = quality.get("task_results") or []
    _require(
        [_task_aggregate(task) for task in scored] == aggregates,
        "quality task totals differ from native episodes",
    )


def read_native_trials(directory):
    """Read trials and cross-check a native eight-worker score directory.

    Args:
        directory: Score directory holding ``settings.json``, ``quality.json``,
            ``model-hashes.json`` and eight worker directories with rollouts.

    Returns:
        Tuple of validated trials, the per-task aggregates they imply, and the
        scored checkpoint step.

    Raises:
        ValueError: when settings, worker identity, task partition, trials or
            aggregate totals disagree.
        OSError: when a settings, quality or worker file is missing.
    """
    directory = Path(directory)
    settings = _read_json(directory / "settings.json")
    _check_settings(settings)
    quality = _read_json(directory / "quality.json")
    # Match evaluate.py's canonical manifest encoding without loading the model.
    manifest = _read_json(directory / "model-hashes.json")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    _require(
        isinstance(manifest, dict)
        and bool(manifest)
        and quality.get("model_manifest_sha256") == digest,
        "model manifest differs from the evaluation report",
    )
    trials, aggregates = _worker_trials(directory, settings["step"])
    _check_quality(quality, settings["step"], aggregates)
    return _validated_trials(trials), aggregates, settings["step"]


def _wilson(successes, total):
    probability, z = successes / total, 1.959963984540054
    denominator = 1 + z * z / total
    center = (probability + z * z / (2 * total)) / denominator
    radius = (
        z
        * math.sqrt(
            probability * (1 - probability) / total + z * z / (4 * total * total)
        )
        / denominator
    )
    return [center - radius, center + radius]


def _task_summary(trials, task_id, descriptions):
    rows = [trial for trial in trials if trial["task_id"] == task_id]
    successes = sum(trial["success"] for trial in rows)
    return {
        "task_id": task_id,
        "task_description": descriptions.get(task_id),
        "successes": successes,
        "valid_trials": len(rows),
        "timeouts": len(rows) - successes,
        "success_rate": successes / len(rows),
    }


def summarize(trials, aggregates=None, step=None):
    """Summarize validated trials per task and overall.

    Args:
        trials: Validated trials from ``read_trial_csv`` or
            ``read_native_trials``.
        aggregates: Native per-task aggregates, used only for task
            descriptions.
        step: Checkpoint step for a native score directory, otherwise None.

    Returns:
        Dict with per-task successes, timeouts and rates, an overall Wilson
        95% interval, and the 450/500 threshold verdict plus whether the score
        is strictly above 90%.

    Raises:
        ValueError: None. Trials are validated before this point.
    """
    descriptions = {
        aggregate["task_id"]: aggregate["task_description"]
        for aggregate in aggregates or ()
    }
    tasks = [_task_summary(trials, task_id, descriptions) for task_id in TASK_IDS]
    successes = sum(trial["success"] for trial in trials)
    total = len(trials)
    return {
        "step": step,
        "valid_trials": total,
        "successes": successes,
        "timeouts": total - successes,
        "success_rate": successes / total,
        "wilson_95_interval": _wilson(successes, total),
        "threshold": THRESHOLD,
        "threshold_successes": THRESHOLD_SUCCESSES,
        "threshold_met": successes >= THRESHOLD_SUCCESSES,
        "threshold_exceeded": successes > THRESHOLD_SUCCESSES,
        "tasks": tasks,
    }


def write_trial_csv(path, trials):
    """Write sanitized trial rows to a new CSV path.

    Args:
        path: Destination path, which must not already exist.
        trials: Validated trials to export.

    Returns:
        The written path.

    Raises:
        FileExistsError: when the destination exists, so exports never
            overwrite a published or private file.
    """
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for trial in trials:
            writer.writerow(
                [
                    trial["task_id"],
                    trial["initial_state_index"],
                    int(trial["success"]),
                    trial["simulator_steps"],
                ]
            )
    return destination


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Recount LIBERO-10 trials from a published CSV or a native score directory."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="published trials CSV")
    source.add_argument(
        "--score-dir", type=Path, help="native score directory with eight workers"
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        help="write sanitized trials to a new CSV path",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Recount trials and print the summary as JSON.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        The summary dict printed to stdout.

    Raises:
        ValueError: when an input breaks the trial or scoring contract.
        OSError: when an input file is missing and cannot be read.
    """
    args = _parse_args(argv)
    if args.csv is not None:
        trials, aggregates, step = read_trial_csv(args.csv), None, None
    else:
        trials, aggregates, step = read_native_trials(args.score_dir)
    summary = summarize(trials, aggregates, step)
    if args.output_csv is not None:
        summary["output_csv"] = str(write_trial_csv(args.output_csv, trials))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
