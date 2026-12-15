"""Exercise the CPU-only LIBERO-10 recount on the published CSV and native fixture score directories."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

RECIPE = Path(__file__).resolve().parents[2] / "workflows/workbench/cosmos3-wam-slurm"
PUBLISHED = (
    Path(__file__).resolve().parents[3]
    / "docs/workbench/evidence/cosmos3-wam-rtx-libero-full500/trials.csv"
)


def _module():
    spec = importlib.util.spec_from_file_location("recount", RECIPE / "recount.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _replace_field(line, index, value):
    fields = line.split(",")
    fields[index] = value
    return ",".join(fields)


def _write_csv(path, lines):
    path.write_text("\n".join(lines) + "\n")
    return path


def _task_result(task, wins):
    episodes = [
        {
            "episode": state,
            "success": state < wins,
            "steps": 280 if state < wins else 520,
            "error": None,
        }
        for state in range(50)
    ]
    return {
        "task_id": task,
        "task_description": f"task {task}",
        "episodes": 50,
        "successes": wins,
        "success_rate": wins / 50,
        "episode_results": episodes,
    }


def _wins(successes):
    base, remainder = divmod(successes, 10)
    return [base + (task < remainder) for task in range(10)]


def _build_score_dir(root, wins_per_task, step):
    tasks = [_task_result(task, wins) for task, wins in enumerate(wins_per_task)]
    settings = {
        "step": step,
        "seed": 42,
        "workers": 8,
        "envs": 1,
        "trials": 50,
        "torch_compile_disable": True,
        "require_transfer_receipt": True,
    }
    _write_json(root / "settings.json", settings)
    manifest = {"model.distcp": {"sha256": "a" * 64, "bytes": 128}}
    _write_json(root / "model-hashes.json", manifest)
    successes = sum(task["successes"] for task in tasks)
    _write_json(
        root / "quality.json",
        {
            "model_manifest_sha256": hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode()
            ).hexdigest(),
            "step": step,
            "trials": 500,
            "successes": successes,
            "success_rate": successes / 500,
            "full_500_trial_evaluation": True,
            "threshold": 0.9,
            "threshold_met": successes >= 450,
            "task_results": tasks,
        },
    )
    for worker in range(8):
        task_ids = list(range(worker, 10, 8))
        results = [task for task in tasks if task["task_id"] in task_ids]
        _write_json(
            root / f"worker-{worker}/server-info.json",
            {
                "checkpoint": f"checkpoints/iter_{step:09d}/model",
                "seed": 42,
                "action_chunk_size": 16,
                "num_steps": 30,
                "guidance": 1.0,
                "fps": 20,
            },
        )
        _write_json(
            root / f"worker-{worker}/rollouts/summary.json",
            {
                "task_suite": "libero_10",
                "total_episodes": 50 * len(task_ids),
                "total_successes": sum(task["successes"] for task in results),
                "num_trials_per_task": 50,
                "selected_task_ids": task_ids,
                "task_results": results,
            },
        )
    return root


def test_published_csv_recounts_429_of_500():
    summary = _module().main(["--csv", str(PUBLISHED)])
    assert summary["valid_trials"] == 500
    assert summary["successes"] == 429
    assert summary["timeouts"] == 71
    assert summary["threshold_met"] is False
    assert summary["threshold_exceeded"] is False
    low, high = summary["wilson_95_interval"]
    assert low < summary["success_rate"] < high < summary["threshold"]
    assert [task["successes"] for task in summary["tasks"]] == [
        48,
        40,
        46,
        39,
        49,
        46,
        35,
        46,
        42,
        38,
    ]
    assert {task["valid_trials"] for task in summary["tasks"]} == {50}


@pytest.mark.parametrize(
    "successes, met, exceeded",
    [(451, True, True), (450, True, False), (429, False, False), (317, False, False)],
)
def test_native_score_dir_supports_1500_and_strict_threshold(
    tmp_path, successes, met, exceeded
):
    root = _build_score_dir(tmp_path / "score", _wins(successes), step=1500)
    summary = _module().main(["--score-dir", str(root)])
    assert summary["step"] == 1500
    assert summary["successes"] == successes
    assert summary["timeouts"] == 500 - successes
    assert summary["threshold_met"] is met
    assert summary["threshold_exceeded"] is exceeded
    assert summary["tasks"][0]["task_description"] == "task 0"


def test_output_csv_is_fresh_and_sanitized(tmp_path):
    module = _module()
    destination = tmp_path / "export/trials.csv"
    summary = module.main(["--csv", str(PUBLISHED), "--output-csv", str(destination)])
    assert summary["output_csv"] == str(destination)
    assert len(destination.read_text().splitlines()) == 501
    assert module.read_trial_csv(destination) == module.read_trial_csv(PUBLISHED)
    with pytest.raises(FileExistsError):
        module.main(["--csv", str(PUBLISHED), "--output-csv", str(destination)])


def test_native_export_matches_published_contract(tmp_path):
    module = _module()
    root = _build_score_dir(tmp_path / "score", _wins(429), step=1500)
    destination = tmp_path / "export/trials.csv"
    module.main(["--score-dir", str(root), "--output-csv", str(destination)])
    trials = module.read_trial_csv(destination)
    assert len(trials) == 500
    assert sum(trial["success"] for trial in trials) == 429


def _drop_row(lines):
    return lines[:-1]


def _duplicate_row(lines):
    return lines + [lines[-1]]


def _rename_header(lines):
    return [_replace_field(lines[0], 3, "steps")] + lines[1:]


def _invalid_success(lines):
    return lines[:1] + [_replace_field(lines[1], 2, "2")] + lines[2:]


def _zero_steps(lines):
    return lines[:1] + [_replace_field(lines[1], 3, "0")] + lines[2:]


def _failure_before_timeout(lines):
    for index, line in enumerate(lines[1:], start=1):
        if line.split(",")[2] == "0":
            return lines[:index] + [_replace_field(line, 3, "519")] + lines[index + 1 :]
    raise AssertionError("published CSV has no failure row")


@pytest.mark.parametrize(
    "corrupt",
    [
        _drop_row,
        _duplicate_row,
        _rename_header,
        _invalid_success,
        _zero_steps,
        _failure_before_timeout,
    ],
)
def test_malformed_csv_is_rejected(tmp_path, corrupt):
    path = _write_csv(
        tmp_path / "trials.csv", corrupt(PUBLISHED.read_text().splitlines())
    )
    with pytest.raises(ValueError):
        _module().main(["--csv", str(path)])


def _settings_seed(root):
    path = root / "settings.json"
    settings = json.loads(path.read_text())
    settings["seed"] = 43
    _write_json(path, settings)


def _changed_model(root):
    _write_json(root / "model-hashes.json", {"other.distcp": {"bytes": 1}})


def _quality_total(root):
    path = root / "quality.json"
    quality = json.loads(path.read_text())
    quality["successes"] += 1
    _write_json(path, quality)


def _quality_episode(root):
    path = root / "quality.json"
    quality = json.loads(path.read_text())
    quality["task_results"][0]["episode_results"][0]["steps"] += 1
    _write_json(path, quality)


def _partition(root):
    path = root / "worker-0/rollouts/summary.json"
    summary = json.loads(path.read_text())
    summary["selected_task_ids"] = [8, 0]
    _write_json(path, summary)


def _duplicate_episode(root):
    path = root / "worker-1/rollouts/summary.json"
    summary = json.loads(path.read_text())
    summary["task_results"][0]["episode_results"][1]["episode"] = 0
    _write_json(path, summary)


def _simulator_error(root):
    path = root / "worker-2/rollouts/summary.json"
    summary = json.loads(path.read_text())
    summary["task_results"][0]["episode_results"][0]["error"] = "simulator crashed"
    _write_json(path, summary)


def _worker_identity(root):
    _write_json(
        root / "worker-7/server-info.json", {"policy": "cosmos3-wam", "step": 1100}
    )


def _worker_total(root):
    path = root / "worker-3/rollouts/summary.json"
    summary = json.loads(path.read_text())
    summary["total_successes"] += 1
    _write_json(path, summary)


@pytest.mark.parametrize(
    "corrupt",
    [
        _settings_seed,
        _changed_model,
        _quality_total,
        _quality_episode,
        _partition,
        _duplicate_episode,
        _simulator_error,
        _worker_identity,
        _worker_total,
    ],
)
def test_native_score_dir_rejects_tampering(tmp_path, corrupt):
    root = _build_score_dir(tmp_path / "score", _wins(451), step=1500)
    corrupt(root)
    with pytest.raises(ValueError):
        _module().main(["--score-dir", str(root)])


def test_native_score_dir_requires_every_worker(tmp_path):
    root = _build_score_dir(tmp_path / "score", _wins(451), step=1500)
    shutil.rmtree(root / "worker-7")
    with pytest.raises(OSError):
        _module().main(["--score-dir", str(root)])


def test_published_1500_csv_matches_evidence():
    evidence = PUBLISHED.parent.parent / "cosmos3-wam-rtx-libero-1500"
    summary = _module().main(["--csv", str(evidence / "trials.csv")])
    result = json.loads((evidence / "results.json").read_text())
    assert summary["successes"] == result["successes"] == 465
    assert summary["timeouts"] == result["timeouts"] == 35
    assert summary["threshold_exceeded"] is result["threshold_exceeded"] is True
    assert [row["successes"] for row in summary["tasks"]] == [
        row["at_1500"] for row in result["matched_states"]
    ]
