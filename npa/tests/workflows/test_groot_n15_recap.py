"""Hermetic contract tests for the GR00T N1.5 RECAP workflow stages.

These tests use synthetic inputs and fake native components.  They prove the
stage wiring, argument contract, fail-closed identity checks, and credential
handling; they do not establish CUDA execution or policy improvement.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from npa.workflows import groot_n15_offline as offline
from npa.workflows import groot_n15_recap as recap

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "workflows/testing/groot-n15-recap.yaml"
SENTINEL_TOKEN = "sentinel-not-a-real-token-value"


def _render(value: Any, config: dict[str, Any], operation: str) -> Any:
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key == "config.operation":
            return operation
        if key == "run.id":
            return "recap-test-run"
        resolved = config[key.removeprefix("config.")]
        return str(_render(resolved, config, operation))

    previous = None
    while previous != value:
        previous = value
        value = re.sub(r"\{\{\s*([\w.]+)\s*\}\}", replace, value)
    return value


def _stage_argv(operation: str, workspace: Path) -> list[str]:
    spec = yaml.safe_load(SPEC.read_text())
    config = dict(spec["config"])
    config["runtime_workspace"] = str(workspace)
    state = next(
        item
        for item in spec["states"].values()
        if item["params"]["operation"] == operation
    )
    argv = [_render(item, config, operation) for item in state["run"]["argv"]]
    assert argv[:3] == ["python3", "-m", recap.RUNTIME_MODULE]
    return argv[3:]


def test_checked_in_spec_dispatches_every_recap_stage_through_the_parser(
    tmp_path: Path,
) -> None:
    spec = yaml.safe_load(SPEC.read_text())
    operations = [state["params"]["operation"] for state in spec["states"].values()]
    assert operations == list(recap.COMMANDS)
    for operation in operations:
        args = recap._parser().parse_args(_stage_argv(operation, tmp_path))
        recap._validate_all_arguments(args)
        assert args.command == operation
        assert args.feedback_mode == "outcome"
        assert args.input_mode == "reference"
    gpu = {
        name for name, state in spec["states"].items() if state["resources"] == "rtxpro"
    }
    assert {spec["states"][name]["params"]["operation"] for name in gpu} == set(
        recap.GPU_COMMANDS
    )


def test_offline_spec_and_readiness_record_are_unchanged() -> None:
    workflow = ROOT / "workflows/testing/groot-n15-offline-rl.yaml"
    readiness = json.loads(
        (ROOT / "workflows/testing/groot-n15-offline-rl.readiness.json").read_text()
    )
    assert (
        readiness["workflow_sha256"]
        == hashlib.sha256(workflow.read_bytes()).hexdigest()
    )


def test_recap_readiness_record_is_bound_to_the_checked_in_spec() -> None:
    readiness = json.loads(SPEC.with_suffix(".readiness.json").read_text())
    assert readiness["schema_version"] == "workflow-readiness/v1"
    assert readiness["workflow_sha256"] == hashlib.sha256(SPEC.read_bytes()).hexdigest()
    assert readiness["prerequisites"]["target_runtime"]["status"] == "unverified"


def test_only_recap_lets_the_reference_profile_skip_progress(
    tmp_path: Path,
) -> None:
    args = recap._parser().parse_args(_stage_argv("prepare", tmp_path))
    recap._validate_all_arguments(args)
    # The #1041 workflow's own reference rule is unchanged: hybrid only.
    with pytest.raises(ValueError, match="requires hybrid feedback"):
        offline._validate_arguments(args)
    args.feedback_mode = "hybrid"
    offline._validate_arguments(args)
    args.feedback_mode = "progress"
    with pytest.raises(ValueError, match="hybrid or outcome"):
        recap._validate_all_arguments(args)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"feedback_mode": "uniform"}, "observed episode outcomes"),
        ({"model_revision": "main"}, "immutable 40-character"),
        ({"model_revision": "A" * 40}, "immutable 40-character"),
        (
            {"train_weighted_baseline": "true", "weighted_candidate_uri": ""},
            "weighted_candidate_uri",
        ),
        ({"recap_lookahead": "0"}, "positive integer"),
        ({"recap_lookahead": "soon"}, "positive integer"),
        ({"recap_failure_reward": "large"}, "auto"),
        ({"export_parity_tolerance": float("nan")}, "export_parity_tolerance"),
        ({"control_uri": ""}, "control_uri"),
        ({"embedding_batch_size": 0}, "embedding_batch_size"),
    ],
)
def test_recap_arguments_fail_closed_before_gpu_setup(
    tmp_path: Path, override: dict[str, Any], message: str
) -> None:
    args = recap._parser().parse_args(_stage_argv("value", tmp_path))
    for key, value in override.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        recap._validate_recap_arguments(args)


def test_invalid_reward_and_value_settings_fail_validation(tmp_path: Path) -> None:
    args = recap._parser().parse_args(_stage_argv("value", tmp_path))
    args.recap_discount = 0.0
    with pytest.raises(ValueError):
        recap._validate_recap_arguments(args)
    args = recap._parser().parse_args(_stage_argv("value", tmp_path))
    args.recap_success_reward = -5.0
    args.recap_failure_reward = "-1"
    with pytest.raises(ValueError):
        recap._validate_recap_arguments(args)
    args = recap._parser().parse_args(_stage_argv("value", tmp_path))
    args.value_bins = 1
    with pytest.raises(ValueError):
        recap._validate_recap_arguments(args)


def test_arm_identity_binds_schedule_method_and_manifest(tmp_path: Path) -> None:
    args = recap._parser().parse_args(_stage_argv("train", tmp_path))
    common = {"manifest_sha": "a" * 64, "base_sha": "b" * 64, "required_steps": 10}
    control = recap._arm_identity(args, training_method="control", **common)
    assert control != recap._arm_identity(args, training_method="candidate", **common)
    assert control != recap._arm_identity(
        args, training_method="control", **{**common, "required_steps": 11}
    )
    assert control != recap._arm_identity(
        args, training_method="control", **{**common, "manifest_sha": "c" * 64}
    )
    # The control's identity covers only the inputs it trains on; the candidate
    # identity carries labels and value bindings through its manifest digest.
    args.value_epochs = 3
    args.recap_positive_fraction = 0.4
    assert control == recap._arm_identity(args, training_method="control", **common)


def test_native_child_receives_token_but_bootstrap_does_not(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}

    def bootstrap(shim: SimpleNamespace) -> Path:
        seen["bootstrap_command"] = shim.command
        seen["bootstrap_env_has_token"] = "HF_TOKEN" in os.environ
        return tmp_path / "python"

    def run(command: list[str], **kwargs: Any) -> SimpleNamespace:
        seen["child"] = command
        seen["child_env"] = kwargs["env"]
        return SimpleNamespace(returncode=0)

    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    monkeypatch.setattr(offline, "_bootstrap_native_runtime", bootstrap)
    monkeypatch.setattr(recap.subprocess, "run", run)
    monkeypatch.setattr(offline, "_resolve_standard_runtime_args", lambda _args: None)
    argv = _stage_argv("value", tmp_path)
    recap.main(argv)

    assert seen["bootstrap_command"] == "train"
    assert seen["bootstrap_env_has_token"] is False
    assert "HF_TOKEN" not in os.environ
    assert seen["child"][:3] == [str(tmp_path / "python"), "-m", recap.RUNTIME_MODULE]
    assert seen["child"][-1] == "--native"
    assert seen["child_env"]["HF_TOKEN"] == SENTINEL_TOKEN
    assert all(SENTINEL_TOKEN not in item for item in seen["child"])


def test_cpu_stage_gets_neither_gpu_runtime_nor_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setenv("HF_TOKEN", SENTINEL_TOKEN)
    monkeypatch.setattr(
        offline,
        "_bootstrap_native_runtime",
        lambda shim: seen.setdefault("command", shim.command) and tmp_path / "python",
    )
    monkeypatch.setattr(
        recap.subprocess, "run", lambda *_a, **k: seen.setdefault("env", k["env"])
    )
    monkeypatch.setattr(offline, "_resolve_standard_runtime_args", lambda _args: None)
    recap.main(_stage_argv("verify", tmp_path))
    assert seen["command"] == "prepare"
    assert "HF_TOKEN" not in seen["env"]


def _write_dataset(
    root: Path, episodes: dict[int, list[int]], tasks: dict[int, str]
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            }
        )
    )
    (root / "meta/tasks.jsonl").write_text(
        "\n".join(json.dumps({"task_index": k, "task": v}) for k, v in tasks.items())
        + "\n"
    )
    for episode, task_indices in episodes.items():
        pq.write_table(
            pa.table({"task_index": pa.array(task_indices, type=pa.int64())}),
            root / f"data/chunk-000/episode_{episode:06d}.parquet",
        )


def _manifest(success: dict[int, bool | None]) -> SimpleNamespace:
    episodes = [
        SimpleNamespace(
            episode_index=index,
            split="eval" if index >= 4 else "train",
            success=value,
            length=3,
        )
        for index, value in success.items()
    ]
    return SimpleNamespace(episodes=episodes)


def test_episode_outcomes_read_only_outcome_group_task_and_length(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    _write_dataset(
        dataset, {index: [0, 0, 0] for index in range(6)}, {0: "synthetic task"}
    )
    feedback = tmp_path / "feedback.json"
    feedback.write_text(
        json.dumps(
            {
                "episodes": [
                    {
                        "episode_index": index,
                        "group": f"group-{index}",
                        "progress": [0.1] * 3,
                    }
                    for index in range(6)
                ]
            }
        )
    )
    success = {0: True, 1: False, 2: True, 3: False, 4: True, 5: False}
    outcomes, texts = recap._episode_outcomes(dataset, _manifest(success), feedback)

    assert [item.success for item in outcomes] == list(success.values())
    assert {item.task_sha256 for item in outcomes} == {
        hashlib.sha256(b"synthetic task").hexdigest()
    }
    assert list(texts.values()) == ["synthetic task"]
    assert all(not hasattr(item, "progress") for item in outcomes)


def test_episode_outcomes_reject_unknown_outcome_and_multitask_episode(
    tmp_path: Path,
) -> None:
    dataset = tmp_path / "dataset"
    _write_dataset(dataset, {index: [0, 0, 0] for index in range(6)}, {0: "a", 1: "b"})
    feedback = tmp_path / "feedback.json"
    feedback.write_text(
        json.dumps(
            [{"episode_index": index, "group": f"g{index}"} for index in range(6)]
        )
    )
    with pytest.raises(offline.WorkflowArtifactError, match="observed success"):
        recap._episode_outcomes(
            dataset,
            _manifest({0: True, 1: None, 2: True, 3: False, 4: True, 5: False}),
            feedback,
        )
    mixed = tmp_path / "mixed"
    _write_dataset(
        mixed,
        {**{index: [0, 0, 0] for index in range(6)}, 2: [0, 1, 1]},
        {0: "a", 1: "b"},
    )
    with pytest.raises(offline.WorkflowArtifactError, match="exactly one task"):
        recap._episode_outcomes(
            mixed,
            _manifest({0: True, 1: False, 2: True, 3: False, 4: True, 5: False}),
            feedback,
        )


def test_grouped_metrics_and_conditioning_sensitivity() -> None:
    import numpy as np

    target = np.zeros((4, 2, 1), dtype=np.float32)
    mask = np.ones((4, 2), dtype=bool)
    positive = np.full_like(target, 0.5)
    negative = positive.copy()
    negative[0] += 1.0
    grouped = recap._grouped_metrics(
        {"candidate_positive": positive},
        target,
        mask,
        ["positive", "negative", "negative", "positive"],
        ("positive", "negative", "unseen"),
    )
    assert grouped["positive"]["frames"] == 2
    assert grouped["unseen"] == {"frames": 0}
    assert grouped["negative"]["candidate_positive"]["mae"] == pytest.approx(0.5)
    sensitivity = recap._conditioning_sensitivity(positive, negative, mask)
    assert sensitivity["frames_with_any_difference"] == 1
    assert sensitivity["max_abs_positive_minus_negative"] == pytest.approx(1.0)
