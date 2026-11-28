"""CPU stage chain for the RECAP workflow with fake native N1.5 components.

The real reward/return, value cross-fitting (CPU torch), chunk labelling,
recap manifest, conditioning sidecar, export bundle, inference CLI, durable
commit, and readback code run end to end.  Only the GPU-bound pieces are fake:
checkpoint download, backbone feature extraction, native trainer, native
``get_action``, and the git source check.  This is wiring evidence, not native
execution evidence.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from npa.workbench.groot import offline_training, recap_embeddings, recap_infer
from npa.workbench.groot import recap_value
from npa.workbench.groot.offline_feedback import (
    OfflineManifest,
    file_digest,
    prepare_feedback,
)
from npa.workbench.groot.recap_conditioning import ConditioningContract
from npa.workflows import groot_n15_offline as offline
from npa.workflows import groot_n15_recap as recap

KEY = "annotation.human.task_description"
CONFIG_LANGUAGE_KEYS = [KEY]
TASK = "synthetic chain task"
HORIZON = 4
LENGTHS = {0: 7, 1: 6, 2: 8, 3: 6, 4: 7, 5: 9, 6: 6, 7: 8, 8: 7, 9: 6, 10: 8}
SUCCESS = {
    0: True,
    1: False,
    2: True,
    3: False,
    4: True,
    5: False,
    6: True,
    7: False,
    8: True,
    9: False,
    10: True,
}
EVAL = {8, 9, 10}

pytest.importorskip("torch")


class LocalStore:
    """Directory-backed stand-in for the runtime S3 store."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, uri: str) -> Path:
        parsed = offline.S3Uri.parse(uri)
        return self.root / parsed.bucket / parsed.key

    def put_file(self, local: Path, uri: str) -> dict[str, Any]:
        target = self._path(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)
        return {"sha256": offline.sha256_file(local), "bytes": local.stat().st_size}

    def put_json(self, value: dict[str, Any], uri: str) -> dict[str, Any]:
        payload = offline.canonical_json(value).encode()
        target = self._path(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return {"sha256": offline.sha256_bytes(payload), "bytes": len(payload)}

    def get_file(self, uri: str, local: Path) -> None:
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._path(uri), local)

    def get_json(self, uri: str) -> dict[str, Any]:
        return json.loads(self._path(uri).read_text())

    def exists(self, uri: str) -> bool:
        return self._path(uri).is_file()

    def put_directory(self, root: Path, uri: str) -> dict[str, Any]:
        inventory = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            relative = path.relative_to(root).as_posix()
            record = self.put_file(
                path, offline.S3Uri.parse(uri).child(relative).as_uri()
            )
            inventory.append({"path": relative, **record})
        return {"files": inventory, "tree_sha256": offline.tree_digest(inventory)}

    def get_directory(self, uri: str, destination: Path) -> list[Path]:
        source = self._path(uri)
        if not source.is_dir():
            raise offline.WorkflowArtifactError(f"remote prefix has no files: {uri}")
        output = []
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            local = destination / path.relative_to(source)
            local.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, local)
            output.append(local)
        return output


def _write_dataset(root: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "videos").mkdir()
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v2.1",
                "chunks_size": 1000,
                "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            }
        )
    )
    (root / "meta/tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": TASK}) + "\n"
    )
    (root / "meta/modality.json").write_text(
        json.dumps(
            {"annotation": {"human.task_description": {"original_key": "task_index"}}}
        )
    )
    (root / "meta/episodes.jsonl").write_text(
        "\n".join(
            json.dumps({"episode_index": e, "length": n}) for e, n in LENGTHS.items()
        )
        + "\n"
    )
    for episode, length in LENGTHS.items():
        pq.write_table(
            pa.table(
                {
                    "episode_index": pa.array([episode] * length, type=pa.int64()),
                    "frame_index": pa.array(list(range(length)), type=pa.int64()),
                    "task_index": pa.array([0] * length, type=pa.int64()),
                }
            ),
            root / f"data/chunk-000/episode_{episode:06d}.parquet",
        )


def _write_checkpoint(root: Path, decoder: bytes) -> None:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"model_type": "gr00t_n1_5"}))
    (root / "model.safetensors").write_bytes(b"backbone" + decoder)
    (root / "experiment_cfg").mkdir()
    (root / "experiment_cfg/metadata.json").write_text('{"new_embodiment": {}}')


class Leaf:
    def __init__(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class UpstreamComposed:
    """Like the pinned upstream, ``eval()`` flips only the child transforms."""

    def __init__(self) -> None:
        self.transforms = [Leaf(), Leaf()]
        self.training = True

    def eval(self) -> None:
        for leaf in self.transforms:
            leaf.eval()


class FakeNative:
    """Native dataset stand-in with recorded steps and raw observations."""

    def __init__(self, transforms: Any) -> None:
        self.all_steps = [(e, f) for e, n in LENGTHS.items() for f in range(n)]
        self.transforms = transforms

    def get_step_data(self, episode: int, frame: int) -> dict[str, Any]:
        return {
            "video.wrist": np.full((1, 4, 4, 3), frame, dtype=np.uint8),
            "state.left_arm": np.full((1, 7), frame / 10, dtype=np.float32),
            "state.right_arm": np.zeros((1, 7), dtype=np.float32),
            "action.left_arm": np.zeros((HORIZON, 7), dtype=np.float32),
            "action.right_arm": np.zeros((HORIZON, 7), dtype=np.float32),
            KEY: [TASK],
        }


class FakeModel:
    """Action head stand-in whose output reveals arm and advantage marker."""

    OFFSETS = {"base-model": 0.0, "ordinary-bc-control": 0.1, "recap-candidate": 0.3}

    def __init__(self, checkpoint: Path) -> None:
        names = [part for part in checkpoint.parts if part in self.OFFSETS]
        self.offset = (
            self.OFFSETS[names[-1]] if names else self.OFFSETS["recap-candidate"]
        )

    def cuda(self) -> "FakeModel":
        return self

    def eval(self) -> "FakeModel":
        return self

    def get_action(self, batch: dict[str, Any]) -> dict[str, Any]:
        import torch

        prompt = batch["prompt"]
        sign = (
            1.0
            if prompt.endswith("Advantage: positive")
            else (-1.0 if prompt.endswith("Advantage: negative") else 0.0)
        )
        torch_noise = torch.rand(1).item() * 1e-3
        value = self.offset + 0.2 * sign + torch_noise
        return {"action_pred": torch.full((1, HORIZON, 32), value)}


class FakeTransform:
    def set_metadata(self, _metadata: Any) -> None:
        return None

    def eval(self) -> None:
        return None

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        return {"prompt": data[KEY][0]}

    def unapply(self, data: dict[str, Any]) -> dict[str, Any]:
        action = data["action"].numpy()
        return {
            "action.left_arm": action[..., :7],
            "action.right_arm": action[..., 7:14],
        }


def _fake_predict(model, _transform, raw, seed, *, expected_action_dim, action_keys):
    import torch

    torch.manual_seed(seed)
    result = model.get_action({"prompt": raw[KEY][0]})
    return result["action_pred"].float().numpy()[0, :, :expected_action_dim]


def _fake_train_offline(**kwargs: Any) -> dict[str, Any]:
    manifest = OfflineManifest.model_validate_json(
        Path(kwargs["manifest_path"]).read_text()
    )
    bindings = offline_training._validate_conditioning_bindings(
        manifest, kwargs.get("conditioning_bindings")
    )
    output = Path(kwargs["output_dir"])
    _write_checkpoint(output, f"trained-{manifest.mode}".encode())
    receipt: dict[str, Any] = {
        "schema_version": "npa.groot-offline-training/v1",
        "upstream_ref": offline_training.GROOT_N15_REF,
        "training_config": {
            "data_config": kwargs["data_config"],
            "embodiment_tag": kwargs["embodiment_tag"],
            "batch_size": kwargs["batch_size"],
            "learning_rate": kwargs["learning_rate"],
            "seed": kwargs["seed"],
            "video_backend": kwargs["video_backend"],
        },
        "dataset_sha256": manifest.dataset_sha256,
        "base_checkpoint_sha256": offline_training.checkpoint_digest(
            kwargs["base_model"]
        ),
        "optimizer_steps": kwargs["max_steps"],
        "train_frames": sum(e.length for e in manifest.episodes if e.split == "train"),
        "eval_frames": sum(e.length for e in manifest.episodes if e.split == "eval"),
        "objective": offline_training._training_objective(manifest.mode),
    }
    if bindings is not None:
        contract = ConditioningContract.model_validate(
            manifest.conditioning["contract"]
        )
        receipt["conditioning"] = offline_training._write_conditioning_sidecar(
            output, contract, manifest, bindings
        )
    receipt["candidate_checkpoint_sha256"] = offline_training.checkpoint_digest(output)
    (output / "offline-training.json").write_text(json.dumps(receipt))
    return receipt


def _fake_features(*, native, model, collator, steps, batch_size, progress=None):
    from npa.workbench.groot.recap_conditioning import transform_in_training_mode

    # The real _native_dataset must have switched every upstream leaf to eval.
    assert native.transforms.training is True
    assert not transform_in_training_mode(native.transforms)
    del model, collator, batch_size, progress
    episodes = np.asarray([e for e, _ in steps], dtype=np.int64)
    frames = np.asarray([f for _, f in steps], dtype=np.int64)
    remaining = np.asarray([LENGTHS[e] - f for e, f in steps], dtype=np.float32)
    outcome = np.asarray(
        [1.0 if SUCCESS[e] else -1.0 for e, _ in steps], dtype=np.float32
    )
    rng = np.random.default_rng(0)
    features = np.stack(
        [remaining / 10, outcome, *rng.normal(size=(6, len(steps))).astype(np.float32)],
        axis=1,
    ).astype(np.float32)
    states = (frames[:, None] / 10).astype(np.float32)
    return {
        "episode_index": episodes,
        "frame_index": frames,
        "features": features,
        "states": states,
    }


@pytest.fixture
def chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    store = LocalStore(tmp_path / "s3")
    monkeypatch.setattr(offline, "S3Store", lambda: store)
    monkeypatch.setattr(recap, "S3Store", lambda: store)
    workspace = tmp_path / "workspace"
    (workspace / "runtime/Isaac-GR00T/gr00t").mkdir(parents=True)
    prefix = "s3://bucket/run"
    argv = _argv(workspace, prefix)
    args = recap._parser().parse_args(["prepare", *argv])
    recap._validate_all_arguments(args)
    _publish_prepared_inputs(tmp_path, store, args)

    def model_download(_args, destination, token):
        assert token is None
        _write_checkpoint(destination, b"base-decoder")
        return {"model_identity_sha256": "f" * 64, "token_supplied": False}

    monkeypatch.setattr(recap, "_model_download", model_download)
    monkeypatch.setattr(
        offline, "_gpu_runtime_evidence", lambda: {"device_name": "fake"}
    )
    monkeypatch.setattr(
        recap,
        "_native_runtime",
        lambda _args: {
            "DefaultDataCollator": lambda: None,
            "load_data_config": lambda _name: SimpleNamespace(
                modality_config=lambda: {},
                transform=UpstreamComposed,
                language_keys=CONFIG_LANGUAGE_KEYS,
            ),
            "LeRobotSingleDataset": lambda **kwargs: FakeNative(kwargs["transforms"]),
            "EmbodimentTag": lambda tag: tag,
        },
    )
    monkeypatch.setattr(
        offline_training,
        "_load_model",
        lambda _rt, checkpoint, _cfg, _h: FakeModel(Path(checkpoint)),
    )
    monkeypatch.setattr(recap_embeddings, "extract_value_features", _fake_features)
    real_crossfit = recap_value.crossfit_values
    monkeypatch.setattr(
        recap_value,
        "crossfit_values",
        lambda *a, device, **k: real_crossfit(*a, device="cpu", **k),
    )
    monkeypatch.setattr(offline_training, "train_offline", _fake_train_offline)
    monkeypatch.setattr(
        offline,
        "_action_decoder_hashes",
        lambda checkpoint: {
            "decoder": file_digest(Path(checkpoint) / "model.safetensors")
        },
    )
    monkeypatch.setattr(offline, "_predict_action", _fake_predict)
    _fake_infer_runtime(monkeypatch)
    return SimpleNamespace(store=store, argv=argv, workspace=workspace, prefix=prefix)


def _fake_infer_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimpleNamespace(
        action_indices=list(range(HORIZON)), transform=FakeTransform
    )
    runtime = {
        "load_data_config": lambda _name: config,
        "DatasetMetadata": SimpleNamespace(model_validate=lambda value: value),
        "DefaultDataCollator": lambda: lambda samples: samples[0],
    }
    monkeypatch.setattr(recap_infer, "_load_runtime", lambda _source: runtime)
    monkeypatch.setattr(
        recap_infer,
        "_load_checkpoint_model",
        lambda _rt, checkpoint, _cfg, _h: FakeModel(Path(checkpoint)),
    )
    monkeypatch.setattr(
        recap_infer,
        "subprocess",
        SimpleNamespace(
            check_output=lambda command, text: (
                offline.GROOT_REVISION_DEFAULT + "\n" if "rev-parse" in command else ""
            )
        ),
    )

    def run(command: list[str], **_kwargs: Any) -> SimpleNamespace:
        assert command[1:3] == ["-m", "npa.workbench.groot.recap_infer"]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            assert recap_infer.main(command[3:]) == 0
        return SimpleNamespace(stdout=buffer.getvalue(), returncode=0)

    monkeypatch.setattr(recap.subprocess, "run", run)


def _argv(workspace: Path, prefix: str) -> list[str]:
    prepared = f"{prefix}/prepared"
    uris = {
        "prepared-dataset": f"{prepared}/dataset",
        "manifest": f"{prepared}/manifest.json",
        "prepare-receipt": f"{prepared}/provenance.json",
        "prepare-commit": f"{prepared}/commit.json",
        "feedback-output": f"{prepared}/feedback.json",
        "gallery-reference": f"{prepared}/gallery",
        "checkpoint-root": f"{prefix}/checkpoints",
        "candidate": f"{prefix}/candidate",
        "control": f"{prefix}/ordinary-bc-control",
        "weighted-candidate": f"{prefix}/weighted",
        "training-receipt": f"{prefix}/training/receipt.json",
        "training-commit": f"{prefix}/training/commit.json",
        "actions": f"{prefix}/evidence/actions.npz",
        "video": f"{prefix}/evidence/unused.mp4",
        "html": f"{prefix}/evidence/unused.html",
        "evaluation": f"{prefix}/evidence/evaluation.json",
        "media-validation": f"{prefix}/evidence/unused-media.json",
        "gallery": f"{prefix}/evidence/unused-gallery",
        "evidence-commit": f"{prefix}/evidence/commit.json",
        "verify-receipt": f"{prefix}/receipts/readback.json",
        "returns": f"{prefix}/value/returns.parquet",
        "value-features": f"{prefix}/value/features.npz",
        "value-features-commit": f"{prefix}/value/features-commit.json",
        "value-model": f"{prefix}/value/value-model",
        "chunk-labels": f"{prefix}/value/labels.parquet",
        "chunk-label-summary": f"{prefix}/value/labels.json",
        "value-metrics": f"{prefix}/value/metrics.json",
        "value-commit": f"{prefix}/value/commit.json",
        "export": f"{prefix}/export/bundle",
        "export-reload": f"{prefix}/export/reload.json",
    }
    argv = [
        "--workspace",
        str(workspace),
        "--input-mode",
        "standard",
        "--standard-input-config-uri",
        f"{prefix}/standard.json",
        "--feedback-mode",
        "outcome",
        "--action-horizon",
        str(HORIZON),
        "--data-config",
        "npa.workbench.groot.reference_inputs:SingleWristAlohaConfig",
        "--action-target-keys",
        "action.left_arm,action.right_arm",
        "--value-epochs",
        "3",
        "--value-hidden-dim",
        "16",
        "--value-bins",
        "11",
        "--value-batch-size",
        "16",
        "--value-crossfit-folds",
        "2",
        "--batch-size",
        "4",
    ]
    for name, uri in uris.items():
        argv += [f"--{name}-uri", uri]
    return argv


def _publish_prepared_inputs(tmp_path: Path, store: LocalStore, args: Any) -> None:
    dataset = tmp_path / "prepared-dataset"
    _write_dataset(dataset)
    feedback = tmp_path / "feedback.json"
    feedback.write_text(
        json.dumps(
            {
                "schema_version": "npa.groot-feedback/v2",
                "label_protocol": "synthetic observed outcome",
                "label_provenance": "synthetic test fixture",
                "privacy_classification": "public",
                "episodes": [
                    {
                        "episode_index": e,
                        "split": "eval" if e in EVAL else "train",
                        "success": SUCCESS[e],
                        "group": f"group-{e}",
                    }
                    for e in LENGTHS
                ],
            }
        )
    )
    manifest = tmp_path / "manifest.json"
    prepare_feedback(
        dataset, feedback, manifest, action_horizon=HORIZON, mode="outcome"
    )
    outputs = {
        "prepared_dataset": store.put_directory(dataset, args.prepared_dataset_uri),
        "feedback": store.put_file(feedback, args.feedback_output_uri),
        "manifest": store.put_file(manifest, args.manifest_uri),
        "provenance": store.put_json(
            {"source": {"kind": "synthetic"}}, args.prepare_receipt_uri
        ),
    }
    store.put_json(
        {
            "schema_version": offline.SCHEMA_VERSION,
            "kind": "prepare-commit",
            "manifest_sha256": outputs["manifest"]["sha256"],
            "dataset_tree_sha256": outputs["prepared_dataset"]["tree_sha256"],
            "outputs": outputs,
        },
        args.prepare_commit_uri,
    )


def _args(chain: SimpleNamespace, command: str) -> Any:
    args = recap._parser().parse_args([command, *chain.argv])
    recap._validate_all_arguments(args)
    return args


def _run(chain: SimpleNamespace, command: str) -> dict[str, Any]:
    stage = chain.workspace / {"evaluate": "evaluate"}.get(command, command)
    if stage.exists():
        shutil.rmtree(stage)
    operation = {
        "value": recap._value,
        "train": recap._train,
        "evaluate": recap._evaluate,
        "verify": recap._verify,
    }[command]
    return operation(_args(chain, command), token=None)


def test_fake_native_chain_produces_bound_and_read_back_artifacts(chain) -> None:
    value = _run(chain, "value")
    assert value["status"] == "value-labelled"
    labels_commit = chain.store.get_json(f"{chain.prefix}/value/commit.json")
    summary = json.loads(
        (chain.store.root / "bucket/run/value/labels.json").read_text()
    )
    assert summary["counts"]
    metrics = chain.store.get_json(f"{chain.prefix}/value/metrics.json")
    assert metrics["value_source_counts"]["out-of-fold"] == sum(
        n for e, n in LENGTHS.items() if e not in EVAL
    )
    assert metrics["value_source_counts"]["full-train"] == sum(LENGTHS[e] for e in EVAL)
    assert metrics["value"]["counts"]["eval_rows"] == sum(LENGTHS[e] for e in EVAL)

    trained = _run(chain, "train")
    assert trained["status"] == "trained"
    assert trained["arms_reused"] == {
        "ordinary-bc-control": False,
        "recap-candidate": False,
    }
    receipt = json.loads(
        (chain.store.root / "bucket/run/training/receipt.json").read_text()
    )
    assert (
        receipt["conditioning"]["bindings"]["labels_sha256"]
        == labels_commit["labels_sha256"]
    )
    assert all(
        all(checks.values()) for checks in receipt["matched_comparisons"].values()
    )
    assert receipt["arms"]["recap-candidate"]["objective"] == (
        "recap-advantage-conditioned-flow-matching"
    )
    assert (
        receipt["arms"]["ordinary-bc-control"]["objective"]
        == "uniform-behavior-cloning"
    )

    evaluated = _run(chain, "evaluate")
    assert evaluated["conditioning_sensitivity"]["frames_with_any_difference"] == sum(
        LENGTHS[e] for e in EVAL
    )
    assert (
        evaluated["mae"]["candidate_positive"] > evaluated["mae"]["candidate_negative"]
    )
    assert evaluated["export_reload_max_abs_difference"] == pytest.approx(0.0, abs=1e-6)

    verified = _run(chain, "verify")
    assert verified["status"] == "verified"
    readback = chain.store.get_json(f"{chain.prefix}/receipts/readback.json")
    assert readback["commits"]["labels_sha256"] == labels_commit["labels_sha256"]


def test_completed_arms_and_value_commit_are_reused_not_retrained(
    chain, monkeypatch
) -> None:
    _run(chain, "value")
    _run(chain, "train")
    assert _run(chain, "value")["status"] == "value-reused"
    monkeypatch.setattr(
        offline_training,
        "train_offline",
        lambda **_k: pytest.fail("completed arms must be read back, not retrained"),
    )
    assert _run(chain, "train")["arms_reused"] == {
        "ordinary-bc-control": True,
        "recap-candidate": True,
    }


def test_changed_value_settings_refuse_to_overwrite_committed_labels(chain) -> None:
    _run(chain, "value")
    chain.argv += ["--recap-positive-fraction", "0.5"]
    with pytest.raises(offline.WorkflowArtifactError, match="different identity"):
        _run(chain, "value")


def test_evaluate_fails_closed_when_base_bytes_change(chain, monkeypatch) -> None:
    _run(chain, "value")
    _run(chain, "train")

    def moved_branch(_args, destination, token):
        _write_checkpoint(destination, b"different-base-bytes")
        return {"model_identity_sha256": "f" * 64}

    monkeypatch.setattr(recap, "_model_download", moved_branch)
    with pytest.raises(offline.WorkflowArtifactError, match="base checkpoint differs"):
        _run(chain, "evaluate")


def test_verify_detects_tampered_export_bundle(chain) -> None:
    for command in ("value", "train", "evaluate"):
        _run(chain, command)
    sidecar = (
        chain.store.root
        / "bucket/run/export/bundle/experiment_cfg/recap_conditioning.json"
    )
    payload = json.loads(sidecar.read_text())
    payload["bindings"]["labels_sha256"] = hashlib.sha256(b"other").hexdigest()
    sidecar.write_text(json.dumps(payload))
    with pytest.raises(offline.WorkflowArtifactError, match="digest mismatch"):
        _run(chain, "verify")


def test_train_refuses_labels_for_other_dataset_bytes(chain) -> None:
    _run(chain, "value")
    commit_uri = f"{chain.prefix}/value/commit.json"
    commit = chain.store.get_json(commit_uri)
    commit["dataset_sha256"] = "0" * 64
    chain.store.put_json(commit, commit_uri)
    with pytest.raises(offline.WorkflowArtifactError, match="different dataset bytes"):
        _run(chain, "train")


def test_train_and_evaluate_refuse_labels_from_another_prepare_run(chain) -> None:
    _run(chain, "value")
    commit_uri = f"{chain.prefix}/value/commit.json"
    commit = chain.store.get_json(commit_uri)
    commit["prepare_manifest_sha256"] = "0" * 64
    chain.store.put_json(commit, commit_uri)
    with pytest.raises(
        offline.WorkflowArtifactError, match="different prepared manifest"
    ):
        _run(chain, "train")


def test_changed_embedding_batch_size_refuses_committed_features(chain) -> None:
    _run(chain, "value")
    chain.argv += ["--embedding-batch-size", "3"]
    with pytest.raises(offline.WorkflowArtifactError, match="different identity"):
        _run(chain, "value")


def test_evaluate_refuses_labels_from_another_prepare_run(chain) -> None:
    _run(chain, "value")
    _run(chain, "train")
    commit_uri = f"{chain.prefix}/value/commit.json"
    commit = chain.store.get_json(commit_uri)
    commit["prepare_manifest_sha256"] = "0" * 64
    chain.store.put_json(commit, commit_uri)
    with pytest.raises(
        offline.WorkflowArtifactError, match="different prepared manifest"
    ):
        _run(chain, "evaluate")


def test_value_stage_checks_named_config_language_before_features(
    chain, monkeypatch
) -> None:
    monkeypatch.setattr(
        recap_embeddings,
        "extract_value_features",
        lambda **_kwargs: pytest.fail("features must not be extracted"),
    )
    monkeypatch.setitem(globals(), "CONFIG_LANGUAGE_KEYS", ["annotation.other"])
    with pytest.raises(offline.WorkflowArtifactError, match="language_keys"):
        _run(chain, "value")


def test_labels_with_another_split_are_refused() -> None:
    manifest_path = Path(__file__)
    manifest = SimpleNamespace(
        episodes=[
            SimpleNamespace(episode_index=0, split="train", length=2),
            SimpleNamespace(episode_index=1, split="eval", length=1),
        ]
    )
    commit = {"prepare_manifest_sha256": offline.sha256_file(manifest_path)}
    labels = SimpleNamespace(
        episode_index=np.array([0, 0, 1]),
        frame_index=np.array([0, 1, 0]),
        split=np.array(["train", "train", "eval"]),
    )
    recap._check_labels_match_prepare(commit, manifest_path, manifest, labels)
    moved = SimpleNamespace(
        **{**vars(labels), "split": np.array(["train", "train", "train"])}
    )
    with pytest.raises(
        offline.WorkflowArtifactError, match="different train/eval split"
    ):
        recap._check_labels_match_prepare(commit, manifest_path, manifest, moved)
    missing = SimpleNamespace(
        episode_index=np.array([0, 1]),
        frame_index=np.array([0, 0]),
        split=np.array(["train", "eval"]),
    )
    with pytest.raises(
        offline.WorkflowArtifactError, match="cover the prepared frames"
    ):
        recap._check_labels_match_prepare(commit, manifest_path, manifest, missing)


def test_verify_detects_tampered_value_features(chain) -> None:
    for command in ("value", "train", "evaluate"):
        _run(chain, command)
    features = chain.store.root / "bucket/run/value/features.npz"
    features.write_bytes(features.read_bytes() + b"tamper")
    with pytest.raises(offline.WorkflowArtifactError, match="digest mismatch"):
        _run(chain, "verify")


def test_failed_export_reload_reports_child_stderr(chain, monkeypatch) -> None:
    import subprocess

    _run(chain, "value")
    _run(chain, "train")

    def failing(command, **_kwargs):
        raise subprocess.CalledProcessError(
            1, command, output="", stderr="Traceback: synthetic loader failure"
        )

    monkeypatch.setattr(recap.subprocess, "run", failing)
    with pytest.raises(offline.WorkflowArtifactError, match="synthetic loader failure"):
        _run(chain, "evaluate")


def test_value_stage_refuses_a_modified_prepared_dataset(chain) -> None:
    dataset = chain.store.root / "bucket/run/prepared/dataset"
    modality = dataset / "meta/modality.json"
    modality.write_text(
        json.dumps(
            {"annotation": {"human.task_description": {"original_key": "other"}}}
        )
    )
    commit_uri = f"{chain.prefix}/prepared/commit.json"
    commit = chain.store.get_json(commit_uri)
    inventory = offline.directory_inventory(dataset)
    commit["outputs"]["prepared_dataset"]["tree_sha256"] = offline.tree_digest(
        inventory
    )
    chain.store.put_json(commit, commit_uri)
    # Even with a consistent commit tree, the bytes no longer match the manifest.
    with pytest.raises(offline.WorkflowArtifactError, match="bytes differ"):
        _run(chain, "value")


def test_language_contract_rejects_mismatched_data_config(tmp_path) -> None:
    from npa.workbench.groot.recap_conditioning import ConditioningContract

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/modality.json").write_text(
        json.dumps(
            {"annotation": {"human.task_description": {"original_key": "task_index"}}}
        )
    )
    args = SimpleNamespace(
        data_config="npa.workbench.groot.reference_inputs:SingleWristAlohaConfig"
    )
    recap._check_language_contract(args, tmp_path, ConditioningContract())
    other = ConditioningContract(language_key="annotation.human.other")
    with pytest.raises(offline.WorkflowArtifactError):
        recap._check_language_contract(args, tmp_path, other)
    missing = SimpleNamespace(data_config="npa.workbench.groot.no_such_module:Config")
    with pytest.raises(offline.WorkflowArtifactError, match="cannot be imported"):
        recap._check_language_contract(missing, tmp_path, ConditioningContract())
    (tmp_path / "meta/modality.json").write_text(
        json.dumps(
            {"annotation": {"human.task_description": {"original_key": "other"}}}
        )
    )
    with pytest.raises(offline.WorkflowArtifactError, match="resolve from task_index"):
        recap._check_language_contract(args, tmp_path, ConditioningContract())
