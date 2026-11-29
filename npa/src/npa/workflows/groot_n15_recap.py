"""Run the experimental GR00T N1.5 RECAP-style advantage-conditioning stages.

This module extends the #1041 offline workflow (``groot_n15_offline``) without
changing its stages.  It reuses that module's input contracts, prepared-input
staging, collection-group splits, resumable native trainer, matched
ordinary-behavior-cloning control, and durable readback helpers, then adds:

* ``value``: per-task step/success/failure rewards and discounted return-to-go,
  frozen native N1.5 vision-language features, a distributional value model
  trained on Monte Carlo returns with collection-group cross-fitting, one
  advantage per action chunk, and train-only per-task positive thresholds;
* ``train``: a matched ordinary-BC control and an advantage-conditioned
  candidate trained on every chunk with an explicit ``Advantage: positive`` or
  ``Advantage: negative`` text marker (optionally a weighted-BC baseline);
* ``evaluate``: held-out foundation/control/positive/negative action metrics,
  a reloadable positive-conditioned export, and a fresh-process reload proof;
* ``verify``: independent readback of every committed artifact.

Recorded-data metrics are offline evidence only; nothing here measures robot
rollouts or task success.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping

from npa.workflows import groot_n15_offline as offline
from npa.workflows.groot_n15_offline import (
    S3Store,
    S3Uri,
    WorkflowArtifactError,
    canonical_json,
    sha256_bytes,
    sha256_file,
)

RECAP_SCHEMA_VERSION = "npa.groot-n15-recap-workflow/v1"
RUNTIME_MODULE = "npa.workflows.groot_n15_recap"
COMMANDS = ("prepare", "value", "train", "evaluate", "verify")
GPU_COMMANDS = frozenset({"value", "train", "evaluate"})
# RECAP reads only observed outcomes, so the shipped reference may skip the
# hybrid recipe's annotation-derived progress.
REFERENCE_FEEDBACK_MODES = frozenset({"hybrid", "outcome"})
CONTROL_ARM = "ordinary-bc-control"
CANDIDATE_ARM = "recap-candidate"
WEIGHTED_ARM = "weighted-bc-baseline"
_VALUE_CODE = (
    "recap_labels.py",
    "recap_value.py",
    "recap_embeddings.py",
)
_TRAINING_CODE = ("offline_training.py", "recap_conditioning.py", "offline_feedback.py")


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    """Return the #1041 stage parser extended with RECAP configuration."""

    parser = offline._parser(commands=COMMANDS)
    parser.description = __doc__
    recap = parser.add_argument_group("RECAP round one")
    recap.add_argument("--reward-config-uri", default="")
    recap.add_argument("--recap-discount", type=float, default=1.0)
    recap.add_argument("--recap-lookahead", default="episode")
    recap.add_argument("--recap-step-reward", type=float, default=-1.0)
    recap.add_argument("--recap-success-reward", type=float, default=0.0)
    recap.add_argument("--recap-failure-reward", default="auto")
    recap.add_argument("--recap-positive-fraction", type=float, default=0.3)
    recap.add_argument(
        "--recap-threshold-scope", choices=("task", "global"), default="task"
    )
    recap.add_argument("--value-bins", type=int, default=201)
    recap.add_argument("--value-hidden-dim", type=int, default=512)
    recap.add_argument("--value-epochs", type=int, default=50)
    recap.add_argument("--value-batch-size", type=int, default=256)
    recap.add_argument("--value-learning-rate", type=float, default=1e-3)
    recap.add_argument("--value-weight-decay", type=float, default=1e-4)
    recap.add_argument("--value-crossfit-folds", type=int, default=5)
    recap.add_argument(
        "--value-target-encoding", choices=("two-hot", "hl-gauss"), default="two-hot"
    )
    recap.add_argument("--value-seed", type=int, default=0)
    recap.add_argument("--value-patience", type=int, default=5)
    recap.add_argument("--embedding-batch-size", type=int, default=16)
    recap.add_argument(
        "--train-weighted-baseline", choices=("true", "false"), default="false"
    )
    recap.add_argument("--export-parity-tolerance", type=float, default=1e-3)
    for name in (
        "returns",
        "value-features",
        "value-features-commit",
        "value-model",
        "chunk-labels",
        "chunk-label-summary",
        "value-metrics",
        "value-commit",
        "export",
        "export-reload",
    ):
        recap.add_argument(f"--{name}-uri", required=True)
    recap.add_argument("--weighted-candidate-uri", default="")
    return parser


def _lookahead(value: str) -> int | str:
    if value == "episode":
        return value
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(
            "recap_lookahead must be 'episode' or a positive integer"
        ) from exc
    if parsed < 1:
        raise ValueError("recap_lookahead must be 'episode' or a positive integer")
    return parsed


def _reward_config_from_args(args: argparse.Namespace) -> Any:
    from npa.workbench.groot.recap_labels import (
        REWARD_CONFIG_SCHEMA,
        RewardConfig,
        TaskRewardSpec,
    )

    failure: float | str = args.recap_failure_reward
    if failure != "auto":
        try:
            failure = float(failure)
        except ValueError as exc:
            raise ValueError("recap_failure_reward must be 'auto' or a number") from exc
    return RewardConfig(
        schema_version=REWARD_CONFIG_SCHEMA,
        discount=args.recap_discount,
        lookahead=_lookahead(args.recap_lookahead),
        threshold_scope=args.recap_threshold_scope,
        default=TaskRewardSpec(
            task_sha256=None,
            step_reward=args.recap_step_reward,
            success_reward=args.recap_success_reward,
            failure_reward=failure,
            positive_fraction=args.recap_positive_fraction,
        ),
        tasks=[],
    )


def _value_config_from_args(args: argparse.Namespace) -> Any:
    from npa.workbench.groot.recap_value import ValueTrainingConfig

    return ValueTrainingConfig(
        bins=args.value_bins,
        hidden_dim=args.value_hidden_dim,
        epochs=args.value_epochs,
        batch_size=args.value_batch_size,
        learning_rate=args.value_learning_rate,
        weight_decay=args.value_weight_decay,
        seed=args.value_seed,
        target_encoding=args.value_target_encoding,
        crossfit_folds=args.value_crossfit_folds,
        patience=args.value_patience,
    )


def _validate_all_arguments(args: argparse.Namespace) -> None:
    """Apply the shared #1041 checks, allowing outcome-only reference input."""

    offline._validate_arguments(args, reference_feedback_modes=REFERENCE_FEEDBACK_MODES)
    _validate_recap_arguments(args)


def _validate_recap_arguments(args: argparse.Namespace) -> None:
    """Fail before any GPU setup when the RECAP configuration is unusable."""

    if args.feedback_mode not in {"outcome", "hybrid"}:
        raise ValueError(
            "RECAP needs observed episode outcomes; use feedback_mode outcome or hybrid"
        )
    if not args.control_uri:
        raise ValueError("RECAP requires control_uri for the matched ordinary-BC arm")
    if args.train_weighted_baseline == "true" and not args.weighted_candidate_uri:
        raise ValueError("train_weighted_baseline requires weighted_candidate_uri")
    if args.embedding_batch_size < 1:
        raise ValueError("embedding_batch_size must be positive")
    if (
        not math.isfinite(args.export_parity_tolerance)
        or args.export_parity_tolerance < 0
    ):
        raise ValueError("export_parity_tolerance must be finite and nonnegative")
    if not args.reward_config_uri:
        _reward_config_from_args(args)
    _value_config_from_args(args)
    revision = str(args.model_revision)
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("model_revision must be an immutable 40-character commit hash")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _code_sha256(names: tuple[str, ...]) -> str:
    """Bind stage identity to the exact library source that computes it."""

    import npa.workbench.groot as package

    root = Path(package.__file__).resolve().parent
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode() + b"\0")
        digest.update(bytes.fromhex(sha256_file(root / name)))
    return digest.hexdigest()


def _identity(payload: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json(dict(payload)).encode("utf-8"))


def _peak_gpu_memory_bytes() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except ImportError:
        return None
    return None


def _release_gpu_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _measured(started: float) -> dict[str, Any]:
    return {
        "wall_seconds": round(time.monotonic() - started, 3),
        "peak_gpu_memory_allocated_bytes": _peak_gpu_memory_bytes(),
        "kind": "measured",
    }


def _verified_prepare(
    args: argparse.Namespace, store: S3Store, stage: Path
) -> tuple[Path, Path, Path, dict[str, Any], dict[str, Any]]:
    """Read back prepared inputs and bind them to their prepare commit."""

    commit = store.get_json(args.prepare_commit_uri)
    outputs = offline._prepare_commit_outputs(commit)
    dataset, manifest_path, provenance = offline._download_prepared_inputs(args, stage)
    feedback_path = stage / "feedback.json"
    store.get_file(args.feedback_output_uri, feedback_path)
    if sha256_file(manifest_path) != outputs["manifest"].get("sha256"):
        raise WorkflowArtifactError("prepared manifest differs from its prepare commit")
    if sha256_file(feedback_path) != outputs["feedback"].get("sha256"):
        raise WorkflowArtifactError("prepared feedback differs from its prepare commit")
    tree = offline.tree_digest(offline.directory_inventory(dataset))
    if tree != outputs["prepared_dataset"].get("tree_sha256"):
        raise WorkflowArtifactError("prepared dataset differs from its prepare commit")
    return dataset, manifest_path, feedback_path, provenance, commit


def _feedback_groups(feedback_path: Path) -> dict[int, str]:
    payload = json.loads(feedback_path.read_text())
    records = payload.get("episodes") if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise WorkflowArtifactError("prepared feedback has no episode records")
    groups: dict[int, str] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("group"), str):
            raise WorkflowArtifactError("prepared feedback episode lacks a group")
        groups[int(record["episode_index"])] = record["group"]
    return groups


def _episode_tasks(
    dataset: Path, episodes: list[int]
) -> tuple[dict[int, str], dict[str, str]]:
    """Return each episode's single task digest and the digest -> text mapping.

    The native reader resolves language through ``task_index`` and
    ``meta/tasks.jsonl``; the RECAP reward/threshold configuration uses the
    same resolution so its per-task semantics match what the policy reads.
    """

    import pyarrow.parquet as parquet

    from npa.workbench.groot.offline_feedback import _bound_dataset_path
    from npa.workbench.groot.recap_labels import task_sha256

    info = json.loads((dataset / "meta" / "info.json").read_text())
    texts: dict[int, str] = {}
    for line in (dataset / "meta" / "tasks.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if type(row.get("task_index")) is not int or not isinstance(
            row.get("task"), str
        ):
            raise WorkflowArtifactError(
                "tasks.jsonl rows need integer task_index and text"
            )
        texts[row["task_index"]] = row["task"]
    chunk_size = int(info["chunks_size"])
    result: dict[int, str] = {}
    digests: dict[str, str] = {}
    for episode in episodes:
        path = _bound_dataset_path(
            dataset,
            "data",
            info["data_path"],
            {"episode_chunk": episode // chunk_size, "episode_index": episode},
        )
        values = set(
            parquet.read_table(path, columns=["task_index"])["task_index"].to_pylist()
        )
        if len(values) != 1:
            raise WorkflowArtifactError(
                "RECAP round one requires exactly one task per episode"
            )
        index = values.pop()
        if index not in texts:
            raise WorkflowArtifactError("episode task_index is absent from tasks.jsonl")
        digest = task_sha256(texts[index])
        result[episode] = digest
        digests[digest] = texts[index]
    return result, digests


def _episode_outcomes(
    dataset: Path, manifest: Any, feedback_path: Path
) -> tuple[list[Any], dict[str, str]]:
    """Read only outcome, split, group, task, and length for each episode."""

    from npa.workbench.groot.recap_labels import EpisodeOutcome, validate_outcomes

    groups = _feedback_groups(feedback_path)
    indices = [episode.episode_index for episode in manifest.episodes]
    tasks, texts = _episode_tasks(dataset, indices)
    outcomes = []
    for episode in manifest.episodes:
        if not isinstance(episode.success, bool):
            raise WorkflowArtifactError(
                "RECAP requires an observed success/failure outcome for every episode"
            )
        if episode.episode_index not in groups:
            raise WorkflowArtifactError("prepared feedback lacks an episode group")
        outcomes.append(
            EpisodeOutcome(
                episode_index=episode.episode_index,
                split=episode.split,
                group=groups[episode.episode_index],
                success=episode.success,
                task_sha256=tasks[episode.episode_index],
                length=episode.length,
            )
        )
    validate_outcomes(outcomes)
    return outcomes, texts


def _check_language_contract(
    args: argparse.Namespace, dataset: Path, contract: Any
) -> None:
    """Require the marker's language key and the reward task column to agree.

    The marker is appended to ``contract.language_key`` and per-task rewards
    are keyed by the ``task_index`` text, so the prepared modality must resolve
    that annotation from ``task_index`` and a ``module:Class`` data config that
    declares ``language_keys`` must declare exactly that key.
    """

    import importlib

    modality = json.loads((dataset / "meta" / "modality.json").read_text())
    subkey = contract.language_key.removeprefix("annotation.")
    annotation = (modality.get("annotation") or {}).get(subkey)
    if (
        not isinstance(annotation, dict)
        or annotation.get("original_key") != "task_index"
    ):
        raise WorkflowArtifactError(
            "RECAP requires the conditioned language annotation to resolve from task_index"
        )
    module_name, separator, class_name = args.data_config.partition(":")
    if not separator:
        return
    try:
        profile = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError) as exc:
        raise WorkflowArtifactError("RECAP data_config cannot be imported") from exc
    declared = getattr(profile, "language_keys", None)
    if declared is not None and list(declared) != [contract.language_key]:
        raise WorkflowArtifactError(
            "RECAP data_config language_keys must be exactly the conditioned key"
        )


def _check_loaded_config_language(
    runtime: Mapping[str, Any], args: argparse.Namespace, contract: Any
) -> None:
    """Check the native-loaded data config, including named built-in configs."""

    config = runtime["load_data_config"](args.data_config)
    declared = getattr(config, "language_keys", None)
    if declared is None or list(declared) != [contract.language_key]:
        raise WorkflowArtifactError(
            "RECAP data_config language_keys must be exactly the conditioned key"
        )


def _check_labels_match_prepare(
    value_commit: Mapping[str, Any], manifest_path: Path, manifest: Any, labels: Any
) -> None:
    """Refuse labels computed for another prepare run or train/eval split."""

    if value_commit.get("prepare_manifest_sha256") != sha256_file(manifest_path):
        raise WorkflowArtifactError(
            "value labels were computed for a different prepared manifest"
        )
    splits = {episode.episode_index: episode.split for episode in manifest.episodes}
    expected = {
        (episode.episode_index, frame)
        for episode in manifest.episodes
        for frame in range(episode.length)
    }
    rows = list(
        zip(
            [int(item) for item in labels.episode_index],
            [int(item) for item in labels.frame_index],
            [str(item) for item in labels.split],
        )
    )
    identities = {(episode, frame) for episode, frame, _ in rows}
    if identities != expected or len(rows) != len(expected):
        raise WorkflowArtifactError("value labels do not cover the prepared frames")
    if any(splits[episode] != split for episode, _, split in rows):
        raise WorkflowArtifactError("value labels use a different train/eval split")


def _reward_config(
    args: argparse.Namespace, store: S3Store, stage: Path
) -> tuple[Any, str]:
    from npa.workbench.groot.recap_labels import load_reward_config

    if args.reward_config_uri:
        path = stage / "reward-config.json"
        store.get_file(args.reward_config_uri, path)
        return load_reward_config(path), "operator-reward-config"
    return _reward_config_from_args(args), "workflow-arguments"


def _model_download(
    args: argparse.Namespace, destination: Path, token: str | None
) -> dict[str, Any]:
    from npa.workbench.groot.model_source import download_checkpoint

    return download_checkpoint(
        args.model_repository, args.model_revision, destination, token=token
    )


def _native_runtime(args: argparse.Namespace) -> dict[str, Any]:
    from npa.workbench.groot.offline_training import GROOT_N15_REF, _load_native_runtime

    if GROOT_N15_REF != args.groot_revision:
        raise WorkflowArtifactError("workflow N1.5 revision differs from adapter pin")
    groot = Path(args.workspace).resolve() / "runtime" / "Isaac-GR00T"
    return _load_native_runtime(groot)


def _native_dataset(
    runtime: Mapping[str, Any], args: argparse.Namespace, dataset: Path
) -> tuple[Any, Any]:
    config = runtime["load_data_config"](args.data_config)
    native = runtime["LeRobotSingleDataset"](
        dataset_path=str(dataset),
        modality_configs=config.modality_config(),
        transforms=config.transform(),
        embodiment_tag=runtime["EmbodimentTag"](args.embodiment_tag),
        video_backend=args.video_backend,
    )
    native.transforms.eval()
    return native, config


def _check_native_alignment(native: Any, manifest: Any) -> list[tuple[int, int]]:
    """Prove native step order matches the manifest's episode/frame identities."""

    expected = {
        (episode.episode_index, frame)
        for episode in manifest.episodes
        for frame in range(episode.length)
    }
    steps = [(int(episode), int(frame)) for episode, frame in native.all_steps]
    if len(steps) != len(expected) or set(steps) != expected:
        raise WorkflowArtifactError(
            "native dataset frames differ from prepared manifest"
        )
    return steps


# ---------------------------------------------------------------------------
# value: returns, native features, distributional value, chunk labels
# ---------------------------------------------------------------------------


def _value(args: argparse.Namespace, *, token: str | None) -> dict[str, Any]:
    """Train the value model and label one advantage per action chunk."""

    import numpy as np

    from npa.workbench.groot.offline_feedback import OfflineManifest, dataset_digest
    from npa.workbench.groot.offline_training import _load_model, checkpoint_digest
    from npa.workbench.groot.recap_embeddings import (
        align_features,
        extract_value_features,
        features_identity,
        read_features,
        write_features,
    )
    from npa.workbench.groot.recap_labels import (
        build_chunk_labels,
        build_returns_table,
        denormalize_values,
        normalize_returns,
        reward_config_sha256,
        write_chunk_labels,
        write_returns_table,
    )
    from npa.workbench.groot.recap_value import (
        crossfit_values,
        save_value_model,
        value_metrics,
    )

    started = time.monotonic()
    stage = offline._new_directory(Path(args.workspace).resolve() / "value")
    store = S3Store()
    dataset, manifest_path, feedback_path, provenance, prepare_commit = (
        _verified_prepare(args, store, stage)
    )
    manifest = OfflineManifest.model_validate_json(manifest_path.read_text())
    dataset_sha = dataset_digest(dataset)
    if dataset_sha != manifest.dataset_sha256:
        raise WorkflowArtifactError("prepared dataset bytes differ from the manifest")
    outcomes, task_texts = _episode_outcomes(dataset, manifest, feedback_path)
    from npa.workbench.groot.recap_conditioning import (
        ConditioningContract,
        validate_task_texts,
    )

    contract = ConditioningContract()
    validate_task_texts(list(task_texts.values()), contract)
    external_code = offline._install_external_runtime_code(args, store, stage)
    _check_language_contract(args, dataset, contract)
    reward_config, reward_source = _reward_config(args, store, stage)
    reward_sha = reward_config_sha256(reward_config)
    value_config = _value_config_from_args(args)
    base = stage / "base-model"
    model_evidence = _model_download(args, base, token)
    base_sha = checkpoint_digest(base)
    feature_bindings = {
        "dataset_sha256": dataset_sha,
        "base_checkpoint_sha256": base_sha,
        "groot_revision": args.groot_revision,
        "data_config": args.data_config,
        "embodiment_tag": args.embodiment_tag,
        "video_backend": args.video_backend,
        # bf16 backbone outputs depend on batch composition.
        "embedding_batch_size": str(args.embedding_batch_size),
        "precision": "bf16-autocast",
        "external_code_sha256": args.external_code_sha256 or "none",
        "code_sha256": _code_sha256(("recap_embeddings.py",)),
    }
    feature_id = features_identity(feature_bindings)
    stage_identity = _identity(
        {
            "kind": "recap-value",
            "manifest_sha256": sha256_file(manifest_path),
            "feedback_sha256": sha256_file(feedback_path),
            "features_identity": feature_id,
            "reward_config_sha256": reward_sha,
            "value_config": value_config.model_dump(mode="json"),
            "code_sha256": _code_sha256(_VALUE_CODE),
        }
    )
    if store.exists(args.value_commit_uri):
        existing = store.get_json(args.value_commit_uri)
        if existing.get("stage_identity_sha256") != stage_identity:
            raise WorkflowArtifactError(
                "existing value commit has a different identity; use a new run prefix"
            )
        _readback_value_commit(args, store, existing, stage / "reused")
        return {"status": "value-reused", "stage_identity_sha256": stage_identity}

    returns = build_returns_table(outcomes, reward_config)
    returns_path = stage / "returns.parquet"
    write_returns_table(returns, returns_path)

    runtime_evidence = offline._gpu_runtime_evidence()
    runtime = _native_runtime(args)
    _check_loaded_config_language(runtime, args, contract)
    features_path = stage / "value-features.npz"
    features_reused = False
    if store.exists(args.value_features_commit_uri):
        features_commit = store.get_json(args.value_features_commit_uri)
        if features_commit.get("features_identity_sha256") != feature_id:
            raise WorkflowArtifactError(
                "existing value features have a different identity; use a new run prefix"
            )
        offline._verify_object(
            store,
            args.value_features_uri,
            str(features_commit.get("sha256", "")),
            features_path,
        )
        features_reused = True
    else:
        native, config = _native_dataset(runtime, args, dataset)
        steps = _check_native_alignment(native, manifest)
        model = (
            _load_model(runtime, base, config, manifest.action_horizon).cuda().eval()
        )
        extraction_started = time.monotonic()
        arrays = extract_value_features(
            native=native,
            model=model,
            collator=runtime["DefaultDataCollator"](),
            steps=steps,
            batch_size=args.embedding_batch_size,
            progress=lambda done, total: (
                print(f"value features {done}/{total}", flush=True)
                if done == total or done % 500 < args.embedding_batch_size
                else None
            ),
        )
        extraction_seconds = round(time.monotonic() - extraction_started, 3)
        del model
        _release_gpu_memory()
        features_sha = write_features(features_path, arrays)
        record = store.put_file(features_path, args.value_features_uri)
        if record["sha256"] != features_sha:
            raise WorkflowArtifactError(
                "uploaded value features differ from local bytes"
            )
        store.put_json(
            {
                "schema_version": RECAP_SCHEMA_VERSION,
                "kind": "value-features-commit",
                "features_identity_sha256": feature_id,
                "bindings": feature_bindings,
                "sha256": features_sha,
                "rows": int(arrays["features"].shape[0]),
                "feature_dim": int(arrays["features"].shape[1]),
                "state_dim": int(arrays["states"].shape[1]),
                "extraction_wall_seconds": extraction_seconds,
            },
            args.value_features_commit_uri,
        )
    arrays = read_features(features_path)
    features, states = align_features(
        arrays, returns.episode_index, returns.frame_index
    )
    norm_targets, clip_count = normalize_returns(
        returns.return_to_go, returns.task_sha256, returns.support
    )
    is_train = returns.split == "train"
    fit = crossfit_values(
        features,
        states,
        norm_targets,
        returns.group,
        is_train,
        value_config,
        device="cuda",
        strata=returns.success,
    )
    values_raw = denormalize_values(
        fit.values_norm, returns.task_sha256, returns.support
    )
    labels = build_chunk_labels(returns, values_raw, fit.value_source, reward_config)
    labels_path = stage / "chunk-labels.parquet"
    summary_path = stage / "chunk-label-summary.json"
    write_chunk_labels(labels, labels_path, summary_path)
    success_by_episode = {item.episode_index: item.success for item in outcomes}
    metrics = value_metrics(
        fit.probs,
        fit.values_norm,
        norm_targets,
        returns.episode_index,
        returns.frame_index,
        success_by_episode,
        returns.task_sha256,
        is_train,
        ~is_train,
        value_config.bins,
        value_config.target_encoding,
        value_config.hl_gauss_sigma_bins,
    )
    value_dir = stage / "value-model"
    value_metadata = {
        "base_checkpoint_sha256": base_sha,
        "features_identity_sha256": feature_id,
        "reward_config_sha256": reward_sha,
        "fold_assignment_sha256": _identity(
            {str(key): int(value) for key, value in fit.fold_assignment.items()}
        ),
        "support": {
            key: [float(low), float(high)]
            for key, (low, high) in returns.support.items()
        },
        "discount": float(reward_config.discount),
        "train_groups": sorted(set(returns.group[is_train].tolist())),
    }
    value_json_sha = save_value_model(value_dir, fit.full_model, value_metadata)
    # Persist the fold models so out-of-fold training values can be re-derived.
    for fold, fold_model in sorted(fit.fold_models.items()):
        save_value_model(
            value_dir / "folds" / f"fold-{fold}",
            fold_model,
            {
                **value_metadata,
                "fold": int(fold),
                "held_out_groups": sorted(
                    group
                    for group, index in fit.fold_assignment.items()
                    if index == fold
                ),
            },
        )
    metrics_payload = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-value-metrics",
        "scope": "held-out evaluation episodes; recorded data only",
        "value": metrics,
        "support_clip_count": int(clip_count),
        "value_source_counts": {
            str(name): int(np.sum(fit.value_source == name))
            for name in sorted(set(fit.value_source.tolist()))
        },
        "fold_histories": _jsonable(
            {str(fold): history for fold, history in fit.fold_histories.items()}
        ),
        "full_model_history": _jsonable(fit.full_model.history),
        "label_summary": json.loads(summary_path.read_text()),
        "reward_source": reward_source,
        "measured_stage": _measured(started),
        "runtime": runtime_evidence,
        "features_reused": features_reused,
        "custom_code": external_code,
        "robot_evaluation_performed": False,
    }
    records = {
        "returns": store.put_file(returns_path, args.returns_uri),
        "value_model": store.put_directory(value_dir, args.value_model_uri),
        "chunk_labels": store.put_file(labels_path, args.chunk_labels_uri),
        "chunk_label_summary": store.put_file(
            summary_path, args.chunk_label_summary_uri
        ),
        "value_metrics": store.put_json(metrics_payload, args.value_metrics_uri),
    }
    commit = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-value-commit",
        "stage_identity_sha256": stage_identity,
        "prepare_manifest_sha256": prepare_commit.get("manifest_sha256"),
        "dataset_sha256": dataset_sha,
        "base_checkpoint_sha256": base_sha,
        "model_identity_sha256": model_evidence["model_identity_sha256"],
        "features_identity_sha256": feature_id,
        "reward_config_sha256": reward_sha,
        "value_model_json_sha256": value_json_sha,
        "labels_sha256": records["chunk_labels"]["sha256"],
        "outputs": records,
    }
    store.put_json(commit, args.value_commit_uri)
    summary = metrics_payload["label_summary"]
    return {
        "status": "value-labelled",
        "stage_identity_sha256": stage_identity,
        "labels_sha256": records["chunk_labels"]["sha256"],
        "label_counts": summary.get("counts"),
        "heldout_value_mae": metrics.get("mae") if isinstance(metrics, dict) else None,
    }


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value)
        return value
    except TypeError:
        return json.loads(json.dumps(value, default=str))


def _readback_value_commit(
    args: argparse.Namespace, store: S3Store, commit: Mapping[str, Any], stage: Path
) -> dict[str, Any]:
    """Independently read back every value-stage artifact named by its commit."""

    if commit.get("kind") != "recap-value-commit":
        raise WorkflowArtifactError("value commit is malformed")
    outputs = commit.get("outputs")
    if not isinstance(outputs, dict):
        raise WorkflowArtifactError("value commit lacks output inventory")
    stage.mkdir(parents=True, exist_ok=False)
    readback = {
        "returns": offline._verify_object(
            store,
            args.returns_uri,
            str(outputs["returns"]["sha256"]),
            stage / "returns.parquet",
        ),
        "value_model": offline._verify_directory(
            store,
            args.value_model_uri,
            str(outputs["value_model"]["tree_sha256"]),
            stage / "value-model",
        ),
        "chunk_labels": offline._verify_object(
            store,
            args.chunk_labels_uri,
            str(outputs["chunk_labels"]["sha256"]),
            stage / "chunk-labels.parquet",
        ),
        "chunk_label_summary": offline._verify_object(
            store,
            args.chunk_label_summary_uri,
            str(outputs["chunk_label_summary"]["sha256"]),
            stage / "chunk-label-summary.json",
        ),
        "value_metrics": offline._verify_object(
            store,
            args.value_metrics_uri,
            str(outputs["value_metrics"]["sha256"]),
            stage / "value-metrics.json",
        ),
    }
    if readback["chunk_labels"]["sha256"] != commit.get("labels_sha256"):
        raise WorkflowArtifactError("value commit does not bind its chunk labels")
    return readback


# ---------------------------------------------------------------------------
# train: matched control, conditioned candidate, optional weighted baseline
# ---------------------------------------------------------------------------


def _arm_identity(
    args: argparse.Namespace,
    *,
    manifest_sha: str,
    base_sha: str,
    training_method: str,
    required_steps: int,
) -> str:
    """Extend #1041's resume identity with schedule and training-code identity."""

    return _identity(
        {
            "resume_identity_sha256": offline._resume_identity(
                args,
                manifest_sha=manifest_sha,
                base_checkpoint_sha=base_sha,
                training_method=training_method,
            ),
            "required_optimizer_steps": required_steps,
            "complete_train_passes": args.complete_train_passes,
            "training_code_sha256": _code_sha256(_TRAINING_CODE),
        }
    )


def _train_arm(
    args: argparse.Namespace,
    store: S3Store,
    *,
    arm: str,
    arm_uri: str,
    manifest_path: Path,
    base: Path,
    base_sha: str,
    dataset: Path,
    output: Path,
    training_method: str,
    required_steps: int,
    conditioning_bindings: Mapping[str, str] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Train one arm, or read back its completed identity-matched result."""

    from npa.workbench.groot.offline_feedback import file_digest
    from npa.workbench.groot.offline_training import checkpoint_digest, train_offline

    manifest_sha = file_digest(manifest_path)
    identity = _arm_identity(
        args,
        manifest_sha=manifest_sha,
        base_sha=base_sha,
        training_method=training_method,
        required_steps=required_steps,
    )
    checkpoint_root = S3Uri.parse(args.checkpoint_root_uri).child(arm)
    commit_uri = checkpoint_root.child("arm-commit.json").as_uri()
    if store.exists(commit_uri):
        commit = store.get_json(commit_uri)
        if commit.get("arm_identity_sha256") != identity:
            raise WorkflowArtifactError(
                f"completed {arm} arm has a different identity; use a new run prefix"
            )
        offline._verify_directory(
            store, arm_uri, str(commit.get("tree_sha256")), output
        )
        receipt = json.loads((output / "offline-training.json").read_text())
        if receipt.get("candidate_checkpoint_sha256") != checkpoint_digest(output):
            raise WorkflowArtifactError(
                f"completed {arm} checkpoint differs from receipt"
            )
        return receipt, True
    resume = offline._restore_checkpoint(
        store, checkpoint_root.as_uri(), output, manifest_sha, identity
    )
    groot = Path(args.workspace).resolve() / "runtime" / "Isaac-GR00T"
    extra: dict[str, Any] = {}
    if conditioning_bindings is not None:
        extra["conditioning_bindings"] = dict(conditioning_bindings)
    receipt = train_offline(
        dataset_root=dataset,
        manifest_path=manifest_path,
        groot_source=groot,
        base_model=base,
        output_dir=output,
        data_config=args.data_config,
        embodiment_tag=args.embodiment_tag,
        max_steps=required_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.training_seed,
        video_backend=args.video_backend,
        checkpoint_steps=args.checkpoint_interval_steps,
        resume_from_checkpoint=resume,
        checkpoint_sync=offline._checkpoint_sync(
            store, checkpoint_root.as_uri(), manifest_sha, identity
        ),
        **extra,
    )
    before = offline._action_decoder_hashes(base)
    after = offline._action_decoder_hashes(output)
    if set(before) != set(after) or not any(
        before[key] != after[key] for key in before
    ):
        raise WorkflowArtifactError(
            f"{arm} training did not change an action decoder tensor"
        )
    inventory = store.put_directory(output, arm_uri)
    store.put_json(
        {
            "schema_version": RECAP_SCHEMA_VERSION,
            "kind": "recap-arm-commit",
            "arm": arm,
            "arm_identity_sha256": identity,
            "manifest_sha256": manifest_sha,
            "tree_sha256": inventory["tree_sha256"],
            "checkpoint_sha256": receipt["candidate_checkpoint_sha256"],
        },
        commit_uri,
    )
    return receipt, False


def _matched(reference: Mapping[str, Any], other: Mapping[str, Any]) -> dict[str, bool]:
    config_a, config_b = reference["training_config"], other["training_config"]
    return {
        "same_dataset_sha256": reference["dataset_sha256"] == other["dataset_sha256"],
        "same_base_checkpoint_sha256": reference["base_checkpoint_sha256"]
        == other["base_checkpoint_sha256"],
        "same_optimizer_steps": reference["optimizer_steps"]
        == other["optimizer_steps"],
        "same_train_frames": reference["train_frames"] == other["train_frames"],
        "same_eval_frames": reference["eval_frames"] == other["eval_frames"],
        "same_batch_size": config_a["batch_size"] == config_b["batch_size"],
        "same_learning_rate": config_a["learning_rate"] == config_b["learning_rate"],
        "same_seed": config_a["seed"] == config_b["seed"],
        "same_video_backend": config_a["video_backend"] == config_b["video_backend"],
    }


def _same_frame_partition(first: Any, second: Any) -> bool:
    def partition(manifest: Any) -> list[tuple[int, str, int]]:
        return sorted((e.episode_index, e.split, e.length) for e in manifest.episodes)

    return partition(first) == partition(second)


def _train(args: argparse.Namespace, *, token: str | None) -> dict[str, Any]:
    """Train matched control and RECAP-conditioned candidate from one base."""

    from npa.workbench.groot.offline_feedback import (
        OfflineManifest,
        build_recap_manifest,
    )
    from npa.workbench.groot.offline_training import (
        checkpoint_digest,
        conditioned_checkpoint_digest,
    )
    from npa.workbench.groot.recap_conditioning import (
        SIDECAR_RELATIVE_PATH,
        ConditioningContract,
        contract_sha256,
        load_sidecar,
    )
    from npa.workbench.groot.recap_labels import labels_by_episode, read_chunk_labels

    started = time.monotonic()
    stage = offline._new_directory(Path(args.workspace).resolve() / "train")
    store = S3Store()
    dataset, manifest_path, _feedback, _provenance, _commit = _verified_prepare(
        args, store, stage
    )
    manifest = OfflineManifest.model_validate_json(manifest_path.read_text())
    value_commit = store.get_json(args.value_commit_uri)
    value_readback = _readback_value_commit(args, store, value_commit, stage / "value")
    if value_commit.get("dataset_sha256") != manifest.dataset_sha256:
        raise WorkflowArtifactError(
            "value labels were computed for different dataset bytes"
        )
    labels = read_chunk_labels(stage / "value" / "chunk-labels.parquet")
    _check_labels_match_prepare(value_commit, manifest_path, manifest, labels)
    external_code = offline._install_external_runtime_code(args, store, stage)
    base = stage / "base-model"
    model_evidence = _model_download(args, base, token)
    base_sha = checkpoint_digest(base)
    if base_sha != value_commit.get("base_checkpoint_sha256"):
        raise WorkflowArtifactError(
            "policy base checkpoint differs from the value-feature checkpoint"
        )
    contract = ConditioningContract()
    bindings = {
        "labels_sha256": str(value_commit["labels_sha256"]),
        "value_model_sha256": str(value_commit["value_model_json_sha256"]),
        "reward_config_sha256": str(value_commit["reward_config_sha256"]),
        "groot_revision": args.groot_revision,
        "base_checkpoint_sha256": base_sha,
    }
    recap_manifest_path = stage / "recap-conditioned-manifest.json"
    build_recap_manifest(
        manifest_path,
        labels_by_episode(labels),
        contract,
        {
            key: bindings[key]
            for key in ("labels_sha256", "value_model_sha256", "reward_config_sha256")
        },
        recap_manifest_path,
    )
    recap_manifest = OfflineManifest.model_validate_json(
        recap_manifest_path.read_text()
    )
    control_manifest_path = stage / "ordinary-bc-manifest.json"
    offline._ordinary_bc_manifest(manifest_path, control_manifest_path)
    control_manifest = OfflineManifest.model_validate_json(
        control_manifest_path.read_text()
    )
    if not _same_frame_partition(recap_manifest, control_manifest):
        raise WorkflowArtifactError("control and candidate frame partitions differ")
    train_frames = sum(e.length for e in manifest.episodes if e.split == "train")
    steps_per_pass = math.ceil(train_frames / args.batch_size)
    required_steps = steps_per_pass * args.complete_train_passes
    runtime_evidence = offline._gpu_runtime_evidence()
    arms: dict[str, dict[str, Any]] = {}
    reused: dict[str, bool] = {}
    timings: dict[str, float] = {}
    plan = [
        (
            CONTROL_ARM,
            args.control_uri,
            control_manifest_path,
            "ordinary-behavior-cloning-control",
            None,
        ),
        (
            CANDIDATE_ARM,
            args.candidate_uri,
            recap_manifest_path,
            "recap-advantage-conditioned-candidate",
            bindings,
        ),
    ]
    if args.train_weighted_baseline == "true":
        plan.append(
            (
                WEIGHTED_ARM,
                args.weighted_candidate_uri,
                manifest_path,
                f"{manifest.mode}-weighted-baseline",
                None,
            )
        )
    for arm, uri, arm_manifest, method, arm_bindings in plan:
        arm_started = time.monotonic()
        arms[arm], reused[arm] = _train_arm(
            args,
            store,
            arm=arm,
            arm_uri=uri,
            manifest_path=arm_manifest,
            base=base,
            base_sha=base_sha,
            dataset=dataset,
            output=stage / arm,
            training_method=method,
            required_steps=required_steps,
            conditioning_bindings=arm_bindings,
        )
        timings[arm] = round(time.monotonic() - arm_started, 3)
    candidate_dir = stage / CANDIDATE_ARM
    contract_loaded, sidecar = load_sidecar(
        candidate_dir,
        expected_groot_revision=args.groot_revision,
        expected_candidate_checkpoint_sha256=checkpoint_digest(candidate_dir),
    )
    if contract_sha256(contract_loaded) != contract_sha256(contract):
        raise WorkflowArtifactError(
            "candidate sidecar records a different marker contract"
        )
    for key, value in bindings.items():
        if sidecar.get("bindings", {}).get(key) != value:
            raise WorkflowArtifactError(f"candidate sidecar binding differs: {key}")
    matched = {
        name: _matched(arms[CANDIDATE_ARM], receipt)
        for name, receipt in arms.items()
        if name != CANDIDATE_ARM
    }
    for name, checks in matched.items():
        if not all(checks.values()):
            raise WorkflowArtifactError(f"{name} is not matched to the RECAP candidate")
    receipt = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-training",
        "objective": "recap-advantage-conditioned-flow-matching",
        "arms": arms,
        "arms_reused_from_completed_commit": reused,
        "matched_comparisons": matched,
        "same_frame_partition": True,
        "freeze_policy": {
            "tune_llm": False,
            "tune_visual": False,
            "tune_projector": True,
            "tune_diffusion_model": True,
            "identical_across_arms": True,
        },
        "conditioning": {
            "contract_sha256": contract_sha256(contract),
            "sidecar_relative_path": SIDECAR_RELATIVE_PATH,
            "sidecar_sha256": sha256_file(candidate_dir / SIDECAR_RELATIVE_PATH),
            "conditioned_checkpoint_sha256": conditioned_checkpoint_digest(
                candidate_dir
            ),
            "bindings": bindings,
        },
        "value_commit": {
            "stage_identity_sha256": value_commit.get("stage_identity_sha256"),
            "labels_readback": value_readback["chunk_labels"],
        },
        "base_checkpoint_sha256": base_sha,
        "model_identity_sha256": model_evidence["model_identity_sha256"],
        "complete_schedule": {
            "train_frames": train_frames,
            "per_device_batch_size": args.batch_size,
            "steps_per_complete_pass": steps_per_pass,
            "complete_train_passes": args.complete_train_passes,
            "required_optimizer_steps": required_steps,
        },
        "runtime": runtime_evidence,
        "measured_stage": {**_measured(started), "arm_wall_seconds": timings},
        "source": {
            "n1_5_repository": args.groot_repository,
            "n1_5_revision": args.groot_revision,
            "flash_attention_revision": offline.FLASH_ATTENTION_REVISION,
            "custom_code": external_code,
        },
        "robot_evaluation_performed": False,
    }
    receipt_path = stage / "recap-training.json"
    receipt_path.write_text(canonical_json(receipt))
    record = store.put_file(receipt_path, args.training_receipt_uri)
    commit = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-training-commit",
        "training_receipt_sha256": record["sha256"],
        "base_checkpoint_sha256": base_sha,
        "candidate_checkpoint_sha256": arms[CANDIDATE_ARM][
            "candidate_checkpoint_sha256"
        ],
        "control_checkpoint_sha256": arms[CONTROL_ARM]["candidate_checkpoint_sha256"],
        "weighted_checkpoint_sha256": arms.get(WEIGHTED_ARM, {}).get(
            "candidate_checkpoint_sha256"
        ),
        "conditioned_checkpoint_sha256": receipt["conditioning"][
            "conditioned_checkpoint_sha256"
        ],
        "labels_sha256": bindings["labels_sha256"],
        "value_stage_identity_sha256": value_commit.get("stage_identity_sha256"),
        "arm_trees": {
            arm: offline.tree_digest(offline.directory_inventory(stage / arm))
            for arm in arms
        },
    }
    store.put_json(commit, args.training_commit_uri)
    return {
        "status": "trained",
        "optimizer_steps": required_steps,
        "candidate_checkpoint_sha256": commit["candidate_checkpoint_sha256"],
        "control_checkpoint_sha256": commit["control_checkpoint_sha256"],
        "arms_reused": reused,
    }


# ---------------------------------------------------------------------------
# evaluate: held-out actions, export, fresh-process reload
# ---------------------------------------------------------------------------


def _grouped_metrics(
    predictions: Mapping[str, Any],
    target: Any,
    mask: Any,
    labels: list[str],
    values: tuple[str, ...],
) -> dict[str, Any]:
    import numpy as np

    result: dict[str, Any] = {}
    label_array = np.asarray(labels)
    for value in values:
        rows = label_array == value
        if not rows.any():
            result[value] = {"frames": 0}
            continue
        result[value] = {
            "frames": int(rows.sum()),
            **{
                name: offline._metrics(array[rows], target[rows], mask[rows])
                for name, array in predictions.items()
            },
        }
    return result


def _conditioning_sensitivity(
    positive: Any, negative: Any, mask: Any
) -> dict[str, Any]:
    import numpy as np

    expanded = np.broadcast_to(mask[..., None], positive.shape)
    difference = np.abs(positive - negative)[expanded]
    per_frame = np.abs(positive - negative).reshape(len(positive), -1).max(axis=1)
    return {
        "mean_abs_positive_minus_negative": float(difference.mean()),
        "max_abs_positive_minus_negative": float(difference.max()),
        "frames_with_any_difference": int((per_frame > 0).sum()),
        "frames": int(len(positive)),
    }


def _observation_npz(raw: Mapping[str, Any], path: Path) -> None:
    import numpy as np

    payload = {}
    for key, value in offline._inference_input(raw).items():
        if key.startswith("annotation."):
            payload[key] = np.asarray([str(item) for item in value])
        else:
            payload[key] = np.asarray(value)
    np.savez(path, **payload)


def _export_reload_environment(stage: Path) -> dict[str, str]:
    """Make the verified run-local adapter importable in a fresh process."""
    environment = dict(os.environ)
    installed = stage / "external-code" / "site"
    if installed.is_dir():
        paths = [str(installed.resolve())]
        paths.extend(filter(None, environment.get("PYTHONPATH", "").split(os.pathsep)))
        environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def _export_reload_proof(
    args: argparse.Namespace,
    *,
    export_dir: Path,
    raw: Mapping[str, Any],
    seed: int,
    expected_positive: Any,
    action_keys: tuple[str, ...],
    stage: Path,
) -> dict[str, Any]:
    """Reload the export in a fresh process through the minimal inference CLI."""

    import numpy as np

    observation = stage / "reload-observation.npz"
    _observation_npz(raw, observation)
    groot = Path(args.workspace).resolve() / "runtime" / "Isaac-GR00T"
    results: dict[str, Any] = {}
    outputs: dict[str, Any] = {}
    for indicator in ("positive", "negative"):
        output = stage / f"reload-{indicator}.npz"
        command = [
            sys.executable,
            "-m",
            "npa.workbench.groot.recap_infer",
            "--checkpoint",
            str(export_dir),
            "--groot-source",
            str(groot),
            "--data-config",
            args.data_config,
            "--embodiment-tag",
            args.embodiment_tag,
            "--observation",
            str(observation),
            "--output",
            str(output),
            "--indicator",
            indicator,
            "--seed",
            str(seed),
        ]
        try:
            completed = subprocess.run(
                command,
                check=True,
                text=True,
                capture_output=True,
                env=_export_reload_environment(stage),
            )
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "")[-4000:]
            raise WorkflowArtifactError(
                f"fresh-process export reload failed ({indicator}):\n{detail}"
            ) from None
        summary_lines = [
            line for line in completed.stdout.splitlines() if line.startswith("{")
        ]
        if not summary_lines:
            raise WorkflowArtifactError("export reload produced no JSON summary")
        results[indicator] = json.loads(summary_lines[-1])
        with np.load(output, allow_pickle=False) as arrays:
            if not all(key in arrays for key in action_keys):
                raise WorkflowArtifactError("export reload lacks declared action keys")
            outputs[indicator] = np.concatenate(
                [np.asarray(arrays[key], dtype=np.float32) for key in action_keys],
                axis=-1,
            ).reshape(expected_positive.shape)
    positive, negative = outputs["positive"], outputs["negative"]
    if not np.isfinite(positive).all() or not np.isfinite(negative).all():
        raise WorkflowArtifactError("export reload produced non-finite actions")
    parity = float(np.abs(positive - expected_positive).max())
    if parity > args.export_parity_tolerance:
        raise WorkflowArtifactError(
            "fresh-process export reload differs from the evaluated positive prediction"
        )
    gap = float(np.abs(positive - negative).max())
    if gap <= 0:
        raise WorkflowArtifactError("export reload ignores the advantage marker")
    return {
        "fresh_process": True,
        "entrypoint": "python -m npa.workbench.groot.recap_infer",
        "summaries": results,
        "max_abs_difference_vs_evaluate_positive": parity,
        "tolerance": args.export_parity_tolerance,
        "max_abs_positive_minus_negative": gap,
        "seed": seed,
    }


def _evaluate(args: argparse.Namespace, *, token: str | None) -> dict[str, Any]:
    """Compare base, control, and positive/negative candidate on held-out data."""

    import numpy as np

    from npa.workbench.groot.offline_feedback import OfflineManifest
    from npa.workbench.groot.offline_training import (
        _load_model,
        checkpoint_digest,
        conditioned_checkpoint_digest,
    )
    from npa.workbench.groot.recap_conditioning import (
        NEGATIVE,
        POSITIVE,
        apply_indicator,
        load_sidecar,
    )
    from npa.workbench.groot.recap_infer import export_bundle, verify_export_bundle
    from npa.workbench.groot.recap_labels import read_chunk_labels

    started = time.monotonic()
    stage = offline._new_directory(Path(args.workspace).resolve() / "evaluate")
    store = S3Store()
    dataset, manifest_path, _feedback, provenance, _commit = _verified_prepare(
        args, store, stage
    )
    manifest = OfflineManifest.model_validate_json(manifest_path.read_text())
    training_commit = store.get_json(args.training_commit_uri)
    if training_commit.get("kind") != "recap-training-commit":
        raise WorkflowArtifactError("training commit is malformed")
    value_commit = store.get_json(args.value_commit_uri)
    _readback_value_commit(args, store, value_commit, stage / "value")
    if value_commit.get("labels_sha256") != training_commit.get("labels_sha256"):
        raise WorkflowArtifactError("training and value commits bind different labels")
    labels = read_chunk_labels(stage / "value" / "chunk-labels.parquet")
    _check_labels_match_prepare(value_commit, manifest_path, manifest, labels)
    external_code = offline._install_external_runtime_code(args, store, stage)
    indicator_by_frame = {
        (int(e), int(f)): str(i)
        for e, f, i in zip(labels.episode_index, labels.frame_index, labels.indicator)
    }
    arm_dirs = {
        CONTROL_ARM: (args.control_uri, stage / CONTROL_ARM),
        CANDIDATE_ARM: (args.candidate_uri, stage / CANDIDATE_ARM),
    }
    if training_commit.get("weighted_checkpoint_sha256"):
        arm_dirs[WEIGHTED_ARM] = (args.weighted_candidate_uri, stage / WEIGHTED_ARM)
    for arm, (uri, directory) in arm_dirs.items():
        offline._verify_directory(
            store, uri, str(training_commit["arm_trees"][arm]), directory
        )
    candidate_dir = stage / CANDIDATE_ARM
    if (
        checkpoint_digest(candidate_dir)
        != training_commit["candidate_checkpoint_sha256"]
    ):
        raise WorkflowArtifactError("candidate checkpoint differs from training commit")
    if (
        checkpoint_digest(stage / CONTROL_ARM)
        != training_commit["control_checkpoint_sha256"]
    ):
        raise WorkflowArtifactError("control checkpoint differs from training commit")
    if (
        conditioned_checkpoint_digest(candidate_dir)
        != training_commit["conditioned_checkpoint_sha256"]
    ):
        raise WorkflowArtifactError(
            "candidate conditioning sidecar differs from commit"
        )
    contract, _sidecar = load_sidecar(
        candidate_dir,
        expected_groot_revision=args.groot_revision,
        expected_candidate_checkpoint_sha256=training_commit[
            "candidate_checkpoint_sha256"
        ],
    )
    base = stage / "base-model"
    model_evidence = _model_download(args, base, token)
    if checkpoint_digest(base) != training_commit["base_checkpoint_sha256"]:
        raise WorkflowArtifactError(
            "downloaded base checkpoint differs from the trained base; pin an immutable revision"
        )
    runtime_evidence = offline._gpu_runtime_evidence()
    runtime = _native_runtime(args)
    native, config = _native_dataset(runtime, args, dataset)
    _check_native_alignment(native, manifest)
    horizon = manifest.action_horizon
    models = {
        "baseline": _load_model(runtime, base, config, horizon).cuda().eval(),
        "ordinary_bc_control": _load_model(
            runtime, stage / CONTROL_ARM, config, horizon
        )
        .cuda()
        .eval(),
        "candidate": _load_model(runtime, candidate_dir, config, horizon).cuda().eval(),
    }
    if WEIGHTED_ARM in arm_dirs:
        models["weighted_bc_baseline"] = (
            _load_model(runtime, stage / WEIGHTED_ARM, config, horizon).cuda().eval()
        )
    episodes = {episode.episode_index: episode for episode in manifest.episodes}
    action_keys = offline._action_keys(args.action_target_keys)
    eval_steps = [
        (int(e), int(f))
        for e, f in native.all_steps
        if episodes[int(e)].split == "eval"
    ]
    if not eval_steps:
        raise WorkflowArtifactError("manifest has no held-out native inference steps")
    names = [name for name in models if name != "candidate"] + [
        "candidate_positive",
        "candidate_negative",
    ]
    predictions: dict[str, list[Any]] = {name: [] for name in names}
    targets, masks, indicators, outcomes = [], [], [], []
    first_raw: Mapping[str, Any] | None = None
    for ordinal, (episode, frame) in enumerate(eval_steps):
        raw = native.get_step_data(episode, frame)
        if ordinal == 0:
            first_raw = raw
        target = offline._raw_targets(raw, horizon=horizon, action_keys=action_keys)
        seed = args.inference_seed + ordinal
        width = int(target.shape[-1])
        for name, model in models.items():
            if name == "candidate":
                continue
            predictions[name].append(
                offline._predict_action(
                    model,
                    native.transforms,
                    raw,
                    seed,
                    expected_action_dim=width,
                    action_keys=action_keys,
                )
            )
        for indicator, name in (
            (POSITIVE, "candidate_positive"),
            (NEGATIVE, "candidate_negative"),
        ):
            predictions[name].append(
                offline._predict_action(
                    models["candidate"],
                    native.transforms,
                    apply_indicator(raw, contract, indicator),
                    seed,
                    expected_action_dim=width,
                    action_keys=action_keys,
                )
            )
        targets.append(target)
        masks.append(np.arange(horizon) + frame < episodes[episode].length)
        indicators.append(indicator_by_frame[(episode, frame)])
        outcomes.append("success" if episodes[episode].success else "failure")
        if ordinal and ordinal % 100 == 0:
            print(
                f"native held-out RECAP inference {ordinal}/{len(eval_steps)}",
                flush=True,
            )
    arrays = {name: np.stack(values) for name, values in predictions.items()}
    target_array = np.stack(targets)
    mask_array = np.stack(masks)
    evidence = stage / "evidence"
    evidence.mkdir()
    actions_path = evidence / "heldout-actions.npz"
    np.savez_compressed(
        actions_path,
        **arrays,
        target=target_array,
        action_mask=mask_array,
        episode_index=np.asarray([e for e, _ in eval_steps], dtype=np.int64),
        frame_index=np.asarray([f for _, f in eval_steps], dtype=np.int64),
        eval_chunk_indicator=np.asarray(indicators),
        outcome=np.asarray(outcomes),
    )
    sensitivity = _conditioning_sensitivity(
        arrays["candidate_positive"], arrays["candidate_negative"], mask_array
    )
    if sensitivity["frames_with_any_difference"] == 0:
        raise WorkflowArtifactError(
            "positive and negative markers produced identical held-out actions"
        )
    # The fresh-process reload loads its own copy of the candidate on the same
    # GPU; release the evaluation models first.
    models.clear()
    del model  # the loop variable still references the last evaluation model
    _release_gpu_memory()
    export_dir = stage / "export"
    export_manifest = export_bundle(
        candidate_dir,
        export_dir,
        bindings={
            "training_commit_candidate_sha256": training_commit[
                "candidate_checkpoint_sha256"
            ],
            "labels_sha256": training_commit["labels_sha256"],
        },
    )
    verify_export_bundle(export_dir)
    assert first_raw is not None
    reload_proof = _export_reload_proof(
        args,
        export_dir=export_dir,
        raw=first_raw,
        seed=args.inference_seed,
        expected_positive=arrays["candidate_positive"][0],
        action_keys=action_keys,
        stage=stage,
    )
    reload_payload = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-export-reload",
        "export_manifest": export_manifest,
        "reload": reload_proof,
    }
    value_metrics = json.loads((stage / "value" / "value-metrics.json").read_text())
    evaluation = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-held-out-offline-comparison",
        "scope": {
            "recorded_observations": True,
            "closed_loop_rollout": False,
            "robot_evaluation": False,
            "policy_improvement_claim": False,
        },
        "held_out": {
            "episodes": sum(e.split == "eval" for e in manifest.episodes),
            "frames": len(eval_steps),
            "action_horizon": horizon,
            "action_dimensions": int(target_array.shape[-1]),
            "common_per_frame_diffusion_seed": args.inference_seed,
        },
        "checkpoints": {
            "baseline_sha256": training_commit["base_checkpoint_sha256"],
            "ordinary_bc_control_sha256": training_commit["control_checkpoint_sha256"],
            "candidate_sha256": training_commit["candidate_checkpoint_sha256"],
            "conditioned_candidate_sha256": training_commit[
                "conditioned_checkpoint_sha256"
            ],
            "weighted_bc_baseline_sha256": training_commit.get(
                "weighted_checkpoint_sha256"
            ),
            "base_redownload_verified": True,
        },
        "metrics": {
            "action": {
                name: offline._metrics(array, target_array, mask_array)
                for name, array in arrays.items()
            },
            "by_eval_chunk_indicator": _grouped_metrics(
                arrays, target_array, mask_array, indicators, (POSITIVE, NEGATIVE)
            ),
            "by_observed_outcome": _grouped_metrics(
                arrays, target_array, mask_array, outcomes, ("success", "failure")
            ),
            "conditioning_sensitivity": sensitivity,
            "value": value_metrics.get("value"),
        },
        "model_identity_sha256": model_evidence["model_identity_sha256"],
        "custom_code": external_code,
        "prepared_provenance_sha256": sha256_bytes(canonical_json(provenance).encode()),
        "actions_sha256": sha256_file(actions_path),
        "runtime": runtime_evidence,
        "measured_stage": _measured(started),
        "limitations": [
            "Recorded observations only; no simulator or robot rollout was performed.",
            "Held-out action error is not task success evidence.",
            "Candidate chunks were always trained with a marker; unmarked inference is out of distribution.",
        ],
    }
    records = {
        "actions": store.put_file(actions_path, args.actions_uri),
        "evaluation": store.put_json(evaluation, args.evaluation_uri),
        "export": store.put_directory(export_dir, args.export_uri),
        "export_reload": store.put_json(reload_payload, args.export_reload_uri),
    }
    store.put_json(
        {
            "schema_version": RECAP_SCHEMA_VERSION,
            "kind": "recap-evidence-commit",
            "outputs": records,
            "candidate_checkpoint_sha256": training_commit[
                "candidate_checkpoint_sha256"
            ],
            "conditioned_checkpoint_sha256": training_commit[
                "conditioned_checkpoint_sha256"
            ],
            "export_manifest_conditioned_sha256": export_manifest.get(
                "conditioned_checkpoint_sha256"
            ),
        },
        args.evidence_commit_uri,
    )
    return {
        "status": "evaluated",
        "held_out_frames": len(eval_steps),
        "mae": {name: evaluation["metrics"]["action"][name]["mae"] for name in arrays},
        "conditioning_sensitivity": sensitivity,
        "export_reload_max_abs_difference": reload_proof[
            "max_abs_difference_vs_evaluate_positive"
        ],
    }


# ---------------------------------------------------------------------------
# verify: independent readback
# ---------------------------------------------------------------------------


def _verify(args: argparse.Namespace, *, token: str | None = None) -> dict[str, Any]:
    """Read every committed RECAP artifact back from durable storage."""

    import numpy as np

    from npa.workbench.groot.recap_infer import verify_export_bundle
    from npa.workbench.groot.recap_embeddings import align_features, read_features
    from npa.workbench.groot.recap_labels import read_chunk_labels, read_returns_table

    del token
    stage = offline._new_directory(Path(args.workspace).resolve() / "verify")
    store = S3Store()
    prepare = store.get_json(args.prepare_commit_uri)
    prepare_outputs = offline._prepare_commit_outputs(prepare)
    value = store.get_json(args.value_commit_uri)
    training = store.get_json(args.training_commit_uri)
    evidence = store.get_json(args.evidence_commit_uri)
    if (
        training.get("kind") != "recap-training-commit"
        or evidence.get("kind") != "recap-evidence-commit"
    ):
        raise WorkflowArtifactError("RECAP stage commits are malformed")
    readback: dict[str, Any] = {
        "prepared_dataset": offline._verify_directory(
            store,
            args.prepared_dataset_uri,
            str(prepare_outputs["prepared_dataset"]["tree_sha256"]),
            stage / "prepared-dataset",
        ),
        "manifest": offline._verify_object(
            store,
            args.manifest_uri,
            str(prepare_outputs["manifest"]["sha256"]),
            stage / "feedback-manifest.json",
        ),
        "feedback": offline._verify_object(
            store,
            args.feedback_output_uri,
            str(prepare_outputs["feedback"]["sha256"]),
            stage / "feedback.json",
        ),
    }
    readback["value"] = _readback_value_commit(args, store, value, stage / "value")
    features_commit = store.get_json(args.value_features_commit_uri)
    if features_commit.get("features_identity_sha256") != value.get(
        "features_identity_sha256"
    ):
        raise WorkflowArtifactError(
            "value features commit differs from the value commit"
        )
    readback["value_features"] = offline._verify_object(
        store,
        args.value_features_uri,
        str(features_commit.get("sha256", "")),
        stage / "value-features.npz",
    )
    feature_arrays = read_features(stage / "value-features.npz")
    returns = read_returns_table(stage / "value" / "returns.parquet")
    labels = read_chunk_labels(stage / "value" / "chunk-labels.parquet")
    if len(returns.episode_index) != len(labels.episode_index):
        raise WorkflowArtifactError("returns and chunk labels cover different frames")
    align_features(feature_arrays, labels.episode_index, labels.frame_index)
    if value.get("labels_sha256") != training.get("labels_sha256"):
        raise WorkflowArtifactError("training commit binds different chunk labels")
    readback["training_receipt"] = offline._verify_object(
        store,
        args.training_receipt_uri,
        str(training["training_receipt_sha256"]),
        stage / "recap-training.json",
    )
    uris = {
        CONTROL_ARM: args.control_uri,
        CANDIDATE_ARM: args.candidate_uri,
        WEIGHTED_ARM: args.weighted_candidate_uri,
    }
    for arm, tree in dict(training.get("arm_trees", {})).items():
        readback[arm] = offline._verify_directory(
            store, uris[arm], str(tree), stage / arm
        )
    outputs = evidence.get("outputs")
    if not isinstance(outputs, dict):
        raise WorkflowArtifactError("evidence commit lacks output inventory")
    readback["actions"] = offline._verify_object(
        store,
        args.actions_uri,
        str(outputs["actions"]["sha256"]),
        stage / "heldout-actions.npz",
    )
    readback["evaluation"] = offline._verify_object(
        store,
        args.evaluation_uri,
        str(outputs["evaluation"]["sha256"]),
        stage / "evaluation.json",
    )
    readback["export"] = offline._verify_directory(
        store, args.export_uri, str(outputs["export"]["tree_sha256"]), stage / "export"
    )
    readback["export_reload"] = offline._verify_object(
        store,
        args.export_reload_uri,
        str(outputs["export_reload"]["sha256"]),
        stage / "export-reload.json",
    )
    export_manifest = verify_export_bundle(stage / "export")
    if export_manifest.get("conditioned_checkpoint_sha256") != training.get(
        "conditioned_checkpoint_sha256"
    ):
        raise WorkflowArtifactError(
            "exported checkpoint differs from the trained candidate"
        )
    evaluation = json.loads((stage / "evaluation.json").read_text())
    if (
        evaluation["checkpoints"]["candidate_sha256"]
        != training["candidate_checkpoint_sha256"]
    ):
        raise WorkflowArtifactError("evaluation candidate differs from training commit")
    reload = json.loads((stage / "export-reload.json").read_text())["reload"]
    if not reload.get("fresh_process") or reload.get(
        "max_abs_difference_vs_evaluate_positive", math.inf
    ) > reload.get("tolerance", -1):
        raise WorkflowArtifactError("export reload proof is incomplete")
    with np.load(stage / "heldout-actions.npz", allow_pickle=False) as arrays:
        required = {
            "baseline",
            "ordinary_bc_control",
            "candidate_positive",
            "candidate_negative",
            "target",
            "action_mask",
            "episode_index",
            "frame_index",
            "eval_chunk_indicator",
        }
        if not required.issubset(arrays.files):
            raise WorkflowArtifactError("read-back held-out actions are incomplete")
        shapes = {
            arrays[name].shape
            for name in (
                "baseline",
                "ordinary_bc_control",
                "candidate_positive",
                "candidate_negative",
            )
        }
        if len(shapes) != 1:
            raise WorkflowArtifactError("read-back arm prediction shapes differ")
    receipt = {
        "schema_version": RECAP_SCHEMA_VERSION,
        "kind": "recap-workflow-independent-readback",
        "status": "verified",
        "commits": {
            "prepare_manifest_sha256": prepare.get("manifest_sha256"),
            "value_stage_identity_sha256": value.get("stage_identity_sha256"),
            "labels_sha256": value.get("labels_sha256"),
            "training_receipt_sha256": training.get("training_receipt_sha256"),
            "candidate_checkpoint_sha256": training.get("candidate_checkpoint_sha256"),
            "conditioned_checkpoint_sha256": training.get(
                "conditioned_checkpoint_sha256"
            ),
            "control_checkpoint_sha256": training.get("control_checkpoint_sha256"),
        },
        "readback": readback,
        "limitations": [
            "Recorded observations only; no simulator or robot rollout was performed.",
            "Offline action error does not establish real-world policy improvement.",
        ],
    }
    record = store.put_json(receipt, args.verify_receipt_uri)
    offline._verify_object(
        store,
        args.verify_receipt_uri,
        str(record["sha256"]),
        stage / "workflow-readback.json",
    )
    return {"status": "verified", "verify_receipt_sha256": record["sha256"]}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _prepare(args: argparse.Namespace, *, token: str | None = None) -> dict[str, Any]:
    """Run the unchanged #1041 prepare stage (no model access needed)."""

    del token
    return offline._prepare(args)


def _run_native(argv: list[str], args: argparse.Namespace, token: str | None) -> None:
    """Re-run this module in the pinned native environment.

    The Hugging Face token, if any, was removed from this process environment
    before bootstrap so apt, pip, git, and source builds never inherit it; only
    the native child that downloads the checkpoint receives it.
    """

    shim = SimpleNamespace(**vars(args))
    shim.command = "train" if args.command in GPU_COMMANDS else "prepare"
    python = offline._bootstrap_native_runtime(shim)
    environment = dict(os.environ)
    source = str(offline._source_path())
    environment["PYTHONPATH"] = source + (
        ":" + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else ""
    )
    environment.update(
        TORCH_CUDA_ARCH_LIST="sm_120",
        FLASH_ATTENTION_FORCE_BUILD="TRUE",
        FLASH_ATTN_CUDA_ARCHS="120",
    )
    # Only the GPU stages download the checkpoint; CPU stages never get the token.
    if token and args.command in GPU_COMMANDS:
        environment["HF_TOKEN"] = token
    child = [str(python), "-m", RUNTIME_MODULE, *argv, "--native"]
    subprocess.run(child, text=True, env=environment, check=True)


def main(argv: list[str] | None = None) -> None:
    """Execute one RECAP stage and print its compact receipt."""

    from npa.workbench.groot.model_source import ModelAccessError, take_hf_token

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(raw_argv)
    token = take_hf_token(os.environ)
    try:
        _validate_all_arguments(args)
        offline._resolve_standard_runtime_args(args)
        _validate_all_arguments(args)
        if not args.native:
            _run_native(raw_argv, args, token)
            return
        operation = {
            "prepare": _prepare,
            "value": _value,
            "train": _train,
            "evaluate": _evaluate,
            "verify": _verify,
        }[args.command]
        print(json.dumps(operation(args, token=token), sort_keys=True))
    except (
        OSError,
        ValueError,
        WorkflowArtifactError,
        ModelAccessError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
