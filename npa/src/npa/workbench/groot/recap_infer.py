"""Run and export positive-conditioned RECAP GR00T N1.5 checkpoints.

A RECAP checkpoint was trained with an advantage marker appended to every task
instruction, so inference must append the positive marker exactly once. This
module reloads such a checkpoint in the pinned native N1.5 runtime with the
same loader and prediction path used to train and evaluate it, refuses
checkpoints whose conditioning sidecar is missing or mismatched, and packages
verified, self-describing export bundles. It needs one CUDA GPU.

Usage::

    python -m npa.workbench.groot.recap_infer --checkpoint CKPT \\
        --groot-source ISAAC_GROOT --data-config CONFIG --embodiment-tag TAG \\
        --observation OBS.npz --output ACTIONS.npz
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from npa.workbench.groot.offline_feedback import file_digest
from npa.workbench.groot.offline_training import (
    checkpoint_digest,
    conditioned_checkpoint_digest,
)
from npa.workbench.groot.recap_conditioning import (
    INDICATORS,
    POSITIVE,
    SIDECAR_RELATIVE_PATH,
    apply_indicator,
    contract_sha256,
    load_sidecar,
    sidecar_sha256,
)

from npa.workbench.groot.recap_inference_contract import (
    INFERENCE_CONTRACT_NAME,
    load_inference_contract,
)

EXPORT_SCHEMA = "npa.groot.recap.export/v2"
LEGACY_EXPORT_SCHEMA = "npa.groot.recap.export/v1"
EXPORT_MANIFEST_NAME = "export-manifest.json"
INFERENCE_ENTRYPOINT = "python -m npa.workbench.groot.recap_infer"


class ConditionedPolicy:
    """Native N1.5 policy that always conditions language on an advantage marker.

    The checkpoint is loaded with the same native loader, normalization, data
    collator, autocast, and seeded flow-matching call used to train and
    evaluate it, so a fresh process reproduces the evaluated positive action.
    Normalization comes from the checkpoint's own ``experiment_cfg/metadata.json``
    (written from the training split's frozen statistics).

    Args:
        checkpoint: RECAP checkpoint directory with its conditioning sidecar.
        groot_source: Clean Isaac-GR00T checkout at the sidecar's revision.
        data_config: Native built-in or ``module:ClassName`` data configuration.
        embodiment_tag: Native embodiment tag present in the checkpoint metadata.
        expected_groot_revision: Required sidecar revision, when known.
    Returns:
        None.
    Raises:
        ValueError: The sidecar is missing or mismatched, the source checkout is
            not clean at the bound revision, or the checkpoint lacks metadata for
            the embodiment.
    """

    def __init__(
        self,
        checkpoint: Path,
        *,
        groot_source: Path,
        data_config: str,
        embodiment_tag: str,
        expected_groot_revision: str | None = None,
    ):
        self.checkpoint = Path(checkpoint)
        self.contract, payload = load_sidecar(
            self.checkpoint,
            expected_groot_revision=expected_groot_revision,
            expected_candidate_checkpoint_sha256=checkpoint_digest(self.checkpoint),
        )
        _check_inference_settings(self.checkpoint, payload, data_config, embodiment_tag)
        source = Path(groot_source).resolve()
        _verify_groot_source(source, payload["bindings"]["groot_revision"])
        runtime = _load_runtime(source)
        config = runtime["load_data_config"](data_config)
        horizon = len(list(config.action_indices))
        metadata = _checkpoint_metadata(self.checkpoint, embodiment_tag)
        transform = config.transform()
        transform.set_metadata(runtime["DatasetMetadata"].model_validate(metadata))
        transform.eval()
        self.transform = transform
        self.collator = runtime["DefaultDataCollator"]()
        self.model = _load_checkpoint_model(runtime, self.checkpoint, config, horizon)
        self.conditioned_checkpoint_sha256 = conditioned_checkpoint_digest(
            self.checkpoint
        )

    def get_action(
        self,
        observation: Mapping[str, Any],
        *,
        indicator: str = POSITIVE,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Predict actions with the advantage marker appended to the instruction.

        Args:
            observation: One unbatched recorded observation with ``video.*``,
                ``state.*``, and the contract's unmarked ``annotation.*``
                language, as returned by the native ``get_step_data``.
            indicator: ``"positive"`` for deployment; ``"negative"`` only for
                diagnostics.
            seed: Optional torch seed for reproducible flow-matching noise.
        Returns:
            Unnormalized ``action.*`` arrays shaped ``[1, horizon, dims]``.
        Raises:
            ValueError: The indicator or seed is invalid, language is missing or
                already marked, or the observation carries action targets.
        """
        import torch

        if indicator not in INDICATORS:
            raise ValueError("indicator must be 'positive' or 'negative'")
        if any(str(key).startswith("action.") for key in observation):
            raise ValueError("inference observations must not carry action targets")
        conditioned = apply_indicator(observation, self.contract, indicator)
        if seed is not None:
            _seed_torch(seed)
        normalized = self.collator([self.transform(conditioned)])
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        ):
            result = self.model.get_action(normalized)
        unnormalized = self.transform.unapply(
            {"action": result["action_pred"].float().cpu()}
        )
        return {
            key: value
            for key, value in unnormalized.items()
            if key.startswith("action.")
        }


def _check_inference_settings(checkpoint, sidecar, data_config, embodiment_tag):
    if (checkpoint / EXPORT_MANIFEST_NAME).exists():
        manifest = verify_export_bundle(checkpoint)
        if manifest["schema"] == LEGACY_EXPORT_SCHEMA:
            raise ValueError(
                "legacy export lacks an inference contract; re-export with the "
                "original offline-training.json receipt"
            )
    bindings = sidecar["bindings"]
    contract = load_inference_contract(
        checkpoint,
        checkpoint_sha256=bindings["candidate_checkpoint_sha256"],
        groot_revision=bindings["groot_revision"],
    )
    if data_config != contract.data_config:
        raise ValueError("data_config differs from training's inference contract")
    if embodiment_tag != contract.embodiment_tag:
        raise ValueError("embodiment tag differs from training's inference contract")


def _load_runtime(source: Path) -> dict[str, Any]:
    """Load the pinned native runtime exactly as training and evaluation do."""

    from npa.workbench.groot.offline_training import _load_native_runtime

    return _load_native_runtime(source)


def _load_checkpoint_model(runtime, checkpoint, config, horizon):
    """Load weights with the training-time loader and move them to the GPU."""

    from npa.workbench.groot.offline_training import _load_model

    return _load_model(runtime, checkpoint, config, horizon).cuda().eval()


def _checkpoint_metadata(checkpoint, embodiment_tag):
    path = checkpoint / "experiment_cfg" / "metadata.json"
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            "checkpoint lacks readable experiment_cfg/metadata.json"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(
        payload.get(embodiment_tag), dict
    ):
        raise ValueError("checkpoint metadata has no entry for the embodiment tag")
    return payload[embodiment_tag]


def _verify_groot_source(source, revision):
    reference = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--", "gr00t"], text=True
    )
    if reference != revision or status.strip():
        raise ValueError("groot_source must be clean at the sidecar GR00T revision")


def _seed_torch(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def export_bundle(
    candidate_dir: Path,
    destination: Path,
    *,
    bindings: Mapping[str, str],
    training_receipt: Path | None = None,
) -> dict[str, Any]:
    """Copy a RECAP checkpoint and its sidecar into a verified export bundle.

    Args:
        candidate_dir: Trained RECAP checkpoint directory.
        destination: New bundle directory.
        bindings: Provenance strings to record; keys shared with the sidecar
            or a source export must carry identical values. Verified source
            export bindings are always preserved.
        training_receipt: Original offline-training.json for a legacy export;
            defaults to the trained checkpoint's own receipt or compact contract.
    Returns:
        The written ``export-manifest.json`` content.
    Raises:
        ValueError: The sidecar is missing or mismatched, bindings disagree,
            files are symlinks, or the copied checkpoint differs.
        FileExistsError: Destination already exists.
    """
    candidate_dir = Path(candidate_dir)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    bindings = _source_export_bindings(candidate_dir, bindings)
    checkpoint_sha = checkpoint_digest(candidate_dir)
    contract, payload = load_sidecar(
        candidate_dir, expected_candidate_checkpoint_sha256=checkpoint_sha
    )
    _check_export_bindings(bindings, payload["bindings"])
    inference = load_inference_contract(
        candidate_dir,
        checkpoint_sha256=checkpoint_sha,
        groot_revision=payload["bindings"]["groot_revision"],
        training_receipt=training_receipt,
    )
    files = _export_files(candidate_dir)
    destination.mkdir(parents=True)
    for relative in files:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate_dir / relative, target)
    if checkpoint_digest(destination) != checkpoint_sha:
        raise ValueError("exported checkpoint differs from the candidate")
    (destination / INFERENCE_CONTRACT_NAME).write_text(
        json.dumps(inference.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    )
    files.append(INFERENCE_CONTRACT_NAME)
    manifest = {
        "schema": EXPORT_SCHEMA,
        "inference_contract_sha256": file_digest(destination / INFERENCE_CONTRACT_NAME),
        "conditioned_checkpoint_sha256": conditioned_checkpoint_digest(destination),
        "checkpoint_sha256": checkpoint_sha,
        "sidecar_sha256": sidecar_sha256(destination),
        "contract_sha256": contract_sha256(contract),
        "bindings": dict(sorted(bindings.items())),
        "files": _inventory(destination, files),
        "inference_entrypoint": INFERENCE_ENTRYPOINT,
    }
    (destination / EXPORT_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def _source_export_bindings(candidate_dir, bindings):
    inherited = {}
    if (candidate_dir / EXPORT_MANIFEST_NAME).exists():
        inherited = verify_export_bundle(candidate_dir)["bindings"]
    for key, value in bindings.items():
        if key in inherited and inherited[key] != value:
            raise ValueError(f"export binding {key} differs from source manifest")
    return {**inherited, **bindings}


def _check_export_bindings(bindings, sidecar_bindings):
    for key, value in bindings.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ValueError("export bindings must map strings to strings")
        if key in sidecar_bindings and sidecar_bindings[key] != value:
            raise ValueError(f"export binding {key} differs from the sidecar")


def _export_files(candidate_dir):
    paths = [candidate_dir / "config.json"]
    paths += sorted(candidate_dir.glob("*.safetensors"))
    paths += sorted(candidate_dir.glob("*.safetensors.index.json"))
    paths += sorted((candidate_dir / "experiment_cfg").rglob("*"))
    files = []
    for path in paths:
        if path.is_symlink():
            raise ValueError("checkpoint export does not follow symlinks")
        if path.is_file():
            files.append(path.relative_to(candidate_dir).as_posix())
    if "config.json" not in files or SIDECAR_RELATIVE_PATH not in files:
        raise ValueError("checkpoint export needs config.json and the sidecar")
    return files


def _inventory(directory, files):
    return [
        {
            "path": relative,
            "sha256": file_digest(directory / relative),
            "bytes": (directory / relative).stat().st_size,
        }
        for relative in sorted(files)
    ]


def verify_export_bundle(directory: Path) -> dict[str, Any]:
    """Verify every file, the sidecar, and checkpoint identities of a bundle.

    Args:
        directory: Export bundle directory.
    Returns:
        The verified export manifest.
    Raises:
        ValueError: The manifest is malformed or any file is missing, extra,
            altered, or bound to a different checkpoint.
    """
    directory = Path(directory)
    manifest = json.loads((directory / EXPORT_MANIFEST_NAME).read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") not in (
        EXPORT_SCHEMA,
        LEGACY_EXPORT_SCHEMA,
    ):
        raise ValueError("export manifest schema mismatch")
    _verify_inventory(directory, manifest.get("files"))
    checkpoint_sha = checkpoint_digest(directory)
    if checkpoint_sha != manifest.get("checkpoint_sha256"):
        raise ValueError("export checkpoint digest mismatch")
    if sidecar_sha256(directory) != manifest.get("sidecar_sha256"):
        raise ValueError("export sidecar digest mismatch")
    contract, sidecar = load_sidecar(
        directory, expected_candidate_checkpoint_sha256=checkpoint_sha
    )
    _verify_inference_contract(directory, manifest, sidecar)
    if contract_sha256(contract) != manifest.get("contract_sha256"):
        raise ValueError("export contract digest mismatch")
    if conditioned_checkpoint_digest(directory) != manifest.get(
        "conditioned_checkpoint_sha256"
    ):
        raise ValueError("export conditioned checkpoint digest mismatch")
    return manifest


def _verify_inference_contract(directory, manifest, sidecar):
    bindings = manifest.get("bindings")
    if not isinstance(bindings, dict):
        raise ValueError("export manifest bindings must be an object")
    _check_export_bindings(bindings, sidecar["bindings"])
    if manifest["schema"] == LEGACY_EXPORT_SCHEMA:
        return
    path = directory / INFERENCE_CONTRACT_NAME
    if not path.is_file() or file_digest(path) != manifest.get(
        "inference_contract_sha256"
    ):
        raise ValueError("export inference contract digest mismatch")
    load_inference_contract(
        directory,
        checkpoint_sha256=sidecar["bindings"]["candidate_checkpoint_sha256"],
        groot_revision=sidecar["bindings"]["groot_revision"],
    )


def _verify_inventory(directory, inventory):
    if not isinstance(inventory, list):
        raise ValueError("export manifest has no file inventory")
    expected = {entry["path"]: entry["sha256"] for entry in inventory}
    present = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("export bundle contains a symlink")
        if path.is_file():
            present.add(path.relative_to(directory).as_posix())
    present.discard(EXPORT_MANIFEST_NAME)
    if present != set(expected):
        raise ValueError("export bundle files are missing or unexpected")
    for relative, digest in expected.items():
        if file_digest(directory / relative) != digest:
            raise ValueError("export bundle file digest mismatch")


def main(argv: Sequence[str] | None = None) -> int:
    """Run positive-conditioned inference on one observation file.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.
    Returns:
        Process exit code zero after writing actions and a JSON summary.
    Raises:
        ValueError: The checkpoint, source, or observation is invalid.
        FileExistsError: The output file already exists.
    """
    args = _parser().parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    with np.load(args.observation, allow_pickle=False) as archive:
        # The native reader yields language as a list of strings; NPZ stores
        # it as a string array, so restore the list the transform expects.
        observation = {
            key: (
                [str(item) for item in archive[key].tolist()]
                if key.startswith("annotation.")
                else archive[key]
            )
            for key in archive.files
        }
    policy = ConditionedPolicy(
        Path(args.checkpoint),
        groot_source=Path(args.groot_source),
        data_config=args.data_config,
        embodiment_tag=args.embodiment_tag,
    )
    actions = policy.get_action(observation, indicator=args.indicator, seed=args.seed)
    arrays = {key: _to_numpy(value) for key, value in actions.items()}
    with output.open("xb") as stream:
        np.savez(stream, **arrays)
    summary = {
        "indicator": args.indicator,
        "conditioned_checkpoint_sha256": policy.conditioned_checkpoint_sha256,
        "action_keys": sorted(arrays),
        "shapes": {key: list(value.shape) for key, value in sorted(arrays.items())},
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


def _parser():
    parser = argparse.ArgumentParser(description=main.__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--groot-source", required=True)
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--embodiment-tag", required=True)
    parser.add_argument("--observation", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--indicator", choices=INDICATORS, default=POSITIVE)
    parser.add_argument("--seed", type=int, default=None)
    return parser


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


if __name__ == "__main__":
    main()
