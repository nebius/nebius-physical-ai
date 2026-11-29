"""Extract frozen native N1.5 vision-language features for the RECAP value model.

The value model in RECAP is conditioned on the observation and the task text.
Round one reuses the frozen base N1.5 checkpoint's Eagle backbone output (after
its own projection), mean-pooled over valid tokens, plus the native transform's
normalized proprioceptive state.  The task text is the plain, unmarked dataset
instruction: the advantage marker is a policy input, never a value input.

The functions here import ``torch`` lazily and need the pinned native runtime
returned by :func:`npa.workbench.groot.offline_training._load_native_runtime`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

FEATURES_SCHEMA = "npa.groot.recap.value-features/v1"
POOLING = "masked-mean-eagle-linear-select-layer"
_ARRAY_KEYS = ("episode_index", "frame_index", "features", "states")


def features_identity(bindings: Mapping[str, Any]) -> str:
    """Bind cached features to every input that changes their values.

    Args:
        bindings: Dataset/model/runtime identities used for extraction.
    Returns:
        SHA-256 of the canonical bindings plus schema and pooling identity.
    Raises:
        ValueError: A required binding is missing or empty.
    """

    required = (
        "dataset_sha256",
        "base_checkpoint_sha256",
        "groot_revision",
        "data_config",
        "embodiment_tag",
        "video_backend",
    )
    missing = [key for key in required if not str(bindings.get(key, "")).strip()]
    if missing:
        raise ValueError(f"feature identity lacks bindings: {', '.join(missing)}")
    payload = {
        "schema_version": FEATURES_SCHEMA,
        "pooling": POOLING,
        **{key: str(bindings[key]) for key in sorted(bindings)},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def pool_backbone_features(features: Any, mask: Any) -> np.ndarray:
    """Mean-pool backbone tokens over their attention mask.

    Args:
        features: ``[batch, tokens, hidden]`` tensor or array.
        mask: ``[batch, tokens]`` attention mask (nonzero means valid).
    Returns:
        ``float32`` array ``[batch, hidden]``.
    Raises:
        ValueError: Shapes disagree, a row has no valid token, or values are
            non-finite.
    """

    values = _as_numpy(features).astype(np.float32)
    valid = _as_numpy(mask).astype(bool)
    if values.ndim != 3 or valid.shape != values.shape[:2]:
        raise ValueError("backbone features and attention mask shapes disagree")
    counts = valid.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("a backbone row has no valid tokens")
    pooled = (values * valid[..., None]).sum(axis=1) / counts[:, None]
    if not np.isfinite(pooled).all():
        raise ValueError("pooled backbone features are non-finite")
    return pooled.astype(np.float32)


def select_state(state: Any, state_mask: Any) -> np.ndarray:
    """Return the valid normalized state dimensions of the first state step.

    Args:
        state: Native transformed ``[batch, horizon, max_state_dim]`` state.
        state_mask: Matching boolean mask of real (unpadded) dimensions.
    Returns:
        ``float32`` array ``[batch, valid_dims]``.
    Raises:
        ValueError: Masks differ across the batch or no dimension is valid.
    """

    values = _as_numpy(state).astype(np.float32)
    mask = _as_numpy(state_mask).astype(bool)
    if values.ndim != 3 or mask.shape != values.shape:
        raise ValueError("native state and state_mask shapes disagree")
    first = mask[:, 0, :]
    if not (first == first[:1]).all() or not first[0].any():
        raise ValueError("native state mask is empty or differs across samples")
    selected = values[:, 0, first[0]]
    if not np.isfinite(selected).all():
        raise ValueError("native normalized state is non-finite")
    return selected.astype(np.float32)


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _batched(items: Sequence[Any], size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def extract_value_features(
    *,
    native: Any,
    model: Any,
    collator: Callable[[list[dict[str, Any]]], Mapping[str, Any]],
    steps: Sequence[tuple[int, int]],
    batch_size: int,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    """Run the frozen native backbone over every requested recorded step.

    Args:
        native: Native ``LeRobotSingleDataset`` whose transforms are in eval mode.
        model: Loaded native ``GR00T_N1_5`` on its execution device, in eval mode.
        collator: Native ``DefaultDataCollator`` instance.
        steps: ``(episode_index, frame_index)`` pairs in output order.
        batch_size: Positive number of observations per backbone call.
        progress: Optional callback receiving ``(done, total)``.
    Returns:
        Arrays ``episode_index``, ``frame_index``, ``features`` and ``states``.
    Raises:
        ValueError: Inputs are malformed, transforms are in training mode, or the
            native transform emitted no VLM content.
    """

    import torch

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("embedding batch_size must be a positive integer")
    if not steps:
        raise ValueError("no recorded steps were requested for value features")
    from npa.workbench.groot.recap_conditioning import transform_in_training_mode

    if transform_in_training_mode(native.transforms):
        raise ValueError("value features require native transforms in eval mode")
    features: list[np.ndarray] = []
    states: list[np.ndarray] = []
    done = 0
    for chunk in _batched(list(steps), batch_size):
        samples = []
        for episode, frame in chunk:
            sample = native.transforms(native.get_step_data(int(episode), int(frame)))
            if "eagle_content" not in sample:
                raise ValueError("native transform did not produce N1.5 VLM inputs")
            samples.append(sample)
        batch = collator(samples)
        with (
            torch.inference_mode(),
            torch.autocast(device_type="cuda", dtype=torch.bfloat16),
        ):
            backbone_inputs, _ = model.prepare_input(batch)
            output = model.backbone(backbone_inputs)
        features.append(
            pool_backbone_features(
                output["backbone_features"], output["backbone_attention_mask"]
            )
        )
        states.append(select_state(batch["state"], batch["state_mask"]))
        done += len(chunk)
        if progress is not None:
            progress(done, len(steps))
    stacked_states = np.concatenate(states, axis=0)
    return {
        "episode_index": np.asarray([int(e) for e, _ in steps], dtype=np.int64),
        "frame_index": np.asarray([int(f) for _, f in steps], dtype=np.int64),
        "features": np.concatenate(features, axis=0),
        "states": stacked_states,
    }


def write_features(path: Path, arrays: Mapping[str, np.ndarray]) -> str:
    """Write validated value features to a new compressed NPZ file.

    Args:
        path: New output path.
        arrays: Output of :func:`extract_value_features`.
    Returns:
        SHA-256 of the written file.
    Raises:
        FileExistsError: The output already exists.
        ValueError: Arrays are malformed.
    """

    _validate_arrays(arrays)
    if path.exists():
        raise FileExistsError(path)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray(FEATURES_SCHEMA),
            **{key: arrays[key] for key in _ARRAY_KEYS},
        )
    return _file_sha256(path)


def read_features(path: Path) -> dict[str, np.ndarray]:
    """Read and validate value features written by :func:`write_features`.

    Args:
        path: NPZ file path.
    Returns:
        Validated arrays.
    Raises:
        ValueError: Schema, shapes, ordering, or values are invalid.
    """

    with np.load(path, allow_pickle=False) as payload:
        if str(payload.get("schema_version", "")) != FEATURES_SCHEMA:
            raise ValueError("value feature file has an unexpected schema")
        arrays = {key: np.asarray(payload[key]) for key in _ARRAY_KEYS}
    _validate_arrays(arrays)
    return arrays


def align_features(
    arrays: Mapping[str, np.ndarray],
    episode_index: np.ndarray,
    frame_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return features/states in the exact row order of a returns table.

    Args:
        arrays: Validated feature arrays.
        episode_index: Target row episode identities.
        frame_index: Target row frame identities.
    Returns:
        ``(features, states)`` aligned to the target rows.
    Raises:
        ValueError: The feature rows do not cover the target rows exactly.
    """

    source = list(zip(arrays["episode_index"].tolist(), arrays["frame_index"].tolist()))
    target = list(
        zip(np.asarray(episode_index).tolist(), np.asarray(frame_index).tolist())
    )
    if len(source) != len(target) or set(source) != set(target):
        raise ValueError("value features do not cover the labelled frames exactly")
    position = {identity: row for row, identity in enumerate(source)}
    order = np.asarray([position[identity] for identity in target], dtype=np.int64)
    return arrays["features"][order], arrays["states"][order]


def _validate_arrays(arrays: Mapping[str, np.ndarray]) -> None:
    missing = [key for key in _ARRAY_KEYS if key not in arrays]
    if missing:
        raise ValueError(f"value features lack arrays: {', '.join(missing)}")
    episode = np.asarray(arrays["episode_index"])
    frame = np.asarray(arrays["frame_index"])
    features = np.asarray(arrays["features"])
    states = np.asarray(arrays["states"])
    rows = len(episode)
    if (
        rows == 0
        or episode.shape != (rows,)
        or frame.shape != (rows,)
        or features.ndim != 2
        or states.ndim != 2
        or features.shape[0] != rows
        or states.shape[0] != rows
        or features.shape[1] == 0
        or states.shape[1] == 0
    ):
        raise ValueError("value feature arrays have inconsistent shapes")
    if not np.issubdtype(episode.dtype, np.integer) or not np.issubdtype(
        frame.dtype, np.integer
    ):
        raise ValueError("value feature identities must be integers")
    if len(set(zip(episode.tolist(), frame.tolist()))) != rows:
        raise ValueError("value features contain duplicate frame identities")
    if not np.isfinite(features).all() or not np.isfinite(states).all():
        raise ValueError("value features contain non-finite values")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
