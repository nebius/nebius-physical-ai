"""Train, cross-fit, evaluate, and persist the RECAP distributional value head.

RECAP predicts a categorical distribution over ``bins`` evenly spaced
normalized returns in [-1, 0] and trains it by cross-entropy against
discretized Monte Carlo returns.  Here a small head sits on frozen GR00T N1.5
VLM features plus proprioceptive state.  Training rows are cross-fitted by
collection group so every training row's value comes from a model that never
saw its episode group; eval rows use a model fitted on all training rows and
never contribute to training.  ``torch`` is imported lazily inside functions.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

VALUE_SCHEMA = "npa.groot.recap.value-model/v1"
OUT_OF_FOLD = "out-of-fold"
IN_SAMPLE = "in-sample"
FULL_TRAIN = "full-train"
_WEIGHTS_FILE = "value-head.pt"
_MANIFEST_FILE = "value-model.json"
_STD_FLOOR = 1e-6


class ValueTrainingConfig(BaseModel):
    """Hyperparameters of the distributional value head and its cross-fitting.

    Args:
        bins: Number of return bins on [-1, 0]; RECAP uses 201.
        hidden_dim: Width of the value MLP.
        epochs: Maximum training epochs.
        batch_size: Rows per optimizer step.
        learning_rate: AdamW learning rate.
        weight_decay: AdamW weight decay.
        dropout: Dropout probability inside the MLP.
        seed: Seed for initialization, shuffling, and inner validation.
        target_encoding: ``"two-hot"`` (mean-preserving) or ``"hl-gauss"``.
        hl_gauss_sigma_bins: HL-Gauss standard deviation in bin widths.
        crossfit_folds: Group folds; 1 means explicit in-sample values.
        inner_validation_fraction: Share of training groups held out for
            early stopping and model selection.
        patience: Epochs without validation improvement before stopping.
    Returns:
        None.
    Raises:
        ValueError: A value is out of range.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    bins: int = Field(default=201, ge=2)
    hidden_dim: int = Field(default=512, ge=1)
    epochs: int = Field(default=50, ge=1)
    batch_size: int = Field(default=256, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0)
    weight_decay: float = Field(default=1e-4, ge=0)
    dropout: float = Field(default=0.1, ge=0, lt=1)
    seed: int = Field(default=0, ge=0)
    target_encoding: Literal["two-hot", "hl-gauss"] = "two-hot"
    hl_gauss_sigma_bins: float = Field(default=0.75, gt=0)
    crossfit_folds: int = Field(default=5, ge=1)
    inner_validation_fraction: float = Field(default=0.2, gt=0, le=0.5)
    patience: int = Field(default=5, ge=1)


def bin_centers(bins: int) -> np.ndarray:
    """Return evenly spaced normalized-return bin centers on [-1, 0].

    Args:
        bins: Number of bins, at least two.
    Returns:
        ``float64[bins]`` from -1 to 0 inclusive.
    Raises:
        ValueError: ``bins`` is not an integer of at least two.
    """
    if type(bins) is not int or bins < 2:
        raise ValueError("bins must be an integer of at least two")
    return np.linspace(-1.0, 0.0, bins)


def encode_targets(
    norm_returns: np.ndarray,
    bins: int,
    encoding: Literal["two-hot", "hl-gauss"] = "two-hot",
    sigma_bins: float = 0.75,
) -> np.ndarray:
    """Discretize normalized returns into categorical training targets.

    Two-hot splits mass between the two neighbouring bins so the expected
    bin center equals the target exactly.  HL-Gauss integrates a Gaussian
    centred on the target over each bin and renormalizes.

    Args:
        norm_returns: Normalized returns in [-1, 0].
        bins: Number of bins.
        encoding: ``"two-hot"`` or ``"hl-gauss"``.
        sigma_bins: HL-Gauss standard deviation in bin widths.
    Returns:
        ``float32[N, bins]`` rows summing to one.
    Raises:
        ValueError: Targets are non-finite or outside [-1, 0], or parameters
            are invalid.
    """
    targets = np.asarray(norm_returns, dtype=np.float64)
    centers = bin_centers(bins)
    if targets.ndim != 1 or not np.isfinite(targets).all():
        raise ValueError("normalized returns must be a finite vector")
    if targets.size and (targets.min() < -1.0 or targets.max() > 0.0):
        raise ValueError("normalized returns must lie in [-1, 0]")
    if encoding == "two-hot":
        return _two_hot(targets, bins)
    if encoding != "hl-gauss":
        raise ValueError("encoding must be 'two-hot' or 'hl-gauss'")
    if not math.isfinite(sigma_bins) or sigma_bins <= 0:
        raise ValueError("sigma_bins must be positive and finite")
    width = centers[1] - centers[0]
    edges = np.concatenate([centers - width / 2, [centers[-1] + width / 2]])
    scaled = (edges[None, :] - targets[:, None]) / (sigma_bins * width * math.sqrt(2))
    cumulative = 0.5 * (1.0 + np.vectorize(math.erf)(scaled))
    mass = np.diff(cumulative, axis=1)
    return (mass / mass.sum(axis=1, keepdims=True)).astype(np.float32)


def _two_hot(targets, bins):
    position = (targets + 1.0) * (bins - 1)
    lower = np.clip(np.floor(position).astype(np.int64), 0, bins - 2)
    upper_weight = position - lower
    encoded = np.zeros((targets.size, bins), dtype=np.float64)
    rows = np.arange(targets.size)
    encoded[rows, lower] = 1.0 - upper_weight
    encoded[rows, lower + 1] += upper_weight
    return encoded.astype(np.float32)


def build_value_head(feature_dim: int, state_dim: int, config: ValueTrainingConfig):
    """Build the value head: LayerNorm(features) + state MLP -> MLP -> logits.

    Args:
        feature_dim: Width of frozen VLM features, at least one.
        state_dim: Width of proprioceptive state; zero disables the encoder.
        config: Training configuration (bins, width, dropout).
    Returns:
        ``torch.nn.Module`` mapping ``(features, states)`` to ``[N, bins]``
        logits.
    Raises:
        ValueError: Dimensions are invalid.
    """
    import torch
    from torch import nn

    if type(feature_dim) is not int or feature_dim < 1:
        raise ValueError("feature_dim must be a positive integer")
    if type(state_dim) is not int or state_dim < 0:
        raise ValueError("state_dim must be a nonnegative integer")
    state_width = max(8, config.hidden_dim // 4) if state_dim else 0

    class ValueHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.feature_norm = nn.LayerNorm(feature_dim)
            self.state_encoder = (
                nn.Sequential(nn.Linear(state_dim, state_width), nn.GELU())
                if state_dim
                else None
            )
            self.trunk = nn.Sequential(
                nn.Linear(feature_dim + state_width, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.bins),
            )

        def forward(self, features, states):
            parts = [self.feature_norm(features)]
            if self.state_encoder is not None:
                parts.append(self.state_encoder(states))
            return self.trunk(torch.cat(parts, dim=-1))

    return ValueHead()


def assign_folds(groups: np.ndarray | list[str], k: int) -> dict[str, int]:
    """Assign collection groups to cross-fitting folds deterministically.

    Args:
        groups: Group of each training row (duplicates allowed).
        k: Number of folds, between one and the number of unique groups.
    Returns:
        Fold per group: the i-th sorted unique group gets ``i % k``.
    Raises:
        ValueError: ``k`` is invalid or exceeds the number of groups.
    """
    unique = sorted({str(group) for group in np.asarray(groups, dtype=object).tolist()})
    if type(k) is not int or k < 1:
        raise ValueError("fold count must be a positive integer")
    if k > len(unique):
        raise ValueError(f"fold count {k} exceeds the {len(unique)} train groups")
    return {group: index % k for index, group in enumerate(unique)}


@dataclass
class TrainedValue:
    """A trained value head with its input normalization and history.

    Args:
        state_dict: CPU tensors of the selected model.
        history: Per-epoch ``{epoch, train_ce, val_ce}`` records.
        selected_epoch: Epoch with the lowest inner-validation cross-entropy.
        feature_mean: Training feature mean.
        feature_std: Training feature standard deviation (floored).
        state_mean: Training state mean.
        state_std: Training state standard deviation (floored).
        config: Training configuration.
    Returns:
        None.
    Raises:
        None.
    """

    state_dict: dict[str, Any]
    history: list[dict[str, Any]]
    selected_epoch: int
    feature_mean: np.ndarray
    feature_std: np.ndarray
    state_mean: np.ndarray
    state_std: np.ndarray
    config: ValueTrainingConfig

    @property
    def feature_dim(self) -> int:
        """Width of the features this model accepts."""
        return int(self.feature_mean.size)

    @property
    def state_dim(self) -> int:
        """Width of the states this model accepts."""
        return int(self.state_mean.size)


def train_value_model(
    features: np.ndarray,
    states: np.ndarray,
    norm_targets: np.ndarray,
    groups: np.ndarray,
    config: ValueTrainingConfig,
    device: str = "cpu",
    strata: np.ndarray | None = None,
) -> TrainedValue:
    """Train a value head with group-held-out early stopping.

    The caller passes training rows only.  A deterministic subset of groups
    (``inner_validation_fraction``) is held out to select the epoch.

    Args:
        features: ``[N, F]`` frozen VLM features.
        states: ``[N, S]`` proprioceptive states (``S`` may be zero).
        norm_targets: ``[N]`` normalized returns in [-1, 0].
        groups: ``[N]`` collection group per row; at least two groups.
        config: Training configuration.
        device: Torch device string.
        strata: Optional ``[N]`` labels (such as episode outcome) that the
            early-stopping split must keep represented in the fitted rows.
    Returns:
        The selected model, history, and normalization statistics.
    Raises:
        ValueError: Inputs are misaligned, non-finite, or have one group.
    """
    import torch

    features, states, targets, groups = _checked_inputs(
        features, states, norm_targets, groups
    )
    validation = _inner_validation_mask(groups, config, strata)
    statistics = _normalization(features[~validation], states[~validation])
    torch.manual_seed(config.seed)
    model = build_value_head(features.shape[1], states.shape[1], config).to(device)
    encoded = encode_targets(
        targets, config.bins, config.target_encoding, config.hl_gauss_sigma_bins
    )
    tensors = _tensors(features, states, statistics, device)
    soft_targets = torch.from_numpy(encoded).to(device)
    best_state, history, selected = _fit(
        model, tensors, soft_targets, validation, config, device
    )
    return TrainedValue(
        state_dict=best_state,
        history=history,
        selected_epoch=selected,
        config=config,
        **statistics,
    )


def _checked_inputs(features, states, targets, groups):
    features = np.asarray(features, dtype=np.float64)
    states = np.asarray(states, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    groups = np.asarray(groups, dtype=object)
    rows = targets.shape[0] if targets.ndim == 1 else -1
    if features.ndim != 2 or states.ndim != 2 or rows < 1:
        raise ValueError("features and states must be 2-D with 1-D targets")
    if features.shape[0] != rows or states.shape[0] != rows or groups.shape != (rows,):
        raise ValueError("features, states, targets, and groups must align")
    for name, array in (
        ("features", features),
        ("states", states),
        ("targets", targets),
    ):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite")
    if not all(isinstance(group, str) and group for group in groups.tolist()):
        raise ValueError("groups must be non-empty strings")
    return features, states, targets, groups


def _inner_validation_mask(groups, config, strata=None):
    """Choose deterministic early-stopping groups.

    With ``strata`` (for example each row's episode outcome), a group is held
    out only while every stratum it contains keeps another fitted group, so a
    rare outcome (such as a single successful episode) is never removed from
    the fitted rows when an alternative exists.
    """

    unique = sorted(set(groups.tolist()))
    if len(unique) < 2:
        raise ValueError("value training needs at least two groups")
    count = math.ceil(config.inner_validation_fraction * len(unique))
    count = min(max(count, 1), len(unique) - 1)
    order = np.random.default_rng(config.seed).permutation(len(unique)).tolist()
    if strata is None:
        held_out = {unique[index] for index in order[:count]}
    else:
        values = np.asarray(strata, dtype=object)
        if values.shape != groups.shape:
            raise ValueError("strata must align with value-training rows")
        members = {group: set(values[groups == group].tolist()) for group in unique}
        remaining: dict[Any, int] = {}
        for group_strata in members.values():
            for stratum in group_strata:
                remaining[stratum] = remaining.get(stratum, 0) + 1
        held_out = set()
        for index in order:
            if len(held_out) == count:
                break
            group = unique[index]
            if all(remaining[stratum] > 1 for stratum in members[group]):
                held_out.add(group)
                for stratum in members[group]:
                    remaining[stratum] -= 1
        if not held_out:
            raise ValueError(
                "value validation cannot preserve every outcome in the fitted "
                "groups; supply more collection groups"
            )
    return np.array([group in held_out for group in groups.tolist()])


def _normalization(features, states):
    return {
        "feature_mean": features.mean(axis=0),
        "feature_std": np.maximum(features.std(axis=0), _STD_FLOOR),
        "state_mean": states.mean(axis=0),
        "state_std": np.maximum(states.std(axis=0), _STD_FLOOR),
    }


def _tensors(features, states, statistics, device):
    import torch

    scaled_features = (features - statistics["feature_mean"]) / statistics[
        "feature_std"
    ]
    scaled_states = (states - statistics["state_mean"]) / statistics["state_std"]
    return (
        torch.from_numpy(scaled_features.astype(np.float32)).to(device),
        torch.from_numpy(scaled_states.astype(np.float32)).to(device),
    )


def _fit(model, tensors, soft_targets, validation, config, device):
    import torch

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_rows = torch.from_numpy(np.flatnonzero(~validation))
    val_rows = torch.from_numpy(np.flatnonzero(validation)).to(device)
    history, best_loss, best_state, selected, stale = [], math.inf, None, 0, 0
    for epoch in range(1, config.epochs + 1):
        train_ce = _train_epoch(
            model,
            optimizer,
            tensors,
            soft_targets,
            train_rows,
            generator,
            config,
            device,
        )
        val_ce = _cross_entropy(model, tensors, soft_targets, val_rows)
        history.append({"epoch": epoch, "train_ce": train_ce, "val_ce": val_ce})
        if val_ce < best_loss:
            best_loss, selected, stale = val_ce, epoch, 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            continue
        stale += 1
        if stale >= config.patience:
            break
    if best_state is None:
        raise ValueError("value training produced no finite validation loss")
    return best_state, history, selected


def _train_epoch(
    model, optimizer, tensors, soft_targets, rows, generator, config, device
):
    import torch

    model.train()
    order = rows[torch.randperm(rows.numel(), generator=generator)].to(device)
    total, count = 0.0, 0
    for start in range(0, order.numel(), config.batch_size):
        batch = order[start : start + config.batch_size]
        logits = model(tensors[0][batch], tensors[1][batch])
        loss = _soft_cross_entropy(logits, soft_targets[batch]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * batch.numel()
        count += batch.numel()
    return total / count


def _cross_entropy(model, tensors, soft_targets, rows):
    import torch

    model.eval()
    with torch.no_grad():
        logits = model(tensors[0][rows], tensors[1][rows])
        return float(_soft_cross_entropy(logits, soft_targets[rows]).mean())


def _soft_cross_entropy(logits, soft_targets):
    import torch

    return -(soft_targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1)


def predict_values(
    trained: TrainedValue,
    features: np.ndarray,
    states: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Predict value distributions and their expected normalized values.

    Args:
        trained: Trained value head.
        features: ``[N, F]`` features.
        states: ``[N, S]`` states.
        device: Torch device string.
    Returns:
        ``(expected_norm_values float64[N], probs float32[N, bins])``.
    Raises:
        ValueError: Inputs do not match the model or are non-finite.
    """
    import torch

    features = np.asarray(features, dtype=np.float64)
    states = np.asarray(states, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != trained.feature_dim:
        raise ValueError("features do not match the model's feature_dim")
    if states.shape != (features.shape[0], trained.state_dim):
        raise ValueError("states do not match the model's state_dim or rows")
    if not (np.isfinite(features).all() and np.isfinite(states).all()):
        raise ValueError("features and states must be finite")
    model = _load_head(trained, device)
    statistics = {
        name: getattr(trained, name)
        for name in ("feature_mean", "feature_std", "state_mean", "state_std")
    }
    feature_tensor, state_tensor = _tensors(features, states, statistics, device)
    with torch.no_grad():
        logits = model(feature_tensor, state_tensor)
        probs = torch.softmax(logits.double(), dim=-1).cpu().numpy()
    values = probs @ bin_centers(trained.config.bins)
    return values.astype(np.float64), probs.astype(np.float32)


def _load_head(trained, device):
    model = build_value_head(trained.feature_dim, trained.state_dim, trained.config)
    model.load_state_dict(trained.state_dict, strict=True)
    return model.to(device).eval()


@dataclass
class CrossFitResult:
    """Cross-fitted values for every row plus the models that produced them.

    Args:
        values_norm: ``[N]`` expected normalized value of each row.
        probs: ``[N, bins]`` value distribution of each row.
        value_source: ``"out-of-fold"``/``"in-sample"`` for train rows and
            ``"full-train"`` for eval rows.
        fold_assignment: Fold of each training group.
        full_model: Model trained on all training rows (used for eval rows).
        fold_models: Per-fold models (empty when ``crossfit_folds`` is 1).
        fold_histories: Training history of each fold model.
    Returns:
        None.
    Raises:
        None.
    """

    values_norm: np.ndarray
    probs: np.ndarray
    value_source: np.ndarray
    fold_assignment: dict[str, int]
    full_model: TrainedValue
    fold_models: dict[int, TrainedValue] = field(default_factory=dict)
    fold_histories: dict[int, list[dict[str, Any]]] = field(default_factory=dict)


def crossfit_values(
    features: np.ndarray,
    states: np.ndarray,
    norm_targets: np.ndarray,
    groups: np.ndarray,
    is_train: np.ndarray,
    config: ValueTrainingConfig,
    device: str = "cpu",
    strata: np.ndarray | None = None,
) -> CrossFitResult:
    """Estimate every row's value without letting it train its own estimate.

    With ``crossfit_folds >= 2`` each training row is predicted by a model
    trained on the other folds' groups.  With one fold training rows are
    predicted in-sample, as in RECAP, and labelled so.  Eval rows are always
    predicted by the model trained on all training rows; their targets never
    enter training.

    Args:
        features: ``[N, F]`` features of all rows.
        states: ``[N, S]`` states of all rows.
        norm_targets: ``[N]`` normalized returns of all rows.
        groups: ``[N]`` collection group per row.
        is_train: ``[N]`` boolean training-row mask.
        config: Training configuration.
        device: Torch device string.
        strata: Optional ``[N]`` labels kept represented in every fit's
            early-stopping split (see :func:`train_value_model`).
    Returns:
        Cross-fitted values, distributions, provenance, and models.
    Raises:
        ValueError: Inputs are misaligned or non-finite, a group crosses
            splits, or the fold count exceeds the training groups.
    """
    inputs = _checked_inputs(features, states, norm_targets, groups)
    features, states, targets, groups = inputs
    train = _checked_train_mask(is_train, groups)
    folds = assign_folds(groups[train], config.crossfit_folds)
    values = np.full(targets.size, np.nan)
    probs = np.zeros((targets.size, config.bins), dtype=np.float32)
    sources = np.full(targets.size, FULL_TRAIN, dtype=object)
    if strata is not None:
        strata = np.asarray(strata, dtype=object)
        if strata.shape != targets.shape:
            raise ValueError("strata must align with rows")

    def stratum(mask):
        return None if strata is None else strata[mask]

    full_model = train_value_model(
        *_rows(inputs, train), config, device, stratum(train)
    )
    fold_models = {}
    if config.crossfit_folds == 1:
        values[train], probs[train] = predict_values(
            full_model, features[train], states[train], device
        )
        sources[train] = IN_SAMPLE
    else:
        row_folds = np.array([folds.get(group, -1) for group in groups.tolist()])
        for fold in range(config.crossfit_folds):
            fitting, held_out = train & (row_folds != fold), train & (row_folds == fold)
            fold_models[fold] = train_value_model(
                *_rows(inputs, fitting), config, device, stratum(fitting)
            )
            values[held_out], probs[held_out] = predict_values(
                fold_models[fold], features[held_out], states[held_out], device
            )
        sources[train] = OUT_OF_FOLD
    if (~train).any():
        values[~train], probs[~train] = predict_values(
            full_model, features[~train], states[~train], device
        )
    return CrossFitResult(
        values_norm=values,
        probs=probs,
        value_source=sources,
        fold_assignment=folds,
        full_model=full_model,
        fold_models=fold_models,
        fold_histories={fold: model.history for fold, model in fold_models.items()},
    )


def _checked_train_mask(is_train, groups):
    train = np.asarray(is_train)
    if train.dtype != bool or train.shape != groups.shape:
        raise ValueError("is_train must be a boolean vector aligned with rows")
    if set(groups[train].tolist()) & set(groups[~train].tolist()):
        raise ValueError("a collection group cannot cross train/eval splits")
    if not train.any():
        raise ValueError("cross-fitting needs training rows")
    return train


def _rows(inputs, mask):
    return tuple(array[mask] for array in inputs)


def value_metrics(
    probs: np.ndarray,
    values_norm: np.ndarray,
    target_norm: np.ndarray,
    episode_index: np.ndarray,
    frame_index: np.ndarray,
    success_by_episode: dict[int, bool],
    task_keys: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    bins: int,
    target_encoding: str = "two-hot",
    hl_gauss_sigma_bins: float = 0.75,
) -> dict[str, Any]:
    """Score eval-row values against targets and train-only baselines.

    Baselines are fitted on training rows only: ``constant`` predicts the
    mean training target; ``time_only`` predicts the mean training target for
    the same task and frames-since-start, falling back to the last known
    frame of that task (or the constant for unseen tasks).

    Args:
        probs: ``[N, bins]`` predicted distributions.
        values_norm: ``[N]`` expected normalized values.
        target_norm: ``[N]`` normalized Monte Carlo returns.
        episode_index: ``[N]`` episode of each row.
        frame_index: ``[N]`` frames since episode start.
        success_by_episode: Observed outcome per episode.
        task_keys: ``[N]`` task digest per row.
        train_mask: ``[N]`` training rows (baselines only).
        eval_mask: ``[N]`` rows to score.
        bins: Number of value bins.
        target_encoding: Encoding the model was trained against; the reported
            cross-entropy uses the same targets.
        hl_gauss_sigma_bins: HL-Gauss width in bins, when used.
    Returns:
        JSON-serializable metrics: eval ``cross_entropy``, ``mae``, ``rmse``,
        ``spearman``, ``pearson``, ``auroc_initial_value_vs_success`` (None
        if one class), ``baselines``, and ``counts``.
    Raises:
        ValueError: Inputs are misaligned or non-finite, masks are empty or
            overlap, or an eval episode lacks frame zero or an outcome.
    """
    arrays = _metric_arrays(
        probs,
        values_norm,
        target_norm,
        episode_index,
        frame_index,
        task_keys,
        train_mask,
        eval_mask,
        bins,
    )
    probs, values, targets, episodes, frames, tasks, train, held_out = arrays
    encoded = encode_targets(
        targets[held_out], bins, target_encoding, hl_gauss_sigma_bins
    )
    clipped = np.clip(probs[held_out].astype(np.float64), 1e-12, None)
    cross_entropy = float(-(encoded * np.log(clipped)).sum(axis=1).mean())
    constant = float(targets[train].mean())
    time_only = _time_only_baseline(targets, frames, tasks, train, held_out, constant)
    metrics = {
        "cross_entropy": cross_entropy,
        **_errors(values[held_out], targets[held_out]),
        "spearman": _correlation(_ranks(values[held_out]), _ranks(targets[held_out])),
        "pearson": _correlation(values[held_out], targets[held_out]),
        "auroc_initial_value_vs_success": _initial_value_auroc(
            values, episodes, frames, held_out, success_by_episode
        ),
        "baselines": {
            "constant": {
                "value": constant,
                **_errors(np.full(int(held_out.sum()), constant), targets[held_out]),
            },
            "time_only": _errors(time_only, targets[held_out]),
        },
        "counts": {
            "train_rows": int(train.sum()),
            "eval_rows": int(held_out.sum()),
            "eval_episodes": len(set(episodes[held_out].tolist())),
        },
    }
    return metrics


def _metric_arrays(
    probs, values, targets, episodes, frames, tasks, train, held_out, bins
):
    probs = np.asarray(probs, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    rows = values.shape[0]
    episodes, frames = np.asarray(episodes), np.asarray(frames)
    tasks, train, held_out = np.asarray(tasks), np.asarray(train), np.asarray(held_out)
    if probs.shape != (rows, bins) or values.ndim != 1:
        raise ValueError("probs must be [N, bins] and values a vector")
    for array in (targets, episodes, frames, tasks, train, held_out):
        if array.shape != (rows,):
            raise ValueError("metric inputs must align with values")
    if train.dtype != bool or held_out.dtype != bool:
        raise ValueError("train_mask and eval_mask must be boolean")
    if (train & held_out).any() or not train.any() or not held_out.any():
        raise ValueError("train and eval masks must be non-empty and disjoint")
    used = train | held_out
    for array in (probs[used], values[used], targets[used]):
        if not np.isfinite(array).all():
            raise ValueError("metric inputs must be finite")
    return probs, values, targets, episodes, frames, tasks, train, held_out


def _errors(predictions, targets):
    residual = np.asarray(predictions, dtype=np.float64) - targets
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
    }


def _ranks(values):
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    for value in np.unique(values):
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    return ranks


def _correlation(left, right):
    if left.size < 2 or np.std(left) == 0 or np.std(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _time_only_baseline(targets, frames, tasks, train, held_out, constant):
    sums: dict[tuple[str, int], list[float]] = {}
    for task, frame, target in zip(
        tasks[train].tolist(), frames[train].tolist(), targets[train].tolist()
    ):
        sums.setdefault((task, frame), []).append(target)
    means = {key: float(np.mean(values)) for key, values in sums.items()}
    known: dict[str, list[int]] = {}
    for task, frame in sorted(means):
        known.setdefault(task, []).append(frame)
    predictions = []
    for task, frame in zip(tasks[held_out].tolist(), frames[held_out].tolist()):
        frames_seen = known.get(task)
        if not frames_seen:
            predictions.append(constant)
            continue
        earlier = [seen for seen in frames_seen if seen <= frame]
        anchor = earlier[-1] if earlier else frames_seen[0]
        predictions.append(means[(task, anchor)])
    return np.array(predictions, dtype=np.float64)


def _initial_value_auroc(values, episodes, frames, held_out, success_by_episode):
    starts = held_out & (frames == 0)
    eval_episodes = sorted(set(episodes[held_out].tolist()))
    if sorted(episodes[starts].tolist()) != eval_episodes:
        raise ValueError("every eval episode needs exactly one frame-zero row")
    missing = [
        episode for episode in eval_episodes if episode not in success_by_episode
    ]
    if missing:
        raise ValueError(f"eval episodes {missing} have no observed outcome")
    scores = values[starts]
    labels = np.array([bool(success_by_episode[e]) for e in episodes[starts].tolist()])
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if positives == 0 or negatives == 0:
        return None
    ranks = _ranks(scores) + 1.0
    statistic = ranks[labels].sum() - positives * (positives + 1) / 2
    return float(statistic / (positives * negatives))


def save_value_model(
    directory: Path | str, trained: TrainedValue, metadata: dict[str, Any]
) -> str:
    """Persist a value head with a digest-bound JSON manifest.

    Args:
        directory: New or empty output directory.
        trained: Trained value head.
        metadata: JSON-serializable provenance (dataset, labels, folds).
    Returns:
        SHA-256 hex digest of the written ``value-model.json`` bytes.
    Raises:
        FileExistsError: The directory already contains model files.
        TypeError: ``metadata`` is not JSON-serializable.
    """
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save({key: value.cpu() for key, value in trained.state_dict.items()}, buffer)
    weights = buffer.getvalue()
    manifest = {
        "schema_version": VALUE_SCHEMA,
        "config": trained.config.model_dump(mode="json"),
        "feature_dim": trained.feature_dim,
        "state_dim": trained.state_dim,
        "selected_epoch": trained.selected_epoch,
        "history": trained.history,
        "normalization": {
            name: getattr(trained, name).tolist()
            for name in ("feature_mean", "feature_std", "state_mean", "state_std")
        },
        "metadata": metadata,
        "weights_sha256": hashlib.sha256(weights).hexdigest(),
    }
    encoded = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()
    with (directory / _WEIGHTS_FILE).open("xb") as stream:
        stream.write(weights)
    with (directory / _MANIFEST_FILE).open("xb") as stream:
        stream.write(encoded)
    return hashlib.sha256(encoded).hexdigest()


def load_value_model(
    directory: Path | str, expected_metadata: dict[str, Any]
) -> TrainedValue:
    """Load a value head after verifying schema, weights digest, and metadata.

    Args:
        directory: Directory written by ``save_value_model``.
        expected_metadata: Keys and values the stored metadata must match.
    Returns:
        The trained value head.
    Raises:
        ValueError: The schema, weights digest, metadata, or state dict do not
            match.
        OSError: Files cannot be read.
    """
    import torch

    directory = Path(directory)
    manifest = json.loads((directory / _MANIFEST_FILE).read_text())
    if not isinstance(manifest, dict) or manifest.get("schema_version") != VALUE_SCHEMA:
        raise ValueError(f"value model manifest is not {VALUE_SCHEMA}")
    weights = (directory / _WEIGHTS_FILE).read_bytes()
    if hashlib.sha256(weights).hexdigest() != manifest.get("weights_sha256"):
        raise ValueError("value head weights do not match the manifest digest")
    stored = manifest.get("metadata") or {}
    for key, value in expected_metadata.items():
        if key not in stored or stored[key] != value:
            raise ValueError(f"value model metadata {key!r} does not match")
    state_dict = torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    normalization = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in manifest["normalization"].items()
    }
    trained = TrainedValue(
        state_dict=state_dict,
        history=manifest["history"],
        selected_epoch=int(manifest["selected_epoch"]),
        config=ValueTrainingConfig.model_validate(manifest["config"]),
        **normalization,
    )
    if (trained.feature_dim, trained.state_dim) != (
        manifest.get("feature_dim"),
        manifest.get("state_dim"),
    ):
        raise ValueError("value model normalization does not match its dimensions")
    try:
        _load_head(trained, "cpu")
    except RuntimeError as error:
        raise ValueError(f"value head state dict does not match: {error}") from error
    return trained
