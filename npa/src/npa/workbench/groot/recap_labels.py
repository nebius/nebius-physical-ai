"""Derive RECAP rewards, returns, advantages, and binary chunk labels for N1.5.

RECAP (advantage-conditioned policies, arXiv 2511.14759) rewards every step
with ``step_reward`` (the paper uses -1); the final step instead receives
``success_reward`` (0) or ``failure_reward`` (-C_fail).  A value function
estimates the return-to-go, the advantage of each action chunk is compared
against a per-task (or global) threshold fitted on training rows only, and the
resulting ``positive``/``negative`` indicator conditions the policy.

This module is pure numpy/pydantic/pyarrow so it can run without torch.  The
value model lives in ``recap_value``; everything here consumes its raw-unit
predictions.  Every split decision (support, thresholds, automatic failure
reward) uses training episodes only so held-out data never leaks into labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

REWARD_CONFIG_SCHEMA = "npa.groot.recap.reward-config/v1"
RETURNS_SCHEMA = "npa.groot.recap.returns/v1"
LABELS_SCHEMA = "npa.groot.recap.chunk-labels/v1"
POSITIVE = "positive"
NEGATIVE = "negative"
GLOBAL_SCOPE_KEY = "__global__"
MONTE_CARLO = "monte-carlo"
N_STEP = "n-step"
SPLITS = ("train", "eval")
_SHA256_PATTERN = r"^[0-9a-f]{64}$"
_METADATA_KEY = b"npa.groot.recap"


def task_sha256(text: str) -> str:
    """Identify a task by the digest of its exact language instruction.

    Args:
        text: Task instruction exactly as recorded, without normalization.
    Returns:
        Lowercase SHA-256 hex digest of the UTF-8 bytes.
    Raises:
        TypeError: ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError("task text must be a string")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TaskRewardSpec(BaseModel):
    """Reward shaping and label balance for one task (or the default).

    Args:
        task_sha256: Task identity; ``None`` only for the default entry.
        step_reward: Reward for every non-terminal step.
        success_reward: Final-step reward when the episode succeeded.
        failure_reward: Final-step reward on failure, or ``"auto"`` for the
            negative maximum training episode length of the task.
        positive_fraction: Requested share of positive training labels.
    Returns:
        None.
    Raises:
        ValueError: Values are non-finite or success does not beat failure.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    task_sha256: str | None = Field(default=None, pattern=_SHA256_PATTERN)
    step_reward: float = -1.0
    success_reward: float = 0.0
    failure_reward: float | Literal["auto"] = "auto"
    positive_fraction: float = Field(default=0.3, gt=0, lt=1)

    @model_validator(mode="after")
    def _check_outcome_order(self) -> "TaskRewardSpec":
        if self.failure_reward == "auto":
            return self
        if self.success_reward <= self.failure_reward:
            raise ValueError("success_reward must exceed failure_reward")
        return self


class RewardConfig(BaseModel):
    """Versioned RECAP reward, estimator, and threshold configuration.

    Args:
        schema_version: Configuration format identity.
        discount: Per-step discount in (0, 1]; the paper uses 1.
        lookahead: N-step horizon, or ``"episode"`` for Monte Carlo returns.
        threshold_scope: Fit one threshold per task or one global threshold.
        default: Spec for tasks without their own entry, or ``None``.
        tasks: Task-specific specs, each with a unique ``task_sha256``.
    Returns:
        None.
    Raises:
        ValueError: The configuration is inconsistent.
    """

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    schema_version: Literal["npa.groot.recap.reward-config/v1"] = REWARD_CONFIG_SCHEMA
    discount: float = Field(default=1.0, gt=0, le=1)
    lookahead: int | Literal["episode"] = "episode"
    threshold_scope: Literal["task", "global"] = "task"
    default: TaskRewardSpec | None = Field(default_factory=TaskRewardSpec)
    tasks: list[TaskRewardSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_config(self) -> "RewardConfig":
        if self.lookahead != "episode" and self.lookahead < 1:
            raise ValueError("lookahead must be a positive integer or 'episode'")
        if self.default is not None and self.default.task_sha256 is not None:
            raise ValueError("the default reward spec must not name a task")
        identities = [spec.task_sha256 for spec in self.tasks]
        if any(identity is None for identity in identities):
            raise ValueError("every task reward spec needs task_sha256")
        if len(identities) != len(set(identities)):
            raise ValueError("duplicate task_sha256 in reward config")
        if self.threshold_scope == "global":
            specs = [*self.tasks, *([self.default] if self.default else [])]
            if len({spec.positive_fraction for spec in specs}) > 1:
                raise ValueError("global threshold scope needs one positive_fraction")
        return self


def load_reward_config(path: Path | str) -> RewardConfig:
    """Load a reward configuration JSON document that names its schema.

    Args:
        path: JSON file containing a ``RewardConfig`` object.
    Returns:
        The validated configuration.
    Raises:
        ValueError: The document is not an object, omits ``schema_version``,
            or fails validation.
        OSError: The file cannot be read.
    """
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or "schema_version" not in payload:
        raise ValueError("reward config must be an object with schema_version")
    return RewardConfig.model_validate(payload)


def reward_config_sha256(config: RewardConfig) -> str:
    """Digest a reward configuration's canonical JSON form.

    Args:
        config: Validated reward configuration.
    Returns:
        SHA-256 hex digest of sorted-key, compact JSON.
    Raises:
        None.
    """
    canonical = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EpisodeOutcome:
    """Observed outcome and split membership of one recorded episode.

    Args:
        episode_index: LeRobot episode identifier.
        split: ``"train"`` or ``"eval"``.
        group: Collection group that must stay inside one split.
        success: Observed outcome; must be a real ``bool``.
        task_sha256: Digest of the task instruction (see ``task_sha256``).
        length: Number of recorded frames.
    Returns:
        None.
    Raises:
        None; call ``validate_outcomes`` before use.
    """

    episode_index: int
    split: Literal["train", "eval"]
    group: str
    success: bool
    task_sha256: str
    length: int


def validate_outcomes(episodes: list[EpisodeOutcome]) -> list[EpisodeOutcome]:
    """Check episode outcomes and return them sorted by episode index.

    Args:
        episodes: Every labelled episode, train and eval.
    Returns:
        The episodes sorted by ``episode_index``.
    Raises:
        ValueError: An outcome is malformed, duplicated, crosses splits, or the
            training split cannot support threshold fitting.
    """
    for episode in episodes:
        _check_outcome_fields(episode)
    identifiers = [episode.episode_index for episode in episodes]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate episode_index in outcomes")
    group_splits: dict[str, str] = {}
    for episode in episodes:
        previous = group_splits.setdefault(episode.group, episode.split)
        if previous != episode.split:
            raise ValueError("a collection group cannot cross train/eval splits")
    train = [episode for episode in episodes if episode.split == "train"]
    if not train:
        raise ValueError("outcomes need at least one train episode")
    if not any(episode.split == "eval" for episode in episodes):
        raise ValueError("outcomes need at least one eval episode")
    if {episode.success for episode in train} != {True, False}:
        raise ValueError("train episodes need both a success and a failure")
    return sorted(episodes, key=lambda episode: episode.episode_index)


def _check_outcome_fields(episode: EpisodeOutcome) -> None:
    if not isinstance(episode, EpisodeOutcome):
        raise ValueError("outcomes must be EpisodeOutcome instances")
    if type(episode.episode_index) is not int or episode.episode_index < 0:
        raise ValueError("episode_index must be a nonnegative integer")
    if episode.split not in SPLITS:
        raise ValueError("split must be 'train' or 'eval'")
    if not isinstance(episode.group, str) or not episode.group:
        raise ValueError("group must be a non-empty string")
    if type(episode.success) is not bool:
        raise ValueError(
            f"episode {episode.episode_index} success must be an observed bool"
        )
    if not isinstance(episode.task_sha256, str) or not _is_sha256(episode.task_sha256):
        raise ValueError("task_sha256 must be 64 lowercase hex characters")
    if type(episode.length) is not int or episode.length < 1:
        raise ValueError("episode length must be a positive integer")


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


@dataclass(frozen=True)
class ResolvedTaskReward:
    """Concrete rewards and label balance for one task after ``auto`` resolution.

    Args:
        task_sha256: Task identity.
        step_reward: Reward of each non-terminal step.
        success_reward: Final-step reward on success.
        failure_reward: Final-step reward on failure.
        positive_fraction: Requested positive share of training labels.
    Returns:
        None.
    Raises:
        None.
    """

    task_sha256: str
    step_reward: float
    success_reward: float
    failure_reward: float
    positive_fraction: float


def resolve_task_rewards(
    config: RewardConfig, episodes: list[EpisodeOutcome]
) -> dict[str, ResolvedTaskReward]:
    """Resolve every observed task's rewards, using training episodes only.

    Args:
        config: Reward configuration.
        episodes: Validated outcomes of both splits.
    Returns:
        Resolved rewards keyed by task digest, sorted by key.
    Raises:
        ValueError: A task has no spec and no default exists, an ``auto``
            failure reward has no training episodes, or success does not beat
            the resolved failure reward.
    """
    specs = {spec.task_sha256: spec for spec in config.tasks}
    train_lengths: dict[str, int] = {}
    for episode in episodes:
        if episode.split == "train":
            longest = max(train_lengths.get(episode.task_sha256, 0), episode.length)
            train_lengths[episode.task_sha256] = longest
    resolved = {}
    for task in sorted({episode.task_sha256 for episode in episodes}):
        spec = specs.get(task, config.default)
        if spec is None:
            raise ValueError(f"task {task} has no reward spec and no default")
        failure = spec.failure_reward
        if failure == "auto":
            if task not in train_lengths:
                raise ValueError(f"task {task} needs train episodes for auto failure")
            failure = -float(train_lengths[task])
        if spec.success_reward <= failure:
            raise ValueError(f"task {task} success_reward must exceed failure_reward")
        resolved[task] = ResolvedTaskReward(
            task_sha256=task,
            step_reward=float(spec.step_reward),
            success_reward=float(spec.success_reward),
            failure_reward=float(failure),
            positive_fraction=float(spec.positive_fraction),
        )
    return resolved


def episode_rewards(length: int, success: bool, spec: ResolvedTaskReward) -> np.ndarray:
    """Build one episode's per-step RECAP rewards.

    Args:
        length: Number of frames, at least one.
        success: Observed outcome.
        spec: Resolved rewards of the episode's task.
    Returns:
        ``float64[length]``; the final entry replaces the step reward with the
        success or failure reward.
    Raises:
        ValueError: ``length`` is not a positive integer.
    """
    if type(length) is not int or length < 1:
        raise ValueError("length must be a positive integer")
    rewards = np.full(length, spec.step_reward, dtype=np.float64)
    rewards[-1] = spec.success_reward if success else spec.failure_reward
    return rewards


def returns_to_go(rewards: np.ndarray, discount: float) -> np.ndarray:
    """Compute discounted returns-to-go backwards from the episode end.

    Args:
        rewards: One episode's finite rewards.
        discount: Discount in (0, 1].
    Returns:
        ``float64`` array where ``G_t = r_t + discount * G_{t+1}``, ``G_T = 0``.
    Raises:
        ValueError: Rewards are empty or non-finite, or discount is invalid.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    _check_discount(discount)
    if rewards.ndim != 1 or rewards.size == 0 or not np.isfinite(rewards).all():
        raise ValueError("rewards must be a non-empty finite vector")
    returns = np.empty_like(rewards)
    running = 0.0
    for index in range(rewards.size - 1, -1, -1):
        running = rewards[index] + discount * running
        returns[index] = running
    return returns


def _check_discount(discount: float) -> None:
    if isinstance(discount, bool) or not math.isfinite(discount):
        raise ValueError("discount must be a finite number")
    if not 0 < discount <= 1:
        raise ValueError("discount must be in (0, 1]")


@dataclass(frozen=True)
class ReturnsTable:
    """Per-frame rewards and returns, sorted by ``(episode_index, frame_index)``.

    Args:
        episode_index: Episode of each row.
        frame_index: Frame within the episode, contiguous from zero.
        split: ``"train"`` or ``"eval"`` per row.
        group: Collection group per row.
        task_sha256: Task digest per row.
        success: Observed episode outcome per row.
        reward: RECAP reward per row.
        return_to_go: Discounted return-to-go per row.
        is_terminal: Whether the row is its episode's last frame.
        resolved: Resolved task rewards keyed by task digest.
        support: Per-task ``(low, high)`` training return range.
        config_sha256: Digest of the reward configuration used.
        discount: Discount used for ``return_to_go``.
    Returns:
        None.
    Raises:
        None.
    """

    episode_index: np.ndarray
    frame_index: np.ndarray
    split: np.ndarray
    group: np.ndarray
    task_sha256: np.ndarray
    success: np.ndarray
    reward: np.ndarray
    return_to_go: np.ndarray
    is_terminal: np.ndarray
    resolved: dict[str, ResolvedTaskReward]
    support: dict[str, tuple[float, float]]
    config_sha256: str
    discount: float

    def __len__(self) -> int:
        return int(self.episode_index.size)

    @property
    def is_train(self) -> np.ndarray:
        """Boolean mask of training rows."""
        return self.split == "train"


def build_returns_table(
    episodes: list[EpisodeOutcome], config: RewardConfig
) -> ReturnsTable:
    """Expand episode outcomes into a sorted per-frame returns table.

    Args:
        episodes: Outcomes of every train and eval episode, in any order.
        config: Reward configuration.
    Returns:
        Returns table with training-only support and resolved rewards.
    Raises:
        ValueError: Outcomes or configuration are invalid, or a task's
            training returns have no spread.
    """
    ordered = validate_outcomes(list(episodes))
    resolved = resolve_task_rewards(config, ordered)
    rows: dict[str, list[np.ndarray]] = {name: [] for name in _RETURNS_COLUMNS}
    for episode in ordered:
        rewards = episode_rewards(
            episode.length, episode.success, resolved[episode.task_sha256]
        )
        _append_episode_rows(rows, episode, rewards, config.discount)
    columns = {name: np.concatenate(parts) for name, parts in rows.items()}
    support = _fit_support(columns)
    return ReturnsTable(
        **columns,
        resolved=resolved,
        support=support,
        config_sha256=reward_config_sha256(config),
        discount=float(config.discount),
    )


_RETURNS_COLUMNS = (
    "episode_index",
    "frame_index",
    "split",
    "group",
    "task_sha256",
    "success",
    "reward",
    "return_to_go",
    "is_terminal",
)


def _append_episode_rows(rows, episode, rewards, discount):
    length = episode.length
    terminal = np.zeros(length, dtype=bool)
    terminal[-1] = True
    rows["episode_index"].append(np.full(length, episode.episode_index, np.int64))
    rows["frame_index"].append(np.arange(length, dtype=np.int64))
    rows["split"].append(np.full(length, episode.split, dtype=object))
    rows["group"].append(np.full(length, episode.group, dtype=object))
    rows["task_sha256"].append(np.full(length, episode.task_sha256, dtype=object))
    rows["success"].append(np.full(length, episode.success, dtype=bool))
    rows["reward"].append(rewards)
    rows["return_to_go"].append(returns_to_go(rewards, discount))
    rows["is_terminal"].append(terminal)


def _fit_support(columns):
    support = {}
    train = columns["split"] == "train"
    for task in sorted(set(columns["task_sha256"][train])):
        values = columns["return_to_go"][train & (columns["task_sha256"] == task)]
        low, high = float(values.min()), float(values.max())
        if not high > low:
            raise ValueError(f"task {task} training returns have no spread")
        support[task] = (low, high)
    return support


def normalize_returns(
    values: np.ndarray, task_keys: np.ndarray, support: dict[str, tuple[float, float]]
) -> tuple[np.ndarray, int]:
    """Map raw returns or values to [-1, 0] with per-task training support.

    Args:
        values: Raw-unit returns or values.
        task_keys: Task digest of each value.
        support: Per-task ``(low, high)`` from training returns.
    Returns:
        ``(normalized, clip_count)`` where ``normalized = (v - high) /
        (high - low)`` clipped to [-1, 0] and ``clip_count`` counts clipped
        entries (typically eval rows outside the training range).
    Raises:
        ValueError: Shapes differ, values are non-finite, or a task has no
            training support.
    """
    values, low, high = _support_arrays(values, task_keys, support)
    normalized = (values - high) / (high - low)
    clipped = np.clip(normalized, -1.0, 0.0)
    return clipped, int(np.count_nonzero(clipped != normalized))


def denormalize_values(
    normalized: np.ndarray,
    task_keys: np.ndarray,
    support: dict[str, tuple[float, float]],
) -> np.ndarray:
    """Invert ``normalize_returns`` without clipping.

    Args:
        normalized: Values in normalized units.
        task_keys: Task digest of each value.
        support: Per-task ``(low, high)`` from training returns.
    Returns:
        Raw-unit ``float64`` values.
    Raises:
        ValueError: Shapes differ, values are non-finite, or a task has no
            training support.
    """
    normalized, low, high = _support_arrays(normalized, task_keys, support)
    return normalized * (high - low) + high


def _support_arrays(values, task_keys, support):
    values = np.asarray(values, dtype=np.float64)
    keys = np.asarray(task_keys)
    if values.ndim != 1 or keys.shape != values.shape:
        raise ValueError("values and task_keys must be equal-length vectors")
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    missing = sorted(set(keys.tolist()) - set(support))
    if missing:
        raise ValueError(f"no training return support for tasks {missing}")
    low = np.array([support[key][0] for key in keys.tolist()], dtype=np.float64)
    high = np.array([support[key][1] for key in keys.tolist()], dtype=np.float64)
    return values, low, high


def chunk_advantages(
    rewards: np.ndarray,
    values: np.ndarray,
    discount: float,
    lookahead: int | None,
) -> dict[str, np.ndarray]:
    """Estimate one episode's per-frame advantages with N-step bootstrapping.

    ``A_t = sum_{k<n} g^k r_{t+k} + g^n V(s_{t+n}) - V(s_t)`` where
    ``n = min(N, T - t)`` and the bootstrap term is used only when
    ``s_{t+N}`` exists inside the episode (``t + N <= T - 1``).  Without a
    bootstrap the reward sum equals the Monte Carlo return ``G_t`` exactly,
    so ``lookahead=None`` (full episode) yields ``A_t = G_t - V(s_t)``.

    Args:
        rewards: The episode's rewards, ``float[T]``.
        values: Raw-unit ``V(s_t)`` for ``t = 0..T-1``.
        discount: Discount in (0, 1].
        lookahead: N-step horizon ``N >= 1``, or ``None`` for the full episode.
    Returns:
        Arrays ``advantage``, ``n_eff``, ``bootstrap_used``,
        ``discounted_reward_sum``, ``v_t``, and ``v_t_plus_n`` (NaN without
        bootstrap).
    Raises:
        ValueError: Shapes differ, inputs are non-finite, or parameters are
            invalid.
    """
    values = np.asarray(values, dtype=np.float64)
    returns = returns_to_go(rewards, discount)
    length = returns.size
    if values.shape != returns.shape or not np.isfinite(values).all():
        raise ValueError("values must be finite and match the episode length")
    horizon = length if lookahead is None else _checked_lookahead(lookahead)
    frames = np.arange(length)
    n_eff = np.minimum(horizon, length - frames)
    bootstrap = frames + horizon <= length - 1
    target = np.where(bootstrap, frames + horizon, 0)
    tail_returns = np.where(bootstrap, returns[target], 0.0)
    scale = np.power(float(discount), n_eff)
    reward_sum = np.where(bootstrap, returns - scale * tail_returns, returns)
    v_next = np.where(bootstrap, values[target], np.nan)
    bootstrap_term = np.where(bootstrap, scale * values[target], 0.0)
    return {
        "advantage": reward_sum + bootstrap_term - values,
        "n_eff": n_eff.astype(np.int64),
        "bootstrap_used": bootstrap,
        "discounted_reward_sum": reward_sum,
        "v_t": values.copy(),
        "v_t_plus_n": v_next,
    }


def _checked_lookahead(lookahead):
    if type(lookahead) is not int or lookahead < 1:
        raise ValueError("lookahead must be a positive integer")
    return lookahead


@dataclass(frozen=True)
class Threshold:
    """A fitted advantage threshold; rows strictly above it are positive.

    Args:
        scope_key: Task digest, or ``"__global__"`` for global scope.
        value: Threshold ``eps``; ties with it are negative.
        train_count: Training rows used for fitting.
        positive_count: Training rows labelled positive.
        realized_fraction: ``positive_count / train_count``.
        requested_fraction: Configured positive fraction.
    Returns:
        None.
    Raises:
        None.
    """

    scope_key: str
    value: float
    train_count: int
    positive_count: int
    realized_fraction: float
    requested_fraction: float


def fit_thresholds(
    advantage: np.ndarray,
    task_keys: np.ndarray,
    is_train: np.ndarray,
    fractions: dict[str, float],
    scope: Literal["task", "global"],
) -> dict[str, Threshold]:
    """Fit advantage thresholds on training rows only.

    Training advantages are sorted descending ``a(1) >= ... >= a(n)``;
    ``k = ceil(p * n)`` clamped to ``[1, n - 1]`` and ``eps = a(k + 1)``.
    Rows with ``A > eps`` are positive, so boundary ties are negative and the
    result does not depend on row order.

    Args:
        advantage: Advantage of every row.
        task_keys: Task digest of every row.
        is_train: Training-row mask.
        fractions: Requested positive fraction per task.
        scope: ``"task"`` for per-task thresholds or ``"global"``.
    Returns:
        Thresholds keyed by task digest or ``"__global__"``.
    Raises:
        ValueError: Inputs are malformed, a scope has fewer than two training
            rows, a fraction is missing or inconsistent, or the threshold
            yields no positives (all top advantages tie).
    """
    advantage = np.asarray(advantage, dtype=np.float64)
    keys = np.asarray(task_keys)
    train = np.asarray(is_train)
    if keys.shape != advantage.shape or train.shape != advantage.shape:
        raise ValueError("advantage, task_keys, and is_train must align")
    if train.dtype != bool or advantage.ndim != 1:
        raise ValueError("is_train must be a boolean vector")
    if not np.isfinite(advantage).all():
        raise ValueError("advantages must be finite")
    train_tasks = sorted(set(keys[train].tolist()))
    missing = [task for task in train_tasks if task not in fractions]
    if missing:
        raise ValueError(f"no positive fraction for tasks {missing}")
    if scope == "global":
        requested = {float(fractions[task]) for task in train_tasks}
        if len(requested) != 1:
            raise ValueError("global threshold scope needs one positive fraction")
        return {
            GLOBAL_SCOPE_KEY: _fit_threshold(
                GLOBAL_SCOPE_KEY, advantage[train], requested.pop()
            )
        }
    if scope != "task":
        raise ValueError("scope must be 'task' or 'global'")
    return {
        task: _fit_threshold(task, advantage[train & (keys == task)], fractions[task])
        for task in train_tasks
    }


def _fit_threshold(key, values, fraction):
    count = int(values.size)
    if count < 2:
        raise ValueError(f"threshold scope {key} needs at least two train rows")
    if not 0 < fraction < 1:
        raise ValueError("positive fraction must be in (0, 1)")
    descending = np.sort(values)[::-1]
    # Rounding absorbs float noise such as 0.3 * 10 = 3.0000000000000004.
    rank = math.ceil(round(fraction * count, 9))
    rank = min(max(rank, 1), count - 1)
    value = float(descending[rank])
    positives = int(np.count_nonzero(values > value))
    if positives == 0:
        raise ValueError(f"threshold scope {key} has no positive rows (tied values)")
    return Threshold(
        scope_key=key,
        value=value,
        train_count=count,
        positive_count=positives,
        realized_fraction=positives / count,
        requested_fraction=float(fraction),
    )


@dataclass(frozen=True)
class ChunkLabels:
    """Per-frame RECAP advantages and binary indicators, sorted by frame.

    Args:
        episode_index: Episode of each row.
        frame_index: Frame within the episode.
        split: ``"train"`` or ``"eval"`` per row.
        group: Collection group per row.
        task_sha256: Task digest per row.
        reward: RECAP reward per row.
        return_to_go: Discounted return-to-go per row.
        value: Raw-unit ``V(s_t)`` per row.
        value_source: Provenance of each value, such as ``"out-of-fold"``.
        advantage: Estimated advantage per row.
        n_eff: Reward terms summed per row.
        bootstrap_used: Whether ``V(s_{t+N})`` was used.
        v_t_plus_n: Bootstrap value, NaN when unused.
        threshold: Threshold applied to the row.
        indicator: ``"positive"`` or ``"negative"`` per row.
        estimator: ``"monte-carlo"`` or ``"n-step"``.
        lookahead: N-step horizon, or ``"episode"``.
        summary: JSON-serializable thresholds, counts, and provenance.
    Returns:
        None.
    Raises:
        None.
    """

    episode_index: np.ndarray
    frame_index: np.ndarray
    split: np.ndarray
    group: np.ndarray
    task_sha256: np.ndarray
    reward: np.ndarray
    return_to_go: np.ndarray
    value: np.ndarray
    value_source: np.ndarray
    advantage: np.ndarray
    n_eff: np.ndarray
    bootstrap_used: np.ndarray
    v_t_plus_n: np.ndarray
    threshold: np.ndarray
    indicator: np.ndarray
    estimator: str
    lookahead: int | str
    summary: dict[str, Any]

    def __len__(self) -> int:
        return int(self.episode_index.size)


def build_chunk_labels(
    returns: ReturnsTable,
    values_raw: np.ndarray,
    value_source: np.ndarray,
    config: RewardConfig,
) -> ChunkLabels:
    """Label every frame positive or negative from its estimated advantage.

    Thresholds are fitted on training rows only; eval rows are labelled with
    those training thresholds.

    Args:
        returns: Returns table built with ``config``.
        values_raw: Raw-unit ``V(s_t)`` aligned with ``returns`` rows.
        value_source: Non-empty provenance string per row.
        config: The same reward configuration used for ``returns``.
    Returns:
        Chunk labels with a JSON-serializable summary.
    Raises:
        ValueError: Configuration differs from the returns table, values are
            misaligned or non-finite, or thresholds cannot be fitted or
            applied (an eval task without a training threshold).
    """
    if reward_config_sha256(config) != returns.config_sha256:
        raise ValueError("reward config differs from the returns table config")
    values, sources = _checked_value_inputs(values_raw, value_source, len(returns))
    lookahead = None if config.lookahead == "episode" else config.lookahead
    estimates = _episode_advantages(returns, values, config.discount, lookahead)
    fractions = {
        task: spec.positive_fraction for task, spec in returns.resolved.items()
    }
    thresholds = fit_thresholds(
        estimates["advantage"],
        returns.task_sha256,
        returns.is_train,
        fractions,
        config.threshold_scope,
    )
    row_threshold = _row_thresholds(returns.task_sha256, thresholds)
    indicator = np.where(estimates["advantage"] > row_threshold, POSITIVE, NEGATIVE)
    labels = ChunkLabels(
        episode_index=returns.episode_index.copy(),
        frame_index=returns.frame_index.copy(),
        split=returns.split.copy(),
        group=returns.group.copy(),
        task_sha256=returns.task_sha256.copy(),
        reward=returns.reward.copy(),
        return_to_go=returns.return_to_go.copy(),
        value=values,
        value_source=sources,
        advantage=estimates["advantage"],
        n_eff=estimates["n_eff"],
        bootstrap_used=estimates["bootstrap_used"],
        v_t_plus_n=estimates["v_t_plus_n"],
        threshold=row_threshold,
        indicator=indicator.astype(object),
        estimator=MONTE_CARLO if lookahead is None else N_STEP,
        lookahead=config.lookahead,
        summary={},
    )
    summary = _labels_summary(labels, returns, config, thresholds)
    return replace(labels, summary=summary)


def _checked_value_inputs(values_raw, value_source, length):
    values = _aligned_vector(values_raw, length, "values_raw", np.float64)
    if not np.isfinite(values).all():
        raise ValueError("values_raw must be finite")
    sources = _aligned_vector(value_source, length, "value_source", object)
    if not all(isinstance(item, str) and item for item in sources.tolist()):
        raise ValueError("value_source must contain non-empty strings")
    return values, sources


def _aligned_vector(values, length, name, dtype):
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1 or array.size != length:
        raise ValueError(f"{name} must be a vector aligned with the returns rows")
    return array.copy()


def _episode_advantages(returns, values, discount, lookahead):
    starts = np.flatnonzero(returns.frame_index == 0)
    ends = [*starts[1:].tolist(), len(returns)]
    parts = []
    for start, end in zip(starts.tolist(), ends):
        parts.append(
            chunk_advantages(
                returns.reward[start:end], values[start:end], discount, lookahead
            )
        )
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def _row_thresholds(task_keys, thresholds):
    if GLOBAL_SCOPE_KEY in thresholds:
        return np.full(task_keys.size, thresholds[GLOBAL_SCOPE_KEY].value)
    missing = sorted(set(task_keys.tolist()) - set(thresholds))
    if missing:
        raise ValueError(f"eval tasks {missing} have no training threshold")
    return np.array([thresholds[key].value for key in task_keys.tolist()])


def _labels_summary(labels, returns, config, thresholds):
    counts = {
        split: {
            POSITIVE: int(
                np.count_nonzero(labels.indicator[labels.split == split] == POSITIVE)
            ),
            NEGATIVE: int(
                np.count_nonzero(labels.indicator[labels.split == split] == NEGATIVE)
            ),
        }
        for split in SPLITS
    }
    episodes = {
        split: len(set(labels.episode_index[labels.split == split].tolist()))
        for split in SPLITS
    }
    return {
        "schema_version": LABELS_SCHEMA,
        "config_sha256": returns.config_sha256,
        "estimator": labels.estimator,
        "lookahead": config.lookahead,
        "discount": float(config.discount),
        "threshold_scope": config.threshold_scope,
        "threshold_fit_split": "train",
        "thresholds": {key: asdict(value) for key, value in sorted(thresholds.items())},
        "counts": counts,
        "episodes": episodes,
        "rows": len(labels),
        "value_source_counts": dict(
            sorted(Counter(labels.value_source.tolist()).items())
        ),
        "support": {task: list(bounds) for task, bounds in returns.support.items()},
        "resolved": {task: asdict(spec) for task, spec in returns.resolved.items()},
    }


def labels_by_episode(
    labels: ChunkLabels, split: Literal["train", "eval"] | None = None
) -> dict[int, list[str]]:
    """Group indicators by episode in frame order.

    Args:
        labels: Chunk labels.
        split: Restrict to one split, or ``None`` for all episodes.
    Returns:
        Indicator strings per episode index, ordered by frame.
    Raises:
        ValueError: ``split`` is not ``"train"``, ``"eval"``, or ``None``.
    """
    if split is not None and split not in SPLITS:
        raise ValueError("split must be 'train', 'eval', or None")
    grouped: dict[int, list[str]] = {}
    order = np.lexsort((labels.frame_index, labels.episode_index))
    for row in order.tolist():
        if split is not None and labels.split[row] != split:
            continue
        grouped.setdefault(int(labels.episode_index[row]), []).append(
            str(labels.indicator[row])
        )
    return grouped


def _pyarrow():
    import pyarrow

    return pyarrow


def _returns_schema():
    pa = _pyarrow()
    return pa.schema(
        [
            ("episode_index", pa.int64()),
            ("frame_index", pa.int64()),
            ("split", pa.string()),
            ("group", pa.string()),
            ("task_sha256", pa.string()),
            ("success", pa.bool_()),
            ("reward", pa.float64()),
            ("return_to_go", pa.float64()),
            ("is_terminal", pa.bool_()),
        ]
    )


def _labels_schema():
    pa = _pyarrow()
    return pa.schema(
        [
            ("episode_index", pa.int64()),
            ("frame_index", pa.int64()),
            ("split", pa.string()),
            ("group", pa.string()),
            ("task_sha256", pa.string()),
            ("reward", pa.float64()),
            ("return_to_go", pa.float64()),
            ("value", pa.float64()),
            ("value_source", pa.string()),
            ("advantage", pa.float64()),
            ("n_eff", pa.int64()),
            ("bootstrap_used", pa.bool_()),
            ("v_t_plus_n", pa.float64()),
            ("threshold", pa.float64()),
            ("indicator", pa.string()),
        ]
    )


def write_returns_table(table: ReturnsTable, parquet_path: Path | str) -> None:
    """Write a returns table as parquet with its metadata in the schema.

    Args:
        table: Returns table.
        parquet_path: New parquet file; must not exist.
    Returns:
        None.
    Raises:
        FileExistsError: The output already exists.
    """
    metadata = {
        "schema_version": RETURNS_SCHEMA,
        "config_sha256": table.config_sha256,
        "discount": table.discount,
        "resolved": {task: asdict(spec) for task, spec in table.resolved.items()},
        "support": {task: list(bounds) for task, bounds in table.support.items()},
    }
    columns = {name: getattr(table, name) for name in _returns_schema().names}
    _write_parquet(columns, _returns_schema(), metadata, Path(parquet_path))


def read_returns_table(parquet_path: Path | str) -> ReturnsTable:
    """Read and re-validate a returns table written by ``write_returns_table``.

    Args:
        parquet_path: Returns parquet file.
    Returns:
        The returns table.
    Raises:
        ValueError: Schema, metadata, row order, or values are invalid, or
            returns do not match the stored rewards and discount.
        OSError: The file cannot be read.
    """
    columns, metadata = _read_parquet(
        Path(parquet_path), _returns_schema(), RETURNS_SCHEMA
    )
    _check_common_columns(columns)
    for name in ("reward", "return_to_go"):
        if not np.isfinite(columns[name]).all():
            raise ValueError(f"{name} must be finite")
    discount = float(metadata["discount"])
    _check_stored_returns(columns, discount)
    resolved = {
        task: ResolvedTaskReward(**spec) for task, spec in metadata["resolved"].items()
    }
    support = {
        task: (float(bounds[0]), float(bounds[1]))
        for task, bounds in metadata["support"].items()
    }
    return ReturnsTable(
        **columns,
        resolved=resolved,
        support=support,
        config_sha256=str(metadata["config_sha256"]),
        discount=discount,
    )


def _check_stored_returns(columns, discount):
    starts = np.flatnonzero(columns["frame_index"] == 0)
    ends = [*starts[1:].tolist(), columns["frame_index"].size]
    terminal = np.zeros(columns["frame_index"].size, dtype=bool)
    terminal[np.array(ends) - 1] = True
    if not np.array_equal(terminal, columns["is_terminal"]):
        raise ValueError("is_terminal must mark exactly each episode's last frame")
    for start, end in zip(starts.tolist(), ends):
        expected = returns_to_go(columns["reward"][start:end], discount)
        if not np.array_equal(expected, columns["return_to_go"][start:end]):
            raise ValueError("return_to_go does not match stored rewards")


def write_chunk_labels(
    labels: ChunkLabels, parquet_path: Path | str, summary_path: Path | str
) -> None:
    """Write chunk labels as parquet plus a JSON summary.

    Args:
        labels: Chunk labels.
        parquet_path: New parquet file; must not exist.
        summary_path: New JSON summary file; must not exist.
    Returns:
        None.
    Raises:
        FileExistsError: An output already exists.
    """
    parquet_path, summary_path = Path(parquet_path), Path(summary_path)
    if summary_path.exists():
        raise FileExistsError(summary_path)
    metadata = {
        "schema_version": LABELS_SCHEMA,
        "estimator": labels.estimator,
        "lookahead": labels.lookahead,
        "summary": labels.summary,
    }
    columns = {name: getattr(labels, name) for name in _labels_schema().names}
    _write_parquet(columns, _labels_schema(), metadata, parquet_path)
    with summary_path.open("x") as stream:
        stream.write(json.dumps(labels.summary, indent=2, sort_keys=True) + "\n")


def read_chunk_labels(parquet_path: Path | str) -> ChunkLabels:
    """Read and re-validate chunk labels written by ``write_chunk_labels``.

    Args:
        parquet_path: Labels parquet file.
    Returns:
        The chunk labels, including their summary.
    Raises:
        ValueError: Schema, metadata, row order, values, or indicators are
            invalid or inconsistent with advantages and thresholds.
        OSError: The file cannot be read.
    """
    columns, metadata = _read_parquet(
        Path(parquet_path), _labels_schema(), LABELS_SCHEMA
    )
    _check_common_columns(columns)
    _check_label_values(columns)
    estimator, lookahead = metadata.get("estimator"), metadata.get("lookahead")
    if (estimator, lookahead == "episode") not in {
        (MONTE_CARLO, True),
        (N_STEP, False),
    }:
        raise ValueError("estimator and lookahead metadata disagree")
    if lookahead != "episode" and (type(lookahead) is not int or lookahead < 1):
        raise ValueError("lookahead metadata must be 'episode' or a positive integer")
    return ChunkLabels(
        **columns, estimator=estimator, lookahead=lookahead, summary=metadata["summary"]
    )


def _check_label_values(columns):
    finite = ("reward", "return_to_go", "value", "advantage", "threshold")
    for name in finite:
        if not np.isfinite(columns[name]).all():
            raise ValueError(f"{name} must be finite")
    bootstrap = columns["bootstrap_used"]
    if not np.isfinite(columns["v_t_plus_n"][bootstrap]).all():
        raise ValueError("v_t_plus_n must be finite where bootstrapping")
    if not np.isnan(columns["v_t_plus_n"][~bootstrap]).all():
        raise ValueError("v_t_plus_n must be NaN without bootstrapping")
    indicator = columns["indicator"]
    if not set(indicator.tolist()) <= {POSITIVE, NEGATIVE}:
        raise ValueError("indicator must be 'positive' or 'negative'")
    expected = np.where(columns["advantage"] > columns["threshold"], POSITIVE, NEGATIVE)
    if not np.array_equal(expected.astype(object), indicator):
        raise ValueError("indicator disagrees with advantage and threshold")
    if any(not item for item in columns["value_source"].tolist()):
        raise ValueError("value_source must be non-empty")


def _write_parquet(columns, schema, metadata, path):
    pa = _pyarrow()
    import pyarrow.parquet as parquet

    if path.exists():
        raise FileExistsError(path)
    arrays = [
        pa.array(np.asarray(columns[name]).tolist(), type=schema.field(name).type)
        for name in schema.names
    ]
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False).encode("utf-8")
    table = pa.Table.from_arrays(
        arrays, schema=schema.with_metadata({_METADATA_KEY: encoded})
    )
    with path.open("xb") as stream:
        parquet.write_table(table, stream)


def _read_parquet(path, expected_schema, schema_version):
    import pyarrow.parquet as parquet

    table = parquet.read_table(path)
    actual = table.schema.remove_metadata()
    if actual.names != expected_schema.names or not actual.equals(expected_schema):
        raise ValueError(f"{path.name} columns or types differ from {schema_version}")
    raw = (table.schema.metadata or {}).get(_METADATA_KEY)
    if raw is None:
        raise ValueError(f"{path.name} lacks RECAP metadata")
    metadata = json.loads(raw)
    if (
        not isinstance(metadata, dict)
        or metadata.get("schema_version") != schema_version
    ):
        raise ValueError(f"{path.name} is not {schema_version}")
    columns = {}
    for name in expected_schema.names:
        column = table[name]
        if column.null_count:
            raise ValueError(f"column {name} contains nulls")
        values = column.to_numpy()
        if expected_schema.field(name).type == _pyarrow().string():
            values = values.astype(object)
        columns[name] = values
    return columns, metadata


def _check_common_columns(columns):
    episodes, frames = columns["episode_index"], columns["frame_index"]
    if episodes.size == 0:
        raise ValueError("table has no rows")
    if frames[0] != 0 or (episodes < 0).any():
        raise ValueError("rows must start at frame zero with nonnegative episodes")
    same = episodes[1:] == episodes[:-1]
    next_frame = frames[1:] == frames[:-1] + 1
    new_episode = (episodes[1:] > episodes[:-1]) & (frames[1:] == 0)
    if not np.all((same & next_frame) | new_episode):
        raise ValueError("rows must be sorted, unique, and frame-contiguous")
    if not set(columns["split"].tolist()) <= set(SPLITS):
        raise ValueError("split must be 'train' or 'eval'")
    for name in ("split", "group", "task_sha256"):
        changed = columns[name][1:] != columns[name][:-1]
        if np.any(changed & same):
            raise ValueError(f"{name} must be constant within an episode")
    group_splits = set(zip(columns["group"].tolist(), columns["split"].tolist()))
    if len(group_splits) != len({group for group, _ in group_splits}):
        raise ValueError("a collection group cannot cross train/eval splits")
