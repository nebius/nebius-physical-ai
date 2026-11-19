"""Exercise RECAP rewards, advantages, train-only thresholds, and label files."""

import hashlib
import json
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from npa.workbench.groot.recap_labels import (
    GLOBAL_SCOPE_KEY,
    LABELS_SCHEMA,
    NEGATIVE,
    POSITIVE,
    RETURNS_SCHEMA,
    EpisodeOutcome,
    RewardConfig,
    TaskRewardSpec,
    build_chunk_labels,
    build_returns_table,
    chunk_advantages,
    denormalize_values,
    fit_thresholds,
    labels_by_episode,
    load_reward_config,
    normalize_returns,
    read_chunk_labels,
    read_returns_table,
    resolve_task_rewards,
    returns_to_go,
    reward_config_sha256,
    task_sha256,
    validate_outcomes,
    write_chunk_labels,
    write_returns_table,
)

TASK_A = task_sha256("pick up the red cube")
TASK_B = task_sha256("open the top drawer")
TASK_C = task_sha256("never trained task")


def _episode(index, split, success, task=TASK_A, length=4, group=None):
    return EpisodeOutcome(
        episode_index=index,
        split=split,
        group=group or f"group-{index}",
        success=success,
        task_sha256=task,
        length=length,
    )


def _outcomes():
    return [
        _episode(0, "train", True, TASK_A, 4),
        _episode(1, "train", False, TASK_A, 5),
        _episode(2, "train", True, TASK_B, 3),
        _episode(3, "train", False, TASK_B, 4),
        _episode(4, "train", True, TASK_A, 6),
        _episode(5, "eval", False, TASK_A, 4),
        _episode(6, "eval", True, TASK_B, 3),
    ]


def _values(returns):
    """A deterministic, imperfect value function in raw units."""
    return -0.8 * returns.frame_index - 0.37 * (returns.episode_index % 3) - 1.0


def _labels(episodes=None, config=None):
    config = config or RewardConfig()
    returns = build_returns_table(episodes or _outcomes(), config)
    sources = np.full(len(returns), "out-of-fold", dtype=object)
    return returns, build_chunk_labels(returns, _values(returns), sources, config)


def _spec(**overrides):
    return TaskRewardSpec(**overrides)


def test_task_digest_is_exact_utf8_text():
    assert task_sha256("Pick") != task_sha256("pick")
    assert task_sha256("ü") == hashlib.sha256("ü".encode("utf-8")).hexdigest()
    assert task_sha256("") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    with pytest.raises(TypeError):
        task_sha256(b"bytes")


def test_hand_computed_discounted_returns():
    success = np.array([-1.0, -1.0, -1.0, 0.0])
    failure = np.array([-1.0, -1.0, -1.0, -5.0])
    assert returns_to_go(success, 0.9) == pytest.approx([-2.71, -1.9, -1.0, 0.0])
    assert returns_to_go(failure, 0.9) == pytest.approx([-6.355, -5.95, -5.5, -5.0])


def test_terminal_reward_replaces_step_reward_and_auto_failure_uses_train_length():
    config = RewardConfig(discount=1.0)
    returns = build_returns_table(_outcomes(), config)
    resolved = returns.resolved
    assert resolved[TASK_A].failure_reward == -6.0
    assert resolved[TASK_B].failure_reward == -4.0
    failed = returns.episode_index == 1
    assert returns.reward[failed].tolist() == [-1.0, -1.0, -1.0, -1.0, -6.0]
    assert returns.return_to_go[failed].tolist() == [-10.0, -9.0, -8.0, -7.0, -6.0]
    assert returns.support[TASK_A] == (-10.0, 0.0)
    assert returns.is_terminal[failed].tolist() == [False] * 4 + [True]


@pytest.mark.parametrize("value", [0.0, 2.5, -3.0])
def test_n_step_with_constant_value_matches_hand_derivation(value):
    rewards = np.array([-1.0, -1.0, -1.0, 0.0])
    values = np.full(4, value)
    result = chunk_advantages(rewards, values, 0.9, 2)
    expected = [-1.9 - 0.19 * value, -1.9 - 0.19 * value, -1.0 - value, -value]
    assert result["advantage"] == pytest.approx(expected, abs=1e-12)
    assert result["bootstrap_used"].tolist() == [True, True, False, False]
    assert result["n_eff"].tolist() == [2, 2, 2, 1]
    assert result["discounted_reward_sum"] == pytest.approx([-1.9, -1.9, -1.0, 0.0])
    assert np.isnan(result["v_t_plus_n"][2:]).all()
    assert result["v_t_plus_n"][:2].tolist() == [value, value]


def test_horizon_reaching_episode_end_equals_monte_carlo_exactly():
    rewards = np.array([-1.0, -1.0, -1.0, -1.0, -7.0])
    values = np.array([-3.0, -2.5, -4.0, -1.0, -0.5])
    returns = returns_to_go(rewards, 0.95)
    full = chunk_advantages(rewards, values, 0.95, None)
    assert np.array_equal(full["advantage"], returns - values)
    assert not full["bootstrap_used"].any()
    for horizon in (5, 9):
        assert np.array_equal(
            chunk_advantages(rewards, values, 0.95, horizon)["advantage"],
            full["advantage"],
        )
    short = chunk_advantages(rewards, values, 0.95, 3)
    assert np.array_equal(short["advantage"][2:], full["advantage"][2:])
    assert short["bootstrap_used"].tolist() == [True, True, False, False, False]


def test_oracle_value_gives_zero_advantage_for_both_estimators():
    rewards = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -12.0])
    for discount in (1.0, 0.9):
        oracle = returns_to_go(rewards, discount)
        for horizon in (None, 1, 3):
            result = chunk_advantages(rewards, oracle, discount, horizon)
            assert result["advantage"] == pytest.approx(np.zeros(7), abs=1e-12)


@pytest.mark.parametrize(
    ("values", "lookahead", "message"),
    [
        (np.array([0.0, np.nan, 0.0, 0.0]), 2, "finite"),
        (np.zeros(3), 2, "match the episode length"),
        (np.zeros(4), 0, "positive integer"),
        (np.zeros(4), True, "positive integer"),
    ],
)
def test_chunk_advantages_fail_closed(values, lookahead, message):
    with pytest.raises(ValueError, match=message):
        chunk_advantages(np.array([-1.0, -1.0, -1.0, 0.0]), values, 1.0, lookahead)


def test_threshold_ties_go_negative_and_counts_are_exact():
    advantage = np.array([3.0, 2.0, 2.0, 2.0, 1.0, 99.0])
    keys = np.array([TASK_A] * 6, dtype=object)
    train = np.array([True] * 5 + [False])
    fitted = fit_thresholds(advantage, keys, train, {TASK_A: 0.3}, "task")[TASK_A]
    assert fitted.value == 2.0
    assert (fitted.train_count, fitted.positive_count) == (5, 1)
    assert fitted.realized_fraction == pytest.approx(0.2)
    distinct = np.arange(10, dtype=np.float64)
    fitted = fit_thresholds(
        distinct, np.array([TASK_A] * 10), np.ones(10, bool), {TASK_A: 0.3}, "task"
    )[TASK_A]
    assert (fitted.value, fitted.positive_count) == (6.0, 3)


def test_threshold_is_independent_of_row_order():
    generator = np.random.default_rng(7)
    advantage = np.round(generator.normal(size=40), 1)
    keys = np.array([TASK_A] * 40)
    train = np.ones(40, bool)
    expected = fit_thresholds(advantage, keys, train, {TASK_A: 0.4}, "task")
    order = generator.permutation(40)
    assert fit_thresholds(advantage[order], keys, train, {TASK_A: 0.4}, "task") == (
        expected
    )


@pytest.mark.parametrize(
    ("advantage", "message"),
    [
        (np.array([1.0, 1.0, 1.0, 1.0]), "no positive rows"),
        (np.array([1.0]), "at least two"),
        (np.array([1.0, np.nan]), "finite"),
    ],
)
def test_threshold_fails_closed(advantage, message):
    size = advantage.size
    with pytest.raises(ValueError, match=message):
        fit_thresholds(
            advantage,
            np.array([TASK_A] * size),
            np.ones(size, bool),
            {TASK_A: 0.3},
            "task",
        )


def test_global_scope_uses_one_threshold_and_needs_one_fraction():
    _, labels = _labels(config=RewardConfig(threshold_scope="global"))
    assert list(labels.summary["thresholds"]) == [GLOBAL_SCOPE_KEY]
    assert len(set(labels.threshold.tolist())) == 1
    with pytest.raises(ValueError, match="one positive_fraction"):
        RewardConfig(
            threshold_scope="global",
            tasks=[_spec(task_sha256=TASK_A, positive_fraction=0.4)],
        )


def test_chunk_labels_follow_train_thresholds_and_summary_counts():
    returns, labels = _labels()
    train = labels.split == "train"
    for task, threshold in labels.summary["thresholds"].items():
        rows = train & (labels.task_sha256 == task)
        positives = int(np.count_nonzero(labels.advantage[rows] > threshold["value"]))
        assert positives == threshold["positive_count"] >= 1
        assert threshold["train_count"] == int(rows.sum())
    expected = np.where(labels.advantage > labels.threshold, POSITIVE, NEGATIVE)
    assert labels.indicator.tolist() == expected.tolist()
    counts = labels.summary["counts"]
    assert sum(counts["train"].values()) == int(train.sum())
    assert sum(counts["eval"].values()) == int((~train).sum())
    assert labels.estimator == "monte-carlo"
    assert labels.advantage == pytest.approx(returns.return_to_go - _values(returns))
    grouped = labels_by_episode(labels, split="eval")
    assert sorted(grouped) == [5, 6]
    assert grouped[5] == labels.indicator[labels.episode_index == 5].tolist()


def test_n_step_labels_record_estimator_and_bootstrap():
    _, labels = _labels(config=RewardConfig(lookahead=2))
    assert (labels.estimator, labels.lookahead) == ("n-step", 2)
    terminal = np.r_[labels.frame_index[1:] == 0, True]
    assert not labels.bootstrap_used[terminal].any()
    assert labels.n_eff.max() == 2


def test_permuting_episode_order_gives_identical_labels():
    _, expected = _labels()
    shuffled = _outcomes()
    random.Random(3).shuffle(shuffled)
    _, actual = _labels(episodes=shuffled)
    assert actual.summary == expected.summary
    for name in ("episode_index", "frame_index", "advantage", "indicator", "threshold"):
        assert getattr(actual, name).tolist() == getattr(expected, name).tolist()


def test_eval_changes_cannot_move_train_support_thresholds_or_labels():
    """Leakage canary: eval outcomes and lengths are invisible to train fitting."""
    base_returns, base = _labels()
    mutated = [
        _episode(e.episode_index, "eval", not e.success, e.task_sha256, 40)
        if e.split == "eval"
        else e
        for e in _outcomes()
    ]
    returns, labels = _labels(episodes=mutated)
    assert returns.support == base_returns.support
    assert returns.resolved == base_returns.resolved
    assert labels.summary["thresholds"] == base.summary["thresholds"]
    train, base_train = labels.split == "train", base.split == "train"
    assert labels.indicator[train].tolist() == base.indicator[base_train].tolist()
    assert labels.advantage[train].tolist() == base.advantage[base_train].tolist()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e[:1] + [_episode(0, "train", True)] + e[1:], "duplicate"),
        (lambda e: [*e[:-1], _episode(6, "eval", None, TASK_B, 3)], "observed bool"),
        (lambda e: [*e, _episode(9, "eval", True, group="group-0")], "cross"),
        (lambda e: [x for x in e if x.split == "train"], "eval episode"),
        (lambda e: [x for x in e if x.split == "eval"], "train episode"),
        (lambda e: [x for x in e if x.success or x.split == "eval"], "both"),
        (lambda e: [*e, _episode(9, "eval", True, length=0)], "length"),
        (lambda e: [*e, _episode(9, "eval", True, task="A" * 64)], "hex"),
    ],
)
def test_outcomes_fail_closed(change, message):
    with pytest.raises(ValueError, match=message):
        validate_outcomes(change(_outcomes()))


@pytest.mark.parametrize(
    "payload",
    [
        {"discount": 0.0},
        {"discount": 1.5},
        {"discount": float("nan")},
        {"lookahead": 0},
        {"lookahead": True},
        {"threshold_scope": "episode"},
        {"unexpected": 1},
        {"default": {"success_reward": -5.0, "failure_reward": -5.0}},
        {"default": {"positive_fraction": 1.0}},
        {"default": {"task_sha256": TASK_A}},
        {"tasks": [{"failure_reward": -3.0}]},
        {"tasks": [{"task_sha256": TASK_A}, {"task_sha256": TASK_A}]},
    ],
)
def test_reward_config_fails_closed(payload):
    with pytest.raises(ValueError):
        RewardConfig.model_validate(payload)


def test_task_resolution_fails_closed():
    episodes = validate_outcomes(_outcomes())
    no_default = RewardConfig(default=None, tasks=[_spec(task_sha256=TASK_A)])
    with pytest.raises(ValueError, match="no reward spec and no default"):
        resolve_task_rewards(no_default, episodes)
    below_auto = RewardConfig(default=_spec(success_reward=-50.0))
    with pytest.raises(ValueError, match="must exceed"):
        resolve_task_rewards(below_auto, episodes)
    eval_only = [*episodes, _episode(9, "eval", True, TASK_C)]
    with pytest.raises(ValueError, match="auto failure"):
        resolve_task_rewards(RewardConfig(), eval_only)


def test_task_specific_rewards_override_default():
    config = RewardConfig(
        tasks=[_spec(task_sha256=TASK_B, failure_reward=-300.0, positive_fraction=0.4)]
    )
    resolved = resolve_task_rewards(config, validate_outcomes(_outcomes()))
    assert resolved[TASK_B].failure_reward == -300.0
    assert resolved[TASK_B].positive_fraction == 0.4
    assert resolved[TASK_A].failure_reward == -6.0


def test_eval_task_without_train_threshold_fails_unless_global():
    episodes = [*_outcomes(), _episode(9, "eval", True, TASK_C, 3)]
    task_c = _spec(task_sha256=TASK_C, failure_reward=-10.0)
    with pytest.raises(ValueError, match="no training threshold"):
        _labels(episodes=episodes, config=RewardConfig(tasks=[task_c]))
    _, labels = _labels(
        episodes=episodes, config=RewardConfig(tasks=[task_c], threshold_scope="global")
    )
    assert (labels.episode_index == 9).sum() == 3


def test_chunk_labels_reject_misaligned_or_nonfinite_values():
    config = RewardConfig()
    returns = build_returns_table(_outcomes(), config)
    sources = np.full(len(returns), "in-sample", dtype=object)
    values = _values(returns)
    with pytest.raises(ValueError, match="aligned"):
        build_chunk_labels(returns, values[:-1], sources, config)
    with pytest.raises(ValueError, match="finite"):
        build_chunk_labels(
            returns, np.where(values < -3, np.nan, values), sources, config
        )
    with pytest.raises(ValueError, match="non-empty"):
        build_chunk_labels(returns, values, np.full(len(returns), "", object), config)
    with pytest.raises(ValueError, match="config differs"):
        build_chunk_labels(returns, values, sources, RewardConfig(discount=0.9))


def test_normalization_uses_train_support_and_counts_clipping():
    returns = build_returns_table(_outcomes(), RewardConfig())
    normalized, clipped = normalize_returns(
        returns.return_to_go, returns.task_sha256, returns.support
    )
    assert normalized.min() >= -1.0 and normalized.max() <= 0.0
    train = returns.is_train
    assert clipped == 0
    assert normalized[train].min() == -1.0 and normalized[train].max() == 0.0
    restored = denormalize_values(normalized, returns.task_sha256, returns.support)
    assert restored == pytest.approx(returns.return_to_go)
    _, clipped = normalize_returns(
        np.array([5.0, -100.0]), np.array([TASK_A, TASK_A]), returns.support
    )
    assert clipped == 2
    with pytest.raises(ValueError, match="no training return support"):
        normalize_returns(np.array([0.0]), np.array([TASK_C]), returns.support)


def test_reward_config_file_requires_schema_and_hash_is_canonical(tmp_path):
    path = tmp_path / "reward.json"
    path.write_text(json.dumps({"discount": 0.9}))
    with pytest.raises(ValueError, match="schema_version"):
        load_reward_config(path)
    path.write_text(
        json.dumps(
            {"schema_version": "npa.groot.recap.reward-config/v1", "discount": 0.9}
        )
    )
    config = load_reward_config(path)
    assert reward_config_sha256(config) == reward_config_sha256(
        RewardConfig(discount=0.9)
    )
    assert reward_config_sha256(config) != reward_config_sha256(RewardConfig())


def test_returns_and_labels_parquet_round_trip(tmp_path):
    returns, labels = _labels(config=RewardConfig(lookahead=2, discount=0.9))
    write_returns_table(returns, tmp_path / "returns.parquet")
    loaded = read_returns_table(tmp_path / "returns.parquet")
    assert loaded.support == returns.support and loaded.resolved == returns.resolved
    assert loaded.return_to_go.tolist() == returns.return_to_go.tolist()
    assert loaded.split.tolist() == returns.split.tolist()
    write_chunk_labels(labels, tmp_path / "labels.parquet", tmp_path / "summary.json")
    restored = read_chunk_labels(tmp_path / "labels.parquet")
    assert restored.summary == labels.summary
    assert json.loads((tmp_path / "summary.json").read_text()) == labels.summary
    assert (restored.estimator, restored.lookahead) == ("n-step", 2)
    for name in ("advantage", "indicator", "bootstrap_used", "value_source"):
        assert getattr(restored, name).tolist() == getattr(labels, name).tolist()
    assert labels_by_episode(restored) == labels_by_episode(labels)
    with pytest.raises(FileExistsError):
        write_returns_table(returns, tmp_path / "returns.parquet")


def _rewrite(source, target, mutate):
    table = parquet.read_table(source)
    metadata = table.schema.metadata
    columns = {name: table[name].to_pylist() for name in table.column_names}
    columns, metadata = mutate(columns, metadata)
    rewritten = pa.table(columns, schema=table.schema.with_metadata(metadata))
    parquet.write_table(rewritten, target)
    return target


def _swap_rows(columns, metadata):
    for values in columns.values():
        values[1], values[2] = values[2], values[1]
    return columns, metadata


def _duplicate_row(columns, metadata):
    for values in columns.values():
        values[2] = values[1]
    return columns, metadata


def _wrong_schema(columns, metadata):
    payload = json.loads(metadata[b"npa.groot.recap"])
    payload["schema_version"] = RETURNS_SCHEMA
    return columns, {b"npa.groot.recap": json.dumps(payload).encode()}


def _set_column(name, row, value):
    def mutate(columns, metadata):
        columns[name][row] = value
        return columns, metadata

    return mutate


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_swap_rows, "sorted"),
        (_duplicate_row, "unique"),
        (_wrong_schema, LABELS_SCHEMA),
        (_set_column("indicator", 0, "maybe"), "indicator"),
        (_set_column("value", 0, float("nan")), "value must be finite"),
        (_set_column("advantage", 0, 1e9), "indicator disagrees"),
        (_set_column("split", 0, "eval"), "constant within an episode"),
        (lambda c, m: (c, {}), "lacks RECAP metadata"),
    ],
)
def test_label_reader_fails_closed(tmp_path, mutate, message):
    _, labels = _labels(config=RewardConfig(lookahead=2))
    write_chunk_labels(labels, tmp_path / "labels.parquet", tmp_path / "summary.json")
    target = _rewrite(tmp_path / "labels.parquet", tmp_path / "bad.parquet", mutate)
    with pytest.raises(ValueError, match=message):
        read_chunk_labels(target)


def test_returns_reader_rejects_tampered_returns_and_types(tmp_path):
    returns, _ = _labels()
    write_returns_table(returns, tmp_path / "returns.parquet")
    tampered = _rewrite(
        tmp_path / "returns.parquet",
        tmp_path / "tampered.parquet",
        _set_column("return_to_go", 0, -1.0),
    )
    with pytest.raises(ValueError, match="does not match stored rewards"):
        read_returns_table(tampered)
    table = parquet.read_table(tmp_path / "returns.parquet")
    retyped = table.set_column(
        1, "frame_index", pa.array(table["frame_index"].to_pylist(), pa.int32())
    )
    parquet.write_table(retyped, tmp_path / "retyped.parquet")
    with pytest.raises(ValueError, match="columns or types"):
        read_returns_table(tmp_path / "retyped.parquet")
    with pytest.raises(ValueError, match=f"differ from {LABELS_SCHEMA}"):
        read_chunk_labels(tmp_path / "returns.parquet")
