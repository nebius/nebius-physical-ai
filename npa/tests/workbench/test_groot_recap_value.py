"""Exercise the RECAP distributional value head, cross-fitting, and persistence."""

import json

import numpy as np
import pytest

from npa.workbench.groot.recap_value import (
    FULL_TRAIN,
    IN_SAMPLE,
    OUT_OF_FOLD,
    VALUE_SCHEMA,
    ValueTrainingConfig,
    assign_folds,
    bin_centers,
    build_value_head,
    crossfit_values,
    encode_targets,
    load_value_model,
    predict_values,
    save_value_model,
    train_value_model,
    value_metrics,
)


@pytest.fixture(autouse=True)
def _require_torch():
    pytest.importorskip("torch")


def _config(**overrides):
    settings = dict(
        bins=21,
        hidden_dim=32,
        epochs=40,
        batch_size=32,
        learning_rate=3e-3,
        dropout=0.0,
        crossfit_folds=3,
        patience=8,
    )
    settings.update(overrides)
    return ValueTrainingConfig(**settings)


def _learnable(groups=16, length=12, eval_groups=4, seed=0):
    """Features linearly encode the normalized target; last groups are eval."""
    generator = np.random.default_rng(seed)
    frames = np.tile(np.arange(length), groups)
    progress = generator.uniform(0.3, 1.0, size=groups)
    targets = -np.repeat(progress, length) * (1 - frames / length)
    direction = generator.normal(size=8)
    features = targets[:, None] * direction + 0.02 * generator.normal(
        size=(targets.size, 8)
    )
    states = (frames / length)[:, None]
    names = np.repeat([f"group-{i:02d}" for i in range(groups)], length).astype(object)
    episodes = np.repeat(np.arange(groups), length)
    is_train = episodes < groups - eval_groups
    success = {int(e): bool(progress[e] < 0.65) for e in range(groups)}
    return features, states, targets, names, is_train, episodes, frames, success


def _memorizable(seed=0, groups=24, length=15):
    """Unique random features per group; targets depend only on the outcome."""
    generator = np.random.default_rng(seed)
    success = generator.random(groups) < 0.5
    frames = np.tile(np.arange(length), groups)
    targets = np.repeat(np.where(success, -0.15, -0.85), length) - 0.01 * frames
    features = np.repeat(generator.normal(size=(groups, 32)), length, axis=0)
    features = features + 0.05 * generator.normal(size=features.shape)
    names = np.repeat([f"group-{i:02d}" for i in range(groups)], length).astype(object)
    return features, (frames / length)[:, None], targets, names


def test_bin_centers_span_normalized_range():
    centers = bin_centers(201)
    assert (centers[0], centers[-1], centers.size) == (-1.0, 0.0, 201)
    with pytest.raises(ValueError):
        bin_centers(1)


def test_two_hot_preserves_expected_value_and_hl_gauss_normalizes():
    targets = np.array([-1.0, -0.73, -0.5, -0.0123, 0.0])
    for bins in (2, 21, 201):
        encoded = encode_targets(targets, bins, "two-hot")
        assert encoded.dtype == np.float32
        assert encoded.sum(axis=1) == pytest.approx(np.ones(5), abs=1e-6)
        assert encoded @ bin_centers(bins) == pytest.approx(targets, abs=1e-6)
        assert (np.count_nonzero(encoded, axis=1) <= 2).all()
    gauss = encode_targets(targets, 51, "hl-gauss", 0.75)
    assert gauss.sum(axis=1) == pytest.approx(np.ones(5), abs=1e-6)
    assert np.argmax(gauss[2]) == 25
    with pytest.raises(ValueError, match=r"\[-1, 0\]"):
        encode_targets(np.array([0.1]), 21)
    with pytest.raises(ValueError, match="finite"):
        encode_targets(np.array([np.nan]), 21)


def test_value_head_maps_features_and_states_to_bin_logits():
    import torch

    head = build_value_head(6, 3, _config())
    logits = head(torch.zeros(4, 6), torch.zeros(4, 3))
    assert tuple(logits.shape) == (4, 21)
    stateless = build_value_head(6, 0, _config())
    assert tuple(stateless(torch.zeros(2, 6), torch.zeros(2, 0)).shape) == (2, 21)


def test_fold_assignment_is_deterministic_and_bounded():
    groups = ["c", "a", "b", "a", "d", "c"]
    assert assign_folds(groups, 2) == {"a": 0, "b": 1, "c": 0, "d": 1}
    assert assign_folds(list(reversed(groups)), 2) == assign_folds(groups, 2)
    with pytest.raises(ValueError, match="exceeds"):
        assign_folds(groups, 5)
    with pytest.raises(ValueError):
        assign_folds(groups, 0)


def test_learnable_problem_beats_train_only_baselines():
    features, states, targets, groups, train, episodes, frames, success = _learnable()
    result = crossfit_values(features, states, targets, groups, train, _config())
    assert set(result.value_source[train]) == {OUT_OF_FOLD}
    assert set(result.value_source[~train]) == {FULL_TRAIN}
    metrics = value_metrics(
        result.probs,
        result.values_norm,
        targets,
        episodes,
        frames,
        success,
        np.full(targets.size, "task"),
        train,
        ~train,
        21,
    )
    constant = metrics["baselines"]["constant"]["mae"]
    assert metrics["mae"] < 0.5 * constant
    assert metrics["mae"] < 0.1
    assert metrics["spearman"] > 0.9
    assert metrics["counts"] == {"train_rows": 144, "eval_rows": 48, "eval_episodes": 4}
    json.dumps(metrics)


def test_training_is_deterministic_for_a_seed():
    features, states, targets, groups, train, *_ = _learnable()
    config = _config(epochs=10)
    first = train_value_model(
        features[train], states[train], targets[train], groups[train], config
    )
    second = train_value_model(
        features[train], states[train], targets[train], groups[train], config
    )
    assert first.history == second.history
    assert np.array_equal(
        predict_values(first, features, states)[1],
        predict_values(second, features, states)[1],
    )
    assert 1 <= first.selected_epoch <= 10


def test_out_of_fold_values_resist_memorization():
    """Leakage canary: in-sample values of memorizable rows look far too good."""
    features, states, targets, groups = _memorizable()
    train = np.ones(targets.size, bool)
    in_sample = crossfit_values(
        features, states, targets, groups, train, _config(crossfit_folds=1, epochs=60)
    )
    held_out = crossfit_values(
        features, states, targets, groups, train, _config(crossfit_folds=4, epochs=60)
    )
    assert set(in_sample.value_source) == {IN_SAMPLE}
    assert set(held_out.value_source) == {OUT_OF_FOLD}
    in_sample_error = np.abs(in_sample.values_norm - targets).mean()
    out_of_fold_error = np.abs(held_out.values_norm - targets).mean()
    assert in_sample_error < 0.5 * out_of_fold_error


def test_eval_targets_never_reach_training():
    features, states, targets, groups, train, *_ = _learnable()
    config = _config(epochs=8)
    base = crossfit_values(features, states, targets, groups, train, config)
    mutated_targets = targets.copy()
    mutated_targets[~train] = -1.0 - mutated_targets[~train]
    mutated = crossfit_values(features, states, mutated_targets, groups, train, config)
    assert np.array_equal(base.values_norm, mutated.values_norm)
    for fold, model in base.fold_models.items():
        for name, tensor in model.state_dict.items():
            assert tensor.equal(mutated.fold_models[fold].state_dict[name])
    assert base.full_model.history == mutated.full_model.history


def test_crossfit_fails_closed():
    features, states, targets, groups, train, *_ = _learnable()
    leaked = groups.copy()
    leaked[~train] = groups[0]
    with pytest.raises(ValueError, match="cross train/eval"):
        crossfit_values(features, states, targets, leaked, train, _config())
    with pytest.raises(ValueError, match="exceeds"):
        crossfit_values(
            features, states, targets, groups, train, _config(crossfit_folds=13)
        )
    with pytest.raises(ValueError, match="align"):
        crossfit_values(features[:-1], states, targets, groups, train, _config())
    broken = features.copy()
    broken[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        crossfit_values(broken, states, targets, groups, train, _config())
    with pytest.raises(ValueError, match="at least two groups"):
        train_value_model(features[:5], states[:5], targets[:5], groups[:5], _config())


def test_value_metrics_baselines_use_train_rows_only():
    rows = 7
    targets = np.array([-0.2, -0.4, -0.6, -0.8, -0.4, -0.6, -0.7])
    episodes = np.array([0, 0, 1, 1, 2, 2, 2])
    frames = np.array([0, 1, 0, 1, 0, 1, 2])
    train = episodes < 2
    values = np.array([-0.3, -0.3, -0.3, -0.3, -0.45, -0.6, -0.6])
    probs = encode_targets(values, 11)
    metrics = value_metrics(
        probs,
        values,
        targets,
        episodes,
        frames,
        {0: True, 1: False, 2: True},
        np.full(rows, "task"),
        train,
        ~train,
        11,
    )
    assert metrics["baselines"]["constant"]["value"] == pytest.approx(-0.5)
    assert metrics["baselines"]["constant"]["mae"] == pytest.approx(0.4 / 3)
    # Frame 2 is unseen in training, so the time-only baseline reuses frame 1.
    assert metrics["baselines"]["time_only"]["mae"] == pytest.approx(0.1 / 3)
    assert metrics["mae"] == pytest.approx(0.05)
    assert metrics["auroc_initial_value_vs_success"] is None
    shifted = targets.copy()
    shifted[~train] += 0.1
    again = value_metrics(
        probs,
        values,
        shifted,
        episodes,
        frames,
        {0: True, 1: False, 2: True},
        np.full(rows, "task"),
        train,
        ~train,
        11,
    )
    assert again["baselines"]["constant"]["value"] == pytest.approx(-0.5)


def test_value_metrics_cross_entropy_uses_the_training_target_encoding():
    targets = np.array([-0.2, -0.4, -0.6, -0.8, -0.45, -0.65])
    episodes = np.array([0, 0, 1, 1, 2, 2])
    frames = np.array([0, 1, 0, 1, 0, 1])
    train = episodes < 2
    probs = encode_targets(targets, 11, "hl-gauss", 0.75)
    arguments = (
        probs,
        targets,
        targets,
        episodes,
        frames,
        {0: True, 1: False, 2: True},
        np.full(6, "task"),
        train,
        ~train,
        11,
    )
    hl_gauss = value_metrics(*arguments, "hl-gauss", 0.75)
    two_hot = value_metrics(*arguments)
    expected_targets = encode_targets(targets[~train], 11, "hl-gauss", 0.75)
    expected = (
        -(
            expected_targets
            * np.log(np.clip(probs[~train].astype(np.float64), 1e-12, None))
        )
        .sum(axis=1)
        .mean()
    )
    assert hl_gauss["cross_entropy"] == pytest.approx(expected)
    assert hl_gauss["cross_entropy"] != pytest.approx(two_hot["cross_entropy"])


def test_initial_value_auroc_orders_eval_episodes():
    episodes = np.repeat(np.arange(5), 2)
    frames = np.tile([0, 1], 5)
    train = episodes < 1
    values = np.array([-0.5, -0.4, -0.1, -0.1, -0.2, -0.2, -0.8, -0.8, -0.9, -0.9])
    success = {0: True, 1: True, 2: True, 3: False, 4: False}
    metrics = value_metrics(
        encode_targets(values, 11),
        values,
        values,
        episodes,
        frames,
        success,
        np.full(10, "task"),
        train,
        ~train,
        11,
    )
    assert metrics["auroc_initial_value_vs_success"] == 1.0
    with pytest.raises(ValueError, match="no observed outcome"):
        value_metrics(
            encode_targets(values, 11),
            values,
            values,
            episodes,
            frames,
            {0: True},
            np.full(10, "task"),
            train,
            ~train,
            11,
        )


def test_save_load_round_trip_and_tamper_detection(tmp_path):
    features, states, targets, groups, train, *_ = _learnable()
    trained = train_value_model(
        features[train], states[train], targets[train], groups[train], _config(epochs=3)
    )
    metadata = {"labels_sha256": "a" * 64, "fold": "full-train"}
    digest = save_value_model(tmp_path / "model", trained, metadata)
    manifest = json.loads((tmp_path / "model/value-model.json").read_text())
    assert manifest["schema_version"] == VALUE_SCHEMA and len(digest) == 64
    loaded = load_value_model(tmp_path / "model", {"labels_sha256": "a" * 64})
    assert np.array_equal(
        predict_values(loaded, features, states)[1],
        predict_values(trained, features, states)[1],
    )
    with pytest.raises(ValueError, match="labels_sha256"):
        load_value_model(tmp_path / "model", {"labels_sha256": "b" * 64})
    with pytest.raises(ValueError, match="'dataset'"):
        load_value_model(tmp_path / "model", {"dataset": "x"})
    with pytest.raises(FileExistsError):
        save_value_model(tmp_path / "model", trained, metadata)
    weights = tmp_path / "model/value-head.pt"
    payload = bytearray(weights.read_bytes())
    payload[-20] ^= 0xFF
    weights.write_bytes(bytes(payload))
    with pytest.raises(ValueError, match="digest"):
        load_value_model(tmp_path / "model", {})
    manifest["schema_version"] = "npa.groot.recap.value-model/v0"
    (tmp_path / "model/value-model.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=VALUE_SCHEMA):
        load_value_model(tmp_path / "model", {})


def test_training_config_rejects_invalid_values():
    for overrides in (
        {"bins": 1},
        {"crossfit_folds": 0},
        {"inner_validation_fraction": 0.6},
        {"target_encoding": "one-hot"},
        {"learning_rate": float("nan")},
        {"unknown": 1},
    ):
        with pytest.raises(ValueError):
            ValueTrainingConfig(**overrides)


def test_stratified_inner_validation_never_holds_out_the_only_success_group():
    from npa.workbench.groot import recap_value

    groups = np.array(
        [f"g{index:02d}" for index in range(15) for _ in range(3)], dtype=object
    )
    success = np.array([index == 7 for index in range(15) for _ in range(3)])
    unstratified_hits = 0
    for seed in range(40):
        config = _config(seed=seed, inner_validation_fraction=0.2)
        held_out = recap_value._inner_validation_mask(groups, config, success)
        assert held_out.sum() == 3 * 3
        assert not held_out[success].any()
        unstratified = recap_value._inner_validation_mask(groups, config)
        unstratified_hits += int(unstratified[success].any())
    # Without strata the lone success group is sometimes held out; with strata never.
    assert unstratified_hits > 0
    two_groups = np.array(["a", "a", "b", "b"], dtype=object)
    with pytest.raises(ValueError, match="preserve every outcome"):
        recap_value._inner_validation_mask(
            two_groups, _config(), np.array([True, True, False, False])
        )
    with pytest.raises(ValueError, match="align"):
        recap_value._inner_validation_mask(groups, _config(), success[:-1])


def test_crossfit_passes_strata_to_every_fit():
    features, states, targets, groups, is_train, *_ = _learnable()
    strata = np.array([group.endswith(("0", "5")) for group in groups.tolist()])
    result = crossfit_values(
        features, states, targets, groups, is_train, _config(epochs=3), strata=strata
    )
    assert np.isfinite(result.values_norm).all()
    with pytest.raises(ValueError, match="strata"):
        crossfit_values(
            features,
            states,
            targets,
            groups,
            is_train,
            _config(epochs=3),
            strata=strata[:-1],
        )
