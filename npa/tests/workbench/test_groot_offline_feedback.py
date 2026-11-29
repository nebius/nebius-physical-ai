"""Exercise content binding, feedback alignment, and offline split isolation."""

import hashlib
import json
import math

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from npa.workbench.groot.offline_feedback import (
    OfflineManifest,
    build_recap_manifest,
    dataset_digest,
    prepare_feedback,
)
from npa.workbench.groot.recap_conditioning import (
    ConditioningContract,
    contract_sha256,
)


@pytest.fixture
def feedback_inputs(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    (root / "videos").mkdir()
    (root / "videos/fingerprint-only.bin").write_bytes(b"synthetic-observation")
    info = {
        "codebase_version": "v2.1",
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    episodes = [{"episode_index": i, "length": 3} for i in range(4)]
    (root / "meta/episodes.jsonl").write_text("\n".join(map(json.dumps, episodes)))
    for episode in episodes:
        identifier = episode["episode_index"]
        parquet.write_table(
            pa.table({"episode_index": [identifier] * 3, "frame_index": [0, 1, 2]}),
            root / f"data/chunk-000/episode_{identifier:06d}.parquet",
        )
    feedback = [
        {
            "episode_index": i,
            "split": "train" if i < 2 else "eval",
            "success": i % 2 == 0,
            "group": f"collection-{i}",
        }
        for i in range(4)
    ]
    return root, feedback, tmp_path


def _prepare(inputs, *, feedback=None, **options):
    root, original, directory = inputs
    path = directory / "feedback.json"
    path.write_text(json.dumps(original if feedback is None else feedback))
    return prepare_feedback(
        root,
        path,
        directory / "weights.json",
        action_horizon=options.pop("action_horizon", 1),
        mode=options.pop("mode", "outcome"),
        **options,
    )


def test_binary_returns_are_train_normalized_and_source_is_immutable(feedback_inputs):
    root, _, _ = feedback_inputs
    before = dataset_digest(root)
    manifest = _prepare(feedback_inputs)
    success, failure, *held_out = manifest.episodes
    assert success.weights[0] / failure.weights[0] == pytest.approx(math.e)
    assert sum(success.weights + failure.weights) / 6 == pytest.approx(1)
    assert all(e.weights == [1.0] * 3 for e in held_out)
    assert dataset_digest(root) == before == manifest.dataset_sha256
    assert (
        OfflineManifest.model_validate_json(
            (feedback_inputs[2] / "weights.json").read_text()
        )
        == manifest
    )


def test_dense_feedback_keeps_regression_and_recovery(feedback_inputs):
    _, feedback, _ = feedback_inputs
    for episode in feedback:
        episode.update(progress=[0.0, 0.9, 0.4], progress_source="measured")
    manifest = _prepare(feedback_inputs, mode="progress")
    for episode in manifest.episodes[:2]:
        assert episode.weights[0] > episode.weights[2] > episode.weights[1]
    assert manifest.episodes[1].weights[0] > 0


def test_hybrid_document_preserves_observed_labels_and_regression(feedback_inputs):
    root, _feedback, directory = feedback_inputs
    document = {
        "schema_version": "npa.groot-feedback/v2",
        "label_protocol": "observed task outcome plus aligned source progress",
        "label_provenance": "independent reference adapter",
        "privacy_classification": "public",
        "progress_contract": {
            "units": "source progress fraction",
            "direction": "higher is forward; decreases are retained",
            "alignment": "one value per recorded frame",
        },
        "episodes": [
            {
                "episode_index": 0,
                "split": "train",
                "success": True,
                "group": "session-a",
                "collection_kind": "operator_demonstration",
                "label_source": "observed",
            },
            {
                "episode_index": 1,
                "split": "train",
                "success": False,
                "group": "session-b",
                "collection_kind": "recorded_failure",
                "label_source": "observed",
            },
            {
                "episode_index": 2,
                "split": "train",
                "group": "session-c",
                "progress": [0.0, 0.8, 0.3],
                "progress_source": "measured",
                "collection_kind": "operator_recovery",
                "tags": ["recovery"],
                "label_source": "source progress",
            },
            {
                "episode_index": 3,
                "split": "eval",
                "success": False,
                "group": "session-d",
                "collection_kind": "policy_rollout",
                "label_source": "observed",
            },
        ],
    }
    feedback_path = directory / "hybrid-feedback.json"
    feedback_path.write_text(json.dumps(document))
    manifest = prepare_feedback(
        root,
        feedback_path,
        directory / "hybrid-weights.json",
        action_horizon=1,
        mode="hybrid",
    )
    assert manifest.schema_version == "npa.groot-offline/v2"
    assert manifest.episodes[0].success is True
    assert manifest.episodes[1].collection_kind == "recorded_failure"
    assert manifest.episodes[2].tags == ["recovery"]
    assert manifest.episodes[0].weights[0] > manifest.episodes[1].weights[0]
    assert manifest.episodes[2].weights[0] > manifest.episodes[2].weights[1]
    assert manifest.episodes[3].weights == [1.0, 1.0, 1.0]


def test_annotation_derived_progress_requires_aligned_values(feedback_inputs):
    _, feedback, directory = feedback_inputs
    feedback[0].update(progress=[0.5, 0.0, 1.0], progress_source="annotation_derived")
    path = directory / "annotation-derived.json"
    path.write_text(json.dumps(feedback))
    manifest = prepare_feedback(
        feedback_inputs[0],
        path,
        directory / "annotation-derived-weights.json",
        action_horizon=1,
        mode="outcome",
    )
    assert manifest.episodes[0].progress_source == "annotation_derived"


def test_hybrid_requires_observed_positive_and_negative_training_examples(
    feedback_inputs,
):
    root, _feedback, directory = feedback_inputs
    document = {
        "schema_version": "npa.groot-feedback/v2",
        "label_protocol": "observed",
        "label_provenance": "reference",
        "privacy_classification": "public",
        "episodes": [
            {
                "episode_index": 0,
                "split": "train",
                "success": True,
                "group": "a",
            },
            {
                "episode_index": 1,
                "split": "train",
                "group": "b",
                "progress": [0.0, 0.5, 1.0],
                "progress_source": "measured",
            },
            {
                "episode_index": 2,
                "split": "eval",
                "success": True,
                "group": "c",
            },
            {
                "episode_index": 3,
                "split": "eval",
                "success": True,
                "group": "d",
            },
        ],
    }
    feedback_path = directory / "missing-failure.json"
    feedback_path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="successful and failed"):
        prepare_feedback(
            root,
            feedback_path,
            directory / "missing-failure-weights.json",
            action_horizon=1,
            mode="hybrid",
        )


def test_uniform_mode_accepts_unlabeled_demonstrations(feedback_inputs):
    _, feedback, directory = feedback_inputs
    for episode in feedback:
        episode.pop("success")
    manifest = _prepare(feedback_inputs, mode="uniform")
    assert manifest.mode == "uniform"
    assert all(
        weight == 1 for episode in manifest.episodes for weight in episode.weights
    )
    assert (
        manifest.feedback_sha256
        == hashlib.sha256((directory / "feedback.json").read_bytes()).hexdigest()
    )


def test_eval_feedback_does_not_fit_training_weights(feedback_inputs):
    _, feedback, directory = feedback_inputs
    first = _prepare(feedback_inputs)
    (directory / "weights.json").unlink()
    feedback[2]["success"] = False
    feedback[3]["success"] = True
    second = _prepare(feedback_inputs)
    assert first.episodes[:2] == second.episodes[:2]
    assert first.feedback_sha256 != second.feedback_sha256


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.append(rows[0]),
        lambda rows: rows.pop(),
        lambda rows: rows[0].update(success="true"),
        lambda rows: rows[0].update(episode_index=True),
        lambda rows: rows[2].update(group="collection-0"),
        lambda rows: rows[0].update(success=False),
        lambda rows: rows[0].update(progress=[0.0, 1.0], progress_source="measured"),
        lambda rows: rows[0].update(
            progress=[0.0, float("nan"), 1.0], progress_source="measured"
        ),
        lambda rows: rows[0].update(progress=[0.0, 0.5, 1.0], progress_source="arm"),
        lambda rows: rows[0].update(progress_source="measured"),
    ],
)
def test_invalid_feedback_fails_before_output(feedback_inputs, change):
    change(feedback_inputs[1])
    with pytest.raises(ValueError):
        _prepare(feedback_inputs)
    assert not (feedback_inputs[2] / "weights.json").exists()


@pytest.mark.parametrize("temperature", [0, -1, float("nan"), float("inf"), True])
def test_invalid_temperature(feedback_inputs, temperature):
    with pytest.raises(ValueError, match="temperature"):
        _prepare(feedback_inputs, temperature=temperature)


def test_tiny_temperature_stays_finite(feedback_inputs):
    manifest = _prepare(feedback_inputs, temperature=1e-300)
    assert manifest.episodes[0].weights == [2.0] * 3
    assert manifest.episodes[1].weights == [0.0] * 3


def test_progress_requires_explicit_per_frame_labels(feedback_inputs):
    with pytest.raises(ValueError, match="explicit progress"):
        _prepare(feedback_inputs, mode="progress")


def test_outcome_requires_observed_labels_and_uniform_rejects_them(feedback_inputs):
    _, feedback, directory = feedback_inputs
    feedback[0].pop("success")
    with pytest.raises(ValueError, match="observed success"):
        _prepare(feedback_inputs)
    assert not (directory / "weights.json").exists()
    feedback_inputs[1][:] = [
        {**episode, "success": True} for episode in feedback_inputs[1]
    ]
    with pytest.raises(ValueError, match="unlabeled"):
        _prepare(feedback_inputs, mode="uniform")


@pytest.mark.parametrize("frames", [[0, 2, 1], [0, 1], [0.0, 1.0, 2.0]])
def test_parquet_alignment_and_integer_types(feedback_inputs, frames):
    root, _, _ = feedback_inputs
    parquet.write_table(
        pa.table({"episode_index": [0] * len(frames), "frame_index": frames}),
        root / "data/chunk-000/episode_000000.parquet",
    )
    with pytest.raises(ValueError):
        _prepare(feedback_inputs)


def test_rejects_dataset_symlink(feedback_inputs):
    root, _, directory = feedback_inputs
    (directory / "outside.bin").write_bytes(b"outside")
    (root / "videos/symlink.bin").symlink_to(directory / "outside.bin")
    with pytest.raises(ValueError, match="symlink"):
        _prepare(feedback_inputs)


def test_rejects_output_inside_dataset_or_overwrite(feedback_inputs):
    root, _, directory = feedback_inputs
    manifest = _prepare(feedback_inputs)
    assert manifest.episodes
    with pytest.raises(FileExistsError):
        _prepare(feedback_inputs)
    with pytest.raises(ValueError, match="outside"):
        prepare_feedback(
            root,
            directory / "feedback.json",
            root / "weights.json",
            action_horizon=1,
            mode="outcome",
        )


def test_manifest_rejects_duplicate_splits_and_nonfinite_weights(feedback_inputs):
    payload = _prepare(feedback_inputs).model_dump()
    payload["episodes"][0]["weights"][0] = float("inf")
    with pytest.raises(ValueError):
        OfflineManifest.model_validate(payload)


def test_runtime_local_prepare_emits_json(feedback_inputs, capsys):
    from npa.workbench.groot.offline import main

    root, feedback, directory = feedback_inputs
    path = directory / "feedback.json"
    path.write_text(json.dumps(feedback))
    main(
        [
            "prepare",
            "--dataset-root",
            str(root),
            "--feedback-path",
            str(path),
            "--output-path",
            str(directory / "weights.json"),
            "--action-horizon",
            "1",
            "--mode",
            "outcome",
        ]
    )
    assert (
        json.loads(capsys.readouterr().out)["schema_version"] == "npa.groot-offline/v1"
    )


def test_runtime_local_train_parser_exposes_native_video_backend():
    from npa.workbench.groot.offline import _parser

    args = _parser().parse_args(
        [
            "train",
            "--dataset-root",
            "dataset",
            "--manifest-path",
            "manifest.json",
            "--groot-source",
            "native",
            "--base-model",
            "checkpoint",
            "--output-dir",
            "output",
            "--data-config",
            "so100_dualcam",
            "--embodiment-tag",
            "new_embodiment",
            "--max-steps",
            "1",
            "--video-backend",
            "decord",
        ]
    )
    assert args.video_backend == "decord"


@pytest.mark.parametrize("payload", [None, 3, {}, {"episodes": []}])
def test_feedback_root_must_be_json_array(feedback_inputs, payload):
    root, _, directory = feedback_inputs
    path = directory / "feedback.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        prepare_feedback(
            root, path, directory / "weights.json", action_horizon=1, mode="outcome"
        )


@pytest.mark.parametrize(
    "field,directory", [("data_path", "meta"), ("video_path", "meta")]
)
def test_native_input_paths_cannot_escape_hashed_directories(
    feedback_inputs, field, directory
):
    root, _, _ = feedback_inputs
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info[field] = f"{directory}/unhashed-episode-{{episode_index:06d}}.bin"
    info_path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="hashed"):
        _prepare(feedback_inputs)


RECAP_BINDINGS = {
    "labels_sha256": "1" * 64,
    "value_model_sha256": "2" * 64,
    "reward_config_sha256": "3" * 64,
}
RECAP_LABELS = {
    0: ["positive", "positive", "negative"],
    1: ["negative", "negative", "positive"],
    2: ["positive", "negative", "negative"],
    3: ["negative", "negative", "negative"],
}


def _build_recap(feedback_inputs, labels=None, bindings=None, name="recap.json"):
    directory = feedback_inputs[2]
    if not (directory / "weights.json").exists():
        _prepare(feedback_inputs)
    destination = directory / name
    digest = build_recap_manifest(
        directory / "weights.json",
        RECAP_LABELS if labels is None else labels,
        ConditioningContract(),
        RECAP_BINDINGS if bindings is None else bindings,
        destination,
    )
    return digest, destination


def test_non_recap_manifest_serialization_omits_conditioning(feedback_inputs):
    manifest = _prepare(feedback_inputs)
    text = (feedback_inputs[2] / "weights.json").read_text()
    assert "conditioning" not in text
    assert text == manifest.model_dump_json(indent=2) + "\n"
    assert list(json.loads(text)) == [
        "schema_version",
        "dataset_sha256",
        "feedback_sha256",
        "mode",
        "action_horizon",
        "temperature",
        "episodes",
    ]
    assert manifest.schema_version == "npa.groot-offline/v1"


def test_recap_manifest_copies_identity_and_uses_unit_weights(feedback_inputs):
    digest, destination = _build_recap(feedback_inputs)
    prepared = OfflineManifest.model_validate_json(
        (feedback_inputs[2] / "weights.json").read_text()
    )
    recap = OfflineManifest.model_validate_json(destination.read_text())
    assert digest == hashlib.sha256(destination.read_bytes()).hexdigest()
    assert recap.schema_version == "npa.groot-offline/v3"
    assert recap.mode == "recap"
    assert recap.dataset_sha256 == prepared.dataset_sha256
    assert recap.feedback_sha256 == prepared.feedback_sha256
    assert recap.action_horizon == prepared.action_horizon
    assert [e.split for e in recap.episodes] == [e.split for e in prepared.episodes]
    assert all(e.weights == [1.0] * e.length for e in recap.episodes)
    assert {e.episode_index: e.conditioning for e in recap.episodes} == RECAP_LABELS
    contract = ConditioningContract()
    assert recap.conditioning == {
        "contract": contract.model_dump(mode="json"),
        "contract_sha256": contract_sha256(contract),
        **RECAP_BINDINGS,
    }


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        ({k: v for k, v in RECAP_LABELS.items() if k != 3}, "every prepared episode"),
        ({**RECAP_LABELS, 9: ["positive"]}, "every prepared episode"),
        ({**RECAP_LABELS, 2: ["positive", "negative"]}, "episode length"),
        ({**RECAP_LABELS, 0: ["positive", "neutral", "negative"]}, "positive"),
        ({**RECAP_LABELS, 0: ["positive"] * 3, 1: ["positive"] * 3}, "negative"),
    ],
)
def test_recap_manifest_rejects_mismatched_labels(feedback_inputs, labels, message):
    with pytest.raises(ValueError, match=message):
        _build_recap(feedback_inputs, labels=labels)
    assert not (feedback_inputs[2] / "recap.json").exists()


def test_recap_manifest_requires_exact_bindings_and_new_destination(feedback_inputs):
    with pytest.raises(ValueError, match="bindings must be exactly"):
        _build_recap(
            feedback_inputs, bindings={"labels_sha256": "1" * 64}, name="a.json"
        )
    with pytest.raises(ValueError, match="SHA-256"):
        _build_recap(
            feedback_inputs,
            bindings={**RECAP_BINDINGS, "labels_sha256": "not-a-digest"},
            name="b.json",
        )
    (feedback_inputs[2] / "c.json").write_text("existing")
    with pytest.raises(FileExistsError):
        _build_recap(feedback_inputs, name="c.json")


def _recap_payload(feedback_inputs):
    _, destination = _build_recap(feedback_inputs)
    return json.loads(destination.read_text())


def test_recap_manifest_round_trips(feedback_inputs):
    payload = _recap_payload(feedback_inputs)
    assert OfflineManifest.model_validate(payload).mode == "recap"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.pop("conditioning"), "conditioning binding"),
        (lambda p: p.update(schema_version="npa.groot-offline/v2"), "v3"),
        (lambda p: p["episodes"][2].pop("conditioning"), "every episode"),
        (lambda p: p["episodes"][0].update(weights=[1.0, 2.0, 1.0]), "exactly 1.0"),
        (
            lambda p: p["episodes"][0].update(conditioning=["positive"] * 2),
            "episode length",
        ),
        (
            lambda p: [
                episode.update(conditioning=["positive"] * 3)
                for episode in p["episodes"][:2]
            ],
            "positive and negative",
        ),
        (lambda p: p["conditioning"].update(contract_sha256="0" * 64), "hash"),
        (lambda p: p["conditioning"].pop("value_model_sha256"), "missing or unknown"),
        (
            lambda p: p["conditioning"]["contract"].update(language_dropout_prob=0.5),
            "language_dropout_prob",
        ),
    ],
)
def test_recap_manifest_validation_failures(feedback_inputs, mutate, message):
    payload = _recap_payload(feedback_inputs)
    payload["episodes"][0]["conditioning"] = ["positive", "negative", "negative"]
    mutate(payload)
    with pytest.raises(ValueError, match=message):
        OfflineManifest.model_validate(payload)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.update(conditioning={"contract": {}}),
        lambda p: p["episodes"][0].update(conditioning=["positive"] * 3),
        lambda p: p.update(schema_version="npa.groot-offline/v3"),
    ],
)
def test_non_recap_manifests_reject_conditioning(feedback_inputs, mutate):
    _prepare(feedback_inputs)
    payload = json.loads((feedback_inputs[2] / "weights.json").read_text())
    mutate(payload)
    with pytest.raises(ValueError, match="recap"):
        OfflineManifest.model_validate(payload)


def test_recap_source_manifest_cannot_be_reconditioned(feedback_inputs):
    _, destination = _build_recap(feedback_inputs)
    with pytest.raises(ValueError, match="non-recap"):
        build_recap_manifest(
            destination,
            RECAP_LABELS,
            ConditioningContract(),
            RECAP_BINDINGS,
            feedback_inputs[2] / "again.json",
        )
