"""Verify weighted flow gradients, split selection, and runtime refusal boundaries."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from npa.workbench.groot.offline_feedback import OfflineManifest, PreparedEpisode
from npa.workbench.groot.offline_training import (
    FeedbackCollator,
    FeedbackDataset,
    _training_trace,
    _terminal_mask_evidence,
    _validate_cuda_runtime,
    _validate_video_backend,
    _load_native_runtime,
    _load_training_dataset,
    checkpoint_digest,
    conditioned_checkpoint_digest,
    train_offline,
    weighted_evaluation_loss,
    weighted_flow_loss,
)
from npa.workbench.groot.recap_conditioning import (
    SIDECAR_RELATIVE_PATH,
    ConditioningContract,
    contract_sha256,
    load_sidecar,
    sidecar_sha256,
    write_sidecar,
)


@pytest.fixture(autouse=True)
def torch_runtime():
    return pytest.importorskip("torch")


def _manifest(**overrides):
    return OfflineManifest(
        dataset_sha256="a" * 64,
        feedback_sha256="b" * 64,
        mode="outcome",
        action_horizon=2,
        temperature=1.0,
        episodes=[
            PreparedEpisode(
                episode_index=0, split="train", length=3, weights=[2.0, 1.0, 0.0]
            ),
            PreparedEpisode(
                episode_index=1, split="eval", length=2, weights=[1.0, 1.0]
            ),
        ],
        **overrides,
    )


def _native_loss_model(torch):
    class NativeReduction(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prediction = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, inputs):
            losses = (self.prediction - inputs["action"]) ** 2
            mask = inputs["action_mask"]
            return {"loss": (losses * mask).sum() / mask.sum()}

    return NativeReduction()


def test_weights_match_unreduced_native_gradient(torch_runtime):
    torch = torch_runtime
    model = _native_loss_model(torch)
    actions = torch.tensor([[[1.0], [2.0]], [[3.0], [8.0]]])
    mask = torch.tensor([[[1], [1]], [[1], [0]]], dtype=torch.bool)
    weights = torch.tensor([2.0, 0.5])
    batch = {"action": actions, "action_mask": mask, "offline_weight": weights}
    loss, _ = weighted_flow_loss(model, batch)
    expected = (
        ((model.prediction - actions) ** 2) * mask * weights[:, None, None]
    ).sum() / mask.sum()
    assert loss.item() == pytest.approx(expected.item())
    expected_gradient = torch.autograd.grad(expected, model.prediction)[0]
    loss.backward()
    assert model.prediction.grad.item() == pytest.approx(expected_gradient.item())
    assert batch["action"] is actions and batch["action_mask"] is mask
    assert "offline_weight" in batch


@pytest.mark.parametrize("weight", [0.0, 0.2, 2.0])
def test_weight_still_applies_with_batch_size_one(torch_runtime, weight):
    torch = torch_runtime
    model = _native_loss_model(torch)
    batch = {
        "action": torch.ones(1, 2, 1),
        "action_mask": torch.ones(1, 2, 1),
        "offline_weight": torch.tensor([weight]),
    }
    loss, _ = weighted_flow_loss(model, batch)
    assert loss.item() == pytest.approx(0.75**2 * weight)
    loss.backward()
    assert model.prediction.grad.item() == pytest.approx(-1.5 * weight)


@pytest.mark.parametrize(
    "weights", [[-1.0], [float("nan")], [float("inf")], [[1.0]], [1.0, 2.0]]
)
def test_invalid_loss_weights_are_rejected(torch_runtime, weights):
    torch = torch_runtime
    batch = {
        "action": torch.ones(1, 2, 1),
        "action_mask": torch.ones(1, 2, 1),
        "offline_weight": torch.tensor(weights),
    }
    with pytest.raises(ValueError, match="weight"):
        weighted_flow_loss(_native_loss_model(torch), batch)


def test_dataset_selects_train_and_masks_terminal_actions():
    class Native:
        all_steps = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
        mask = np.ones((2, 3), dtype=bool)

        def __getitem__(self, index):
            return {"action_mask": self.mask, "action": np.full((2, 3), index)}

    native = Native()
    dataset = FeedbackDataset(native, _manifest())
    assert len(dataset) == 3
    final = dataset[2]
    assert final["offline_weight"] == 0
    assert final["action_mask"].tolist() == [[True] * 3, [False] * 3]
    np.testing.assert_array_equal(final["action"], np.full((2, 3), 2))
    assert native.mask.all()
    assert len(FeedbackDataset(native, _manifest(), split="eval")) == 2


def test_dataset_rejects_misaligned_native_steps():
    with pytest.raises(ValueError, match="frames differ"):
        FeedbackDataset(SimpleNamespace(all_steps=[(0, 0)]), _manifest())


@pytest.mark.parametrize("video_key", ["video.front", "video"])
def test_terminal_mask_evidence_decodes_observation_and_excludes_padding(video_key):
    class Native:
        all_steps = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

        def get_step_data(self, episode, frame):
            return {video_key: np.zeros((1, 2, 2, 3), dtype=np.uint8)}

        def __getitem__(self, index):
            return {
                "action_mask": np.ones((2, 3), dtype=bool),
                "action": np.full((2, 3), index),
                "eagle_content": {"decoded_by": "native"},
            }

    evidence = _terminal_mask_evidence(FeedbackDataset(Native(), _manifest()))
    assert evidence == {
        "episode_index": 0,
        "frame_index": 2,
        "valid_action_horizon_steps": 1,
        "masked_action_horizon_steps": 1,
        "decoded_observation_shapes": {video_key: [1, 2, 2, 3]},
        "transformed_model_input": "eagle_content",
    }


def test_collator_does_not_feed_weight_to_native_processor(torch_runtime):
    def native(features):
        assert all("offline_weight" not in sample for sample in features)
        return {"action": "preserved"}

    features = [{"offline_weight": 0.5, "action": "preserved"}]
    result = FeedbackCollator(native)(features)
    assert result["offline_weight"].tolist() == [0.5]
    assert result["action"] == "preserved"
    assert features[0]["offline_weight"] == 0.5


def test_weighted_evaluation_uses_native_mapping_call(torch_runtime):
    torch = torch_runtime

    class NativeMappingModel:
        def __call__(self, batch):
            assert set(batch) == {"action", "action_mask"}
            return {"loss": torch.tensor(2.0)}

    loss = weighted_evaluation_loss(
        NativeMappingModel(),
        {
            "action": torch.ones((1, 2, 3)),
            "action_mask": torch.ones((1, 2, 3)),
            "offline_weight": torch.ones(1),
        },
    )
    assert loss.item() == 2.0


def test_changed_dataset_refuses_before_native_import(tmp_path, monkeypatch):
    dataset = tmp_path / "dataset"
    (dataset / "meta").mkdir(parents=True)
    (dataset / "meta/info.json").write_text("{}")
    checkpoint = tmp_path / "base"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"model_type":"gr00t_n1_5"}')
    path = tmp_path / "manifest.json"
    path.write_text(_manifest().model_dump_json())
    monkeypatch.setattr(
        "npa.workbench.groot.offline_training._load_native_runtime",
        lambda *_: pytest.fail("native runtime must not be loaded"),
    )
    with pytest.raises(ValueError, match="dataset bytes changed"):
        train_offline(
            dataset_root=dataset,
            manifest_path=path,
            groot_source=tmp_path / "native",
            base_model=checkpoint,
            output_dir=tmp_path / "run",
            data_config="synthetic",
            embodiment_tag="new_embodiment",
            max_steps=1,
        )
    assert not (tmp_path / "run").exists()


def test_distributed_runtime_refuses_before_source_access(monkeypatch, tmp_path):
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="one GPU"):
        _load_native_runtime(tmp_path)


@pytest.mark.parametrize("visible_devices", [0, 2])
def test_cuda_runtime_refuses_non_single_visible_device(visible_devices):
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: visible_devices,
        is_bf16_supported=lambda: True,
    )
    with pytest.raises(ValueError, match="exactly one visible CUDA GPU"):
        _validate_cuda_runtime(SimpleNamespace(cuda=cuda))


def test_cuda_runtime_reports_one_visible_device():
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        is_bf16_supported=lambda: True,
    )
    assert _validate_cuda_runtime(SimpleNamespace(cuda=cuda)) == 1


def test_training_trace_requires_ordered_finite_optimizer_losses():
    trainer = SimpleNamespace(
        state=SimpleNamespace(
            log_history=[
                {"step": 1, "loss": 1.25},
                {"step": 2, "loss": 0.75, "learning_rate": 0.0001},
            ]
        )
    )
    assert _training_trace(trainer) == [
        {"step": 1, "loss": 1.25},
        {"step": 2, "loss": 0.75},
    ]
    trainer.state.log_history = [{"step": 2, "loss": 1.0}, {"step": 1, "loss": 0.5}]
    with pytest.raises(ValueError, match="step ordered"):
        _training_trace(trainer)


def test_native_statistics_cannot_be_silently_recomputed(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/stats.json").write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        _load_training_dataset({}, tmp_path, _manifest(), "unused", "new_embodiment")


@pytest.mark.parametrize("backend", ["torchcodec", "decord", "torchvision_av"])
def test_supported_native_video_backends_are_accepted(backend):
    _validate_video_backend(backend)


def test_unknown_native_video_backend_is_rejected():
    with pytest.raises(ValueError, match="video_backend"):
        _validate_video_backend("invented_backend")


def test_selected_video_backend_reaches_native_dataset(tmp_path, monkeypatch):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/stats.json").write_text('{"state": {"mean": [0]}}')
    config = SimpleNamespace(
        action_indices=[0, 1],
        modality_config=lambda: {"video.front": "native"},
        transform=lambda: "native-transform",
    )
    captured = {}

    def native_dataset(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "npa.workbench.groot.offline_training.FeedbackDataset",
        lambda native, manifest, split: (native, split),
    )
    runtime = {
        "DatasetStatisticalValues": SimpleNamespace(model_validate=lambda _: None),
        "load_data_config": lambda _: config,
        "LeRobotSingleDataset": native_dataset,
        "EmbodimentTag": lambda value: f"native-{value}",
    }
    train, evaluation, returned_config = _load_training_dataset(
        runtime, tmp_path, _manifest(), "native", "new_embodiment", "decord"
    )
    assert captured["video_backend"] == "decord"
    assert train[1] == "train" and evaluation[1] == "eval"
    assert returned_config is config


def test_checkpoint_digest_binds_weights_and_normalization(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gr00t_n1_5"}))
    (tmp_path / "model.safetensors").write_bytes(b"synthetic-identity-only")
    initial = checkpoint_digest(tmp_path)
    (tmp_path / "experiment_cfg").mkdir()
    (tmp_path / "experiment_cfg/metadata.json").write_text("{}")
    assert checkpoint_digest(tmp_path) != initial


LANGUAGE_KEY = "annotation.human.task_description"
GROOT_REVISION = "4af2b622892f7dcb5aae5a3fb70bcb02dc217b96"
RECAP_BINDINGS = {
    "labels_sha256": "1" * 64,
    "value_model_sha256": "2" * 64,
    "reward_config_sha256": "3" * 64,
}


def _uniform_manifest():
    return _manifest().model_copy(update={"mode": "uniform"})


def _recap_manifest():
    contract = ConditioningContract()
    return OfflineManifest(
        schema_version="npa.groot-offline/v3",
        dataset_sha256="a" * 64,
        feedback_sha256="b" * 64,
        mode="recap",
        action_horizon=2,
        temperature=1.0,
        episodes=[
            PreparedEpisode(
                episode_index=0,
                split="train",
                length=3,
                weights=[1.0] * 3,
                conditioning=["positive", "negative", "negative"],
            ),
            PreparedEpisode(
                episode_index=1,
                split="eval",
                length=2,
                weights=[1.0] * 2,
                conditioning=["negative", "positive"],
            ),
        ],
        conditioning={
            "contract": contract.model_dump(mode="json"),
            "contract_sha256": contract_sha256(contract),
            **RECAP_BINDINGS,
        },
    )


class RecordingNative:
    """Native dataset fake whose transforms record the language they receive."""

    all_steps = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]

    def __init__(self):
        self.languages = []
        self.indexed = []
        self.transforms = self._transform

    def get_step_data(self, episode, frame):
        return {
            LANGUAGE_KEY: ["synthetic-task"],
            "video.front": np.zeros((1, 2, 2, 3), dtype=np.uint8),
        }

    def _transform(self, raw):
        language = raw[LANGUAGE_KEY][0]
        self.languages.append(language)
        return {
            "action_mask": np.ones((2, 3), dtype=bool),
            "eagle_content": {"text_list": [f"<user>{language}<assistant>"]},
        }

    def __getitem__(self, index):
        self.indexed.append(index)
        return self._transform(self.get_step_data(*self.all_steps[index]))


def test_recap_dataset_conditions_language_per_manifest_label():
    native = RecordingNative()
    train = FeedbackDataset(native, _recap_manifest())
    samples = [train[index] for index in range(len(train))]
    assert native.languages == [
        "synthetic-task\nAdvantage: positive",
        "synthetic-task\nAdvantage: negative",
        "synthetic-task\nAdvantage: negative",
    ]
    assert native.indexed == []
    assert [sample["offline_weight"] for sample in samples] == [1.0, 1.0, 1.0]
    assert samples[2]["action_mask"].tolist() == [[True] * 3, [False] * 3]
    evaluation = FeedbackDataset(native, _recap_manifest(), split="eval")
    evaluation[1]
    assert native.languages[-1] == "synthetic-task\nAdvantage: positive"


def test_control_manifest_keeps_native_unmarked_indexing():
    native = RecordingNative()
    dataset = FeedbackDataset(native, _uniform_manifest())
    dataset[1]
    assert native.indexed == [1]
    assert native.languages == ["synthetic-task"]
    assert dataset.contract is None


def test_recap_dataset_requires_native_processor_inputs():
    native = RecordingNative()
    native.transforms = lambda raw: {"action_mask": np.ones((2, 3), dtype=bool)}
    with pytest.raises(ValueError, match="processor inputs"):
        FeedbackDataset(native, _recap_manifest())[0]


def test_recap_dataset_rejects_unvalidated_contract_hash():
    manifest = _recap_manifest()
    tampered = manifest.model_copy(
        update={"conditioning": {**manifest.conditioning, "contract_sha256": "0" * 64}}
    )
    with pytest.raises(ValueError, match="contract hash"):
        FeedbackDataset(RecordingNative(), tampered)


def test_recap_terminal_evidence_proves_label_marker_without_text():
    evidence = _terminal_mask_evidence(
        FeedbackDataset(RecordingNative(), _recap_manifest())
    )
    assert evidence["conditioning"]["indicator"] == "negative"
    assert evidence["conditioning"]["label_marker_count"] == 1
    assert evidence["conditioning"]["other_marker_count"] == 0
    assert evidence["masked_action_horizon_steps"] == 1
    assert "synthetic-task" not in json.dumps(evidence)


def test_recap_terminal_evidence_rejects_dropped_marker():
    native = RecordingNative()
    native.transforms = lambda raw: {
        "action_mask": np.ones((2, 3), dtype=bool),
        "eagle_content": {"text_list": ["default instruction"]},
    }
    with pytest.raises(ValueError, match="label marker"):
        _terminal_mask_evidence(FeedbackDataset(native, _recap_manifest()))


def _write_inputs(tmp_path, manifest):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"gr00t_n1_5"}')
    (base / "model.safetensors").write_bytes(b"synthetic-base")
    path = tmp_path / "manifest.json"
    path.write_text(manifest.model_dump_json())
    return dataset, base, path


def _train(tmp_path, manifest_path, dataset, base, **kwargs):
    return train_offline(
        dataset_root=dataset,
        manifest_path=manifest_path,
        groot_source=tmp_path / "native",
        base_model=base,
        output_dir=tmp_path / "run",
        data_config="synthetic",
        embodiment_tag="new_embodiment",
        max_steps=1,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("manifest", "bindings", "message"),
    [
        (_recap_manifest, None, "require conditioning_bindings"),
        (_manifest, RECAP_BINDINGS, "only valid for recap"),
        (_recap_manifest, {**RECAP_BINDINGS, "labels_sha256": "9" * 64}, "differs"),
        (_recap_manifest, {"labels_sha256": "1" * 64}, "missing or unknown"),
        (_recap_manifest, {**RECAP_BINDINGS, "groot_revision": "0" * 40}, "pinned"),
    ],
)
def test_conditioning_bindings_are_checked_before_native_runtime(
    tmp_path, monkeypatch, manifest, bindings, message
):
    dataset, base, path = _write_inputs(tmp_path, manifest())
    monkeypatch.setattr(
        "npa.workbench.groot.offline_training._load_native_runtime",
        lambda *_: pytest.fail("native runtime must not be loaded"),
    )
    with pytest.raises(ValueError, match=message):
        _train(tmp_path, path, dataset, base, conditioning_bindings=bindings)
    assert not (tmp_path / "run").exists()


class FakeTrainer:
    """Trainer stand-in that saves a synthetic checkpoint like the native one."""

    state = SimpleNamespace(log_history=[{"step": 1, "loss": 0.5}])

    def train(self, resume_from_checkpoint=None):
        return SimpleNamespace(training_loss=0.5, global_step=1)

    def evaluate(self):
        return {"eval_loss": 0.25}

    def save_model(self, output, _internal_call=False):
        root = Path(output)
        (root / "experiment_cfg").mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text('{"model_type":"gr00t_n1_5"}')
        (root / "model.safetensors").write_bytes(b"synthetic-candidate")
        (root / "experiment_cfg/metadata.json").write_text("{}")

    def save_state(self):
        return None


def _fake_native_training(monkeypatch):
    module = "npa.workbench.groot.offline_training"
    runtime = {"set_seed": lambda _seed: None, "visible_cuda_devices": 1}

    def datasets(_runtime, _root, manifest, *_args):
        native = RecordingNative()
        return (
            FeedbackDataset(native, manifest),
            FeedbackDataset(native, manifest, split="eval"),
            None,
        )

    monkeypatch.setattr(f"{module}.dataset_digest", lambda _root: "a" * 64)
    monkeypatch.setattr(f"{module}._load_native_runtime", lambda _source: runtime)
    monkeypatch.setattr(f"{module}._load_training_dataset", datasets)
    monkeypatch.setattr(f"{module}._terminal_mask_evidence", lambda _d: {})
    monkeypatch.setattr(f"{module}._load_model", lambda *_args: object())
    monkeypatch.setattr(f"{module}._create_trainer", lambda *_args: FakeTrainer())
    monkeypatch.setattr(
        f"{module}._verify_candidate_reload", lambda *_args: {"verified": True}
    )


def test_recap_training_writes_bound_sidecar_and_receipt(tmp_path, monkeypatch):
    _fake_native_training(monkeypatch)
    dataset, base, path = _write_inputs(tmp_path, _recap_manifest())
    receipt = _train(
        tmp_path, path, dataset, base, conditioning_bindings=dict(RECAP_BINDINGS)
    )
    output = tmp_path / "run"
    contract, payload = load_sidecar(
        output,
        expected_groot_revision=GROOT_REVISION,
        expected_candidate_checkpoint_sha256=checkpoint_digest(output),
    )
    assert payload["bindings"]["base_checkpoint_sha256"] == checkpoint_digest(base)
    assert payload["bindings"]["labels_sha256"] == "1" * 64
    assert receipt["objective"] == "recap-advantage-conditioned-flow-matching"
    assert receipt["candidate_checkpoint_sha256"] == checkpoint_digest(output)
    assert receipt["conditioning"] == {
        "contract_sha256": contract_sha256(contract),
        "sidecar_sha256": sidecar_sha256(output),
        "train_positive_frames": 1,
        "train_negative_frames": 2,
        "eval_positive_frames": 1,
        "eval_negative_frames": 1,
    }
    assert receipt["training_weight_statistics"]["minimum"] == 1.0
    assert json.loads((output / "offline-training.json").read_text()) == receipt


def test_recap_training_rejects_base_binding_mismatch(tmp_path, monkeypatch):
    _fake_native_training(monkeypatch)
    dataset, base, path = _write_inputs(tmp_path, _recap_manifest())
    bindings = {**RECAP_BINDINGS, "base_checkpoint_sha256": "0" * 64}
    with pytest.raises(ValueError, match="base_checkpoint_sha256"):
        _train(tmp_path, path, dataset, base, conditioning_bindings=bindings)


def test_control_training_receipt_has_no_conditioning(tmp_path, monkeypatch):
    _fake_native_training(monkeypatch)
    dataset, base, path = _write_inputs(tmp_path, _uniform_manifest())
    receipt = _train(tmp_path, path, dataset, base)
    assert receipt["objective"] == "uniform-behavior-cloning"
    assert "conditioning" not in receipt
    assert not (tmp_path / "run" / SIDECAR_RELATIVE_PATH).exists()


def test_conditioned_checkpoint_digest_binds_weights_and_sidecar(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gr00t_n1_5"}))
    (tmp_path / "model.safetensors").write_bytes(b"synthetic-identity-only")
    with pytest.raises(ValueError, match="sidecar"):
        conditioned_checkpoint_digest(tmp_path)
    bindings = {
        **RECAP_BINDINGS,
        "groot_revision": GROOT_REVISION,
        "base_checkpoint_sha256": "4" * 64,
        "candidate_checkpoint_sha256": checkpoint_digest(tmp_path),
    }
    write_sidecar(tmp_path, ConditioningContract(), bindings)
    first = conditioned_checkpoint_digest(tmp_path)
    assert first != checkpoint_digest(tmp_path)
    (tmp_path / SIDECAR_RELATIVE_PATH).write_text("{}")
    assert conditioned_checkpoint_digest(tmp_path) != first


@pytest.mark.parametrize("dropout", [0.1, 1.0, float("nan")])
def test_recap_dataset_refuses_configured_language_dropout(dropout):
    native = RecordingNative()
    native.transforms = SimpleNamespace(
        transforms=[SimpleNamespace(language_dropout_prob=dropout)]
    )
    with pytest.raises(ValueError, match="language dropout"):
        FeedbackDataset(native, _recap_manifest())
