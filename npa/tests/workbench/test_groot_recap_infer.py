"""Verify positive-conditioned N1.5 inference and verified RECAP export bundles."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from npa.workbench.groot import recap_infer
from npa.workbench.groot.offline_training import (
    checkpoint_digest,
    conditioned_checkpoint_digest,
)
from npa.workbench.groot.recap_conditioning import (
    SIDECAR_RELATIVE_PATH,
    ConditioningContract,
    sidecar_sha256,
    write_sidecar,
)
from npa.workbench.groot.recap_infer import (
    ConditionedPolicy,
    export_bundle,
    verify_export_bundle,
)

KEY = "annotation.human.task_description"
REVISION = "4af2b622892f7dcb5aae5a3fb70bcb02dc217b96"


def _checkpoint(root: Path, *, sidecar=True) -> Path:
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": "gr00t_n1_5"}))
    (root / "model-00001-of-00002.safetensors").write_bytes(b"synthetic-weights-1")
    (root / "model-00002-of-00002.safetensors").write_bytes(b"synthetic-weights-2")
    (root / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    (root / "experiment_cfg").mkdir()
    (root / "experiment_cfg/metadata.json").write_text('{"new_embodiment": {}}')
    (root / "optimizer.pt").write_bytes(b"not exported")
    if sidecar:
        write_sidecar(root, ConditioningContract(), _bindings(root))
    _write_receipt(root)
    return root


def _write_receipt(root, **overrides):
    receipt = {
        "schema_version": "npa.groot-offline-training/v1",
        "objective": "recap-advantage-conditioned-flow-matching",
        "upstream_ref": REVISION,
        "candidate_checkpoint_sha256": checkpoint_digest(root),
        "training_config": {
            "data_config": "synthetic",
            "embodiment_tag": "new_embodiment",
        },
        **overrides,
    }
    if (root / SIDECAR_RELATIVE_PATH).exists():
        receipt.setdefault("conditioning", {"sidecar_sha256": sidecar_sha256(root)})
    (root / "offline-training.json").write_text(json.dumps(receipt))


def _bindings(root):
    return {
        "labels_sha256": "1" * 64,
        "value_model_sha256": "2" * 64,
        "reward_config_sha256": "3" * 64,
        "groot_revision": REVISION,
        "base_checkpoint_sha256": "4" * 64,
        "candidate_checkpoint_sha256": checkpoint_digest(root),
    }


def test_export_bundle_round_trip_copies_only_inference_files(tmp_path):
    candidate = _checkpoint(tmp_path / "candidate")
    manifest = export_bundle(
        candidate, tmp_path / "bundle", bindings={"labels_sha256": "1" * 64}
    )
    paths = [entry["path"] for entry in manifest["files"]]
    assert paths == [
        "config.json",
        "experiment_cfg/metadata.json",
        SIDECAR_RELATIVE_PATH,
        "inference-contract.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    ]
    assert manifest["schema"] == "npa.groot.recap.export/v2"
    assert manifest["checkpoint_sha256"] == checkpoint_digest(candidate)
    assert manifest["conditioned_checkpoint_sha256"] == conditioned_checkpoint_digest(
        candidate
    )
    assert manifest["inference_entrypoint"] == (
        "python -m npa.workbench.groot.recap_infer"
    )
    assert verify_export_bundle(tmp_path / "bundle") == manifest
    assert not (tmp_path / "bundle/optimizer.pt").exists()


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (
            lambda b: (b / "model-00001-of-00002.safetensors").write_bytes(b"x"),
            "digest",
        ),
        (lambda b: (b / "config.json").unlink(), "missing or unexpected"),
        (lambda b: (b / "extra.bin").write_bytes(b"x"), "missing or unexpected"),
        (lambda b: (b / SIDECAR_RELATIVE_PATH).write_text("{}"), "digest"),
    ],
)
def test_export_bundle_tamper_is_detected(tmp_path, tamper, message):
    export_bundle(_checkpoint(tmp_path / "candidate"), tmp_path / "bundle", bindings={})
    tamper(tmp_path / "bundle")
    with pytest.raises(ValueError, match=message):
        verify_export_bundle(tmp_path / "bundle")


def test_export_rejects_rewritten_manifest_with_mismatched_sidecar(tmp_path):
    bundle = tmp_path / "bundle"
    export_bundle(_checkpoint(tmp_path / "candidate"), bundle, bindings={})
    manifest = json.loads((bundle / "export-manifest.json").read_text())
    manifest["sidecar_sha256"] = "0" * 64
    (bundle / "export-manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="sidecar digest"):
        verify_export_bundle(bundle)


def test_export_refuses_missing_sidecar_changed_weights_and_bad_bindings(tmp_path):
    with pytest.raises(ValueError, match="sidecar"):
        export_bundle(
            _checkpoint(tmp_path / "plain", sidecar=False), tmp_path / "a", bindings={}
        )
    changed = _checkpoint(tmp_path / "changed")
    (changed / "model-00001-of-00002.safetensors").write_bytes(b"retrained")
    with pytest.raises(ValueError, match="candidate checkpoint mismatch"):
        export_bundle(changed, tmp_path / "b", bindings={})
    with pytest.raises(ValueError, match="differs from the sidecar"):
        export_bundle(
            _checkpoint(tmp_path / "c"),
            tmp_path / "d",
            bindings={"groot_revision": "0" * 40},
        )
    assert not any((tmp_path / name).exists() for name in ("a", "b", "d"))


@pytest.fixture
def native(tmp_path, monkeypatch):
    """Fake the pinned native runtime, checkpoint loader, and git checkout.

    The fake model returns +1 actions when the transformed prompt carries the
    positive marker and -1 otherwise, so a test can see which prompt reached it.
    """

    torch = pytest.importorskip("torch")
    source = tmp_path / "isaac-groot"
    (source / "gr00t").mkdir(parents=True)
    state = {
        "revision": REVISION,
        "status": "",
        "transformed": [],
        "metadata": None,
        "eval": False,
        "loaded": None,
        "runtime_source": None,
    }

    class Transform:
        def set_metadata(self, metadata):
            state["metadata"] = metadata

        def eval(self):
            state["eval"] = True

        def __call__(self, data):
            state["transformed"].append(data)
            return {"prompt": data[KEY][0]}

        def unapply(self, data):
            return {
                "action.left_arm": data["action"][..., :7].numpy(),
                "state.unused": np.zeros(1),
            }

    class Model:
        def get_action(self, batch):
            sign = 1.0 if batch["prompt"].endswith("Advantage: positive") else -1.0
            return {"action_pred": torch.full((1, 16, 32), sign, dtype=torch.bfloat16)}

    config = SimpleNamespace(action_indices=list(range(16)), transform=Transform)
    runtime = {
        "load_data_config": lambda name: config,
        "DatasetMetadata": SimpleNamespace(
            model_validate=lambda value: ("meta", value)
        ),
        "DefaultDataCollator": lambda: lambda samples: samples[0],
    }

    def load_runtime(path):
        state["runtime_source"] = path
        return runtime

    def load_model(_runtime, checkpoint, _config, horizon):
        state["loaded"] = (checkpoint, horizon)
        return Model()

    def check_output(command, text):
        assert command[:3] == ["git", "-C", str(source.resolve())]
        return state["revision"] + "\n" if "rev-parse" in command else state["status"]

    monkeypatch.setattr(recap_infer, "_load_runtime", load_runtime)
    monkeypatch.setattr(recap_infer, "_load_checkpoint_model", load_model)
    monkeypatch.setattr(
        recap_infer, "subprocess", SimpleNamespace(check_output=check_output)
    )
    return source, state


def _policy(checkpoint, source, **kwargs):
    return ConditionedPolicy(
        checkpoint,
        groot_source=source,
        data_config="synthetic",
        embodiment_tag="new_embodiment",
        **kwargs,
    )


def _observation(language):
    return {
        "video.wrist": np.zeros((1, 4, 4, 3), dtype=np.uint8),
        "state.left_arm": np.zeros((1, 7)),
        KEY: language,
    }


def test_policy_appends_positive_marker_exactly_once_through_native_path(
    tmp_path, native
):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    policy = _policy(checkpoint, source, expected_groot_revision=REVISION)
    observation = _observation(["place the cup"])
    action = policy.get_action(observation, seed=7)

    (sent,) = state["transformed"]
    assert sent[KEY] == ["place the cup\nAdvantage: positive"]
    assert observation[KEY] == ["place the cup"]
    assert set(action) == {"action.left_arm"}
    assert action["action.left_arm"].shape == (1, 16, 7)
    assert (action["action.left_arm"] == 1.0).all()
    assert state["eval"] is True
    assert state["metadata"] == ("meta", {})
    assert state["loaded"] == (checkpoint, 16)
    assert state["runtime_source"] == source.resolve()
    assert policy.conditioned_checkpoint_sha256 == conditioned_checkpoint_digest(
        checkpoint
    )


def test_policy_negative_indicator_is_diagnostic_and_seeded(tmp_path, native):
    torch = pytest.importorskip("torch")
    source, state = native
    policy = _policy(_checkpoint(tmp_path / "candidate"), source)
    action = policy.get_action(_observation(["wipe"]), indicator="negative", seed=3)
    first = torch.rand(1)
    torch.manual_seed(3)
    assert torch.equal(first, torch.rand(1))
    assert state["transformed"][0][KEY] == ["wipe\nAdvantage: negative"]
    assert (action["action.left_arm"] == -1.0).all()
    with pytest.raises(ValueError, match="indicator"):
        policy.get_action(_observation(["wipe"]), indicator="neutral")


def test_policy_rejects_premarked_language_targets_and_missing_language(
    tmp_path, native
):
    source, state = native
    policy = _policy(_checkpoint(tmp_path / "candidate"), source)
    with pytest.raises(ValueError, match="already contains"):
        policy.get_action(_observation(["sort\nAdvantage: positive"]))
    with pytest.raises(ValueError, match="action targets"):
        policy.get_action({**_observation(["sort"]), "action.left_arm": np.zeros(7)})
    observation = _observation(["sort"])
    del observation[KEY]
    with pytest.raises(ValueError, match="language key"):
        policy.get_action(observation)
    assert state["transformed"] == []


def test_policy_refuses_missing_sidecar_or_embodiment_metadata(tmp_path, native):
    source, state = native
    with pytest.raises(ValueError, match="sidecar"):
        _policy(_checkpoint(tmp_path / "plain", sidecar=False), source)
    checkpoint = _checkpoint(tmp_path / "candidate")
    with pytest.raises(ValueError, match="embodiment tag"):
        ConditionedPolicy(
            checkpoint,
            groot_source=source,
            data_config="synthetic",
            embodiment_tag="other_embodiment",
        )
    assert state["loaded"] is None


def test_policy_refuses_revision_mismatch_and_dirty_source(tmp_path, native):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    with pytest.raises(ValueError, match="revision mismatch"):
        _policy(checkpoint, source, expected_groot_revision="0" * 40)
    state["revision"] = "f" * 40
    with pytest.raises(ValueError, match="sidecar GR00T revision"):
        _policy(checkpoint, source)
    state["revision"], state["status"] = REVISION, " M gr00t/model/policy.py\n"
    with pytest.raises(ValueError, match="clean"):
        _policy(checkpoint, source)
    assert state["loaded"] is None


def test_policy_refuses_retrained_weights_under_old_sidecar(tmp_path, native):
    source, _ = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    (checkpoint / "model-00002-of-00002.safetensors").write_bytes(b"other")
    with pytest.raises(ValueError, match="candidate checkpoint mismatch"):
        _policy(checkpoint, source)


def test_cli_restores_language_list_and_writes_actions(tmp_path, native, capsys):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    observation = tmp_path / "obs.npz"
    np.savez(observation, **_observation(np.array(["stack"])))
    output = tmp_path / "actions.npz"
    code = recap_infer.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--groot-source",
            str(source),
            "--data-config",
            "synthetic",
            "--embodiment-tag",
            "new_embodiment",
            "--observation",
            str(observation),
            "--output",
            str(output),
            "--seed",
            "1701",
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert code == 0
    assert summary == {
        "indicator": "positive",
        "conditioned_checkpoint_sha256": conditioned_checkpoint_digest(checkpoint),
        "action_keys": ["action.left_arm"],
        "shapes": {"action.left_arm": [1, 16, 7]},
    }
    assert state["transformed"][0][KEY] == ["stack\nAdvantage: positive"]
    with np.load(output) as actions:
        assert (actions["action.left_arm"] == 1.0).all()
    with pytest.raises(FileExistsError):
        recap_infer.main(
            [
                "--checkpoint",
                str(checkpoint),
                "--groot-source",
                str(source),
                "--data-config",
                "synthetic",
                "--embodiment-tag",
                "new_embodiment",
                "--observation",
                str(observation),
                "--output",
                str(output),
            ]
        )


def test_policy_refuses_a_different_data_config_before_native_import(tmp_path, native):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    receipt = {
        "schema_version": "npa.groot-offline-training/v1",
        "objective": "recap-advantage-conditioned-flow-matching",
        "upstream_ref": REVISION,
        "candidate_checkpoint_sha256": checkpoint_digest(checkpoint),
        "training_config": {
            "data_config": "training-config",
            "embodiment_tag": "new_embodiment",
        },
    }
    (checkpoint / "offline-training.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="data_config.*training"):
        _policy(checkpoint, source)
    assert state["runtime_source"] is None
    assert state["loaded"] is None


def test_export_inference_uses_training_settings_and_omits_full_receipt(
    tmp_path, native
):
    source, state = native
    candidate = _checkpoint(tmp_path / "candidate")
    bundle = tmp_path / "bundle"
    export_bundle(candidate, bundle, bindings={})
    assert not (bundle / "offline-training.json").exists()
    contract = json.loads((bundle / "inference-contract.json").read_text())
    assert contract["data_config"] == "synthetic"
    assert contract["embodiment_tag"] == "new_embodiment"
    _policy(bundle, source)
    assert state["loaded"] == (bundle, 16)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"candidate_checkpoint_sha256": "0" * 64}, "checkpoint mismatch"),
        ({"upstream_ref": "0" * 40}, "revision mismatch"),
        ({"objective": "uniform-behavior-cloning"}, "original RECAP"),
        ({"training_config": {}}, "validation errors"),
    ],
)
def test_export_refuses_unbound_training_receipt(tmp_path, overrides, message):
    candidate = _checkpoint(tmp_path / "candidate")
    _write_receipt(candidate, **overrides)
    with pytest.raises(ValueError, match=message):
        export_bundle(candidate, tmp_path / "bundle", bindings={})
    assert not (tmp_path / "bundle").exists()


def test_missing_training_receipt_fails_before_runtime_import(tmp_path, native):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    (checkpoint / "offline-training.json").unlink()
    with pytest.raises(ValueError, match="original offline-training.json"):
        _policy(checkpoint, source)
    assert state["runtime_source"] is None


def _legacy_export(tmp_path):
    candidate = _checkpoint(tmp_path / "candidate")
    bundle = tmp_path / "legacy"
    manifest = export_bundle(candidate, bundle, bindings={})
    (bundle / "inference-contract.json").unlink()
    manifest["schema"] = "npa.groot.recap.export/v1"
    manifest.pop("inference_contract_sha256")
    manifest["files"] = [
        entry
        for entry in manifest["files"]
        if entry["path"] != "inference-contract.json"
    ]
    (bundle / "export-manifest.json").write_text(json.dumps(manifest))
    return candidate, bundle


def test_legacy_bundle_verifies_but_requires_reexport_for_inference(tmp_path, native):
    source, state = native
    _, legacy = _legacy_export(tmp_path)
    assert verify_export_bundle(legacy)["schema"] == "npa.groot.recap.export/v1"
    with pytest.raises(ValueError, match="legacy export.*re-export"):
        _policy(legacy, source)
    assert state["runtime_source"] is None


def test_reexport_legacy_preserves_weights_sidecar_and_old_manifest(tmp_path, native):
    source, _ = native
    candidate, legacy = _legacy_export(tmp_path)
    original_manifest = (legacy / "export-manifest.json").read_bytes()
    destination = tmp_path / "upgraded"
    export_bundle(
        legacy,
        destination,
        bindings={},
        training_receipt=candidate / "offline-training.json",
    )
    assert conditioned_checkpoint_digest(destination) == conditioned_checkpoint_digest(
        legacy
    )
    assert (legacy / "export-manifest.json").read_bytes() == original_manifest
    _policy(destination, source)


def test_export_checks_contract_integrity_and_shared_provenance(tmp_path):
    bundle = tmp_path / "bundle"
    export_bundle(_checkpoint(tmp_path / "candidate"), bundle, bindings={})
    manifest_path = bundle / "export-manifest.json"
    original = manifest_path.read_text()
    manifest = json.loads(original)
    manifest["inference_contract_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="inference contract digest"):
        verify_export_bundle(bundle)
    manifest = json.loads(original)
    manifest["bindings"]["groot_revision"] = "0" * 40
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="differs from the sidecar"):
        verify_export_bundle(bundle)


def test_wrong_data_config_export_is_rejected_before_native_import(tmp_path, native):
    source, state = native
    candidate = _checkpoint(tmp_path / "candidate")
    _write_receipt(
        candidate,
        training_config={
            "data_config": "other-config",
            "embodiment_tag": "new_embodiment",
        },
    )
    bundle = tmp_path / "bundle"
    export_bundle(candidate, bundle, bindings={})
    with pytest.raises(ValueError, match="data_config.*training"):
        _policy(bundle, source)
    assert state["runtime_source"] is None


def test_wrong_embodiment_is_rejected_before_native_import(tmp_path, native):
    source, state = native
    checkpoint = _checkpoint(tmp_path / "candidate")
    with pytest.raises(ValueError, match="embodiment tag.*training"):
        ConditionedPolicy(
            checkpoint,
            groot_source=source,
            data_config="synthetic",
            embodiment_tag="other_embodiment",
        )
    assert state["runtime_source"] is None


@pytest.mark.parametrize("source_schema", ["legacy", "v2"])
def test_reexport_refuses_tampered_source_before_creating_destination(
    tmp_path, source_schema
):
    candidate, source = _legacy_export(tmp_path)
    if source_schema == "v2":
        source = tmp_path / "source-v2"
        export_bundle(candidate, source, bindings={})
        path = source / "inference-contract.json"
        payload = json.loads(path.read_text())
        payload["data_config"] = "changed-selector"
    else:
        path = source / SIDECAR_RELATIVE_PATH
        payload = json.loads(path.read_text())
        payload["bindings"]["labels_sha256"] = "9" * 64
    path.write_text(json.dumps(payload))
    destination = tmp_path / "destination"
    kwargs = (
        {"training_receipt": candidate / "offline-training.json"}
        if source_schema == "legacy"
        else {}
    )
    with pytest.raises(ValueError, match="digest"):
        export_bundle(source, destination, bindings={}, **kwargs)
    assert not destination.exists()


def test_reexport_preserves_source_provenance_bindings(tmp_path):
    candidate, source = _legacy_export(tmp_path)
    path = source / "export-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["bindings"] = {"training_commit_candidate_sha256": "6" * 64}
    path.write_text(json.dumps(manifest))
    result = export_bundle(
        source,
        tmp_path / "destination",
        bindings={},
        training_receipt=candidate / "offline-training.json",
    )
    assert result["bindings"] == manifest["bindings"]


def test_reexport_rejects_replacing_source_provenance(tmp_path):
    candidate, source = _legacy_export(tmp_path)
    path = source / "export-manifest.json"
    manifest = json.loads(path.read_text())
    manifest["bindings"] = {"training_commit_candidate_sha256": "6" * 64}
    path.write_text(json.dumps(manifest))
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="source manifest"):
        export_bundle(
            source,
            destination,
            bindings={"training_commit_candidate_sha256": "7" * 64},
            training_receipt=candidate / "offline-training.json",
        )
    assert not destination.exists()


def test_export_rejects_receipt_with_another_conditioning_sidecar(tmp_path):
    candidate = _checkpoint(tmp_path / "candidate")
    _write_receipt(candidate, conditioning={"sidecar_sha256": "0" * 64})
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="receipt.*sidecar"):
        export_bundle(candidate, destination, bindings={})
    assert not destination.exists()


@pytest.mark.parametrize("with_receipt", [False, True])
def test_reexport_v2_preserves_verified_inference_contract(tmp_path, with_receipt):
    candidate = _checkpoint(tmp_path / "candidate")
    source = tmp_path / "source"
    export_bundle(
        candidate, source, bindings={"training_commit_candidate_sha256": "6" * 64}
    )
    kwargs = (
        {"training_receipt": candidate / "offline-training.json"}
        if with_receipt
        else {}
    )
    manifest = export_bundle(source, tmp_path / "destination", bindings={}, **kwargs)
    assert manifest == verify_export_bundle(tmp_path / "destination")
    assert manifest == verify_export_bundle(source)


def test_reexport_v2_refuses_replacement_inference_settings_from_receipt(tmp_path):
    candidate = _checkpoint(tmp_path / "candidate")
    source = tmp_path / "source"
    export_bundle(candidate, source, bindings={})
    _write_receipt(
        candidate,
        training_config={
            "data_config": "different",
            "embodiment_tag": "new_embodiment",
        },
    )
    destination = tmp_path / "destination"
    with pytest.raises(ValueError, match="recorded inference contract"):
        export_bundle(
            source,
            destination,
            bindings={},
            training_receipt=candidate / "offline-training.json",
        )
    assert not destination.exists()
