"""Exercise the strict update-1,500 continuation plan and its launch recheck."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

RECIPE = Path(__file__).resolve().parents[2] / "workflows/workbench/cosmos3-wam-slurm"
SOURCES = json.loads((RECIPE / "sources.json").read_text())
RTX = "RTX PRO 6000 Blackwell Server Edition"
DATASET = "dataloader_train.dataloader.datasets.libero.dataset"
DROP = object()
COMPONENTS = ("model", "optim", "scheduler", "trainer")


def _load(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "wam_recipe_resume", RECIPE / "recipe.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def storage(directory):
        shard = directory / "__0_0.distcp"
        return {
            0: SimpleNamespace(
                relative_path=shard.name, offset=0, length=shard.stat().st_size
            )
        }

    monkeypatch.setattr(module, "_dcp_storage", storage)
    return module


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parent(
    tmp_path,
    *,
    path_name="libero-phase-s42-1x",
    receipt_name=None,
    step=1100,
    **overrides,
):
    run = tmp_path / "parent"
    settings = {
        "schema": "npa.cosmos3.wam-slurm.v2",
        "hardware": {"default": False, "label": RTX},
        "launcher": "torchrun",
        "run_id": "parent-run",
        "torch_compile_disable": True,
        "name": receipt_name or path_name,
        "nodes": 1,
        "gpus": 8,
        "gpus_per_node": 8,
        "steps": 1100,
        "samples_per_rank": 64,
        "global_batch": 2048,
        "gradient_accumulation": 4,
        "profile": False,
        "seed": 42,
        "shared_root": "/shared",
        "sources": SOURCES,
        "phase": {"weight": 1, "checkpoint": "/prior", "sha256": {}},
    }
    settings.update(overrides)
    for key, value in overrides.items():
        if value is DROP:
            del settings[key]
    checkpoint = (
        run
        / "output/cosmos3_wam/libero_10"
        / path_name
        / f"checkpoints/iter_{step:09d}"
    )
    for component in COMPONENTS:
        directory = checkpoint / component
        directory.mkdir(parents=True)
        (directory / ".metadata").write_bytes(b"metadata")
        (directory / "__0_0.distcp").write_bytes(b"shard")
    receipt = run / "run.json"
    receipt.write_text(json.dumps(settings, indent=2) + "\n")
    return checkpoint, receipt


def _args(
    recipe,
    tmp_path,
    checkpoint,
    *,
    steps=1500,
    weight=1,
    parent=None,
    name="resume",
    run_name="run",
):
    argv = [
        "plan",
        "--shared-root",
        str(tmp_path / "shared"),
        "--run-dir",
        str(tmp_path / run_name),
        "--name",
        name,
        "--nodes",
        "1",
        "--hardware",
        "rtx-pro-6000",
        "--launcher",
        "torchrun",
        "--steps",
        str(steps),
    ]
    if weight is not None:
        argv += ["--phase-weight", str(weight)]
    if checkpoint is not None:
        argv += ["--phase-checkpoint", str(checkpoint)]
    if parent is not None:
        argv += ["--parent-run-sha256", parent]
    return recipe._parser().parse_args(argv)


def test_update_1500_plan_binds_parent_checkpoint_and_save_interval(
    tmp_path, monkeypatch
):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    phase = settings["phase"]
    assert settings["steps"] == 1500
    assert "max_iter = 1500" in (run / "train.toml").read_text()
    assert phase["weight"] == 1
    assert phase["start_step"] == 1100
    assert phase["checkpoint"] == str(checkpoint.resolve())
    assert phase["parent_run_sha256"] == _digest(receipt)
    expected = {
        f"{component}/{name}"
        for component in COMPONENTS
        for name in (".metadata", "__0_0.distcp")
    }
    assert set(phase["checkpoint_files"]) == expected
    assert (
        phase["checkpoint_sha256"]
        == hashlib.sha256(
            json.dumps(phase["checkpoint_files"], sort_keys=True).encode()
        ).hexdigest()
    )
    command = recipe._local_argv(settings, run)
    assert "checkpoint.save_iter=500" in command
    assert f"checkpoint.load_path={json.dumps(str(checkpoint.resolve()))}" in command
    for option in (
        "checkpoint.load_training_state=true",
        "checkpoint.strict_resume=true",
        "checkpoint.keys_to_skip_loading=[]",
        "checkpoint.keys_not_to_resume=[]",
        "checkpoint.load_ema_to_reg=false",
    ):
        assert option in command
    assert f"+{DATASET}.phase_weight=1" in command


@pytest.mark.parametrize("weight", [1, 2])
def test_update_1100_arm_keeps_original_plan(tmp_path, monkeypatch, weight):
    recipe = _load(monkeypatch)
    checkpoint, _ = _parent(tmp_path, step=1000)
    recipe._plan(_args(recipe, tmp_path, checkpoint, steps=1100, weight=weight))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    assert set(settings["phase"]) == {"weight", "checkpoint", "sha256"}
    assert settings["phase"]["weight"] == weight
    assert "checkpoint.save_iter=100" in recipe._local_argv(settings, run)


def test_parent_digest_is_rejected_on_the_update_1100_arm(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    with pytest.raises(ValueError, match="only to the update-1,500"):
        recipe._plan(
            _args(
                recipe,
                tmp_path,
                checkpoint,
                steps=1100,
                parent=_digest(receipt),
            )
        )
    assert not (tmp_path / "run").exists()


def test_update_1500_rejects_weight_two(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    with pytest.raises(ValueError, match="weight 1"):
        recipe._plan(
            _args(recipe, tmp_path, checkpoint, weight=2, parent=_digest(receipt))
        )
    assert not (tmp_path / "run").exists()


def test_update_1500_requires_trusted_parent_digest(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, _ = _parent(tmp_path)
    with pytest.raises(ValueError, match="parent-run-sha256"):
        recipe._plan(_args(recipe, tmp_path, checkpoint))
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "digest", ["0" * 64, "A" * 64, "0" * 63, "sha256:" + "0" * 64, "  " + "0" * 63]
)
def test_update_1500_rejects_wrong_or_malformed_parent_digest(
    tmp_path, monkeypatch, digest
):
    recipe = _load(monkeypatch)
    checkpoint, _ = _parent(tmp_path)
    with pytest.raises(ValueError, match="parent-run-sha256"):
        recipe._plan(_args(recipe, tmp_path, checkpoint, parent=digest))


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"seed": 7}, "seed"),
        ({"gpus_per_node": 4, "gpus": 4}, "eight-GPU"),
        ({"sources": {"framework": "0" * 40}}, "pins"),
        ({"steps": 1000}, "update 1,100"),
        (
            {"phase": {"weight": 2, "checkpoint": "/prior", "sha256": {}}},
            "weight 1 arm",
        ),
        ({"hardware": DROP}, "hardware"),
        ({"phase": DROP}, "weight 1 arm"),
        ({"phase": {"weight": True}}, "weight 1 arm"),
        ({"global_batch": 1024}, "global_batch"),
        ({"launcher": "slurm"}, "torchrun"),
    ],
)
def test_update_1500_rejects_untrusted_parent(
    tmp_path, monkeypatch, overrides, message
):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path, **overrides)
    with pytest.raises(ValueError, match=message):
        recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    assert not (tmp_path / "run").exists()


def test_update_1500_rejects_checkpoint_from_another_run_name(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(
        tmp_path, path_name="control-2x", receipt_name="control-1x"
    )
    with pytest.raises(ValueError, match="parent run name"):
        recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))


def test_update_1500_rejects_wrong_parent_step_directory(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    checkpoint.rename(checkpoint.with_name("iter_000001000"))
    with pytest.raises(ValueError, match="iter_000001100"):
        recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))


def test_fresh_base_plan_needs_no_parent_digest(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    recipe._plan(_args(recipe, tmp_path, None, weight=None, steps=1000))
    settings = json.loads((tmp_path / "run" / "run.json").read_text())
    assert "phase" not in settings
    with pytest.raises(ValueError, match="parent-run-sha256"):
        recipe._plan(
            _args(recipe, tmp_path, None, weight=None, parent="0" * 64, run_name="next")
        )


def test_continuation_cannot_silently_start_from_base(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    with pytest.raises(ValueError, match="--phase-checkpoint"):
        recipe._plan(_args(recipe, tmp_path, None, weight=None))
    with pytest.raises(ValueError, match="missing RTX continuation"):
        recipe._native_options({"launcher": "torchrun", "steps": 1500}, tmp_path)


def test_launch_rejects_changed_checkpoint_bytes(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    (checkpoint / "optim" / "__0_0.distcp").write_bytes(b"other")
    with pytest.raises(ValueError, match="changed after planning"):
        recipe._local_argv(settings, run)


def test_launch_rejects_changed_parent_receipt(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    data = json.loads(receipt.read_text())
    data["seed"] = 7
    receipt.write_text(json.dumps(data, indent=2) + "\n")
    with pytest.raises(ValueError, match="parent-run-sha256"):
        recipe._local_argv(settings, run)


@pytest.mark.parametrize(
    "edit,message",
    [
        (lambda phase: phase.__setitem__("weight", 2), "weight 1"),
        (lambda phase: phase.__setitem__("start_step", 1000), "update-1,500"),
    ],
)
def test_launch_rejects_edited_phase_block(tmp_path, monkeypatch, edit, message):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    edit(settings["phase"])
    with pytest.raises(ValueError, match=message):
        recipe._local_argv(settings, run)


def test_update_1500_rejects_stale_latest_pointer(tmp_path, monkeypatch):
    recipe = _load(monkeypatch)
    checkpoint, receipt = _parent(tmp_path)
    recipe._plan(_args(recipe, tmp_path, checkpoint, parent=_digest(receipt)))
    run = tmp_path / "run"
    settings = json.loads((run / "run.json").read_text())
    latest = (
        run / "output/cosmos3_wam/libero_10/resume/checkpoints/latest_checkpoint.txt"
    )
    latest.parent.mkdir(parents=True)
    latest.write_text("iter_000001500")
    with pytest.raises(ValueError, match="latest checkpoint"):
        recipe._local_argv(settings, run)
