"""Exercise the RTX continuation receipts and CPU-written PyTorch checkpoints."""

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pytest
import yaml

RECIPE = Path(__file__).resolve().parents[2] / "workflows/workbench/cosmos3-wam-slurm"


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPE))
    return importlib.import_module("checkpoint_report")


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def _dcp(path, step):
    torch = pytest.importorskip("torch")
    import torch.distributed.checkpoint as dcp

    heads = [
        "net.action2llm.weight",
        "net.llm2action.weight",
        "net.action_modality_embed",
    ]
    model = {key: torch.ones(2) for key in heads}
    model.update({key.replace("net.", "net_ema."): torch.ones(2) for key in heads})
    optim = {
        f"state.{key}.{kind}": torch.ones(2)
        for key in heads
        for kind in ("exp_avg", "exp_avg_sq")
    }
    optim.update({"param_groups.head.lr": 0.001, "param_groups.head.step": step})
    rng = {
        "torch": torch.Generator().get_state(),
        "torch_cuda": torch.ones(1),
        "numpy_packed_len": 1,
        "random_packed_len": 1,
    }
    trainer = {f"rng_state_{i}": rng for i in range(8)}
    trainer["iteration"] = step
    scheduler = {"last_epoch": step, "_step_count": step + 1, "_last_lr": [0.001]}
    for name, state in (
        ("model", model),
        ("optim", optim),
        ("scheduler", scheduler),
        ("trainer", trainer),
    ):
        dcp.save(state, checkpoint_id=path / name, no_dist=True)
    (path / "scheduler/__7_0.distcp").touch()


def _plan(root):
    parent = root / "control"
    run = root / "new"
    checkpoint = (
        parent / "output/cosmos3_wam/libero_10/control/checkpoints/iter_000001100"
    )
    _dcp(checkpoint, 1100)
    settings = dict(
        name="control",
        hardware={"label": "RTX PRO 6000 Blackwell Server Edition"},
        launcher="torchrun",
        steps=1100,
        seed=42,
        nodes=1,
        gpus_per_node=8,
        gpus=8,
        global_batch=2048,
        samples_per_rank=64,
        gradient_accumulation=4,
        torch_compile_disable=True,
        sources=json.loads((RECIPE / "sources.json").read_bytes()),
        phase={"weight": 1},
    )
    _write(parent / "run.json", settings)
    digest = hashlib.sha256((parent / "run.json").read_bytes()).hexdigest()
    command = [
        sys.executable,
        str(RECIPE / "recipe.py"),
        "plan",
        "--run-dir",
        str(run),
        "--shared-root",
        str(root / "inputs"),
        "--name",
        "resume",
        "--nodes",
        "1",
        "--hardware",
        "rtx-pro-6000",
        "--launcher",
        "torchrun",
        "--steps",
        "1500",
        "--phase-weight",
        "1",
        "--phase-checkpoint",
        str(checkpoint),
        "--parent-run-sha256",
        digest,
    ]
    subprocess.run(command, check=True, env=dict(os.environ, TORCH_COMPILE_DISABLE="1"))
    return run, checkpoint


def _fixture_receipts(run, parent, checkpoint, report):
    digest = hashlib.sha256((run / "run.json").read_bytes()).hexdigest()
    job = checkpoint.parents[1]
    config = {
        "trainer": {"grad_accum_iter": 4, "max_iter": 1500},
        "dataloader_train": {"max_samples_per_batch": 64},
        "model": {
            "config": {
                "parallelism": {
                    "data_parallel_shard_degree": 8,
                    "data_parallel_replicate_degree": 1,
                    "context_parallel_shard_degree": 1,
                }
            }
        },
    }
    (job / "config.yaml").write_text(yaml.safe_dump(config))
    (run / "node-0.log").write_text(f"Saved checkpoint to {checkpoint}\n")
    _write(
        run / "node-0.finished.json",
        dict(
            rank=0,
            returncode=0,
            run_sha256=digest,
            hardware={"gpu_names": [report.RTX_PRO_6000["names"][0]] * 8},
        ),
    )
    _write(
        run / "distributed-preflight.json",
        dict(status="passed", backend="nccl", world_size=8, hosts=1, all_reduce_sum=36),
    )
    for i in range(8):
        _write(
            run / f"ranks/{i}.json",
            dict(
                rank=i,
                local_rank=i,
                returncode=0,
                host="fixture",
                run_sha256=digest,
                device_uuid=str(uuid.UUID(int=i + 1)),
                loaded_step=1100,
                loaded_path=str(parent),
                optimizer_losses=[0.5] * 400,
                peak_allocated_bytes=1,
            ),
        )


def test_cpu_checkpoint_and_transfer_contract(tmp_path, report, monkeypatch):
    run, parent = _plan(tmp_path)
    checkpoint = run / "output/cosmos3_wam/libero_10/resume/checkpoints/iter_000001500"
    _dcp(checkpoint, 1500)
    _fixture_receipts(run, parent, checkpoint, report)

    def reload_fixture(command, **kwargs):
        assert "--reload-only" in command
        source = Path(command[command.index("--source-training-report") + 1])
        output = Path(command[command.index("--output-dir") + 1])
        training = json.loads(source.read_bytes())
        assert training["completed_optimizer_updates"] == 400
        _write(
            output / "reload.json",
            dict(step=1500, loaded_sha256=training["checkpoint_sha256"]),
        )

    monkeypatch.setattr(report.subprocess, "run", reload_fixture)
    receipt = report._qualify(run, 1500)
    assert receipt["status"] == "passed"
    receiver = importlib.import_module("receive_model")
    import shutil

    def pull_fixture(host, sources, directory):
        for source in sources:
            if source.is_dir():
                shutil.copytree(source, directory / source.name)
            else:
                shutil.copyfile(source, directory / source.name)

    monkeypatch.setattr(receiver, "_pull", pull_fixture)
    result = receiver._receive(
        run, None, tmp_path / "dest", receipt["source_training_report_sha256"], 1500
    )
    assert result["step"] == 1500
    assert result["model_files"] == 2


def test_corrupt_distributed_checkpoint_fails_before_reload(tmp_path, report):
    run, parent = _plan(tmp_path)
    checkpoint = run / "output/cosmos3_wam/libero_10/resume/checkpoints/iter_000001500"
    _dcp(checkpoint, 1500)
    _fixture_receipts(run, parent, checkpoint, report)
    shard = checkpoint / "optim/__0_0.distcp"
    data = shard.read_bytes()
    for altered in (data[:-1], None):
        if altered is None:
            shard.rename(shard.with_suffix(".missing"))
        else:
            shard.write_bytes(altered)
        with pytest.raises(ValueError, match="extent"):
            report._summarize(run, 1500)
    assert not (run / "qualification/step-1500/qualification.json").exists()


def test_observer_checks_base_checkpoint_before_first_update(report, tmp_path):
    wrapper = importlib.import_module("trainer_rank")

    class Group:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    record = {}
    settings = {"steps": 1000, "shared_root": str(tmp_path)}
    wrapper._observe_updates(Group, settings, record)
    group = Group()
    with pytest.raises(ValueError, match="out-of-order"):
        wrapper._record_update(record, 0, 1, 0.5)
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        group.on_load_checkpoint_end(iteration=0, checkpoint_path=tmp_path)
    base = tmp_path / "base-dcp"
    group.on_load_checkpoint_end(iteration=0, checkpoint_path=base)
    wrapper._record_update(record, 0, 1, 0.5)
    assert record["loaded_step"] == 0
    assert record["loaded_path"] == str(base.resolve())
    assert record["optimizer_losses"] == [0.5]


def test_observer_guards_native_resume_and_order(report, tmp_path):
    wrapper = importlib.import_module("trainer_rank")

    class Group:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    class Loss:
        def detach(self):
            return self

        def item(self):
            return 0.5

    from io import StringIO

    record = {}
    progress = StringIO()
    wrapper._observe_updates(
        Group, dict(steps=1500, phase={"checkpoint": str(tmp_path)}), record, progress
    )
    group = Group()
    with pytest.raises(ValueError, match="unexpected checkpoint"):
        group.on_load_checkpoint_end(iteration=1000, checkpoint_path=tmp_path)
    group.on_load_checkpoint_end(iteration=1100, checkpoint_path=tmp_path)
    group.on_training_step_end(None, None, None, Loss(), iteration=1101)
    assert record["optimizer_losses"] == [0.5]
    assert [json.loads(row) for row in progress.getvalue().splitlines()] == [
        {"step": 1100, "loss": None},
        {"step": 1101, "loss": 0.5},
    ]
    with pytest.raises(ValueError, match="nonfinite"):
        wrapper._record_update(record, 1100, 1102, float("nan"))
    with pytest.raises(ValueError, match="out-of-order"):
        group.on_training_step_end(None, None, None, Loss(), iteration=1103)
