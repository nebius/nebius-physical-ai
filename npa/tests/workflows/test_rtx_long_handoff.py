"""Exercise transfer and scoring of long RTX checkpoints on CPU."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

RECIPE = Path(__file__).resolve().parents[2] / "workflows/workbench/cosmos3-wam-slurm"
CHECKPOINT_SCHEMA = "npa.cosmos3.wam-rtx-checkpoint.v1"
SMOKE_SCHEMA = "npa.cosmos3.wam-rtx-smoke.v1"
PARENTS = {500: 0, 1000: 0, 1100: 1000, 1500: 1100}


def _module(name, monkeypatch):
    monkeypatch.syspath_prepend(str(RECIPE))
    spec = importlib.util.spec_from_file_location(name, RECIPE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def _checkpoint_files(checkpoint):
    return {
        str(path.relative_to(checkpoint)): {
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(checkpoint.rglob("*"))
        if path.is_file()
    }


def _make_run(root, step, start, schema=CHECKPOINT_SCHEMA, steps=None):
    run = root / "run"
    run.mkdir(parents=True)
    settings = {
        "launcher": "torchrun",
        "hardware": {"label": "RTX PRO 6000 Blackwell Server Edition"},
        "name": "trial",
        "seed": 42,
        "steps": step if steps is None else steps,
        "run_id": "cpu-run",
        "sources": {"framework": "pin", "libero": "pin"},
    }
    raw = json.dumps(settings).encode()
    (run / "run.json").write_bytes(raw)
    checkpoint = run / f"output/cosmos3_wam/libero_10/trial/checkpoints/iter_{step:09d}"
    for component in ("model", "optim", "scheduler", "trainer"):
        directory = checkpoint / component
        directory.mkdir(parents=True)
        (directory / ".metadata").write_bytes(component.encode() + b"-meta")
        (directory / f"rank0_{component}.distcp").write_bytes(
            b"data-" + component.encode()
        )
    files = _checkpoint_files(checkpoint)
    report = {
        "schema": schema,
        "run_sha256": hashlib.sha256(raw).hexdigest(),
        "checkpoint_sha256": _digest(files),
        "checkpoint_files": files,
        "start_step": start,
        "terminal_step": step,
        "completed_optimizer_updates": step - start,
    }
    evidence = (
        run / "qualification" if step == 2 else run / f"qualification/step-{step}"
    )
    evidence.mkdir(parents=True)
    report_bytes = json.dumps(report).encode()
    (evidence / "native-training.json").write_bytes(report_bytes)
    (evidence / "qualification.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "step": step,
                "source_training_report_sha256": hashlib.sha256(
                    report_bytes
                ).hexdigest(),
                "run_sha256": report["run_sha256"],
                "checkpoint_sha256": report["checkpoint_sha256"],
            }
        )
    )
    return run, report, evidence, hashlib.sha256(report_bytes).hexdigest()


def _copy(argv, check):
    for source in map(Path, argv[argv.index("--") + 1 : -1]):
        target = Path(argv[-1]) / source.name
        if source.is_dir():
            shutil.copytree(source, target, symlinks=True)
        else:
            shutil.copy2(source, target, follow_symlinks=False)


def _received_run(tmp_path, source_run, step):
    run = tmp_path / "evaluation"
    run.mkdir()
    shutil.copy2(source_run / "run.json", run / "run.json")
    relative = f"output/cosmos3_wam/libero_10/trial/checkpoints/iter_{step:09d}"
    shutil.copytree(source_run / relative / "model", run / relative / "model")
    return run


def _shared_root(tmp_path, run):
    shared = tmp_path / "shared"
    shared.mkdir()
    settings = json.loads((run / "run.json").read_text())
    (shared / "prepared.json").write_text(json.dumps({"sources": settings["sources"]}))
    return shared


def _scored_run(tmp_path, step, monkeypatch):
    source_run, report, evidence, sha = _make_run(
        tmp_path / "source", step, PARENTS[step]
    )
    run = _received_run(tmp_path, source_run, step)
    expected = {
        name.removeprefix("model/"): entry
        for name, entry in report["checkpoint_files"].items()
        if name.startswith("model/")
    }
    receipt = {
        "step": step,
        "source_training_report_sha256": sha,
        "run_sha256": report["run_sha256"],
        "model_manifest_sha256": _digest(expected),
        "model_bytes": sum(entry["bytes"] for entry in expected.values()),
        "model_files": len(expected),
        "model_transfer_seconds": 3,
        "destination_hash_seconds": 2,
        "total_receive_seconds": 6,
    }
    (run / "transfer.json").write_text(json.dumps(receipt))
    args = SimpleNamespace(
        shared_root=_shared_root(tmp_path, run),
        run_dir=run,
        output_dir=tmp_path / "score",
        seed=42,
        workers=None,
        envs=None,
        trials=None,
        record_rollouts=False,
        step=step,
        reload_only=False,
        require_transfer_receipt=False,
        source_training_report=evidence / "native-training.json",
    )
    return args, report, run


@pytest.mark.parametrize("step", sorted(PARENTS))
def test_receive_moves_each_long_checkpoint(step, tmp_path, monkeypatch):
    mod = _module("receive_model", monkeypatch)
    source, report, _, sha = _make_run(
        tmp_path / "src", step, PARENTS[step], steps=max(step, 1000)
    )
    destination = tmp_path / "destination"
    monkeypatch.setattr(subprocess, "run", _copy)
    receipt = mod._receive(source, None, destination, sha, step)
    assert receipt["step"] == step
    assert receipt["run_sha256"] == report["run_sha256"]
    model = (
        destination
        / f"output/cosmos3_wam/libero_10/trial/checkpoints/iter_{step:09d}/model"
    )
    assert (model / ".metadata").is_file()
    assert json.loads((destination / "transfer.json").read_text())["step"] == step


def test_receive_rejects_unsupported_step(tmp_path, monkeypatch):
    mod = _module("receive_model", monkeypatch)
    source, _, _, sha = _make_run(tmp_path / "src", 1000, 0)
    with pytest.raises(ValueError, match="unsupported checkpoint step"):
        mod._receive(source, None, tmp_path / "destination", sha, 750)
    assert not (tmp_path / "destination").exists()


@pytest.mark.parametrize("fault", ["status", "report-hash", "origin", "completed"])
def test_receive_rejects_unqualified_long_checkpoint(fault, tmp_path, monkeypatch):
    mod = _module("receive_model", monkeypatch)
    source, report, evidence, sha = _make_run(tmp_path / "src", 1100, 1000)
    if fault == "status":
        qualified = json.loads((evidence / "qualification.json").read_text())
        qualified["status"] = "failed"
        (evidence / "qualification.json").write_text(json.dumps(qualified))
    elif fault == "report-hash":
        sha = "0" * 64
    else:
        if fault == "origin":
            report["start_step"] = 500
        else:
            report["completed_optimizer_updates"] = 1100
        raw = json.dumps(report).encode()
        (evidence / "native-training.json").write_bytes(raw)
        sha = hashlib.sha256(raw).hexdigest()
        qualified = json.loads((evidence / "qualification.json").read_text())
        qualified["source_training_report_sha256"] = sha
        (evidence / "qualification.json").write_text(json.dumps(qualified))
    monkeypatch.setattr(subprocess, "run", _copy)
    destination = tmp_path / "destination"
    with pytest.raises(ValueError):
        mod._receive(source, None, destination, sha, 1100)
    assert not (destination / "transfer.json").exists()


def test_receive_requires_the_reported_step_directory(tmp_path, monkeypatch):
    mod = _module("receive_model", monkeypatch)
    source, _, _, sha = _make_run(tmp_path / "src", 500, 0)
    monkeypatch.setattr(subprocess, "run", _copy)
    with pytest.raises(OSError):
        mod._receive(source, None, tmp_path / "destination", sha, 1000)


@pytest.mark.parametrize(
    "fault", ["schema", "terminal", "origin", "completed", "digest", "run"]
)
def test_source_model_rejects_mismatched_reports(fault, tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, report, _, _ = _make_run(tmp_path, 1100, 1000)
    raw = (run / "run.json").read_bytes()
    if fault == "schema":
        report["schema"] = SMOKE_SCHEMA
    elif fault == "terminal":
        report["terminal_step"] = 1000
    elif fault == "origin":
        report["start_step"] = 500
    elif fault == "completed":
        report["completed_optimizer_updates"] = 1100
    elif fault == "digest":
        report["checkpoint_sha256"] = "0" * 64
    elif fault == "run":
        raw += b" "
    with pytest.raises(ValueError):
        evaluation._source_model(report, raw, 1100)


def test_source_model_keeps_update_two_smoke_schema(tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, report, _, _ = _make_run(tmp_path, 2, 0, schema=SMOKE_SCHEMA)
    report.pop("start_step")
    model = evaluation._source_model(report, (run / "run.json").read_bytes(), 2)
    assert set(model) == {".metadata", "rank0_model.distcp"}
    with pytest.raises(ValueError):
        evaluation._source_model(report, (run / "run.json").read_bytes(), 500)


def test_source_model_rejects_long_schema_for_update_two(tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, report, _, _ = _make_run(tmp_path, 2, 0)
    with pytest.raises(ValueError, match="unsupported schema"):
        evaluation._source_model(report, (run / "run.json").read_bytes(), 2)


@pytest.mark.parametrize("step", sorted(PARENTS))
def test_score_long_checkpoint_with_verified_transfer(step, tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    args, report, _ = _scored_run(tmp_path, step, monkeypatch)
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)

    def score(args, checkpoint):
        args.output_dir.joinpath("worker-0").mkdir()
        args.output_dir.joinpath("worker-0/completion.json").write_text(
            '{"rollout_seconds": 0.1, "server_ready_seconds": 0.01}'
        )
        return [{"successes": 0} for _ in range(10)]

    monkeypatch.setattr(evaluation, "_evaluate_tasks", score)
    assert args.require_transfer_receipt is False
    evaluation._main(args)
    settings = json.loads((args.output_dir / "settings.json").read_text())
    assert settings["require_transfer_receipt"] is True
    quality = json.loads((args.output_dir / "quality.json").read_text())
    assert quality["step"] == step
    assert quality["source_checkpoint_sha256"] == report["checkpoint_sha256"]
    assert quality["model_bytes"] == sum(
        entry["bytes"]
        for name, entry in report["checkpoint_files"].items()
        if name.startswith("model/")
    )
    assert quality["trials"] == 10


@pytest.mark.parametrize("fault", ["missing", "wrong-step", "shard"])
def test_long_scoring_requires_the_verified_transfer(fault, tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    args, _, run = _scored_run(tmp_path, 1100, monkeypatch)
    receipt = json.loads((run / "transfer.json").read_text())
    if fault == "missing":
        (run / "transfer.json").unlink()
    elif fault == "wrong-step":
        receipt["step"] = 1000
        (run / "transfer.json").write_text(json.dumps(receipt))
    else:
        (
            run / "output/cosmos3_wam/libero_10/trial/checkpoints/iter_000001100"
        ).joinpath("model/rank0_model.distcp").write_bytes(b"changed")
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)
    monkeypatch.setattr(
        evaluation,
        "_evaluate_tasks",
        lambda *_: pytest.fail("started scoring before verification"),
    )
    with pytest.raises(ValueError):
        evaluation._main(args)
    assert not (args.output_dir / "quality.json").exists()


@pytest.mark.parametrize("step", sorted(PARENTS))
def test_reload_only_verifies_the_reported_manifest(step, tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, report, evidence, _ = _make_run(tmp_path, step, PARENTS[step])
    args = SimpleNamespace(
        shared_root=_shared_root(tmp_path, run),
        run_dir=run,
        output_dir=tmp_path / "reload",
        seed=42,
        workers=1,
        envs=None,
        trials=None,
        record_rollouts=False,
        step=step,
        reload_only=True,
        require_transfer_receipt=False,
        source_training_report=evidence / "native-training.json",
    )
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)
    monkeypatch.setattr(
        evaluation, "_evaluate_worker", lambda *_: {"server_ready_seconds": 0.5}
    )
    evaluation._main(args)
    reload = json.loads((args.output_dir / "reload.json").read_text())
    assert reload["step"] == step
    assert reload["loaded_sha256"] == report["checkpoint_sha256"]
    hashes = json.loads((args.output_dir / "checkpoint-hashes.json").read_text())
    assert hashes == report["checkpoint_files"]


def test_reload_only_rejects_a_tampered_local_shard(tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, _, evidence, _ = _make_run(tmp_path, 1100, 1000)
    model = run / "output/cosmos3_wam/libero_10/trial/checkpoints/iter_000001100/model"
    (model / "rank0_model.distcp").write_bytes(b"changed")
    args = SimpleNamespace(
        shared_root=_shared_root(tmp_path, run),
        run_dir=run,
        output_dir=tmp_path / "reload",
        seed=42,
        workers=1,
        envs=None,
        trials=None,
        record_rollouts=False,
        step=1100,
        reload_only=True,
        require_transfer_receipt=False,
        source_training_report=evidence / "native-training.json",
    )
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)
    monkeypatch.setattr(
        evaluation, "_evaluate_worker", lambda *_: {"server_ready_seconds": 0.5}
    )
    with pytest.raises(ValueError, match="differ from the reported checkpoint"):
        evaluation._main(args)
    assert not (args.output_dir / "reload.json").exists()


def test_reload_only_allows_a_periodic_local_checkpoint(tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, _, _, _ = _make_run(tmp_path, 500, 0, steps=1000)
    checkpoint = run / "output/cosmos3_wam/libero_10/trial/checkpoints/iter_000000500"
    args = SimpleNamespace(
        shared_root=_shared_root(tmp_path, run),
        run_dir=run,
        output_dir=tmp_path / "reload",
        seed=42,
        workers=1,
        envs=None,
        trials=None,
        record_rollouts=False,
        step=500,
        reload_only=True,
        require_transfer_receipt=False,
        source_training_report=None,
    )
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)
    monkeypatch.setattr(
        evaluation, "_evaluate_worker", lambda *_: {"server_ready_seconds": 0.5}
    )
    evaluation._main(args)
    reload = json.loads((args.output_dir / "reload.json").read_text())
    assert reload["loaded_sha256"] == _digest(_checkpoint_files(checkpoint))


def test_reload_only_keeps_update_two_terminal_requirement(tmp_path, monkeypatch):
    evaluation = _module("evaluate", monkeypatch)
    run, _, _, _ = _make_run(tmp_path, 2, 0, schema=SMOKE_SCHEMA)
    earlier = (
        run / "output/cosmos3_wam/libero_10/trial/checkpoints/iter_000000001/model"
    )
    earlier.mkdir(parents=True)
    (earlier / ".metadata").write_bytes(b"metadata")
    args = SimpleNamespace(
        shared_root=_shared_root(tmp_path, run),
        run_dir=run,
        output_dir=tmp_path / "reload",
        seed=42,
        workers=1,
        envs=None,
        trials=None,
        record_rollouts=False,
        step=1,
        reload_only=True,
        require_transfer_receipt=False,
        source_training_report=None,
    )
    monkeypatch.setattr(evaluation, "_check_revision", lambda *_: None)
    with pytest.raises(ValueError, match="reload-only requires"):
        evaluation._main(args)
    assert not (args.output_dir / "reload.json").exists()
