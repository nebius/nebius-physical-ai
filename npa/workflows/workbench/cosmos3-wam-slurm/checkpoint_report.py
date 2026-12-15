"""Verify a saved RTX training step and reload its policy before transferring it."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

from recipe import RTX_PRO_6000, _check_checkpoint_shards
from report import _check_log_errors, _checkpoint
from smoke_report import _fixed_batch, _trainer_ranks


def _read(path):
    return json.loads(path.read_bytes())


def _start(settings, step):
    end = settings["steps"]
    if (end, step) not in {
        (500, 500),
        (1000, 500),
        (1000, 1000),
        (1100, 1100),
        (1500, 1500),
    }:
        raise ValueError("unsupported RTX run and checkpoint combination")
    if (
        settings["launcher"] != "torchrun"
        or settings["seed"] != 42
        or settings["torch_compile_disable"] is not True
        or settings["hardware"]["label"] != RTX_PRO_6000["label"]
        or not re.fullmatch(r"[A-Za-z0-9_-]+", settings["name"])
    ):
        raise ValueError("expected the eager seed-42 RTX training plan")
    start = {1100: 1000, 1500: 1100}.get(end, 0)
    if start:
        phase = settings["phase"]
        if (
            phase["weight"] not in (1, 2)
            or (end == 1500 and phase["weight"] != 1)
            or Path(phase["checkpoint"]).name != f"iter_{start:09d}"
        ):
            raise ValueError("unexpected continuation parent or sampling weight")
    elif "phase" in settings:
        raise ValueError("unexpected phase for a base run")
    return start


def _rank_proof(run, settings, digest, start):
    proof = _read(run / "distributed-preflight.json")
    if tuple(
        proof[k] for k in ("status", "backend", "world_size", "hosts", "all_reduce_sum")
    ) != ("passed", "nccl", 8, 1, 36):
        raise ValueError("missing eight-rank NCCL proof")
    node = _read(run / "node-0.finished.json")
    if (
        node["rank"] != 0
        or node["returncode"] != 0
        or node["run_sha256"] != digest
        or node["hardware"]["gpu_names"] != [RTX_PRO_6000["names"][0]] * 8
    ):
        raise ValueError("unverified trainer exit or hardware")
    parent = (
        Path(settings["phase"]["checkpoint"])
        if start
        else Path(settings["shared_root"]) / "base-dcp"
    )
    ranks = _trainer_ranks(run, 8, digest)
    for rank in ranks:
        if rank["loaded_step"] != start or rank["loaded_path"] != str(parent.resolve()):
            raise ValueError("mismatched trainer load")
        losses = rank["optimizer_losses"]
        if (
            not isinstance(losses, list)
            or len(losses) != settings["steps"] - start
            or not all(type(x) in (int, float) and math.isfinite(x) for x in losses)
        ):
            raise ValueError("missing or nonfinite optimizer updates")
    return [rank["peak_allocated_bytes"] for rank in ranks]


def _load_component(path):
    # The pinned Cosmos trainer saves flattened FSDP keys. Restore one component
    # at a time on CPU to avoid holding the full model and optimizer together.
    from torch.distributed.checkpoint import FileSystemReader
    from torch.distributed.checkpoint.state_dict_loader import (
        _load_state_dict_from_keys,
    )

    reader = FileSystemReader(path)
    state = _load_state_dict_from_keys(storage_reader=reader)
    if (
        path.name in {"model", "optim"}
        and state.keys() != reader.read_metadata().state_dict_metadata.keys()
    ):
        raise ValueError(f"incomplete {path.name} state")
    return state


def _head_names(state):
    import torch

    heads = []
    for family in ("action2llm", "llm2action", "action_modality_embed"):
        keys = [key for key in state if key.startswith("net.") and family in key]
        if not keys:
            raise ValueError(f"missing trained action head {family}")
        for key in keys:
            for name in (key, key.replace("net.", "net_ema.", 1)):
                if not torch.isfinite(state[name]).all().item():
                    raise ValueError(f"nonfinite weights in {name}")
        heads.extend(keys)
    return heads


def _verify_state(checkpoint, step):
    import torch

    trainer = _load_component(checkpoint / "trainer")
    if trainer["iteration"] != step:
        raise ValueError("wrong saved trainer iteration")
    for rank in range(8):
        rng = trainer[f"rng_state_{rank}"]
        torch.Generator(device="cpu").set_state(rng["torch"])
        if (
            rng["torch_cuda"].numel() == 0
            or min(rng["numpy_packed_len"], rng["random_packed_len"]) <= 0
        ):
            raise ValueError("missing saved random state")
    scheduler = _load_component(checkpoint / "scheduler")
    if scheduler["last_epoch"] != step or scheduler["_step_count"] != step + 1:
        raise ValueError("wrong scheduler position")
    heads = _head_names(_load_component(checkpoint / "model"))
    optim = _load_component(checkpoint / "optim")
    for key in heads:
        for moment in ("exp_avg", "exp_avg_sq"):
            value = optim[f"state.{key}.{moment}"]
            if (
                not torch.isfinite(value).all().item()
                or not torch.count_nonzero(value).item()
            ):
                raise ValueError(f"invalid optimizer moment for {key}")
    groups = [k for k in optim if k.startswith("param_groups.") and k.endswith(".step")]
    if not groups or any(int(optim[k]) != step for k in groups):
        raise ValueError("wrong optimizer step")
    if {float(optim[k[:-4] + "lr"]) for k in groups} != set(
        map(float, scheduler["_last_lr"])
    ):
        raise ValueError("optimizer and scheduler rates differ")
    return len(groups)


def _summarize(run, step):
    raw = (run / "run.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    settings = json.loads(raw)
    start = _start(settings, step)
    peaks = _rank_proof(run, settings, digest, start)
    job = run / "output/cosmos3_wam/libero_10" / settings["name"]
    batch = _fixed_batch(settings, job, settings["steps"])
    checkpoint = job / "checkpoints" / f"iter_{step:09d}"
    log = (run / "node-0.log").read_text()
    _check_log_errors(log)
    if not re.search(
        r"Saved checkpoint to " + re.escape(str(checkpoint)) + r"\s*$", log, re.M
    ):
        raise ValueError("missing native save marker for selected step")
    if checkpoint.is_symlink() or any(p.is_symlink() for p in checkpoint.rglob("*")):
        raise ValueError("checkpoint contains symbolic links")
    _check_checkpoint_shards(checkpoint)
    counters = _verify_state(checkpoint, step)
    full, files = _checkpoint(run, dict(settings, steps=step))
    return {
        "schema": "npa.cosmos3.wam-rtx-checkpoint.v1",
        "run_sha256": digest,
        "start_step": start,
        "terminal_step": step,
        "completed_optimizer_updates": step - start,
        "checkpoint_sha256": full,
        "checkpoint_files": files,
        "optimizer_steps_checked": counters,
        "resolved_batch_fields": batch,
        "peak_allocated_bytes": peaks,
        "updates_finite": True,
    }


def _reload(run, step, directory, report):
    settings = _read(run / "run.json")
    subprocess.run(
        [
            sys.executable,
            Path(__file__).with_name("evaluate.py"),
            "--shared-root",
            settings["shared_root"],
            "--run-dir",
            run,
            "--source-training-report",
            directory / "native-training.json",
            "--step",
            str(step),
            "--seed",
            "42",
            "--workers",
            "1",
            "--reload-only",
            "--output-dir",
            directory / "reload",
        ],
        check=True,
        stdout=sys.stderr,
    )
    result = _read(directory / "reload/reload.json")
    if result["step"] != step or result["loaded_sha256"] != report["checkpoint_sha256"]:
        raise ValueError("reloaded checkpoint differs from training report")


def _qualify(run, step):
    directory = run / "qualification" / f"step-{step}"
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    # The DCP reader chooses the current accelerator at import time. Only the
    # native reload subprocess needs the caller's GPU visibility.
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        report = _summarize(run, step)
    finally:
        if previous is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
    raw = json.dumps(report, indent=2, allow_nan=False).encode()
    (directory / "native-training.json").write_bytes(raw)
    _reload(run, step, directory, report)
    receipt = {
        "status": "passed",
        "run_sha256": report["run_sha256"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "source_training_report_sha256": hashlib.sha256(raw).hexdigest(),
        "step": step,
    }
    with (directory / "qualification.json").open("x") as stream:
        json.dump(receipt, stream, indent=2)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--step", required=True, type=int, choices=(500, 1000, 1100, 1500)
    )
    args = parser.parse_args()
    try:
        print(json.dumps(_qualify(args.run_dir.resolve(strict=True), args.step)))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(1, f"Checkpoint verification failed: {error}\n")
