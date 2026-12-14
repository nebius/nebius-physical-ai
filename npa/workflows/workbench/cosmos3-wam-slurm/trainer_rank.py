"""Run one native Cosmos trainer rank and record its physical device and outcome."""

import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import socket
import sys
import uuid


def _run_native():
    try:
        runpy.run_module(
            "cosmos_framework.scripts.train", run_name="__main__", alter_sys=True
        )
    except SystemExit as exc:
        if exc.code is None:
            return 0
        if isinstance(exc.code, int):
            return exc.code
        print(exc.code, file=sys.stderr)
        return 1
    return 0


def _train_and_measure(cuda, local_rank, record):
    # Cosmos resets PyTorch's allocator peak in its monitoring callbacks.
    # Keep the maximum across those windows while preserving each native reset.
    native_reset = cuda.reset_peak_memory_stats
    peak = 0

    def reset_peak(device=None):
        nonlocal peak
        peak = max(peak, cuda.max_memory_allocated(local_rank))
        return native_reset(device)

    cuda.reset_peak_memory_stats = reset_peak
    try:
        return _run_native()
    finally:
        cuda.reset_peak_memory_stats = native_reset
        record["peak_allocated_bytes"] = max(
            peak, cuda.max_memory_allocated(local_rank)
        )


def _record_update(record, start, step, loss):
    losses = record["optimizer_losses"]
    if record.get("loaded_step") != start or step != start + len(losses) + 1:
        raise ValueError("missing or out-of-order optimizer update")
    if not math.isfinite(loss):
        raise ValueError("nonfinite optimizer loss")
    losses.append(loss)


def _observe_updates(group, settings, record, progress=None):
    # The speed logger omits an update at its warmup transition. Observe the
    # pinned trainer's post-optimizer hook, which runs once per accumulated batch.
    original = group.__getattr__
    phase = settings.get("phase")
    start = {1100: 1000, 1500: 1100}[settings["steps"]] if phase else 0
    expected = (
        phase["checkpoint"] if phase else Path(settings["shared_root"]) / "base-dcp"
    )
    losses = record["optimizer_losses"] = []

    def observe(self, name):
        callback = original(self, name)
        if name not in ("on_load_checkpoint_end", "on_training_step_end"):
            return callback

        def checked(*args, **kwargs):
            result = callback(*args, **kwargs)
            step = kwargs["iteration"]
            if name == "on_load_checkpoint_end":
                path = Path(kwargs["checkpoint_path"]).resolve()
                if (
                    "loaded_step" in record
                    or step != start
                    or path != Path(expected).resolve()
                ):
                    raise ValueError("trainer loaded an unexpected checkpoint")
                record.update(loaded_step=step, loaded_path=str(path))
            else:
                loss = float(args[3].detach().item())
                _record_update(record, start, step, loss)
            if progress is not None:
                progress.write(
                    json.dumps({"step": step, "loss": losses[-1] if losses else None})
                    + "\n"
                )
                progress.flush()
            return result

        return checked

    group.__getattr__ = observe
    return original


def _train_rank(cuda, rank, record, settings, directory):
    if settings.get("steps") not in (500, 1000, 1100, 1500):
        return _train_and_measure(cuda, rank, record)
    with (directory / f"{rank}.updates.jsonl").open("x") as progress:
        return _tracked_rank(cuda, rank, record, settings, progress)


def _tracked_rank(cuda, rank, record, settings, progress):
    from cosmos_framework.utils.callback import CallBackGroup

    original = _observe_updates(CallBackGroup, settings, record, progress)
    try:
        code = _train_and_measure(cuda, rank, record)
        if (
            code == 0
            and record.get("loaded_step", -1) + len(record["optimizer_losses"])
            != settings["steps"]
        ):
            raise ValueError("trainer exited without all optimizer callbacks")
        return code
    finally:
        CallBackGroup.__getattr__ = original


def _rank_record(torch, run):
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if rank != local_rank or not 0 <= rank < 8 or os.environ["WORLD_SIZE"] != "8":
        raise ValueError("expected eight local trainer ranks on one RTX host")
    torch.cuda.set_device(local_rank)
    device = uuid.UUID(
        str(torch.cuda.get_device_properties(local_rank).uuid).removeprefix("GPU-")
    )
    if device.int == 0:
        raise ValueError("CUDA device UUID is empty")
    return {
        "rank": rank,
        "local_rank": local_rank,
        "host": socket.gethostname(),
        "device_uuid": str(device),
        "run_sha256": hashlib.sha256((run / "run.json").read_bytes()).hexdigest(),
    }


def _rank_main():
    import torch

    run = Path(os.environ["NPA_WAM_RUN_DIR"])
    record = _rank_record(torch, run)
    rank = record["rank"]
    directory = run / "ranks"
    directory.mkdir(mode=0o700, exist_ok=True)
    # The native optional fast exit bypasses Python finally blocks. Defer it
    # until the success receipt is closed, retaining the native shutdown choice.
    fast_exit = os.environ.pop("COSMOS_EXIT_WITHOUT_FINALIZE", "").lower() in (
        "1",
        "true",
    )
    with (directory / f"{rank}.json").open("x") as stream:
        code = 1
        try:
            code = _train_rank(
                torch.cuda,
                record["local_rank"],
                record,
                json.loads((run / "run.json").read_bytes()),
                directory,
            )
        finally:
            record["returncode"] = code
            json.dump(record, stream)
    if fast_exit and code == 0:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return code


if __name__ == "__main__":
    sys.exit(_rank_main())
