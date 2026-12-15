# Cosmos 3 Nano WAM on LIBERO-10

[Workbench reference assets](../README.md) · [Full runbook](../../../../docs/workbench/cookbooks/cosmos3-wam-slurm.md) · [Measured results](../../../../docs/workbench/evidence/cosmos3-wam-scaling/README.md)

## Quick start

Train Cosmos 3 Nano to predict robot actions from two camera views and a task
description. On CPU, inspect a demonstration or recount a published result.
On RTX, start with two updates to check the training and evaluation setup.
Use the same pinned inputs for the full run. The [RTX first-rollout
cookbook](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md)
carries host staging, expected output files and recovery steps.

For training, use the revisions pinned in [sources.json](sources.json),
a host with eight RTX PRO 6000
Blackwell cards, and a separate CPU simulator environment. Use one GPU for the
ten-trial smoke evaluation and eight for the 500-trial benchmark. You can reuse
the training host after training. The RTX path uses eager mode with driver 580.173.02 and
PyTorch 2.10.0+cu130. Budget about 247 GB for staged inputs, the converted base
and one terminal checkpoint, about 177 GB for each additional checkpoint and
about 122 GB on the scoring host for a direct model receive.

| Stage | Entry point | Host |
| --- | --- | --- |
| Inspect one demonstration | [CPU inspector in the cookbook](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#inspect-a-demonstration-before-reserving-training-gpus) | CPU only |
| Smoke two updates and reload | [`qualify.py`](#qualify-two-updates-and-the-local-policy-reload) | 8 GPUs |
| Train or continue a long run | [long-run path](#train-a-long-run-from-a-saved-checkpoint) | 8 GPUs |
| Receive and score a step | [receiver and evaluator](#receive-and-score-a-reported-checkpoint) | 1 GPU for 10 trials, 8 for 500 |
| Recount a result | [recount](#recount-a-score-on-cpu) | CPU only |

The long-run path covers a fresh base run to 1,000, the 1x control to 1,100 and
the continuation to 1,500. The two-update smoke stays separate because its
2,700-second supervisor cannot cover a long run.

### Frequently asked questions

| Developer question | Short answer |
|---|---|
| How do I know my data is formatted correctly? | Run the [CPU inspector](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#inspect-a-demonstration-before-reserving-training-gpus). Open both camera views and compare 17 state timestamps and 16 actions with your controller log. Confirm units, coordinate frame and gripper direction separately. |
| How do I know my training job worked? | Check that [all eight trainer processes exited and the policy reloaded](#qualify-two-updates-and-the-local-policy-reload). Verify the copied model against the saved files. Then run one simulated trial per task. |
| Should I worry if my first checkpoint scores zero? | The [two-update check](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#measured-runtime-for-the-first-rollout) scored 0/10 with ten valid timeouts. At this stage you are checking training, saving, loading and simulation together. |
| How long should I train? | On the same 500 initial states, the RTX run scored [429/500 at update 1,000](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-full500/README.md) and [465/500 at update 1,500](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-1500/README.md). Choose a target for your application before training and compare checkpoints on the same states. |
| How much GPU capacity should I budget? | The [first 1,000 updates](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#measured-runtime-for-the-first-rollout) took about ten hours on eight RTX PRO 6000s. Starting with a full 1,100 checkpoint, [training to 1,500 and scoring 500 trials](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#budget-for-the-continuation-and-evaluation) took another 7 hours 47 minutes on eight cards. Allow about 177 GB per full checkpoint. |
| Did the policy fail, or did the infrastructure fail? | Check the error field and step count first. A valid 520-step timeout counts as a failed task. In [the drawer replays](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-full500/cpu-replay.md), the robot placed the bowl inside but the drawer never registered closed in all 11 timeouts. |
| What does the score tell me about my robot? | The score measures one policy on simulated initial states for ten tasks seen during training. A new robot needs its own camera mapping, timing checks, action units, coordinate frame, gripper direction, normalization and evaluation. |

## Reserved B200s with Slurm

This native Slurm recipe runs NVIDIA's **LIBERO-10 world action model (WAM)**
post-training experiment. It trains the action and generation pathways together.
It is a standalone Slurm application recipe, alongside the existing
[single-node policy workflow](../../../../docs/workbench/cosmos3-policy-model-factory.md).
It does not add a new `npa.workflow` toolRef or claim that the inference image is
a training image.

The native bootstraps install FFmpeg on every node. Each launcher checks real
TorchCodec decoding of both camera streams before starting distributed model
loading; the shared Python environment alone does not supply host libraries.

**Validation:** experimental; a reserved B200 passed real CUDA forward/backward
and native fused-optimizer checks. Native checkpoint conversion and trainer
configuration checks passed. A one-GPU WAM attempt exhausted memory at its first
optimizer update with FP32 parameters and EMA, even with one sample per step.
Both native Slurm runs completed 2,000 updates: **7 h 50 m 33 s on eight
B200s** and **4 h 23 m 33 s on sixteen**, using **62.74** and **70.28
training-process GPU-hours**. Three matched timing repeats per topology measured
**1.9334× speedup and 96.7% efficiency**; actual token work differed by 0.0108%.
See the [scaling evidence](../../../../docs/workbench/evidence/cosmos3-wam-scaling/README.md)
and [eight-GPU](../../../../docs/workbench/evidence/cosmos3-wam-full-8/README.md)
and [sixteen-GPU full reports](../../../../docs/workbench/evidence/cosmos3-wam-full-16/README.md).

A [fresh reproduction](../../../../docs/workbench/evidence/cosmos3-wam-reproduction-20261002/README.md)
started from merged main on October 2, 2026. Its six completed timing runs
measured **1.9407× speedup and 97.03% efficiency**. See that record for current
full-schedule, profiling, and evaluation status, plus the native Slurm MEMLOCK
fix exposed by the new deployment. Historical results below remain unchanged.

Four 500-trial evaluations per topology completed without infrastructure errors.
The [eight-GPU quality curve](../../../../docs/workbench/evidence/cosmos3-wam-quality-8/README.md)
scored 45.4%, 85.6%, 92.8%, 95.0%; the
[sixteen-GPU curve](../../../../docs/workbench/evidence/cosmos3-wam-quality-16/README.md)
scored 49.0%, 81.4%, 94.2%, 95.8%. The first saved checkpoint above 90% was
update 1,500, ready after about 5 h 53 m and 3 h 19 m respectively. Evaluation
happened afterward; this does not establish exact threshold crossing or a
quality improvement from GPU count with one training seed.

The historical 8/16-GPU deployment used native Slurm 23.11.4 on dedicated
reserved GPU VMs, with controller, accounting and NFS on the first worker.
The four-node extension has
[successful NPA Soperator deployment and all-worker CUDA qualification](../../../../docs/workbench/evidence/cosmos3-wam-soperator-32/README.md).
[Actual 32-rank WAM execution](../../../../docs/workbench/evidence/cosmos3-wam-live-training-32/README.md)
passed NCCL with every GPU process attributed and all four workers sampled.
The [full 32-GPU schedule](../../../../docs/workbench/evidence/cosmos3-wam-full-32/README.md)
completed in **2 h 10 m 47 s**. Three [timing repetitions](../../../../docs/workbench/evidence/cosmos3-wam-timing-32/README.md)
measured **3.6046 ± 0.0026 seconds/update** (mean and sample standard deviation
of three run means). Four [500-trial evaluations](../../../../docs/workbench/evidence/cosmos3-wam-quality-32/README.md)
scored **47.4%, 81.8%, 94.0%, 95.6%**, with zero infrastructure errors.
Update 1,500 was the first saved checkpoint above 90%, ready after
**1 h 39 m 02 s**; the native log bounds this timestamp to a one-second interval.
[Four sampled CUDA ranks](../../../../docs/workbench/evidence/cosmos3-wam-profile-32/README.md),
[all-device full-run telemetry](../../../../docs/workbench/evidence/cosmos3-wam-full-gpu-activity-32/README.md)
and [final checkpoint recordings](../../../../docs/workbench/evidence/cosmos3-wam-final-visual-32/README.md)
provide profiling and visual evidence. This Soperator cohort changes the driver,
scheduler and storage; its timing ratios do not isolate GPU-count scaling.
An earlier [four-GPU execution check](../../../../docs/workbench/evidence/cosmos3-wam-live-training-4/README.md)
was cancelled at observed update 535 after correcting the requested topology to
**four nodes, eight B200s per node, 32 GPUs total**. Its partial results are
excluded from scaling and quality results. The original private checkpoints
were removed during the operator-requested
[post-merge cleanup](../../../../docs/workbench/evidence/cosmos3-wam-soperator-32/post-merge-cleanup.json);
public numeric and visual evidence remains. Two GPUs are untested. The
[32-GPU plan](../../../../docs/workbench/evidence/cosmos3-wam-plan-32/README.md)
retains the original capacity rejection. Capacity subsequently became available;
all 32 GPUs were deployed, qualified and used for the completed campaign.
Slurm allocates nodes and records accounting; torchrun launches the ranks.
The published B200 measurements used Slurm. The single-host launcher completed
two updates on eight RTX PRO 6000 cards. The supervisor rejected the saved
scheduler layout. After a verifier correction, the policy server reloaded the
original checkpoint and an independent host verified the transferred model.

[Sixteen-rank InfiniBand proof](../../../../docs/workbench/evidence/cosmos3-wam-collective-16/README.md),
[process-attributed live training](../../../../docs/workbench/evidence/cosmos3-wam-live-training-16/README.md),
[252,656 full-run GPU samples](../../../../docs/workbench/evidence/cosmos3-wam-full-gpu-activity-16/README.md)
and [CUDA traces from both hosts](../../../../docs/workbench/evidence/cosmos3-wam-profile-16/README.md)
establish actual execution. Profiled runs are separate from timing repetitions.
The [final sixteen-GPU checkpoint videos](../../../../docs/workbench/evidence/cosmos3-wam-final-visual-16/README.md)
retain a successful and an unsuccessful native rollout, all ten illustrative
outcomes, checkpoint hashes and GPU telemetry. Their nine successes are a
visual execution check; the separate 500-trial evaluation establishes quality.
Historical raw training reports may say quality was unmeasured when they were
written. Their original bytes are retained; the subsequent linked evaluations
provide the final campaign status.

## Plan without cloud resources

From the Workbench checkout, choose absolute paths that will exist on the Slurm
shared filesystem. Planning creates a new directory and never submits a job:

```bash
export WAM_SHARED_ROOT=/shared/cosmos3-wam
export WAM_RUN_ROOT="$WAM_SHARED_ROOT/runs"
npa/.venv/bin/python npa/workflows/workbench/cosmos3-wam-slurm/recipe.py plan \
  --shared-root "$WAM_SHARED_ROOT" --run-dir "$WAM_RUN_ROOT/b200-8" \
  --name b200-8 --nodes 1 --steps 2000
```

The run directory contains `train.toml`, `train.sbatch`, `run.json`, and copies
of the launch/preflight scripts. Submit only after the runbook's reserved-capacity,
runtime, input preparation, and GPU checks:

```bash
sbatch "$WAM_RUN_ROOT/b200-8/train.sbatch"
```

There is one Slurm task per node; each task launches eight torchrun ranks. FSDP
shards within an eight-GPU node; HSDP replicates across nodes. The default
sample cap is 64 per rank, nominal global batch is 2,048, and gradient
accumulation is derived exactly. For 1/2/4 nodes it is 4/2/1. Incompatible batch
arithmetic fails before files are written. `--steps` is required: the launcher
adds no wall-time, spend, or automatic cancellation limit. The 2,000-step
example follows upstream LIBERO-10's training schedule.

## RTX two-update smoke

On eight RTX PRO 6000 cards, update 2 took 35.0 seconds and saving the
177.28 GB checkpoint took 9 minutes 57 seconds. A separate verification
reloaded that checkpoint after a scheduler validation fix. The 121.41 GB
model took 5 minutes 43 seconds to relay to the evaluation host. The
single-GPU evaluator finished in 32 minutes 3 seconds and recorded zero
successes across ten valid trials, one initial state per task.
[RTX settings, timings and per-task results](../../../../docs/workbench/evidence/cosmos3-wam-rtx-update2.json)

A subsequent run passed training and native reload under one supervisor and scored the copied checkpoint on the evaluation host. [Clean two-update qualification](../../../../docs/workbench/evidence/cosmos3-wam-rtx-clean-update2.json) · [First-rollout instructions and timings](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md)

For the longer RTX run, see the [paired LIBERO-10 results at updates 500 and 1,000 and the microwave replay video](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-paired/README.md).

### Stage the two single-host runtimes

Use fresh absolute paths and a private run directory. Set `WAM_RECIPE` to this directory in the patched checkout on each host. Install the pinned Linux framework and CUDA 13 training environment on both hosts using [cookbook section 2](../../../../docs/workbench/cookbooks/cosmos3-wam-slurm.md#2-install-the-pinned-native-training-environment). Install FFmpeg with the system libav libraries, CMake, OSMesa and the simulator build dependencies in the actual worker environment. The training host also serves the policy for the local reload. Prepare the pinned guardrail cache and access on both hosts as described under [native VM and evaluation additions](#native-vm-and-evaluation-additions).

Run `uv python install 3.11.16` before preparing the simulator. The RTX staging run used uv 0.13.10. Version 0.12.1 could install the training environment but could not resolve the pinned simulator Python.

On the training host, run the full input preparation directly with the framework interpreter. Check the user systemd manager from the Linux execution environment that will own the eight trainer processes. An unavailable user manager stops qualification before training.

Before a detached run on a dedicated Ubuntu host, test whether the data loader's POSIX shared memory survives the operator's last SSH logout. Start [the logout probe](ipc_probe.py) as a system service under the training user with a fresh `--output-path`, disconnect all SSH sessions for that user and read the receipt after 30 seconds. If `survived_logout` is false, apply [the same logind setting used by the Slurm bootstrap](preserve-slurm-ipc.sh) and repeat the probe with a new output path. Start training after it reports true. The data-loader feeder can lose a batch and emit a Python traceback while the optimizer continues to log updates. [Reproduction and probe results](../../../../docs/workbench/evidence/cosmos3-wam-slurm-ipc.json)

```bash
export WAM_PYTHON="$WAM_SHARED_ROOT/framework/.venv/bin/python"
systemd-run --user --scope --quiet --property=RuntimeMaxSec=10s /bin/true
"$WAM_PYTHON" "$WAM_RECIPE/prepare.py" --shared-root "$WAM_SHARED_ROOT"
```

On the evaluation host, stage `data/libero_10/`, `tokenizer/`, `vae/` and the matching training `prepared.json` under its own `WAM_SHARED_ROOT`. Preserve their bytes. Each host needs clean checkouts at the recorded framework and LIBERO revisions. On each fresh host, run the simulator setup and policy-server import check. On the evaluation host, also run the two-camera simulator probe before copying model shards.

```bash
export WAM_PYTHON="$WAM_SHARED_ROOT/framework/.venv/bin/python"
python3 "$WAM_RECIPE/prepare_simulation.py" --shared-root "$WAM_SHARED_ROOT"
(cd "$WAM_SHARED_ROOT/framework" && LD_LIBRARY_PATH= COSMOS_TRAINING=1 \
  "$WAM_PYTHON" -m cosmos_framework.scripts.action_policy_server_libero --help >/dev/null)
"$WAM_SHARED_ROOT/simulation/libenv/bin/python" "$WAM_RECIPE/simulation_probe.py" \
  --shared-root "$WAM_SHARED_ROOT" --output-path "$WAM_SHARED_ROOT/simulation/readiness"
```

Check free bytes on each selected filesystem. Historical inputs, the converted base and one terminal checkpoint total about 247.24 GB on the training host before the environment, guardrail, caches and temporary files. Each additional full RTX checkpoint needs 177.28 GB. A direct receive needs 121.41 GB on the evaluation host per model. If the evaluation host first stages a relay mirror and then runs the receiver locally, budget 242.82 GB for both copies. [Base size](../../../../docs/workbench/evidence/cosmos3-wam-b200-runtime.json) · [Checkpoint sizes](../../../../docs/workbench/evidence/cosmos3-wam-checkpoint-io/evidence.json)

### Qualify two updates and the local policy reload

On the exclusive eight-card RTX training host, set `WAM_RUN_ROOT` to a writable parent. Plan into a fresh directory for each attempt.

The native RTX run used driver 580.173.02 and PyTorch 2.10.0+cu130. On this combination, the default compiled backward kernel requested 114,760 bytes of shared memory against an SM 12.0 limit of 101,376 bytes. Disabling Inductor persistent reductions alone reproduced the failure before update 1. Use the eager-mode setting from the [Workbench DROID training recipe](../cosmos3-droid-h200/recipe.py) for this qualification. Record the setting with the run and use it on the evaluation host as well. For provisioning managed Kubernetes, use the existing [Workbench GPU driver strategy](../../../../docs/workbench/mk8s-gpu-driver-strategy.md).

```bash
export TORCH_COMPILE_DISABLE=1
export WAM_RUN="$WAM_RUN_ROOT/rtx-smoke"
"$WAM_PYTHON" "$WAM_RECIPE/recipe.py" plan \
  --shared-root "$WAM_SHARED_ROOT" --run-dir "$WAM_RUN" --name rtx-smoke \
  --launcher torchrun --hardware rtx-pro-6000 --nodes 1 --gpus-per-node 8 \
  --samples-per-rank 64 --global-batch 2048 --steps 2
"$WAM_PYTHON" "$WAM_RECIPE/qualify.py" --run-dir "$WAM_RUN"
```

`qualify.py` runs the saved launcher, the native smoke reporter, and a single policy-server reload under one 2,700-second systemd scope. Timeout kills the scope, including descendants with their own process groups. Inspect `qualification/qualification.json` for the final status and `qualification/qualification.log` for the failure boundary. The native policy server loads the model component from update 2. The verifier then hashes the full terminal checkpoint again and binds the matching digest to `qualification/native-training.json`. Retain the original node log, eight rank receipts, resolved config and `qualification/reload/`. The receiver needs the value of `source_training_report_sha256` from this passing receipt through the operator's trusted channel.

Replicated scheduler state can occupy one DCP shard while seven other rank files are empty. For each of the four components (model, optimizer, scheduler, and trainer), the RTX verifier checks that every byte range recorded in the native DCP metadata fits in its shard. A missing referenced shard or a truncated range fails verification. Empty scheduler writer files are valid when the metadata assigns them no records. The evaluation host receives `run.json`, `native-training.json` and `qualification.json` at the top of its receiving run directory. The source host keeps its two qualification receipts under `qualification/`.

### Verify the model copy before timing LIBERO

Run on the evaluation host with SSH and rsync 3 installed on both ends. Set `TRAIN_SSH` to the training host, `TRAIN_RUN` to its absolute run directory, `REPORT_SHA256` to the digest from qualification, and `EVAL_RUN` and `EVAL_OUTPUT` to fresh local paths. The receiver checks the source receipts, pulls only the model component into the receiving run, verifies every file against the training manifest, and renames the verified directory into place. A failed copy retains its own directory for diagnosis and a retry uses a fresh path.

```bash
export TORCH_COMPILE_DISABLE=1
"$WAM_PYTHON" "$WAM_RECIPE/receive_model.py" --source-host "$TRAIN_SSH" \
  --source-run "$TRAIN_RUN" --source-report-sha256 "$REPORT_SHA256" --run-dir "$EVAL_RUN" --step 2
"$WAM_PYTHON" "$WAM_RECIPE/evaluate.py" --shared-root "$WAM_SHARED_ROOT" \
  --run-dir "$EVAL_RUN" --step 2 --source-training-report "$EVAL_RUN/native-training.json" --require-transfer-receipt \
  --workers 1 --trials 1 --envs 1 --seed 42 --output-dir "$EVAL_OUTPUT"
```

This timing cohort runs the first initial state on each of ten LIBERO tasks. Reserve GPU 0 and loopback ports 8000 and 31000 for the sole server. Use `transfer.json` for model bytes, copy seconds and destination hashing. Use the evaluator's verification, server-readiness and rollout measurements separately. Size the longer job from the measured startup, warmup updates, save, reload, transfer and rollout. Steady-state throughput requires a longer run. The Slurm fleet reporter validates B200 hardware.

## Train a long run from a saved checkpoint

`recipe.py plan` binds the parent checkpoint, the sampling weight, the target
step and the input hashes to the saved plan. It records `phase.checkpoint` and
`phase.weight`. A 1,500-step continuation also binds the SHA-256 of the parent
run's `run.json` and the parent checkpoint manifest. `run-local` executes the
saved plan, so the flags used at plan time are the flags the trainer runs with.

The start step comes from the parent checkpoint. A fresh run starts at 0, a
continuation from `iter_000001000` starts at 1,000 and a continuation from
`iter_000001100` starts at 1,100. `completed_optimizer_updates` in the report is
the terminal step minus the start. Only weight 1 continues past 1,100. The 2x
arm ends at 1,100, and planning rejects weight 2 for a 1,500-step run even when
a checkpoint directory has a matching name.

Follow the [three training stages](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#continue-to-a-long-run).
A developer with a verified full 1x control can begin at stage 3. The launcher
restores the optimizer, scheduler, trainer and model. The checkpoint has no
data-loader cursor, so the seeded sample order restarts at an epoch boundary.
An uninterrupted run can see a different sequence.

Watch `ranks/<rank>.updates.jsonl` on each rank during training. For the final
stage, expect a load at 1,100 and 400 consecutive finite losses through 1,500.
Use a fresh directory after a failed launch. Only new runs with rank receipts
can produce a long-run report with `checkpoint_report.py`.

### Receive and score a reported checkpoint

Use the [scoring commands](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#score-a-verified-checkpoint)
with the trusted report digest for the chosen step. For a periodic save at
500 in a completed 1,000-update run, qualify that checkpoint separately with
`checkpoint_report.py --run-dir "$TRAIN_RUN" --step 500`.

### Recount a score on CPU

Run these commands from the repository root with Python 3.10 or later. Each
CSV covers 500 trials. Expect 429 successes and 71 timeouts at update 1,000,
then [465 successes and 35 timeouts at update 1,500](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-1500/README.md).

```bash
python3 npa/workflows/workbench/cosmos3-wam-slurm/recount.py \
  --csv docs/workbench/evidence/cosmos3-wam-rtx-libero-full500/trials.csv
python3 npa/workflows/workbench/cosmos3-wam-slurm/recount.py \
  --csv docs/workbench/evidence/cosmos3-wam-rtx-libero-1500/trials.csv
```

For your own 500 trials, keep `model-hashes.json` and the eight worker
directories beside `quality.json`. The recount checks the saved manifest
digest and every episode against the report. The receiver and evaluator
verify the model files themselves. Missing or duplicate states, simulator
errors and mismatched outcomes invalidate the evaluation. Choose a new output file.

```bash
python3 "$WAM_RECIPE/recount.py" --score-dir "$EVAL_OUTPUT" --output-csv trials.csv
```

## Four-GPU experiment

Use `--nodes 1 --gpus-per-node 4` to allocate four B200s on one host. The
launcher starts exactly four ranks, shards the model across those ranks and
checks that only four B200 devices are visible. With the default sample cap
of 64 and nominal batch of 2,048, gradient accumulation is eight. Eight GPUs
per node remains the default. Source, precision, optimizer, seed and dataset
settings are unchanged.

This option specifies active training devices, not the cloud VM shape. The
reserved B200 platform currently offers one- and eight-GPU VMs in the campaign
project. Running on four devices of an exclusive eight-GPU host still retains
the whole VM allocation. Report active training GPU-hours and provisioned
capacity separately. The [four-rank process proof and GPU telemetry](../../../../docs/workbench/evidence/cosmos3-wam-live-training-4/README.md)
establish initial native training with these settings. The attempt was cancelled
after the operator clarified the requested four-node topology. It did not finish
the schedule, timing repeats or policy evaluations. See the appended cancellation
receipt; the original capture is retained unchanged.

## Files and settings

| File | Purpose |
| --- | --- |
| `sources.json` | Immutable framework, model, tokenizer, dataset, VAE, and simulator revisions |
| `probe.py` | Actual BF16 CUDA attention forward/backward and native FP32 fused Adam update |
| `cluster.py` | Private reserved-capacity Soperator spec; 2 TiB shared jail, explicit node count |
| `prepare.py` | Pinned HF downloads, actual Parquet/camera checks, dataset hashes, DCP conversion |
| `inspect_episode.py` | Check one local LeRobot window against the RTX two-camera and action contract on CPU |
| `export_data_sample.py` | Native decoded camera/action window for the reproducible data-pipeline figure |
| `recipe.py` / `train.toml.in` | Native TOML, batch arithmetic, parent binding, Slurm launch, per-node completion evidence |
| `receive_model.py` | Source receipts, model-only transfer, per-file verification and checkpoint step selection |
| `checkpoint_report.py` | Terminal checkpoint verification and training receipt for a long run |
| `recount.py` | CPU recount from native worker summaries or a per-state CSV |
| `distributed_preflight.py` | Rank/host placement and a real NCCL all-reduce before training |
| `report.py` | Complete-checkpoint verification, timings, GPU-hours, and comparable-run speedup |
| `scaling_report.py` | Three-repeat scaling summary, run variability and actual token-work comparison |
| `profile_report.py` | CUDA trace hashes, kernel categories and overlap-aware observed busy time |
| `storage_telemetry.py` | Timestamped Linux disk counters to quantify checkpoint I/O |
| `benchmark-protocol.json` | Full schedules, repeated timing runs, separate profiles, and the 90% quality target |
| `bootstrap-controller.sh` / `slurm_controller.py` / `slurm.conf.in` | Fresh dedicated Ubuntu Slurm controller and first worker |
| `preserve-slurm-ipc.sh` | Prevent login-session cleanup from deleting batch-job shared memory |
| `ipc_probe.py` | Thirty-second background shared-memory survival check across SSH logout |
| `add_worker.py` / `bootstrap-worker.sh` / `slurm_worker.py` | Private second-worker bundle, shared storage, and native Slurm join |
| `prepare_simulation.py` / `simulation-requirements.txt` | Separate pinned Python 3.11.16 CPU LIBERO environment |
| `simulation_probe.py` | All 500 initial states and actual two-camera renders for all ten tasks |
| `simulation_client.py` | Native evaluator with restricted NumPy state deserialization |
| `evaluate.py` | Native policy servers and all ten tasks, with per-trial evidence and strict result checks |
| `quality_curve.py` | Checkpoint-linked success curve and observed training time to the first passing checkpoint |

`recipe.py plan` requires `--shared-root`, `--run-dir`, `--name`, `--nodes`, and
`--steps`. Optional `--samples-per-rank=64`, `--global-batch=2048`, `--seed=42`,
and `--profile` control the documented experiment. A run name accepts letters,
digits, underscores, and dashes.
`--launcher torchrun --hardware rtx-pro-6000 --gpus-per-node 8` selects
the single-host RTX path. `--phase-weight` (1 or 2) and `--phase-checkpoint` are
used together and bind a full training checkpoint. A continuation past 1,100
also requires `--parent-run-sha256`, the SHA-256 of the parent run's
`run.json`. The launcher rechecks the saved framework revision, input hashes,
phase hashes and checkpoint before training starts. Reusing a run directory
fails. Both 1,000 to 1,100 arms use a 100-update save interval. The control
continuation from 1,100 to 1,500 uses a 500-update interval, so its only
scheduled save is at 1,500. Training seeds are fixed without claiming bitwise identity across
different distributed topologies.

`prepare.py --shared-root PATH` must run in the pinned Linux training
environment. `--data-only` performs a CPU data check without downloading model
weights or converting a checkpoint. The data checker needs `huggingface_hub`,
NumPy, PyArrow and PyAV. It verifies raw state/action shapes and finite values,
all Parquet row/episode/task counts, both camera streams, and one decoded frame
per video file. It does **not** fully decode every video frame. Downloads use
the caller's HF configuration; `HF_TOKEN` is optional for these public payloads.
Conversion overrides the native moving processor reference with the staged
model's processor and uses the staged VAE. Training uses a separately pinned
Qwen tokenizer. Child processes receive the native virtualenv's executable path.

`export_data_sample.py --shared-root PATH --output-path FRESH_DIRECTORY` runs
the native LIBERO loader on CPU and exports its first training window. The
[data figure](../../../../docs/workbench/evidence/cosmos3-wam-data/README.md)
includes the recorded images, action arrays and regeneration instructions.

For a runtime check on an allocated B200, run in that Linux training environment:

```bash
COSMOS_TRAINING=1 LD_LIBRARY_PATH="" \
  "$WAM_SHARED_ROOT/framework/.venv/bin/python" "$WAM_RECIPE/probe.py" \
  --output "$WAM_SHARED_ROOT/runtime-probe.json"
```

This checks one visible device and refuses to overwrite an existing receipt.
It does not load WAM weights, test cross-node NCCL, or establish training capacity.

`cluster.py` requires `NPA_PROJECT_ID`, `NPA_TENANT_ID`, and
`NPA_CAPACITY_BLOCK_GROUP` from private operator configuration, plus explicit
`--name`, `--nodes`, and `--output`. It always selects non-preemptible reserved
B200 capacity in `us-central1`; NPA checks reservation ownership, available
quantity and `us-central1-b` fabric compatibility before deployment. It never
falls back to on-demand capacity. Exact IDs belong in the private generated
spec, never in Git. `WAM_SHARED_ROOT`, `WAM_RUN_ROOT`, `WAM_RECIPE`, and
`NPA_PYTHON` in the runbook are operator-selected shell paths.

At runtime, Slurm supplies `SLURM_NODEID`, `SLURM_NNODES`, and
`SLURM_JOB_NODELIST`. The batch script derives `MASTER_ADDR` from the allocation;
`MASTER_PORT` defaults to 29500 and may be overridden. It sets
`COSMOS_TRAINING=1`, `OMP_NUM_THREADS=4`, `TZ=UTC`, disables W&B, and supplies native
`LIBERO_ROOT`, `BASE_CHECKPOINT_PATH`, `WAN_VAE_PATH`, and
`IMAGINAIRE_OUTPUT_ROOT`. `NPA_WAM_RUN_DIR` is an internal preflight output path.
CUDA, NCCL, network-interface and InfiniBand settings otherwise come from the
qualified cluster environment; the recipe does not force TCP or disable IB.
If Soperator supplies a FIFO through `NCCL_DEBUG_FILE`, the launcher replaces
that logging destination with `nccl-node-<node-rank>-%p.log` in the run directory.
The FIFO reader exits after the preflight's writers close and would block the
subsequent trainer. Separate process logs preserve NCCL diagnostics without
changing the selected transport. Regular-file destinations remain unchanged.
The launcher clears the inherited `SLURM_TRES_PER_TASK` and explicitly supplies
128 CPUs and eight GPUs to `srun`. Slurm 23.11 otherwise rejects the inherited
CPU-only TRES together with `--gpus-per-task` before starting a worker.

## Native VM and evaluation additions

Follow [native-cluster.md](native-cluster.md) for the deployment used in the
campaign, including second-worker joining, accounting and cleanup.

On a **fresh dedicated Ubuntu 24.04 B200 VM**, with the qualified NVIDIA driver
and fabric manager already installed, `bootstrap-controller.sh` installs Slurm
23.11.4 and configures the first worker, controller and MariaDB accounting.
It refuses to replace an existing Slurm configuration. Set private
`NPA_SLURM_CLUSTER_NAME` and `NPA_SLURM_ACCOUNT` values before running it as the
operator user with sudo. Accounting credentials are generated on the VM and
written with mode 0600. The dedicated IPv4 firewall permits SSH, established
connections, loopback and the worker's own address. IPv6 permits SSH, loopback,
established connections and ICMPv6, denying new Slurm/NFS connections;
`persist-firewall.sh` saves both families for reboot. Required, ordered systemd
dependencies prevent Slurm, accounting, NFS and rpcbind from starting when either
restore fails. The [real systemd activation check](../../../../docs/workbench/evidence/cosmos3-wam-firewall/README.md)
injects both failures in a disposable container. This hardening postdates the
measured campaign; it is not a GPU-cluster reboot qualification. See
[native-cluster.md](native-cluster.md) for the original runtime scope.
`add_worker.py` requires unambiguous node, partition and accounting-host targets
before writing configuration, and refuses to overwrite an existing NFS export.
Multi-node joining additionally requires private peer
addresses, shared Munge credentials and a common filesystem. This research
deployment colocates the controller on a worker; it has no controller failover.

Both bootstrap scripts run `preserve-slurm-ipc.sh`, which sets
`RemoveIPC=no` in a systemd-logind drop-in and restarts that service. Without
this setting, closing the last SSH session can delete shared-memory objects
belonging to a running Slurm data loader. The campaign reproduced this failure
with a separate background process; a normal training exit status alone is
insufficient evidence. The reporter rejects Python tracebacks from worker
threads as well as failed optimizer updates.

`prepare_simulation.py --shared-root PATH` creates a fresh `PATH/simulation`
with Python 3.11.16, CPU PyTorch 2.14.0, the pinned LIBERO source and the exact
packages in `simulation-requirements.txt`. It needs `uv`, git, `libosmesa6`,
`cmake` and `build-essential`. It preserves the separate CUDA training venv.
The simulator's `LIBERO_CONFIG_PATH` and source `PYTHONPATH` are set explicitly.
The environment contains the dependencies used by evaluation; LIBERO's separate
policy-training dependencies are omitted. PyTorch retains weights-only loading.
The client permits only the NumPy constructors needed by the pinned initial-state
arrays, after checking both native source revisions. It does not enable general
pickle loading to accommodate legacy states.

Before allocating GPUs to evaluation, verify all initial states and simulator
assets with an actual CPU rendering pass:

```bash
"$WAM_SHARED_ROOT/simulation/libenv/bin/python" "$WAM_RECIPE/simulation_probe.py" \
  --shared-root "$WAM_SHARED_ROOT" \
  --output-path "$WAM_SHARED_ROOT/simulation/readiness"
```

The output directory must be fresh. Its manifest records all 500 state inputs,
twenty camera images, pixel hashes and runtime versions. This checks simulator
readiness; it does not execute or score a learned policy.

The [executed simulator check](../../../../docs/workbench/evidence/cosmos3-wam-simulation-runtime.json)
records a fresh bootstrap, all 500 finite states, twenty rendered camera frames,
and the exact dependency inventory hash. Updating the CPU environment preserved
all state values and rendered pixels. The recorded dependency scan is dated;
it is not a guarantee about future vulnerability reports.

The native policy server also initializes Cosmos Guardrail. Before evaluation,
run `npa workbench health access --capability cosmos3 --json` with the operator's
configured credential and require successful exact-payload checks. Pass the
same credential to each evaluation host through an owner-readable token file.
On the native-VM path, keep it outside the shared NFS tree. In the dedicated
Soperator jail, use a restricted operator-private directory that is explicitly
excluded from evidence exports and archives. Set `HF_TOKEN_PATH` to that file
in the actual Slurm batch script or service environment; an interactive SSH shell's credentials
do not automatically reach those processes. Keep the file's parent directory
mode 0700 and the file mode 0600. Never put the token value in job arguments,
scripts, logs or version control.

Prefetch the framework's pinned guardrail before measuring server startup:

```bash
export HF_TOKEN_PATH="$WAM_PRIVATE_HF_TOKEN_FILE"
export HF_HUB_DISABLE_XET=1
uv run --isolated --project "$WAM_SHARED_ROOT/framework/cosmos_framework/utils/hf_cli" \
  --locked --no-default-groups hf download --format=json \
  nvidia/Cosmos-Guardrail1 --repo-type model \
  --revision d6d4bfa899a71454a700907664f3e88f503950cf --include '*'
```

`WAM_PRIVATE_HF_TOKEN_FILE` is the operator-provided absolute file path on that
host. Keep both exports in the evaluation job environment. The pinned helper's
Xet client produced `Unable to parse string as hex hash value` in the live
deployment; `HF_HUB_DISABLE_XET=1` selects the documented alternative download
path without changing the pinned payload or disabling guardrails. See the
[Hugging Face environment reference](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables).
Record download time separately from model loading and trial execution.

After training, use `evaluate.py --shared-root PATH --run-dir RUN --step 500
--output-dir OUTPUT` inside an exclusive eight-GPU Slurm allocation. Run only one
evaluation per host: fixed HTTP ports 8000–8007 and rendezvous ports 31000–31007
are part of this dedicated-host launcher; concurrent evaluations are unsupported.
Repeat for
steps 1000, 1500 and 2000. It defaults to eight policy servers, eight simulator
environments per server, all ten tasks, fifty trials per task and seed 42.
`--workers` selects one to eight visible GPUs; `--trials`, `--envs` and `--seed`
are explicit experimental controls. The 500-trial qualification flag is emitted
only for fifty trials per task. Server or simulator errors fail evaluation;
they do not become policy failures. The script checks revisions and the actual
checkpoint loaded by each loopback-bound server. Native evaluation loads EMA
weights, uses thirty UniPC denoising steps and guidance 1.0.
Simulator processes use one OpenMP, BLAS and software-renderer thread each,
so parallel environments do not create nested CPU thread pools. Tracked
modifications to either pinned source checkout fail the evaluation preflight.
Single-environment requests use the native batch client's 300-second HTTP
timeout: the observed first inference required 32.9 seconds and exceeded the
single-environment client's upstream 30-second default. This transport timeout
does not limit the number of trials or the total evaluation duration. Preserve
any failed attempt separately; a request timeout cannot count as a policy failure.

`--record-rollouts --envs 1` preserves native rollout and prediction-comparison
GIFs. Upstream vectorized evaluation does not save those videos, so the script
rejects video recording with multiple environments. Keep separately recorded
illustrative rollouts distinct from the full benchmark's trial results.

After the full schedule and all four 500-trial evaluations finish, run:

```bash
"$WAM_SHARED_ROOT/framework/.venv/bin/python" "$WAM_RECIPE/quality_curve.py" \
  --run-dir "$WAM_RUN_ROOT/b200-8" \
  --evaluations "$WAM_EVAL_500" "$WAM_EVAL_1000" "$WAM_EVAL_1500" "$WAM_EVAL_2000" \
  --output-path "$WAM_RUN_ROOT/b200-8/quality-curve.json"
```

Each `WAM_EVAL_*` value selects an `evaluate.py` output directory. The tool
requires all four scheduled checkpoints and rejects mismatched runs, seeds,
model hashes, trial counts or evaluation parallelism. Keep the number of policy
servers and simulator environments fixed across checkpoints and topologies;
single-trial visual passes are a separate protocol. It uses the native UTC
checkpoint-completion events and verified process duration to report training
time with one-second
log resolution. It identifies the first evaluated checkpoint reaching 90%
success without estimating an unobserved crossing. Evaluation duration and
process GPU-hours are separate from training time. Pooled Wilson intervals
describe the recorded trial counts; they do not measure variation across
training seeds or tasks. The [executed eight-GPU reduction](../../../../docs/workbench/evidence/cosmos3-wam-quality-8/README.md)
includes every original trial result and a reproducible quality figure.

The [completed checkpoint-500 visual check](../../../../docs/workbench/evidence/cosmos3-wam-trained-visual/README.md)
records ten real closed-loop trials, four successes and six failures, trained
model hashes, B200 telemetry and native prediction-versus-simulator videos.
Its one-trial-per-task protocol is separate from the full quality benchmark.

## Measurements and cleanup

```bash
npa/.venv/bin/python npa/workflows/workbench/cosmos3-wam-slurm/report.py \
  --run-dir "$WAM_RUN_ROOT/b200-8"
npa/.venv/bin/python npa/workflows/workbench/cosmos3-wam-slurm/report.py \
  --run-dir "$WAM_RUN_ROOT/b200-16" --baseline "$WAM_RUN_ROOT/b200-8"
```

`--warmup` defaults to 50 optimizer steps. The pinned upstream timing callback
starts emitting regular measurements at step 52; shorter execution checks
cannot produce a steady-state report. This timing exclusion is independent
of the optimizer schedule's 500-update learning-rate warmup. Missing node
receipts, failed jobs,
missing NCCL evidence, gaps/duplicates/non-finite timings and incomplete final
checkpoints fail reporting. Profiling runs cannot be compared as throughput
results. Reports also retain actual processed-token throughput and native VAE
and data-preparation timers. VAE time is included in data preparation; those
timers must not be added together. No automatic extrapolation or policy-quality
assertion is emitted by the training report.

The reporter also writes `iteration-series.csv` with the selected native step
times, loss, processed tokens, and overlapping VAE/data-preparation timers.
Its SHA-256 is recorded in `measurement.json`. This numeric export lets readers
reproduce timing distributions and learning curves without publishing raw
worker logs. It keeps checkpoint-bearing iterations in the series; distinguish
them explicitly when discussing steady compute time.

The pinned trainer saves periodic checkpoints before the timing callback
records the elapsed iteration time.
Consequently, the 2,000-update series includes the writes at updates 500, 1,000,
1,500 and 2,000. A 200-update repeat saves its final checkpoint after the timed
loop: its 149 reported iterations, 52 through 200, measure steady training,
while its process duration includes the final save. The CSV's loss is the
native rank-zero callback value for the last microbatch; it is not a measured
global loss average. Token counts cover every rank and accumulation microbatch.

Every node's log is checked for Python failures and skipped optimizer updates,
including nodes that emit no rank-zero timing lines. Successful process exit
codes alone cannot qualify a run with a failed background data-loader thread.

For the campaign's steady-state comparison, plan three separate 200-update
runs per topology using fresh run names and the same settings. Run `report.py`
on each completed job before archiving its checkpoint. Given repeat directories
named as below, aggregate their saved reports and numeric series:

```bash
npa/.venv/bin/python npa/workflows/workbench/cosmos3-wam-slurm/scaling_report.py \
  --run-dirs \
  "$WAM_RUN_ROOT/b200-8-repeat-1" "$WAM_RUN_ROOT/b200-8-repeat-2" \
  "$WAM_RUN_ROOT/b200-8-repeat-3" "$WAM_RUN_ROOT/b200-16-repeat-1" \
  "$WAM_RUN_ROOT/b200-16-repeat-2" "$WAM_RUN_ROOT/b200-16-repeat-3" \
  --output-path "$WAM_RUN_ROOT/repeated-scaling.json"
```

Both `--run-dirs` and `--output-path` are required. Supplying only the three
eight-GPU repetitions produces a baseline summary with no scaling claim. The
tool requires three reports per supplied topology, matching recorded source,
batch, seed and hardware contracts, and every timing from update 52 to 200.
It verifies CSV hashes and recomputes timing/token summaries before comparison;
duplicate directories or byte-identical copied reports cannot supply repeats.
It reads saved reports without rehashing archived checkpoint payloads or
overwriting the original measurements. Both producer and reducer use `math.fsum`
for elapsed-time totals so Python floating-point summation changes do not alter
receipts. Regression tests reproduce the nine committed producer work summaries
and both documented reducer outputs. Supplying three matching 32-GPU reports adds
`comparisons_vs_8_gpus`, using the fourfold GPU ratio for efficiency and preserving
the existing eight-to-sixteen comparison.

The measured Soperator extension changes the scheduler, driver and shared
storage relative to the original native-Slurm cohort. Report its three repeats
separately instead of assuming that the reducer's recorded fields establish
an otherwise identical environment:

```bash
npa/.venv/bin/python npa/workflows/workbench/cosmos3-wam-slurm/scaling_report.py \
  --single-topology \
  --run-dirs "$WAM_RUN_ROOT/repeat-32-a-r1" "$WAM_RUN_ROOT/repeat-32-b-r1" \
  "$WAM_RUN_ROOT/repeat-32-c-r1" \
  --output-path "$WAM_RUN_ROOT/repeated-timing-32.json"
```

This mode requires one GPU topology with three compatible completed reports.
It reports repeat variability and token throughput without a scaling baseline.

The result retains each run's mean, median and p95, then reports the mean and
sample standard deviation of the three run means. That deviation describes
run variability, not a confidence interval or independent step-to-step noise.
Speedup divides the eight-GPU average run mean by the sixteen-GPU average run
mean; efficiency divides speedup by two. Pooled token throughput and the ratio
of observed token work show whether the nominally matched batches processed
comparable work. The repetitions use the same seed and do not measure
variation in policy quality across training seeds.

For a completed 110-step `--profile` run, use `profile_report.py --run-dir RUN`.
It requires actual CUDA kernels in the two active profiler steps on ranks 0,
8 and so on, and writes `profile-summary.json`. Optional `--output-path PATH`
writes a separate analysis, so an archived original report can be preserved.
Host profiler annotations define distinct steps; duplicate GPU annotations do
not count as additional steps. Kernel categories prefer CPU operators linked
by trace `External id`, with names used for NCCL and unlinked kernels. Fused
Triton kernels remain other; generated names alone do not identify one operation.
Kernel-duration sums can exceed
wall time because streams overlap; the report computes interval unions for
observed kernel busy time and never labels collective duration as exposed
communication stalls. Memory and utilization come from the separate GPU
telemetry. Keep the compressed native traces for timeline inspection.

Retain private `node-*.log`, node receipts, Slurm accounting, native resolved
config, DCP state, profiler traces, `checkpoint-hashes.json`, and
`measurement.json`. Native setup logs can capture environment and infrastructure
details; inspect and redact before publication. Upload artifacts to a private
run-scoped S3 prefix for durable cross-tool handoff. Stop only this recipe's
active jobs with `scancel`, verify they are absent from `squeue`, preserve
artifacts, then remove the dedicated native VMs and GPU cluster as described in
[native-cluster.md](native-cluster.md). For the four-node Soperator cluster,
use `npa soperator destroy` after the same cancellation and archival checks.

## Tests

```bash
npa/.venv/bin/python -m pytest \
  npa/tests/workflows/test_cosmos3_wam_slurm.py \
  npa/tests/workflows/test_cosmos3_wam_scaling_report.py \
  npa/tests/workflows/test_cosmos3_wam_worker.py \
  npa/tests/workflows/test_cosmos3_wam_add_worker.py \
  npa/tests/workflows/test_rtx_qualification.py \
  npa/tests/workflows/test_rtx_handoff.py \
  npa/tests/workflows/test_cosmos_closeout_episode.py \
  npa/tests/workflows/test_cosmos_closeout_pairs.py \
  npa/tests/workflows/test_rtx_resume.py \
  npa/tests/workflows/test_rtx_long_handoff.py \
  npa/tests/workflows/test_rtx_recount.py \
  npa/tests/workflows/test_rtx_checkpoint_report.py -q
```

The opt-in live test runs real one- and two-node jobs from a Slurm login. It
requires `NPA_INTEGRATION_E2E=1`, `NPA_WAM_LIVE_ROOT` (fresh shared run parent),
`NPA_WAM_SHARED_ROOT` (prepared inputs/runtime), and `NPA_WAM_STEPS` (explicit
training steps, at least 53 for reporting). It has no automatic timeout:

```bash
npa/.venv/bin/python -m pytest npa/tests/e2e/test_cosmos3_wam_slurm_live.py -q
```

### Reproduce phase-sampler training

Both arms start from the same **full native update-1,000 training checkpoint**. Set `DCP` to its `iter_000001000` directory. It must contain the DCP metadata and data shards for `model`, `optim`, `scheduler`, and `trainer`. A base model or the model-only copy used for evaluation cannot resume these runs. Use a checkpoint you produced or obtained from a trusted training run, together with the pinned training inputs. Planning reads the native PyTorch checkpoint metadata. The reviewed [phase labels](phase/phase-labels.json) cover 35 drawer and 35 mug-and-pudding training episodes. The sampler verifies the corpus hashes before loading it.

From the prepared training host, set `WAM_RECIPE`, `WAM_SHARED_ROOT`, and `WAM_RUN_ROOT` as in the single-host instructions. Allow about 177 GB per terminal checkpoint. Use a fresh run directory for each arm so the native trainer's latest-checkpoint pointer cannot select a different starting point.

```bash
set -eu
export TORCH_COMPILE_DISABLE=1
for weight in 1 2; do
  name="libero-phase-s42-${weight}x"
  run="$WAM_RUN_ROOT/$name"
  "$WAM_SHARED_ROOT/framework/.venv/bin/python" "$WAM_RECIPE/recipe.py" plan \
    --launcher torchrun --hardware rtx-pro-6000 --nodes 1 --gpus-per-node 8 \
    --shared-root "$WAM_SHARED_ROOT" --run-dir "$run" --name "$name" \
    --seed 42 --steps 1100 --samples-per-rank 64 --global-batch 2048 \
    --phase-weight "$weight" --phase-checkpoint "$DCP"
  "$WAM_SHARED_ROOT/framework/.venv/bin/python" "$run/recipe.py" run-local --run-dir "$run"
done
```

Both arms run 100 additional optimizer updates. Across all ten tasks, a logical epoch at weight 1 visits each of the 94,250 eligible windows once. Weight 2 repeats the 5,930 windows whose 16 actions lie wholly inside a reviewed phase of the 70 labeled episodes. Both arms use the native episode shuffle. Each run snapshots its sampler and labels and checks their hashes before preflight and training. The checkpoint has no data-loader cursor, so both arms start the same seeded sampling epoch. [Paired evaluation and replay findings](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-phase-sampler/README.md)

Use `qualify.py` for the update-2 smoke test. For updates 500, 1,000, 1,100 and 1,500, produce a passing report for the selected step with `checkpoint_report.py` as described in [Train a long run from a saved checkpoint](#train-a-long-run-from-a-saved-checkpoint). To check the published update-1,100 comparison on CPU, run the [paired report on the bundled episode records](../../../../docs/workbench/evidence/cosmos3-wam-rtx-libero-phase-sampler/README.md#reproduce-the-paired-comparison-on-cpu).

## Self-check before handing off

Before you hand this route to someone else, record these facts from your own
run. The [cookbook self-check](../../../../docs/workbench/cookbooks/cosmos3-wam-rtx-first-rollout.md#self-check-before-handing-off)
lists the same records on the scoring host.

- The checkout revision from `git rev-parse HEAD` and the revisions in `sources.json`.
- A passing `qualification/qualification.json` for the two-update smoke, with its `source_training_report_sha256`.
- Ten rows from the scored run, one per task, each with the initial state, success flag and step count.
- One `window.json` from `inspect_episode.py` with the 17 state timestamps and 16 actions you compared with your controller log.
