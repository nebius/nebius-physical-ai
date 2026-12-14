# A first scored Cosmos 3 Nano rollout on RTX

The first job trains for two optimizer updates, saves the policy, reloads it and runs one LIBERO-10 trial per task. A 520-step timeout counts as a failed trial. After this check, [train a longer run](#continue-to-a-long-run) or [score a verified checkpoint](#score-a-verified-checkpoint). You can also [check the published 500 trials on CPU](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#recount-a-score-on-cpu).

## Prerequisites

- For a CPU recount, use Python 3.10 or later and the two CSV files in the checkout. [Recount both scores](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#recount-a-score-on-cpu) before setting up a GPU host.
- For the commands below, use Bash 4.4 or later, Git, `jq` and `rsync` on Linux. For a remote source, check that the scoring host can read the training run over SSH.
- A Workbench checkout at the revision you intend to reproduce, with the framework, model, tokenizer, dataset, VAE and simulator revisions pinned in `sources.json`.
- A training host with eight RTX PRO 6000 Blackwell Server Edition GPUs, driver 580.173.02, PyTorch 2.10.0+cu130 and eager mode through `TORCH_COMPILE_DISABLE=1`.
- The separate CPU simulator environment and one GPU for ten trials or eight GPUs for 500. You can use the training host after the trainer exits. For local copies, omit `--source-host` and keep the source and destination directories separate.
- Access to the pinned guardrail cache and the Hugging Face payloads named in the recipe on both hosts.
- About 247 GB for staged inputs, the converted base and one terminal checkpoint, about 177 GB per extra checkpoint and about 122 GB on the scoring host for a direct model receive.
- A persistent session for a long run, so the eight trainer processes keep their parent after your SSH session ends.

## Start from the public recipe

Use the full commit ID of the version you intend to reproduce. Check that your revision includes `checkpoint_report.py` and `recount.py` before using the long-run commands. Set `WORKBENCH_REV` to that ID and use the same value on both hosts. Set `WAM_SHARED_ROOT` to the absolute private input directory on each host and `WAM_RUN_ROOT` to its absolute output directory.

If you are testing an unpublished patch, set `WORKBENCH_REV` to its base commit and `WORKBENCH_PATCH` to the absolute path of the reviewed patch before running the block below. Leave `WORKBENCH_PATCH` unset when the commit already includes the changes.

```bash
set -eu
git clone https://github.com/nebius/nebius-physical-ai.git
cd nebius-physical-ai
git fetch origin refs/pull/1101/head  # makes unmerged PR commits available by ID
git switch --detach "${WORKBENCH_REV:?set the full Workbench commit ID}"
test "$(git rev-parse HEAD)" = "$WORKBENCH_REV"
if [ -n "${WORKBENCH_PATCH:-}" ]; then
  git apply --check "$WORKBENCH_PATCH"
  git apply "$WORKBENCH_PATCH"
fi
export WAM_RECIPE="$PWD/npa/workflows/workbench/cosmos3-wam-slurm"
test -f "$WAM_RECIPE/checkpoint_report.py" && test -f "$WAM_RECIPE/recount.py"
```

1. **Prepare inputs.** Choose private absolute paths for the shared inputs and the fresh run directories. Follow [the pinned Linux installation](cosmos3-wam-slurm.md#2-install-the-pinned-native-training-environment) and [the two-host RTX staging commands](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#stage-the-two-single-host-runtimes). Use an account with access to the [pinned guardrail](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#native-vm-and-evaluation-additions). Verify the policy import on both hosts and the two-camera simulation probe on the evaluation host. A gated download or failed decoder probe needs fixing before training.
2. **Budget scratch.** The measured training inputs, converted base and one full checkpoint total about 247 GB before environments, caches and temporary files. Each extra full checkpoint needs about 177 GB. Allow at least 122 GB for a direct model receive or 243 GB if the receiving host holds a relay mirror and a second verified copy. Check the free space on the *actual output filesystem*. A RAM-backed checkpoint survives only while that filesystem exists.
3. **Train and reload.** On the training host use the [RTX smoke commands](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#rtx-two-update-smoke), including the IPC probe for a detached job. Use eager mode with the qualified driver 580.173.02 and PyTorch 2.10.0+cu130. Plan one host with eight ranks, two updates and seed 42, then run `qualify.py`. Use the fresh run only when `qualification/qualification.json` reports `passed`. Save that receipt and its `source_training_report_sha256` separately from the model transfer.
4. **Receive and score.** Use [the receiver and evaluator commands](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#verify-the-model-copy-before-timing-libero) on the scoring host. Pass the trusted digest to the receiver and require its transfer receipt when scoring. The receiver writes `run.json`, `native-training.json` and `qualification.json`, then `transfer.json`, to `EVAL_RUN`. Pass `--source-training-report "$EVAL_RUN/native-training.json" --require-transfer-receipt` to the evaluator. Pass `--step 2` for this route. Use one worker, one environment, seed 42 and one trial per task. Inspect `quality.json` and the worker's native task summaries. If you already have authorized access to a qualified update-2 source run and its trusted digest, start at this step after preparing the evaluation host. The public evidence contains measurements and hashes. Model weights require a separately accessible checkpoint.

After scoring, run this on the evaluation host with `EVAL_OUTPUT` set to the output directory passed to `evaluate.py`. Each row gives the task ID, initial-state index, native success flag and episode step count.

```bash
jq -r '.task_results[] | .task_id as $task | .episode_results[] |
  [$task, .episode, .success, .steps] | @tsv' "$EVAL_OUTPUT/quality.json"
```

## Continue to a long run

The smoke test checks the runtime. For a continuation, `recipe.py plan` records the parent checkpoint, sampling weight, target step and input hashes. `run-local` executes that saved plan. `checkpoint_report.py` verifies the terminal checkpoint and reloads the policy before transfer. See the [resume requirements](../../../npa/workflows/workbench/cosmos3-wam-slurm/README.md#train-a-long-run-from-a-saved-checkpoint).

A fresh base run starts at update 0, a continuation from `iter_000001000` starts at 1,000 and a continuation from `iter_000001100` starts at 1,100. Only weight 1 continues past 1,100. Set `WAM_RECIPE`, `WAM_SHARED_ROOT` and `WAM_RUN_ROOT` as above. Use a fresh run directory for each stage. Start with a verified full control at stage 3 if you already have one. A model-only copy cannot resume training. The loader starts a new seeded epoch because the checkpoint omits its position in the data stream.

```bash
set -eu
export TORCH_COMPILE_DISABLE=1
export WAM_PYTHON="$WAM_SHARED_ROOT/framework/.venv/bin/python"
```

Stage 1 trains a fresh base to 1,000. Skip it when you hold a trusted full update-1,000 checkpoint.

```bash
run="$WAM_RUN_ROOT/rtx-base-1000"
"$WAM_PYTHON" "$WAM_RECIPE/recipe.py" plan \
  --launcher torchrun --hardware rtx-pro-6000 --nodes 1 --gpus-per-node 8 \
  --shared-root "$WAM_SHARED_ROOT" --run-dir "$run" --name rtx-base-1000 \
  --seed 42 --steps 1000 --samples-per-rank 64 --global-batch 2048
"$WAM_PYTHON" "$run/recipe.py" run-local --run-dir "$run"
"$WAM_PYTHON" "$WAM_RECIPE/checkpoint_report.py" --run-dir "$run" --step 1000
```

Stage 2 runs the 1x control from update 1,000 to 1,100 with the phase sampler.

```bash
base="$WAM_RUN_ROOT/rtx-base-1000"
run="$WAM_RUN_ROOT/rtx-control-1100"
base_name="$(jq -er '.name' "$base/run.json")"
"$WAM_PYTHON" "$WAM_RECIPE/recipe.py" plan \
  --launcher torchrun --hardware rtx-pro-6000 --nodes 1 --gpus-per-node 8 \
  --shared-root "$WAM_SHARED_ROOT" --run-dir "$run" --name rtx-control-1100 \
  --seed 42 --steps 1100 --samples-per-rank 64 --global-batch 2048 \
  --phase-weight 1 \
  --phase-checkpoint "$base/output/cosmos3_wam/libero_10/$base_name/checkpoints/iter_000001000"
"$WAM_PYTHON" "$run/recipe.py" run-local --run-dir "$run"
"$WAM_PYTHON" "$WAM_RECIPE/checkpoint_report.py" --run-dir "$run" --step 1100
```

Stage 3 trains 400 more updates. Keep the passing qualification receipt separate from the checkpoint. Set `CONTROL_RECEIPT` to that trusted copy of `qualification/step-1100/qualification.json`. For an archived control, first verify the archive and all files against the original manifest. Set `CONTROL_RUN` to its restored run directory and `CONTROL_SHA256` to the independently recorded SHA-256 of its `run.json`. The launcher rechecks the checkpoint files at launch.

```bash
control="${CONTROL_RUN:-$WAM_RUN_ROOT/rtx-control-1100}"
run="$WAM_RUN_ROOT/rtx-continue-1500"
control_name="$(jq -er '.name' "$control/run.json")"
parent_sha256="${CONTROL_SHA256:-}"
if [ -z "$parent_sha256" ]; then
  parent_sha256="$(jq -er 'select(.status == "passed" and .step == 1100) | .run_sha256' \
    "${CONTROL_RECEIPT:?set the trusted control receipt}")"
fi
"$WAM_PYTHON" "$WAM_RECIPE/recipe.py" plan \
  --launcher torchrun --hardware rtx-pro-6000 --nodes 1 --gpus-per-node 8 \
  --shared-root "$WAM_SHARED_ROOT" --run-dir "$run" --name rtx-continue-1500 \
  --seed 42 --steps 1500 --samples-per-rank 64 --global-batch 2048 \
  --phase-weight 1 \
  --phase-checkpoint "$control/output/cosmos3_wam/libero_10/$control_name/checkpoints/iter_000001100" \
  --parent-run-sha256 "$parent_sha256"
if [ -n "${CONTROL_RECEIPT:-}" ]; then
  test "$(jq -er '.phase.checkpoint_sha256' "$run/run.json")" = \
    "$(jq -er '.checkpoint_sha256' "$CONTROL_RECEIPT")"
fi
"$WAM_PYTHON" "$run/recipe.py" run-local --run-dir "$run"
"$WAM_PYTHON" "$WAM_RECIPE/checkpoint_report.py" --run-dir "$run" --step 1500
```

Expected output for each stage.

| Path under the run directory | Content |
| --- | --- |
| `run.json` | Saved plan with input revisions and batch settings. Continuations include `phase.weight` and the parent checkpoint. The 1,500 plan also includes the parent run and checkpoint digests. |
| `output/cosmos3_wam/libero_10/<name>/checkpoints/iter_<step>` | Full checkpoint with `model`, `optim`, `scheduler` and `trainer` |
| `qualification/step-<step>/native-training.json` | Schema `npa.cosmos3.wam-rtx-checkpoint.v1` with `run_sha256`, `checkpoint_sha256`, `checkpoint_files`, `start_step`, `terminal_step` and `completed_optimizer_updates` |
| `qualification/step-<step>/qualification.json` | `status` set to `passed`, `step`, `run_sha256`, `checkpoint_sha256` and `source_training_report_sha256`. Stage 3 checks the run and checkpoint hashes. The receiver checks the report hash. |
| `qualification/step-<step>/reload/reload.json` | Native policy reload of the same checkpoint |

A passing 1,500 report records start 1100, terminal 1500 and 400 completed optimizer updates.

## Score a verified checkpoint

The example below reuses the training host after stage 3. Use fresh destinations for the model and score. For two hosts, set `TRAIN_RUN` to the absolute path on the training host, read `REPORT_SHA256` from its trusted qualification receipt, and set `TRAIN_SSH` to its SSH host name. Run the receiver and evaluation on the scoring host with its own `WAM_RUN_ROOT`, `WAM_SHARED_ROOT` and `WAM_RECIPE`. Pass the same step to the receiver and evaluator.

```bash
set -eu
export TORCH_COMPILE_DISABLE=1
export WAM_PYTHON="$WAM_SHARED_ROOT/framework/.venv/bin/python"
EVAL_RUN="$WAM_RUN_ROOT/received-1500"
EVAL_OUTPUT="$WAM_RUN_ROOT/score-1500"
source_args=()
if [ -n "${TRAIN_SSH:-}" ]; then
  source_args=(--source-host "$TRAIN_SSH")
  : "${TRAIN_RUN:?set the remote training directory}" "${REPORT_SHA256:?set the trusted report digest}"
else
  TRAIN_RUN="$WAM_RUN_ROOT/rtx-continue-1500"
  REPORT_SHA256="$(jq -er 'select(.status == "passed" and .step == 1500) | .source_training_report_sha256' \
    "$TRAIN_RUN/qualification/step-1500/qualification.json")"
fi
"$WAM_PYTHON" "$WAM_RECIPE/receive_model.py" "${source_args[@]}" \
  --source-run "$TRAIN_RUN" --source-report-sha256 "$REPORT_SHA256" \
  --run-dir "$EVAL_RUN" --step 1500
"$WAM_PYTHON" "$WAM_RECIPE/evaluate.py" --shared-root "$WAM_SHARED_ROOT" \
  --run-dir "$EVAL_RUN" --step 1500 --source-training-report "$EVAL_RUN/native-training.json" \
  --require-transfer-receipt --workers 8 --trials 50 --envs 1 --seed 42 \
  --output-dir "$EVAL_OUTPUT"
"$WAM_PYTHON" "$WAM_RECIPE/recount.py" --score-dir "$EVAL_OUTPUT" --output-csv "$EVAL_OUTPUT/trials.csv"
```

The receiver writes `run.json`, `native-training.json`, `qualification.json` and `transfer.json` at the top of `EVAL_RUN`. Use step 2 for the smoke test. Steps 500, 1,000, 1,100 and 1,500 each require a passing long-run report for that step.

## Common failures and recovery

| Symptom | Cause | Recovery |
| --- | --- | --- |
| Plan refuses the run directory | The path already exists, or a latest-checkpoint pointer would override the parent | Plan into a new directory |
| Plan rejects the parent digest | The digest came from a different run, or the parent `run.json` changed after verification | Recompute the SHA-256 of the trusted control `run.json` and compare it with the recorded value |
| `run-local` refuses the saved plan | The framework revision, input hashes, phase hashes or checkpoint changed after planning | Restore the pinned inputs and plan a new run |
| The trainer exits before the target step | A rank failed, the loss went nonfinite, or the data loader raised | Keep the node log and rank receipts, fix the cause and plan a new directory |
| `checkpoint_report.py` reports a missing or truncated shard | A referenced DCP shard is absent or damaged | Restore the shard from your verified copy of the checkpoint, or rerun from the parent |
| `checkpoint_report.py` cannot write its report | A partial `qualification/step-N` remains from an earlier attempt | Preserve it for diagnosis, move it aside and rerun the report |
| The receiver rejects the report digest | The digest came from a different step or run | Use `source_training_report_sha256` from `qualification/step-N/qualification.json` |
| The evaluator refuses to score | The transfer receipt is missing or a file did not match the training manifest | Receive again into a fresh `EVAL_RUN` |
| The recount disagrees with the aggregate | A row is missing, duplicated or malformed | Keep the invalid attempt, fix its cause and rerun the full evaluation in a new directory |

## Measured runtime for the first rollout

A clean run from prepared inputs passed the training supervisor on its first attempt. All eight ranks exited successfully after update 2. The native policy server loaded the model weights. The supervisor rehashed the files in all four checkpoint components and matched the digest recorded after training. Seed 42 then scored 0/10 on the second host, one initial state per task, with zero simulator or inference errors.

| Operation | Wall time | Resources |
| --- | ---: | --- |
| Training qualification, including save, hashing and reload | 9.3 min | 8 GPUs reserved, 1.24 allocated GPU-hours |
| Model-only network relay | 5.5 min | 121.41 GB |
| Receiver copy and verification | 3.5 min | Separate scoring copy |
| Checkpoint verification, server startup and ten scored rollouts | 31.5 min | 1 GPU assigned, 0.53 assigned GPU-hours |

The checkpoint files were on RAM-backed scratch. The 34.88-second save is specific to that storage. In the [earlier recovered run](../evidence/cosmos3-wam-rtx-update2.json), saving a comparable checkpoint took 596.85 seconds. The relay retry created a missing destination scratch directory before any model bytes were sent. The times above cover the successful operations. [Clean-run receipt and per-task results](../evidence/cosmos3-wam-rtx-clean-update2.json)

For comparison, the first 1,000 updates on eight RTX PRO 6000s took 27.3 seconds for preflight and 35,992.5 seconds for training (80.04 assigned GPU-hours combined). The [500-trial evaluation](../evidence/cosmos3-wam-rtx-libero-full500/README.md) took 3.98 hours on eight GPUs. The workers finished at different times and used 15.79 worker-hours in total. Holding all eight cards for the entire evaluation would use about 31.84 GPU-hours.

## Budget for the continuation and evaluation

Starting from the verified 1,100 control, one eight-GPU host took 7 hours 47 minutes through the final recount. Keeping all eight cards assigned for that time costs 62.24 GPU-hours. This excludes the original training to 1,100, staging the inputs and retaining the archive. The [1,500 checkpoint passed 465/500 trials](../evidence/cosmos3-wam-rtx-libero-1500/README.md).

| Operation | Wall time | What to budget |
| --- | ---: | --- |
| Preflight and 400 optimizer updates | 3 h 58 min | 31.80 GPU-hours on eight cards |
| Qualification, reload and rehash | 6 min 51 s | 177.28 GB for the new full checkpoint |
| Same-host model copy and verification | 3 min 18 s | 121.41 GB in the receiving directory |
| 500 trials on eight workers | 3 h 38 min | 14.12 summed worker-hours or 29.09 GPU-hours if all eight cards stay assigned |

The first two workers each ran two tasks. The other six each ran one, so they finished earlier. Use the full assignment time when pricing a whole host. Keep the parent checkpoint until you have verified a durable copy of the new one. RAM-backed files can disappear on logout or reboot.

## Inspect a demonstration before reserving training GPUs

The [worked reference](../evidence/cosmos3-wam-data/README.md) shows both camera views, timestamps, raw actions and native normalized values. The reference loader expects 20 Hz, front and wrist views, eight state values and seven action values per frame. For this dataset the actions are native-frame translation and axis-angle deltas plus one gripper command. The loader converts rotation to six values and applies the reference quantile statistics to the resulting ten-dimensional action.

With the staged framework interpreter, run the data-only preparation on CPU to download and check the reference dataset, then inspect episode 0. Run the same command with your local LeRobot v3 dataset and its episode number. Set `LOCAL_DATASET` to its absolute directory and `LOCAL_EPISODE` to an episode index present in its metadata. Use a fresh output directory under an existing parent.

```bash
export WAM_PYTHON="$WAM_SHARED_ROOT/framework/.venv/bin/python"
"$WAM_PYTHON" "$WAM_RECIPE/prepare.py" --shared-root "$WAM_SHARED_ROOT" --data-only
"$WAM_PYTHON" "$WAM_RECIPE/inspect_episode.py" \
  --dataset "$WAM_SHARED_ROOT/data/libero_10" --episode 0 --output-dir reference-window
"$WAM_PYTHON" "$WAM_RECIPE/inspect_episode.py" \
  --dataset "$WAM_SHARED_ROOT/data/libero_10" --episode 1 --start-frame 4 --output-dir second-window
```

For an optional check with your own dataset, run the following command.

```bash
"$WAM_PYTHON" "$WAM_RECIPE/inspect_episode.py" \
  --dataset "$LOCAL_DATASET" --episode "$LOCAL_EPISODE" --output-dir local-window
```

Open `front.png` and `wrist.png`. In `window.json`, compare the 17 state timestamps and 16 raw actions to your controller log. The inspector checks decoded presentation times against each camera's episode offset in its shared video file. It also shifts expected times by 25 ms and checks that the misalignment is detected. For the pinned dataset, [the native exporter](../evidence/cosmos3-wam-data/README.md) produces the converted and normalized actions for comparison.

Use your controller specification to identify units, the action frame, absolute versus relative motion and which gripper value means open. Matching array sizes and timestamps cannot establish those conventions. If your data differs, document the camera mapping or action conversion and identify matching normalization statistics and an evaluator before training. Keep local recordings and inspection outputs private.

## Self-check before handing off

Record these facts from your own run before another developer follows this guide.

- The checkout revision from `git rev-parse HEAD` and the revisions in `sources.json`.
- A passing `qualification/qualification.json` for the two-update smoke, with its `source_training_report_sha256`.
- Ten rows from the scored run, one per task, each with the initial state, success flag and step count.
- One `window.json` from `inspect_episode.py` with the 17 state timestamps and 16 actions you compared with your controller log.

These records document your own run. Independent reproduction requires another developer to repeat it with access to the same inputs.
