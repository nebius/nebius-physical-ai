# Experimental GR00T N1.5 RECAP-style advantage conditioning (round one)

[`workflows/testing/groot-n15-recap.yaml`](../../../workflows/testing/groot-n15-recap.yaml)
extends the [N1.5 offline policy-improvement workflow](groot-n15-offline-policy-improvement.md)
with a RECAP-style recipe: learn a value function from recorded episode
outcomes, label every action chunk as better or worse than expected, and train
one N1.5 policy that is conditioned on that label through an explicit text
marker. At inference the policy is asked for the positive behavior.

The offline workflow, its readiness record, and its feedback-weighted recipe
are unchanged. This workflow reuses its input contracts (shipped public
reference, declarative standard LeRobot input, or trusted custom adapter),
H.264 staging, collection-group train/eval split, train-only normalization,
resumable native trainer, matched ordinary behavior-cloning (BC) control, and
durable readback.

Everything here is offline evidence on recorded observations. It is not a
simulator or robot rollout and makes no task-success claim.

## Stages

| Stage | Hardware | What it does |
|---|---|---|
| `prepare-recap-inputs` | CPU | Runs the unchanged offline prepare contract with `feedback_mode: outcome`. |
| `recap-value` | 1 × RTX PRO 6000 | Rewards and return-to-go, frozen N1.5 features, cross-fitted distributional value model, one advantage and label per action chunk. |
| `train-recap-policies` | 1 × RTX PRO 6000 | Matched ordinary-BC control and the advantage-conditioned candidate (optionally a weighted-BC baseline). |
| `evaluate-and-export` | 1 × RTX PRO 6000 | Held-out foundation, control, positive-, and negative-conditioned `get_action`; positive-conditioned export; fresh-process reload. |
| `verify-durable-readback` | CPU | Reads every committed artifact back and checks the identity chain from labels to export. |

## Inputs: outcomes only

RECAP needs exactly one observed outcome per episode: success or failure. No
progress, keyframe, or dense label is read. The value stage stops before any
checkpoint download or GPU computation in any of these cases:

- an episode has no observed outcome;
- an episode's frames carry more than one task;
- a collection group appears in both splits;
- the conditioned `annotation.human.task_description` does not resolve from
  `task_index`.

Later stages refuse value labels computed for a different prepared manifest or
train/eval split.

## Rewards and returns

For an episode with frames `0 … T−1` of task `ℓ`:

- `r_t = step_reward` for `t < T−1` (default `−1`);
- `r_{T−1} = success_reward` (default `0`) or `failure_reward`, replacing the
  step reward. `failure_reward: auto` uses minus the longest **training**
  episode of that task;
- `G_t = r_t + γ · G_{t+1}` with `γ = recap_discount` (default `1.0`).

Per-task values can be supplied in an operator reward configuration
(`reward_config_uri`, schema `npa.groot.recap.reward-config/v1`). Tasks are
keyed by the SHA-256 of their exact `meta/tasks.jsonl` text, so task wording
never needs to appear in the workflow spec:

```json
{
  "schema_version": "npa.groot.recap.reward-config/v1",
  "discount": 1.0,
  "lookahead": "episode",
  "threshold_scope": "task",
  "default": {"step_reward": -1.0, "success_reward": 0.0, "failure_reward": "auto", "positive_fraction": 0.3},
  "tasks": [
    {"task_sha256": "<64 lowercase hex>", "failure_reward": -400.0, "positive_fraction": 0.4}
  ]
}
```

When `reward_config_uri` is set, that file replaces every `recap_*` reward
setting in the spec.

## Value model

- **Features.** The frozen base N1.5 checkpoint's Eagle backbone output (after
  its projection), mean-pooled over valid tokens, for each recorded
  observation with the plain, unmarked task text, plus the native transform's
  normalized state.
- **Head.** A small MLP produces a distribution over `value_bins` (default
  201) evenly spaced on `[−1, 0]`. Returns are mapped to that range per task
  with a support fitted on training rows only.
- **Loss.** Cross-entropy against two-hot (default) or HL-Gauss targets of the
  Monte Carlo return.
- **Held-out validation.** Early stopping uses collection groups held out from
  the training split. It never holds out the last group with a given outcome,
  so a single successful episode always remains in the fitted rows.
  If no group can be held out while preserving every outcome, fitting stops
  and asks for more collection groups instead of silently dropping an outcome.
  Training-split values are predicted out of fold
  (`value_crossfit_folds`, default 5); held-out episodes are scored by a model
  trained on the whole training split. Set `value_crossfit_folds: "1"` to
  reproduce RECAP's in-sample values explicitly.

Reported held-out value metrics include cross-entropy, MAE/RMSE, rank
correlation, and initial-state AUROC for success, next to train-only constant
and time-only baselines.

## Advantages and labels

There is one advantage per action chunk, that is, per start frame `t`:

- `recap_lookahead: episode` — `A_t = G_t − V(s_t)`;
- `recap_lookahead: "N"` — `A_t = Σ_{k<n} γ^k r_{t+k} + γ^n V(s_{t+n}) − V(s_t)`
  with `n = min(N, T−t)`. There is never a bootstrap at or past the final
  recorded frame.

For each task (or globally with `recap_threshold_scope: global`), the top
`positive_fraction` of **training** chunks by advantage are positive and the
rest negative. Ties at the boundary are negative, so the result does not depend
on row order. A task without both labels fails closed. Held-out chunks are
labelled with the training threshold for diagnostics only.

## Conditioning

The candidate sees the task text followed by a separate line:

```text
<task text>
Advantage: positive
```

or `Advantage: negative`. Every training chunk carries its own label; the
marker is inserted into the recorded instruction after
`LeRobotSingleDataset.get_step_data` and before the native N1.5 transform, so
the dataset bytes and the control's inputs never change. The same function
builds the prompt for training, held-out evaluation, and the exported
inference script. The vision-language backbone stays frozen in both arms; the
marker reaches the action head through its trainable projection, attention,
and diffusion layers.

The control trains on the same frames, seed, base checkpoint, and schedule
with the plain task text.

## Export and inference

The candidate checkpoint carries `experiment_cfg/recap_conditioning.json`,
which binds the marker contract, the chunk labels, the value model, the reward
configuration, the N1.5 source revision, and the checkpoint digest. The
evaluate stage exports a self-verifying bundle and reloads it in a fresh
process. Export v2 also includes `inference-contract.json`, derived from the
original `offline-training.json`: it records the exact `data_config`,
`embodiment_tag`, native source revision, checkpoint digest, and receipt digest.
Inference rejects different data-config selectors or embodiment tags before
importing the native runtime. Use the exact selectors from this contract:

```bash
python -m npa.workbench.groot.recap_infer \
  --checkpoint <export-dir> --groot-source <pinned Isaac-GR00T checkout> \
  --data-config npa.workbench.groot.reference_inputs:SingleWristAlohaConfig \
  --embodiment-tag new_embodiment --observation observation.npz --output action.npz
```

The script runs in the pinned native N1.5 environment on one CUDA GPU. It
loads the checkpoint with the same loader, normalization metadata, and seeded
`get_action` path that the evaluate stage uses. It defaults to the positive
marker, refuses a checkpoint without a matching sidecar, and refuses an
observation whose instruction already carries a marker. Querying the candidate
without a marker is out of distribution.

Legacy v1 exports remain verifiable as historical artifacts. To use them with
the updated inference entrypoint, re-export into a **new** directory using the
original training receipt. This is CPU file processing; it preserves weights,
normalization metadata, conditioning sidecar, and the old export. Re-export
first verifies the source bundle's original manifest and retains all its
provenance bindings. Conflicting bindings, altered source files, or a receipt
whose recorded conditioning sidecar differs are refused before creating the
new directory. Re-exporting v2 also preserves its verified inference contract:

```python
from pathlib import Path
from npa.workbench.groot.recap_infer import export_bundle, verify_export_bundle

export_bundle(
    Path("legacy-export"), Path("export-with-inference-contract"),
    bindings={}, training_receipt=Path("original-offline-training.json"),
)
verify_export_bundle(Path("export-with-inference-contract"))
```

A raw training checkpoint can derive the same contract from its own original
receipt. An absent or mismatched receipt fails closed; do not reconstruct one
from guessed settings. A data-config selector identifies trusted executable code;
keep custom adapter code and the NPA implementation at the versions used for
training. The selector check does not verify an arbitrary custom module's bytes.

## Model source and private checkpoints

`model_repository` / `model_revision` select the base N1.5 checkpoint or a
task-finetuned N1.5 checkpoint. The revision must be a 40-character commit.
Only `config.json`, safetensors weights and indexes, and `experiment_cfg/` are
downloaded, and every GPU stage re-checks the checkpoint digest.

For a private checkpoint, add `--secret-env HF_TOKEN` when submitting. Bootstrap
subprocesses do not inherit the token; the checkpoint-download stage receives it.
The workflow does not write it to argv or receipts, and download errors report
a model-identity digest instead of the repository name.

This controls environment inheritance, not isolation from other processes running
as the same user. Runtime installers, build dependencies, and declared custom
adapters execute trusted code with that user's privileges. Removing an environment
variable does not erase its original bytes from a process's operating-system
environment. Use only trusted bootstrap dependencies and adapter code.

RECAP also rejects native transforms configured with nonzero language dropout:
the explicit advantage marker must be present in every conditioned training prompt.
Verified custom adapter packages are added to the fresh export-reload process's
Python import path, just as they are in the evaluation process.

## Launch and resume

```bash
npa/.venv/bin/python -m npa workbench workflow validate-spec \
  workflows/testing/groot-n15-recap.yaml --json
npa/.venv/bin/python -m npa workbench workflow plan-spec \
  workflows/testing/groot-n15-recap.yaml --run-id <run-id> \
  --var bucket="$NPA_BUCKET" --check-render --json
npa/.venv/bin/python -m npa workbench workflow submit \
  workflows/testing/groot-n15-recap.yaml --runtime \
  --var bucket="$NPA_BUCKET" --max-wait-seconds 0 --output-format json
```

Use the [operator walkthrough](../guides/groot-n15-custom-lerobot-walkthrough.md)
for credentials, standard and custom inputs, and artifact download. To resume
after an interruption, resubmit with `--resume --resume-run "<same-run-id>"`.
Each stage reuses only identity-matched work:

- `recap-value` reuses committed features (bound to the dataset, checkpoint,
  N1.5 revision, data config, and extraction code) and a complete value commit
  with the same reward, value, and code identity;
- each training arm resumes from its own last durable trainer checkpoint, and a
  completed arm is read back instead of retrained;
- any identity mismatch, including changed reward or value settings, stops the
  stage; use a new run prefix instead of overwriting.

## Resource estimates and measured reference costs

Start with one RTX PRO 6000 with 96 GiB VRAM per GPU stage, 16 vCPUs and
180 GiB host memory. CPU prepare/readback stages use 8 vCPUs and 32 GiB host
memory. These estimates describe a 20-episode public reference: 4,947 training
frames, 2,084 held-out frames, horizon 16, batch 4, and 1,237 steps per arm.
The optional weighted baseline adds one arm's training and checkpoint storage.

| Stage | Planning estimate, including fresh setup | Historical scheduler wall | Historical peak GPU allocation |
| --- | --- | --- | --- |
| Prepare inputs (CPU) | 10–30 min | 6.3 min | Not applicable |
| Value features and fitting | 26–90 min | 47.4 min | 9.44 GB |
| Matched control and candidate training | 40–140 min | 58.7 min | 24.7 GB |
| Held-out evaluation, export, reload | 45–150 min | 148.6 min | 24.3 GB |
| Durable readback (CPU) | 10–40 min | 19.0 min | Not applicable |

Estimates are planning ranges, not deadlines. Historical measurements came from
the native reference run at source commit `cda92c89`; they do not claim another
GPU run of later validation-only changes. Scheduler wall includes pod setup and
runtime builds. Stage-body compute was 381 seconds for value, 2,341 seconds for
training, and 7,775 seconds for evaluation/export. Evaluation exceeded its
25–90 minute compute estimate; budget from the measurement rather than assuming
the estimate is an upper bound.

The retained reference artifacts occupied about 152 GB in 205 objects:
96.8 GB of trainer checkpoints, 23.7 GB per trained arm, 7.6 GB of exported
weights, and smaller feature, prepared-data and evaluation artifacts. Retained
optimizer state is a substantial part of that storage. Resource measurements
and recorded-action comparisons are not evidence of improved robot success.

## Differences from RECAP and RLinf

- The value model uses frozen N1.5 vision-language features and a small head,
  not a separately trained vision-language value model.
- Training-split values are cross-fitted by collection group by default; RECAP
  uses in-sample values.
- Two-hot targets are the default. The discount and lookahead are
  configurable; RECAP uses no discount.
- The vision-language backbone stays frozen and the marker is learned
  downstream. RECAP trains the whole model.
- There is no indicator dropout or classifier-free guidance, and
  interventions are not forced positive. These are deferred, as are N1.7 and
  automated retraining.
- Negative chunks carry an explicit `Advantage: negative` marker, as in RECAP;
  RLinf instead trains negatives unconditioned.
