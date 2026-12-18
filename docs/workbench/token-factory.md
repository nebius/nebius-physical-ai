# Nebius Token Factory integration

[Workbench docs](README.md)

For robot demonstrations with actual camera video and actions, use
[robot SDG and LeRobot export](token-factory-robot-sdg.md). `robot-sdg` routes
scene planning through Token Factory, then runs MuJoCo and physics acceptance.

Token Factory provides hosted text generation, image captioning, and scene
reasoning. Use these capabilities to annotate inputs or interpret results from
your Nebius GPU workloads. Direct CLI calls run from your machine; the
checked-in NPA workflows run their calling stages on Kubernetes CPUs.

For seed-to-training-data generation, use the
[automatically routed SDG pipeline](token-factory-sdg.md). It selects a hosted
open-weight generator per seed, reviews candidates, and exports training JSONL
with separate rejection and provenance artifacts.

The public defaults were migrated after the August 2026 model retirements. See
[the verification report](token-factory-deprecation-verification.md) for exact
IDs, observed provider differences, explicit override behavior, and vendor terms.
For measured on-demand behavior of every reachable model — latency, throughput
against the advertised rate, concurrency, structured output, tool calling,
vision, long context, and cost per unit of work — see
[the on-demand model audit](token-factory-on-demand-audit.md).

## Configure and verify the key

Complete the [installation](../install.md), then create a key in the
[Token Factory console](https://tokenfactory.nebius.com/) and enter it through
`npa configure`. The key is separate from your Nebius Cloud IAM token. See
[key setup](token-factory-key.md) for credential-file and environment options.

```bash
npa workbench token-factory status
npa workbench token-factory verify
npa workbench token-factory models
```

`status` checks local settings. `verify` makes a live model-list request and
reports `authenticated` and `model_count`; it does not test inference or
billing access. Select compatible text and vision models from your key's
catalog. The implementation defaults below are not guaranteed to be available:

| Command | Default model |
| --- | --- |
| `generate` | `nvidia/Nemotron-3_5-Lightning` |
| `caption` | `MiniMaxAI/MiniMax-M3` |
| `reason` | `MiniMaxAI/MiniMax-M3` |
| `batch-generate` | `openai/gpt-oss-120b` |
| `sdg` | Lightning router; Lightning or MiniMax generator; MiniMax reviewer |
| `robot-sdg` | Lightning router; Lightning or MiniMax scene planner; MuJoCo physics judge |

NPA reads `NEBIUS_TOKEN_FACTORY_KEY` from the environment or
`tokens.NEBIUS_TOKEN_FACTORY_KEY` in `~/.npa/credentials.yaml`. Keep the file
mode `0600`. The default API URL is
`https://api.tokenfactory.nebius.com/v1/`; use
`NEBIUS_TOKEN_FACTORY_BASE_URL` only when selecting another endpoint deliberately.

## Generate and inspect artifacts

The generation, captioning, and reasoning commands below accept local paths or
`s3://` URIs. The new `sdg` CLI uses S3 handoffs; its SDK also supports local
development files. Direct S3 calls require
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and the correct `AWS_ENDPOINT_URL`
in the process environment; their storage client does not load those values
from the NPA credential file. Supply them through your protected credential
loader. Workflow submission resolves named secrets from the selected project's
credentials instead. Use inputs you are authorized to send to the hosted model.

Set the model names selected above, then create a prompt file:

```bash
text_model="<available-text-model>"
vision_model="<available-vision-model>"
reason_model="<available-vision-reasoning-model>"
mkdir -p ./token-factory-results
cat > ./token-factory-results/prompts.jsonl <<'PROMPTS'
{"id":"pick-place","prompt":"Write a robot task instruction for moving a red block into a tray."}
{"id":"inspection","prompt":"List observable success criteria for a robot moving a red block into a tray."}
PROMPTS

npa workbench token-factory generate \
  --input-path ./token-factory-results/prompts.jsonl \
  --output-path ./token-factory-results/generations.jsonl \
  --model "$text_model" --output json
```

Each prompt is an independent request. A `.txt` file with one prompt per line
also works. Open `generations.jsonl`: it should contain one row per input with
`id`, `prompt`, and a nonempty `completion`. `generate` processes all prompts by
default.

For images, place your JPEG, PNG, WebP, BMP, or PPM files under `./frames`:

```bash
npa workbench token-factory caption \
  --input-path ./frames \
  --output-path ./token-factory-results/captions.json \
  --model "$vision_model" --output json

npa workbench token-factory reason \
  --input-path ./frames \
  --output-path ./token-factory-results/scene_reasoning.json \
  --task "Describe the scene and the steps a robot would need to move the red block into the tray." \
  --model "$reason_model" --output json
```

Captioning sends one request per image. Its request preserves your caption
instruction and appends this image-availability directive:
`If you cannot see the image pixels, respond exactly: NO IMAGE RECEIVED.` An
exact case-insensitive whole-answer match marks that image `image_unavailable`.
For presentation tolerance, the final period may be absent and the complete
answer may have one or more nested matching pairs of Markdown asterisk or
underscore emphasis, ASCII quotes, or smart quotes. The stored caption remains
the model's exact stripped answer. Longer answers, mismatched wrappers, code
wrappers, punctuation outside the wrappers, other punctuation, and paraphrases
do not match. Any legitimate complete caption that normalizes to the sentinel
can therefore false-fail, including an image whose only salient text is that
phrase. Earlier hosted evidence observed the punctuated sentinel; the composed
thinking panel also observed MiniMax's periodless sentinel for a valid blank
PNG. Both are false unavailability indications, not proof of missing image
delivery. Wrapped, nested, and emphasis variants remain deterministic local
controls, not observed hosted outputs.
The command continues through every selected image once, writes the complete
failed result, and exits 1 if any image was unavailable. It does not silently
retry the sentinel. This persistence guarantee is specific to cooperative
sentinel responses: provider/configuration exceptions and storage-write failures
can abort before a result is saved.

Reasoning sends the selected images together with the task. Neither command
reads video files directly; extract frames first. Check saved results against
the source images:

`caption` leaves thinking control unchanged unless `--thinking` or
`--no-thinking` is explicit. The built-in Lightning, MiniMax, and exact
`Qwen/Qwen3.8-27B` profiles already disable thinking with their verified
model-specific fields; Qwen uses `chat_template_kwargs.enable_thinking=false`.
Other selected models receive the generic `thinking` field only after an explicit override,
except known `reasoning_effort` profiles such as Kimi-K3: those reject either
boolean override before inference, rather than send an unsupported template
field while silently retaining the existing effort. Omitting the option keeps
their model-specific defaults; direct client callers may set `reasoning_effort`
through `extra` explicitly.
Use `--no-thinking` when a reasoning-capable vision model returns no visible
caption. Use `--thinking` only deliberately: reasoning can consume the output
allowance and still leave no visible caption. A provider may reject or ignore a
control it does not support. Rejected requests and empty or reasoning-only
answers fail; silently ignored controls that still produce visible text cannot
be detected, so control compliance is not validated. This option
is available to direct CLI, workbench, and SDK callers; the existing
`workbench.token_factory.caption` workflow toolRef does not expose it.

| Artifact | Check |
| --- | --- |
| `captions.json` | `image_count` matches the attempted inputs; `failed_count` is zero; every entry has `status: completed`, names an image, and has a useful `caption`. |
| `scene_reasoning.json` | `images` names the intended inputs and `analysis` addresses the supplied `task`. |

The default image limits are 50 for `caption` and 8 for `reason`. Set
`--max-images` to your intended input count when processing more. A directory
output appends the filenames shown above. Use an explicit `.json` filename
for caption/reason results or `.jsonl` for generations. `--output json` formats status on stdout;
`--output-path` controls the saved artifact.

**`--dry-run` still calls the model.** It only skips saving the result. A caption
sentinel is still emitted and exits 1 during a dry run, but no artifact is
written. Use `workflow validate-spec` or `plan-spec` for static workflow checks.

Scene reasoning produces a proposed plan. To score observed rollout frames
against a task, use `npa workbench vlm-eval run --backend api`; see the
[rollout cookbook](cookbooks/tokenfactory-compute-combos.md). A generated plan
does not establish task success.

Hosted VLM judges require complete JSON, boolean `success`, a finite numeric
score in `[0, 1]`, a nonempty rationale, and a completed provider response.
MiniMax uses prompted JSON because its constrained JSON modes were malformed
in the verified scope; invalid output is rejected without score repair. Results
preserve the requested `model` and separately report the actual `served_model`.
Every hosted model ID must match the provider response exactly, including IDs
without a registered request profile. An alias that resolves to a different
model is rejected; select the provider's canonical model ID instead.
The Qwen direct-output profile is an explicit request profile, not a default
model selection or a workflow-readiness claim.

When `moonshotai/Kimi-K3` is explicitly selected for hosted VLM evaluation, NPA
requests low reasoning effort and leaves fixed sampling and output-token limits
unset so the response allowance remains available for visible JSON. The
returned model must match the requested Kimi-K3 ID exactly. Model availability
remains key-scoped; verify it with `npa workbench token-factory models` before
inference.

VLM evaluation records the effective generation settings, including Kimi's
`reasoning_effort`, together with frame hashes and the exact provider response.
Request evidence excludes authentication headers. The same provenance path
preserves the existing request format for other hosted models. Self-hosted
endpoints still record the actual served identity separately from the requested
alias.

## Batch generation

`batch-generate` submits text prompts asynchronously and writes the same JSONL
row format as `generate`. Batch access is a separate model entitlement, so a
model working for direct generation may still be rejected for batch.

```bash
npa workbench token-factory batch-generate \
  --input-path ./token-factory-results/prompts.jsonl \
  --output-path ./token-factory-results/batch/generations.jsonl \
  --model "<batch-enabled-text-model>" --no-wait --output json

npa workbench token-factory batch-status \
  --operation-id "<operation-id-from-submit>" \
  --output-path ./token-factory-results/batch/generations.jsonl \
  --wait --output json
```

Submission writes a `batch_operation.json` handle beside the eventual output.
Without `--no-wait`, submission waits for collection; `batch-status` without
`--wait` reports the current state. Pending is not completion. Check
`request_counts` and the collected `failures`, then inspect saved rows.
The completion window is a service deadline, not expected response latency.
Batch does not provide image captioning.

Request and response datasets are deleted after results are collected unless
`--keep-datasets` is set. A pending operation still needs its request dataset.
If the service rejects or cannot execute batches, follow its reported error and
cancel your pending batch through the provider before switching to `generate`.

## Run a workflow on Nebius

The files under `workflows/` are
`npa.workflow/v0.0.1` specs. Submit them through NPA, which renders SkyPilot
tasks. Passing these files directly to `sky jobs launch` does not work.

Complete [Workbench setup](getting-started.md), including the selected
Kubernetes context, writable S3 storage, and `npa skypilot bootstrap`. Upload
the prompt file to the S3 URI you supply below. Replace the placeholders and use
the same config overrides for planning and execution:

```bash
spec=workflows/testing/token-factory-generate.yaml
bucket="<your-bucket>"
run_id="<unique-run-id>"
prompts_uri="s3://${bucket}/inputs/prompts.jsonl"

npa workbench workflow validate-spec "$spec"
npa workbench workflow plan-spec "$spec" --run-id "$run_id" \
  --var "bucket=${bucket}" --var "prompts_uri=${prompts_uri}" \
  --var "generate_model=${text_model}" --json

npa workbench workflow submit "$spec" \
  --project "<project-alias>" --infra "k8s/<context>" \
  --run-id "$run_id" --stage-src \
  --var "bucket=${bucket}" --var "prompts_uri=${prompts_uri}" \
  --var "generate_model=${text_model}" \
  --secret-env NEBIUS_TOKEN_FACTORY_KEY \
  --secret-env AWS_ACCESS_KEY_ID --secret-env AWS_SECRET_ACCESS_KEY
```

`--stage-src` stages the current package for the calling stage. `--secret-env`
takes credential names, never values. For a rendered preview, add `--plan-only`
to the same submit command. Config keys are case-sensitive: `bucket`,
`prompts_uri`, and `generate_model` are declared by this spec.

The default result is
`s3://<your-bucket>/runs/<run-id>/token-factory/generations.jsonl`.
Use `workflow status`, `logs`, and `artifacts` with the returned run ID and
selected project, as described in the [run lifecycle](../run-lifecycle.md).
Verify the saved output after the stage succeeds. See the
[composition guide](composing-cloud-and-token-factory.md) for GPU producer and
hosted consumer stages.

## Python integration

The SDK wrapper performs the CLI operation, saves the artifact, and prints its
status; it returns `None`. Select an available model as above:

```python
from npa.sdk.workbench import token_factory

token_factory.generate(
    input_path="./token-factory-results/prompts.jsonl",
    output_path="./token-factory-results/sdk-generations.jsonl",
    model="<available-text-model>",
    output="json",
)
```

The `caption` SDK wrapper preserves the CLI failure signal: a cooperative
sentinel writes the failed artifact and prints its status (JSON with
`output="json"`) before raising
`typer.Exit` with `exit_code == 1`. Catch that exception to inspect the saved
partial result; it is not a returned success value. With `dry_run=True`, the
failed status is printed and the same exception propagates, but no artifact is
written. Configuration/provider failures also use exit code 1 and are
distinguished by their error output, not by a successful result payload.

For in-memory results, use `generate_text`, `caption_images`, or `reason_scene`
from `npa.workbench.token_factory`. These return dataclasses; persistence
requires the corresponding `write_generations`, `write_captions`, or
`write_reason` function. `TokenFactoryClient.chat_completion_text` returns text
without creating an artifact.

## Troubleshooting and validation

| Symptom | Next step |
| --- | --- |
| Key missing | Run `npa configure`, then `token-factory status`. |
| Authentication fails | Check that you supplied the Token Factory key, not an IAM token; check revocation and project access. |
| Model or inference request rejected | Check `models`, the returned error, and your project's inference/billing entitlement. |
| Workflow says the key is required | Include `--secret-env NEBIUS_TOKEN_FACTORY_KEY` on `workflow submit`. |
| S3 read/write fails | Check storage credentials, endpoint, bucket, and input objects; direct calls need AWS variables in their process environment. |
| Batch remains pending | Inspect `batch-status` and provider status; acceptance alone does not prove execution. |

With the real key already configured in the process environment, run all three
migration suites and provider contract checks from the repository root:

```bash
npa/.venv/bin/python npa/scripts/token_factory_live_recheck.py \
  --evidence-dir "$NPA_PRIVATE_EVIDENCE_DIR"
```

Use a new private evidence directory for every invocation. The entrypoint
requires the key and fails if any test fails or skips; a configured but
unavailable default is an error. Ordinary pytest invocations remain able to
skip without credentials, so their skipped tests are not provider proof.
The [protected provider workflow](../testing/token-factory-live-contracts.md)
uses this same entrypoint, verifies a missing key fails closed, and rechecks
model availability, thinking controls, complete outputs, MiniMax JSON behavior,
and Kimi-K3 visual verdicts for completed and incomplete diagrams. Kimi is an
explicit required model in that lane; lack of access fails instead of skipping.
Its daily schedule activates only after the workflow reaches `main`.

GPU served-model provenance uses the separate
[operator provenance lane](cookbooks/vlm-eval-loop-runbook.md#live-provenance-verification),
with private local fixtures, endpoint credentials, and explicit resource lifecycle.
