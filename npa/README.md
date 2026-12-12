# npa

`npa` is the Nebius Physical AI CLI and Python package. Its primary command
namespace, `npa workbench`, runs robotics training, simulation, perception,
world-model generation, dataset curation, and evaluation on Nebius. Workbench
tools compose through S3 artifacts and `npa.workflow/v0.0.1` specifications
executed through SkyPilot.

Start with the [Workbench guide](../docs/workbench/README.md), choose a workload,
and follow [installation](../docs/install.md) and
[project setup](../docs/configuration.md) before provisioning its GPU resources.
The [command reference](../docs/cli/workbench.md) lists the installed tools;
`npa workbench <tool> --help` exposes each tool's actual commands.

Sim2Real's `rerun regen` and `rerun serve --local-record` operate on existing
artifacts without resolving execution image defaults. Regeneration therefore
remains available after an old runtime is quarantined. Executing new workloads,
including `rerun heldout-only`, still requires qualified component images.
For `rerun regen` and `rerun heldout-only`, explicit `--s3-bucket` and
`--s3-endpoint` override their corresponding project coordinates. With
`--project`, a complete isolated project record supplies the remaining bucket,
endpoint, and client credentials; an unknown or incomplete record refuses rather
than falling back to host credentials or environment settings. Without
`--project`, the existing Sim2Real environment settings apply. For `workbench
health sim2real`, `--project` applies when the selected checks include `s3`: it
supplies the reachability-probe target and isolated credentials unless the
corresponding S3 flag is explicit. It has no effect on selections without `s3`.
See the [Sim2Real guide](../docs/workbench/guides/sim2real-workflow.md).

Existing-project setup supports project-admin credentials. Agent setup,
`provision-if-absent`, and direct `cluster up` share the same quota scope rules:
only a tenant-level IAM denial permits fallback to the exact project's complete
quota catalog. Existing project rows with an omitted optional limit impose no
additional project cap; explicit limits and incomplete evidence still block.
Strict GPU reservations can likewise use an active allowance for the exact
reservation under that project. NPA reports the unavailable tenant view;
Nebius still enforces tenant limits, reservation compatibility and free capacity
at apply time. No tenant-wide grant is added during setup.

Fleet applies the same fallback to verified existing projects, combining every
selected cluster and pending bucket in each project before checking its cap.
Creating projects still requires tenant evidence. Reserved Soperator workers
can use project allowances with explicit immutable reservation IDs; resolving
reservation names requires tenant inventory. Legacy shared-filesystem creation
uses the same scoped quota parser. A readable tenant constraint remains enforced
even if a different tenant inventory API is denied.
Creating a legacy shared filesystem requires a resolved tenant and region;
missing identity now stops provisioning before apply.

Sim2Real's `rerun regen` and `rerun serve --local-record` operate on existing
artifacts without resolving execution image defaults. Regeneration therefore
remains available after an old runtime is quarantined. Executing new workloads,
including `rerun heldout-only`, still requires qualified component images.
For `rerun regen` and `rerun heldout-only`, explicit `--s3-bucket` and
`--s3-endpoint` override their corresponding project coordinates. With
`--project`, a complete isolated project record supplies the remaining bucket,
endpoint, and client credentials; an unknown or incomplete record refuses rather
than falling back to host credentials or environment settings. Without
`--project`, the existing Sim2Real environment settings apply. For `workbench
health sim2real`, `--project` applies when the selected checks include `s3`: it
supplies the reachability-probe target and isolated credentials unless the
corresponding S3 flag is explicit. A selection without `s3` refuses `--project`
with an explicit error.
`--s3-prefix` is an execution-config seam. An S3 reachability check accepts it
but probes only the bucket and endpoint; image-independent selections that
include none of `s3`, `config`, or `registry` refuse it.
See the [Sim2Real guide](../docs/workbench/guides/sim2real-workflow.md).

Optional [Workbench access](../docs/workbench/team-access.md) adds CLI/API/SDK shared
execution through `npa workbench submit`, `runs`, `run`, and `whoami`, and the
existing `npa.sdk.workbench.team` SDK. Administrators use `npa workbench access`.
The same commands serve individual and shared installations; `npa workbench team`
remains a compatibility alias with the same saved accounts and run receipts.
Use the [setup and usage guide](../docs/workbench/shared-workbench-quickstart.md)
for the operator installation order, both login methods, coding-agent access,
and existing clusters. `submit` starts an execution, `runs` lists executions,
and `run RUN_ID` inspects or manages that one execution.
Administrators create local users and groups, then assign explicit personal
namespaces, GPU allocations, and scoped artifact storage. Users receive
revocable personal key files for submit, status, logs, and artifacts; they do
not receive scheduler or cluster credentials. Set `account_namespace` once to
enable persistent local accounts through `npa workbench access account`.
External JWT identities can be explicitly linked later without changing local
ownership or allocations. Workbench access has no standalone portal or browser-login
flow. `npa workbench whoami` and `TeamClient.whoami()` report the same
personal permissions; see the [local account and key guide](../docs/workbench/team-identity.md).
Sign in once with `npa login --endpoint <workbench-HTTPS-endpoint> --token-file <key-file>`
or `npa login --endpoint <workbench-HTTPS-endpoint> --nebius`. The latter uses official
Nebius browser sign-in and automatic CLI token refresh for a linked local
account; no manual IAM-token files are needed. Both remember the connection and
unambiguous workspace/cluster placement, so the next command can be
`npa workbench submit --spec workflow.yaml`. Repeating it recovers the same
run; add `--new-run` to deliberately repeat an acknowledged submission.
`--profile` selects named connections, `--ca-file` trusts an administrator's
private CA, and `npa logout` forgets the local connection. Private saved state
uses `$NPA_CONFIG_DIR/team` or `~/.npa/team`. Agents can use the same saved login
through `npa.sdk.workbench.team.connect()`. Native Nebius verification remains
mutually exclusive with generic JWT identity mode and never imports cloud roles
as Workbench grants.

The server can stay on Nebius while workloads use other enrolled Kubernetes
clusters. `npa workbench access export-connections --config <runtime-policy.yaml>
--output-dir <new-private-directory>` prepares gateway and scheduler connections
with server paths (default `/etc/npa-team`; override with `--server-directory`).
`npa workbench access check-clusters --config <server-policy.yaml>` verifies access
and allocation boundaries from the server environment. Both functions are also
available in `npa.sdk.workbench.team`. The server includes the AWS CLI for EKS
authentication; provider credentials are supplied privately at runtime. See the
[external Kubernetes guide](../docs/workbench/external-kubernetes.md) for EKS,
credential refresh and network requirements. Direct cloud VMs remain unsupported
by this shared execution boundary.

`npa workbench access setup --input-path <private-setup.yaml> --output-path
<private-installation.json>` deploys the shared HTTPS gateway, creates its
Nebius LoadBalancer, and retains the address. It uses operator cloud/Kubernetes
credentials and existing server/TLS/state resources; no personal key or VDI
client is required. See [shared server setup](../docs/workbench/team-access.md#deploy-and-qualify-the-service)
for ownership checks, retries, and qualification.

The [Marble quadruped workflow](../docs/workbench/guides/marble-warehouse-quadruped.md)
reuses a generated warehouse and captures a simulated Go1 on one Nebius GPU.
Its `motion_profile=turnaround` and `speed_mps=1.2` workflow defaults add fast
aisle traversals and physical U-turns. Direct CLI/SDK callers retain
`motion_profile=straight` and `speed_mps=0.35`; select `--motion-profile
turnaround --speed-mps 1.2` to enable the patrol. The standalone HTML embeds
the resulting videos and measured motion for offline playback.

Sim2Real's `rerun regen` and `rerun serve --local-record` operate on existing
artifacts without resolving execution image defaults. Regeneration therefore
remains available after an old runtime is quarantined. Executing new workloads,
including `rerun heldout-only`, still requires qualified component images.
For `rerun regen` and `rerun heldout-only`, explicit `--s3-bucket` and
`--s3-endpoint` override their corresponding project coordinates. With
`--project`, a complete isolated project record supplies the remaining bucket,
endpoint, and client credentials for `regen` and its CLI-side artifact work in
`heldout-only`; the submitted held-out evaluation stage keeps its configured
workload storage authority and does not receive those project client credentials.
An unknown or incomplete record refuses rather than falling back to host
credentials or environment settings. Without `--project`, the existing Sim2Real
environment settings apply. `rerun serve --project` retains its legacy
saved/default-project and environment fallback behavior. For `workbench
health sim2real`, `--project` applies when the selected checks include `s3`: it
supplies the reachability-probe target and isolated credentials unless the
corresponding S3 flag is explicit. A selection without `s3` refuses `--project`
with an explicit error.
See the [Sim2Real guide](../docs/workbench/guides/sim2real-workflow.md).

`npa workbench vlm-eval review-visual` and its SDK write a separate private rich
visual audit. Choose an exact hosted model, neutral task, and fresh output path;
optional `--baseline-path` compares both sources in both A/B orders. See the
[visual-review guide](../docs/workbench/vlm-visual-review.md) for all options and
the retained limitations. These records never affect the completion score or gate.

VLM `--frame-selection sequence` samples uniformly. For known-count inputs,
`keyframes` allocates half its frame budget to a terminal window covering at
least the final 10%, widening when needed for unique samples. Both include the
first and final frame when at least two are selected. This is temporal sampling,
not event detection; unknown-count video compatibility is unchanged. See the
[sampling evidence](../docs/workbench/evidence/vlm-frame-selection-semantics.md).

The [NuRec sample workflow](../docs/workbench/guides/neural-reconstruction.md)
and [four-camera warehouse workflow](../docs/workbench/multicamera-rgbd-capture.md)
download public sample data automatically and publish compact, offline
`reports/index.html` previews beside their complete artifacts. NuRec's public
PPISP sample is pinned; `nurec check --revision` and `nurec fetch --revision`
select another revision, with `NPA_NUREC_DATASET_REVISION` as the direct CLI/SDK
default and `config.dataset_revision` as the workflow setting. Stage the
reviewed checkout so GPU and CPU viewer stages execute the same source.

Durable workflow diagnostics and stage logs use conservative credential
redaction: URL user information, complete query strings, and bearer-like values
are removed even when they could be harmless prose. Storage ownership recovery
rejects explicit credential assignments, recognized tokens and private keys;
other reasons are accepted and stored with that same conservative redaction.
Use an unsigned evidence URL without a query to retain a navigable reference.

[flex-pi inference](../docs/workbench/flex-pi.md#cli-and-sdk) emits one JSON
document on stdout (`--output-format json`, the default); runtime diagnostics
go to stderr.

[Flex-Pi public training](../docs/workbench/flex-pi.md#public-yam-training)
uses a pinned real YAM dataset on four GPUs with effective batch 96. Run
`npa workbench flex-pi train --output-path s3://<artifact-bucket>/<run-prefix>`
inside the documented GPU workflow; `--mode profile` measures the same workload
before a complete training epoch. Outputs include full validation and a fresh
checkpoint-resume check. `--dry-run` returns the fixed contract without GPUs.
`--memory-fill` (`config.memory_fill` in workflows) defaults to `on`; `off` is
an unqualified candidate that requires verified normalization and exact parity
checks before execution.
`--activation-checkpointing` (`config.activation_checkpointing`) defaults to
`on`. Selecting `off` retains activations instead of recomputing them during
backward, using more GPU memory. Qualify each memory policy with a profile,
numerical parity and fresh resume before a full epoch; durable checkpoints
remain enabled with either policy.
`--microbatch-per-rank` (`config.microbatch_per_rank`) accepts `1` (default)
or `3`, with 24 or 8 accumulation steps respectively. Both keep effective
batch 96 and the complete 36-sample epoch tail. Larger microbatches use more
memory and can change numerical results; qualify the selected configuration
with a profile, fresh resume and held-out validation before accepting it.
`--cuda-graphs` (`config.cuda_graphs`) defaults to `off`. The experimental
`mot` option captures mixed-attention training with the pinned Torch 2.7.1
native CUDA graph API and requires `--activation-checkpointing off`. Input
preparation, noise sampling, validation and optimizer updates remain eager.
Capture failures are errors; every rank must report native forward and
backward graph replays. Qualify the GPU trace, numerical results, full held-out pass
and fresh resume before accepting a performance claim.

The four-host B300 workflow sets `config.training_nodes: "4"` and requests one
GPU on each host. `NPA_FLEX_PI_NODE_COUNT` comes from the resolved workflow
resources; the adapter checks SkyPilot's allocation and publishes only from
node zero. Provide the same original normalization and run `profile-resume`
before a full epoch. The [training guide](../docs/workbench/flex-pi.md#public-yam-training)
documents the per-host checkpoint join, runtime variables and topology caveats.

The package also provides project provisioning, storage, artifact conversion,
viewers, and an agent interface. Python access includes typed clients, shared
implementation functions, and wrappers around CLI callbacks; available imports
and return types vary by tool. See the
[CLI / SDK / workflow walkthrough](../docs/workbench/cli-sdk-yaml-walkthrough.md)
before integrating a tool programmatically.

PAIDF's native Nano structural generation now seals verified per-variant
receipts so a recovered worker can reuse complete clips from the same run.
The workflow's immutable `NPA_TASK_IMAGE` enables this path; standalone calls
without that image identity, mutable image references, and custom checkpoints
continue fresh generation. Set `variant_recovery=disabled` to intentionally
regenerate after an operational runtime change.
`NPA_COSMOS3_NANO_REVISION` is the internal full Hugging Face revision handoff
from the sealed batch to the native interpreter, with no operator default.
Let the coordinator set it. See the [recovery contract](../docs/workbench/guides/paidf-cosmos3.md#native-variant-recovery)
for the source, weight, control and artifact checks and live qualification.

For a first contest evaluation, use the [one-file BEHAVIOR DEV setup](../docs/workbench/challenge-onboarding.md)
through `npa workbench workflow challenge init`, `check`, and `prepare`.
The same helpers are available in `npa.sdk.workbench.workflow_challenge`.
For resumable contest evaluations, see the [BEHAVIOR campaign guide](../docs/workbench/behavior-campaign.md).
It documents case ownership, verified results, and workflow task activity. The
guide also documents the CPU-only `policy-identity-inspect` internal command for
checking checkpoint and serving digests before simulator allocation. The
optional `NPA_WORKFLOW_TASK_ACTIVITY_LIVE_CONFIG` environment variable points to
private JSON settings for the read-only live status regression; it is unset by
default and submits no work.

Campaign workers can serve a parity-qualified selected Comet export with
`--policy-kind comet-trained`. This kind requires the four managed policy paths,
`--policy-task-name`, and `--policy-trained-input-root`; the input root contains
the provider-read parity originals and selected-reader record. The checkpoint
path contains the admitted BF16 `params/` tree and its exact normalization asset.
The execution variant defaults to `native`, which is the only accepted value for
this policy kind. See the
[selected trained-Comet contract](../docs/workbench/behavior-campaign.md#prescribed-non-reporting-train-panels)
for the admission boundary and derivative-checkpoint limitations.
Recorded `comet-trained` TRAIN runs may use `--policy-prompt-override` to test
one frozen literal prompt while retaining the admitted task slug as the wrapper
metadata lookup key. The option requires `--train-experience` and a
non-reporting TRAIN panel; omitting it uses the released task-mapping
instruction. DEV and REPORT reject it. The campaign guide documents the
serving-identity and recording contract.

Released Comet12 params checkpoints use the distinct TRAIN-only
`--policy-kind comet-released`. This admission requires
`--policy-released-binding` and `--policy-released-input-root`, rechecks the
complete public checkpoint inventory and archive, and binds the exact TRAIN
panel, evaluator, RNG, normalization, tokenizer, task mapping, and serving
sources before startup. It records inference experience and does not claim an
optimizer or resumable TrainState.

The unchanged Native RLC policy has a separate audit-only TRAIN recorder.
Pass `--native-train-trace --native-train-admission PATH` with
`--policy-kind rlc` and the `native` execution variant. The admission is
required and binds the frozen TRAIN panel, Native checkpoint/source, and
official semantic-label implementation. This mode records lossless allowed
decision observations, raw 30-action model chunks, raw post-wrapper 20-action
chunks, every float32 returned/applied action, and the final allowed observation. It
keeps Native stage, grasp, inside, and official-Q labels separate from policy
inputs. It cannot be combined with Comet `--train-experience`, DEV, or REPORT.
See the [Native RLC TRAIN trace contract](../docs/workbench/behavior-campaign.md#native-rlc-train-semantic-traces).

Fleet recovery can remove a failed CPU pool without charging unchanged reserved
GPUs against free capacity again. The requested CPU count must be zero, every
other rendered capacity setting must match, and fresh provider evidence must
verify the retained pools and the removed CPU group's Terraform ownership.
Unknown identity or GPU growth still requires the normal capacity preflight.

For [Isaac Arena footage](../docs/workbench/isaac-arena.md#supported-policies),
`npa workbench isaac-arena evaluate --record-video --video-profile film`
requests native 4K capture with additional physics-frozen settling renders.
`standard` remains the default; workflows opt in with `config.video_profile`.
The updated capture runtime must be present in the selected image or a recorded
source overlay. Retained live output can be checked with
`NPA_INTEGRATION_E2E=1 NPA_ARENA_FILM_RESULT=/path/to/result.json npa/.venv/bin/python -m pytest npa/tests/e2e/test_isaac_arena_film_capture_live.py -q`.
That check reads the complete downloaded output bundle and launches no new job.

For shared Kubernetes clusters, use [team namespaces](../docs/workbench/namespaces.md) to configure
namespace selection and private SkyPilot contexts with `npa workbench namespace`.

## Install

For a persistent remote development environment, use
[`npa tools desktop`](../docs/tools/development-desktop.md). This operator tool
installs VS Code and Codex on an existing Ubuntu VM, provides a sharp browser
desktop with adjustable workspace size, and can enable authenticated HTTPS on a
public IP. Its setup and operation commands live under `npa tools`.
The browser desktop shares text with your device through copy/paste shortcuts
and **Paste** / **Copy to device** controls, with a manual clipboard fallback.
`npa tools desktop chat-setup --connect-vscode` adds authenticated mobile Codex
chat to the same HTTPS gateway; `npa tools desktop open --chat` opens it. Mobile
and VS Code share conversations, model/reasoning selections, and live activity.
The shared runtime setting covers desktop VS Code and Remote SSH clients on the VM.
Cloud chat setup also enables a persistent browser sign-in, automatic phone
routing to chat, and an installable Home Screen app using the same login.
`npa tools desktop chat-setup --local` attaches the same interface to existing Mac
sessions, including native VS Code views of mobile-owned running chats. Add
`--gateway-ssh-host <alias>` to use an existing authenticated gateway.
`npa tools desktop optimize --ssh-host <alias>` reduces desktop effects for faster
clicking and typing while preserving the running session and display resolution.

From the repository root, with your virtual environment active:

```bash
pip install -e npa
npa --version
npa workbench --help
```

The base package includes the non-GPU Workbench dependencies, including
FastAPI, LanceDB, and Rerun. Local engine extras such as `npa[genesis]`,
`npa[groot]`, and `npa[sonic]` are needed only when running those engines in
your Python environment; remote workloads use their container dependencies.
See [installation](../docs/install.md) for supported platforms, virtual
environments, and the separate SkyPilot environment.

For experimental real-data GR00T N1.5 policy improvement, use the
[offline policy improvement recipe](../docs/workbench/cookbooks/groot-n15-offline-policy-improvement.md).
Its runtime-local `python -m npa.workbench.groot.offline` entrypoint prepares
success/failure or per-frame progress weights, trains in a separate pinned
native N1.5 CUDA environment, and compares recorded matched policy trials.
It does not change the promoted N1.7 fine-tuning image or require simulation.

Cosmos checkpoint fetch supports the current Hugging Face `hf` CLI and older
`huggingface-cli` environments, including installations whose scripts are absent
from `PATH`. Self-hosted Cosmos Reason supports the official Reason1 7B and
Reason2 8B/2B models at reviewed immutable revisions. Custom remote repositories
still require `NPA_COSMOS_REASON_MODEL_REVISION` set to a full 40-character commit
SHA; model and processor loading keeps remote code execution disabled.

The cluster GPU smoke manages an owned SkyPilot API session through workload
cleanup; see [SkyPilot setup](../docs/orchestration/skypilot-setup.md#verify).
GPU submission also checks reviewed SkyPilot bridge labels after node replacement;
native Ready/allocatable GPU capacity alone does not establish placement. See the
same setup guide for the exact-context repair and supported workflow resume.
The [PAIDF starter guide](../workflows/guides/paidf-cosmos3.md#audit-a-completed-default-starter-run)
also provides a read-only live audit using the selected run URI, project, and
saved pre-submission UTC timestamp. Its test settings are scoped to the audit
shell and do not submit work. New Cosmos 3 preparation records the original
scene rectangle and detects persistent paired black edge bands across the full
source clip. Publication restores known and detected borders from the source,
verifies every generated scene pixel survives lossless encoding, and retains
`raw_model_video.mp4` separately. Evaluator checks exclude verified padding and
report border changes in `spatial_evidence.padding`. Older outputs without
region provenance retain full-frame scoring. See the [copy-paste twelve-profile guide](../docs/workbench/guides/paidf-appearance-12.md#apply-the-recipe)
for updating NPA, running your MP4 and checking the corrected video receipts.
For task-specific augmentation, set the optional
`appearance_profiles_json` workflow config to a JSON array of coherent lighting,
background, color-grade and surface-finish profiles; its empty default retains
the starter sampler. Cosmos3's `caption_instruction` supplies `augment_subject`
as context while requiring uncertainty for unclear features; override it for
task or camera terminology. Source and generated-video caption frames are sampled
across the complete decoded clip, including both endpoints, instead of stopping
after its first eight seconds. Older caption workflows retain their default
instruction. With edge transfer, `transfer_rgb_weight` optionally adds the
complete source RGB video as a native conditioning hint, weighted relative to
edge weight 1. Its default 0 disables the hint; it never blends source pixels
into generated output. Independently, `transfer_first_chunk_conditional_frames`
defaults to 1, anchoring the first generation window to the original RGB frame.
Set it to 0 with edge transfer to allow a new appearance from the first frame;
complete source edges and generated overlap between later windows remain active.
This can also reduce object-identity preservation, so review actual paired clips.
`transfer_cfg_normalization` accepts `disabled` (the compatibility default) or
`enabled` with edge transfer. It forwards the pinned framework's `normalize_cfg`
sampling option and records the effective boolean in `transfer.json`. Compare
matched sources, prompts and seeds before adopting it; this option does not
establish geometry or contact fidelity.
The [realistic manipulation guide](../docs/workbench/guides/paidf-realistic-augmentation.md)
includes the battery dataset, configuration examples and quality review.
The [LeRobot comparison](../docs/workbench/guides/paidf-lerobot-realism.md)
extends that review to cup opening, coffee preparation and a simulated cube lift.

Extra tools required by specific commands:

- `ray[default]==2.58.0` in the NPA application environment for
  `npa workbench alpamayo2-super sweep`. The workflow renderer installs this
  dependency for the [Ray experiment templates](../docs/workbench/alpamayo2-super.md#ray-experiments).
  Use `--sample-indices`, `--seeds`, and `--diffusion-steps` for a baseline,
  or `--input-path` and `--minimum-ade` to refine a completed S3 report.
- `nebius` CLI for Serverless AI Endpoint deploys and managed Nebius deploy commands
  For `npa workbench cosmos deploy --runtime serverless`, choose a GPU alias
  such as `--gpu h200`, an exact GPU shape such as
  `--gpu gpu-h200-sxm/8gpu-128vcpu-1600gb`, or a CPU shape such as
  `--cpu cpu-d3/16vcpu-64gb` for a CPU-compatible image.
- `terraform` for VM and container workbench deploys
- `ffmpeg` for `npa adapter convert`
- `ffmpeg` and Chrome/Chromium for `npa convert lerobot-to-mp4 --renderer rerun`
  (`NPA_RERUN_FFMPEG` and `NPA_RERUN_CHROME` may point to explicit executables)

## CLI layout

```text
npa workbench lerobot ...
npa workbench genesis ...
npa workbench cosmos ...
npa workbench dataset ...
npa workbench workflow ...
npa workbench health ...
npa adapter convert ...
npa convert lerobot-to-mp4 ...
```

For a complete workflow, use the
[reference catalog](../workflows/README.md) and
[workflow guide](../docs/workbench/npa-workflow-guide.md): validate and plan the
chosen specification, prepare its data and resources, submit it, then inspect
`npa workbench workflow status`, `logs`, and `artifacts`. The
[recovery guide](../docs/workbench/troubleshooting/known-footguns.md) covers
setup and runtime failures.

If an original failed Sky submit still holds a project lease after its controller
was removed, the [absence-only recovery contract](../docs/architecture/skypilot-absence-recovery.md)
requires original producer identities and fresh complete Kubernetes reads.
`npa workbench workflow reconcile-absent --evidence-file /private/evidence.json`
retains an audit; add `--apply` to commit the bound local lease transition.
Historical workload outcome remains unknown. This does not delete resources or
replace the normal preflight and cleanup gates for a new workflow.

[Read-only Sky absence regression](../docs/architecture/skypilot-absence-recovery.md#read-only-live-regression)
uses `NPA_SKY_ABSENCE_PREVIEW_LIVE_CONFIG` only when an exact original-operation
preview is explicitly selected; it never applies recovery.
The separate [never-accepted attempt evidence schema](../docs/architecture/skypilot-absence-recovery.md#issued-attempt-with-no-accepted-managed-id)
also covers an original single failed launch with no managed ID, while retaining
its controller-derived first absence decision and missing historical queue-output
limit. Fresh provider and complete metadata absence remain required.

Custom workflow stages receive `NPA_CONTROL_PYTHON`, the executable interpreter
recorded by setup, or an empty value when none is available. Use it for NPA
storage operations alongside a separate policy environment; see
[Python environments in custom stages](../docs/workbench/npa-workflow-guide.md#python-environments-in-custom-stages).

Workflow image preflight accepts `--image-pull-timeout-seconds` on both
`preflight-images` and `submit`. Use `0` for no pull deadline. Omitting it
inherits `--image-bootstrap-timeout-seconds` (1800 seconds by default);
see the [workflow guide](../docs/workbench/npa-workflow-guide.md).

The [Franka transfer workflow](../docs/workbench/guides/franka-rl-transfer.md)
retains invalid hosted visual judgments as failed audit evidence. Its
`npa.workflows.franka_rl visual-evaluate --prior-judgments-path` option accepts
a verified interrupted audit so saved responses are revalidated and only missing
episodes make new requests; omit the option for a fresh audit.
The workflow's `learning_recipe=adaptive-bounded-exploration` selects bounded learned joint targets and exploration,
hold-aligned rewards, richer observations, and a training-outcome curriculum.
Use `learning_recipe=joint-baseline` for the historical comparison. The module's
`prepare --learning-recipe` option seals this choice. Lift/hold thresholds stay fixed;
new runs additionally enforce measured simulation limits and a task-domain envelope.
UR10e's new sealed physics profile preserves its USD mimic-joint mechanics.

## Workbench Runtimes

Agent status, live verification and final-artifact handoff verify HTTPS using
the installed certificate read over authenticated SSH. The saved provider
instance, public address and SSH key must still identify that agent. Unknown
SSH keys, a substituted TLS certificate, expiry or a wrong hostname fail before
HTTP credentials are sent. See [agent access](../docs/agent.md) for recovery.
When trust setup fails, `agent status --json` returns an unhealthy status with
an `error_category` and withheld endpoints, and exits with code 1.

LeIsaac relay setup reads the agent's TLS certificate fingerprint through
host-key-verified SSH before sending HTTPS or WSS credentials. To check an
existing agent's certificate without changing it, set
`NPA_LEISAAC_CERTIFICATE_LIVE_PROJECT` to its saved project alias and
`NPA_LEISAAC_CERTIFICATE_LIVE_AGENT` to its saved agent name, then run
`NPA_INTEGRATION_E2E=1 npa/.venv/bin/python -m pytest
npa/tests/e2e/test_leisaac_certificate_live.py -q` from the repository root.
Both variables are required for this opt-in check; there is no default target.
See [LeIsaac transport security](../docs/workbench/leisaac-teleoperation.md)
for certificate rotation and SSH trust requirements.

Choose a runtime supported by the selected tool:

| Mode | Runs on |
| --- | --- |
| Workflow | SkyPilot jobs on the configured cluster; see [Workbench setup](../docs/workbench/getting-started.md) |
| `vm` / `container` | A Nebius VM managed through Terraform and SSH |
| `byovm` | An existing SSH-accessible VM supplied by you |
| `serverless` | Nebius AI Jobs or Endpoints, where the tool supports them |

See [runtime modes](../docs/workbench/runtime-modes.md) for direct deploy,
BYOVM, and serverless examples. A mode supported by one tool does not imply
support in every other tool.

Genesis teacher training and LeRobot training or profiling reject quarantined
public images with an actionable `Error:` and exit code 1 before contacting the
serverless job provider. Pass `--image <reviewed-image@sha256:digest>` to select
a separately validated replacement. This does not change the public image
acceptance policy. Isaac Lab can reconnect to an existing job without selecting
a new image; creating a new job still enforces quarantine.

<a id="config"></a>

## Configuration

See [configuration](../docs/configuration.md) for project setup, credential
precedence, the credential-file layout, token access, and cross-project storage.
Use the [first-run prompts](../docs/workbench/agent-first-run.md) with a coding agent.
For a headless machine, choose
[service-account authentication or human OAuth](../docs/configuration.md#authentication-on-a-headless-machine).
Separate skills cover unattended service identities, SSH callback forwarding,
and the original private callback copy/paste helper.

Managed workbench teardown reuses the saved Terraform backend. See
[Terraform state](../docs/configuration.md#terraform-state-for-managed-workbenches)
for its storage path and permissions.

Genesis, Isaac Lab, and LeRobot container deployment resolves the selected image
before bootstrapping an environment, provisioning a VM, or writing service
credentials. A quarantined default fails with an actionable CLI error even in
`--dry-run`; supply `--image` with an independently qualified operator image.
Isaac Lab and LeRobot infrastructure-only deployment, and all teardown paths,
do not need a runnable app image.

## SDK examples

Plan a workflow from Python without credentials or cloud resources. Run this
from the repository root in the environment where you installed `npa`:

```python
from npa.orchestration.npa_workflow import build_plan, load_spec, validate_spec

spec = load_spec("workflows/testing/cosmos3-generate.yaml")
validate_spec(spec)
plan = build_plan(spec, run_id="demo")
for step in plan.steps:
    print(step.state, step.tool_ref)
```

Expect `generate workbench.cosmos3.generate`. The plan resolves the checked-in
example; execution still requires real input, storage, credentials, and GPUs.

After submitting a real run, read its artifacts through the monitoring SDK.
Set `NPA_RUN_ID` and `NPA_WORKFLOW_S3_URI` to the values returned by submission,
and configure the project's S3 credentials first:

```python
import os
from npa.sdk.workbench import workflow

artifacts = workflow.artifacts(
    os.environ["NPA_RUN_ID"],
    workflow_s3_uri=os.environ["NPA_WORKFLOW_S3_URI"],
)
print(artifacts)
```

`npa.sdk.workbench.workflow` provides durable monitoring (`status`, `logs`,
`artifacts`, `runs`). Specification loading and planning live in
`npa.orchestration.npa_workflow`. Some tools, such as LeRobot and Genesis,
expose CLI callback wrappers under `npa.workbench`; those wrappers can print
output or raise CLI exits and do not guarantee typed response objects.
The [walkthrough](../docs/workbench/cli-sdk-yaml-walkthrough.md) explains these
differences with a detection-training service example.

For public-data GPU training and deployment, use the single
[`robot-policy-train-and-serve.yaml`](../workflows/testing/robot-policy-train-and-serve.yaml).
The [operator cookbook](../docs/workbench/cookbooks/robot-policy-train-and-serve.md)
covers prerequisites and standard `npa workbench workflow` validation, submission,
monitoring, resume and cancellation. Catalog stages run pinned public LeRobot data
through FiftyOne curation, native SmolVLA continued training, both measured
promotion gates, export, independent GPU HTTP serving and native simulation.
The same run produces standalone HTML/MP4 proof. This qualified recipe uses
managed Kubernetes plus torchrun and needs no private trainer scripts.

For artifact conversion and sharing, see the
[CLI / SDK walkthrough](../docs/workbench/cli-sdk-yaml-walkthrough.md),
[Foxglove export](../docs/workbench/foxglove-export.md), and
[Rerun sharing](../docs/workbench/rerun-sharing.md).

The [Sim2Real runbook](../docs/workbench/guides/sim2real-workflow.md) follows
the canonical 14-stage graph. Fresh stock-Franka training defaults
`NPA_BYO_ISAAC_BOOTSTRAP=auto` to `franka-cartesian-gru-distillation-v2`: native
Cartesian actions, normalized measured observations, and a recurrent actor
shared by training and inference. At least three retained demonstration fits
precede a strict actor-only placement check across the complete training split.
If the initial mixed collection misses its placement guard, another guarded
teacher-only collection refits the actor before retrying the mixture. The audit
retains each failed collection and recovery fit; the placement threshold stays fixed.
Corrective fitting repeats when that check fails, before the complete PPO pass
begins. `none` disables the training bootstrap; an explicit profile rejects
ineligible tasks and resumed checkpoints. Native checkpoint
metadata binds the action scale, observations, model, and reset-clock contract.
Successful demonstration training freezes its empirical observation statistics
before PPO. Every checkpoint records that bound and restores it on resume.
Stock demonstration and resumed transport/convergence passes default to fixed
PPO updates at `0.00001`, zero entropy, and initial/convergence action noise
`0.005`; existing learning-rate, entropy, and noise overrides still apply.
Validation and Gold execute the learned actor alone.

NPA pins its recording SDK and default hosted/share viewers to Rerun 0.38.1.
Recording inspection uses the supported streaming reader and accepts existing
0.31.4 RRD files without rewriting their contents or provenance. A recording
validator rejects ambiguous multi-recording files unless it selects each store
explicitly. For a custom viewer image, use a version that supports the producing
SDK; previously published container pins retain their recorded build versions.

## Package map

- `npa.cli`: Typer CLI entrypoints
- `npa.clients`: Nebius, SSH, HTTP, config, and S3 helpers
- `npa.deploy`: Terraform provisioning and remote app deployment
- `npa.server`: FastAPI checkpoint-serving and inference server
- `npa.adapter`: sim demo -> LeRobotDataset v3 conversion
- `npa.genesis`: teacher training, demo generation, student evaluation
  The [public Genesis image contract](docker/workbench/genesis/README.md) explains
  its rigid workload, ACT dependencies and `NPA_GENESIS_SUPPORTED_STUDENT_POLICIES`
  capability declaration; additional student policies require a qualified
  operator image.

  Genesis teacher training uses RSL-RL 5.5.1 actor/critic models. The loader
  retains legacy ActorCritic checkpoint support and validates saved dimensions
  before inference. ONNX export preserves RSL-RL 5 observation normalization.
  The Genesis extra pins an upstream MoviePy compatibility fix by source revision
  and archive hash so installation retains Pillow 12.3 or newer. The
  `genesis-test` extra adds CPU checkpoint regression tests to the complete test
  stage; the fast precheck does not install PyTorch. Genesis simulation remains
  in the separate `genesis` extra.
  The [Genesis skill](../skills/tools/genesis/SKILL.md#teacher-checkpoint-compatibility)
  describes the live GPU migration check and its numerical report.
- `npa.lerobot`: local student training helpers
- `npa.convert`, `npa.demo`, `npa.rerun`, `npa.workbench`, `npa.network`,
  `npa.workflow`: public SDK namespaces mirroring supported CLI commands
- `npa.sdk.workbench`: tool-specific clients and compatibility imports
- `npa.orchestration.npa_workflow`: specification loading, planning, execution,
  durable state, and recovery
- `npa.workflows`: workflow implementations and artifact discovery

## Developing and testing npa

The `npa agent verify-live` command delegates endpoint and pytest gates to
`npa/src/npa/cli/agent_verification.py`; UI wiring checks live in
`npa/src/npa/cli/agent_verification_ui.py`. Keep new verification checks in these
modules so the deployment CLI remains reviewable. Run
`npa/.venv/bin/python -m pytest npa/tests/cli/test_agent_verification.py npa/tests/cli/test_agent.py -q`
from the repository root to check verification failures and command integration.

The [served-model VLM sampling lane](../docs/workbench/cookbooks/vlm-eval-loop-runbook.md#served-model-sampling-live-lane)
extends `npa/scripts/vlm_provenance_live_recheck.py` against an operator-owned GPU
endpoint. Set `NPA_INTEGRATION_E2E=1` and `NPA_VLM_PROVENANCE_LIVE_CONFIG` to a
private JSON configuration; both are unset by default. The configuration supplies
local input/output paths, endpoint and model identities, a task, and optionally
`api_key_env` (default `VLM_EVAL_API_KEY`). That environment variable must contain
the endpoint key. The runner retains private per-case evidence outside Git and
fails unless every inference case executes and passes. The linked runbook covers
configuration, credential/access checks, provisioning ownership, and cleanup.

Build actual RGB/action robot demonstrations with
[robot SDG and LeRobot export](../docs/workbench/token-factory-robot-sdg.md).
`npa workbench token-factory robot-sdg` uses S3 handoffs; the SDK's `robot_sdg`
accepts local paths. Install `npa[robot-sdg]` and `ffmpeg`. The default router
is Token Factory, and the simulator seed defaults to zero. Set
`NPA_TOKEN_FACTORY_ROBOT_SDG_LIVE=1` and `NPA_LEROBOT_PROOF_PYTHON` to a native
LeRobot 0.5.1 interpreter to run live simulation and dataset validation. Optional
`NPA_ROBOT_SDG_OUTPUT_DIR` preserves the run in a new local directory. These
environment variables are unset by default; the simulator uses no physical robot.

Build synthetic instruction datasets with the
[automatically routed Token Factory SDG pipeline](../docs/workbench/token-factory-sdg.md).
`npa workbench token-factory sdg` accepts S3 input/output paths; the SDK accepts
local files for development. Routing defaults to Token Factory's hosted Lightning
model, with Lightning/MiniMax generation and MiniMax review. Optional `--router jev`
requires a separate TypeSafe key. `NPA_TOKEN_FACTORY_SDG_LIVE=1` opts into paid live
pipeline tests; it defaults to unset.

The optional [Jev model router](../docs/workbench/jev-routing.md) selects between
eligible Token Factory text models in agent chat. `NPA_AGENT_MODEL_ROUTER=jev`
enables it during agent deployment/bootstrap; it defaults to unset.
`TYPESAFE_API_KEY` is required and can be saved in the existing private NPA
credential store. The guide includes the live evaluation script, the opt-in
`NPA_JEV_ROUTING_LIVE=1` tests, and provider-reported prefix-cache evidence.

To work on `npa` itself, create the contributor environment and use the `make`
targets from the repo root:

```bash
python3 -m venv npa/.venv
npa/.venv/bin/python -m pip install -e "npa[dev,adapter]"

make test-smoke PYTHON="$(pwd)/npa/.venv/bin/python"  # onboarding CLI checks
make precheck  # CI pins, lint, formatting, and CI contract regressions
npa/.venv/bin/python -m pytest npa/tests/guardrails/test_documentation_examples.py -q
```

VLM score, loop, and benchmark artifacts disclose that independent human-label
calibration is not established. Their ordered limitations distinguish sampled
observations, mean-score loop gates, and fixture/stub inputs from real provider
evidence. Direct results also emit `provider_call_made`, which is false for
stub and score-override paths.

Packaged VLM benchmark samples are four single-frame synthetic 2x2 color-swatch
rollouts plus a separate three-frame 4x2 truncated-progress sequence with an
omitted terminal outcome. Benchmark reports preserve their `illustrative_only`
evidence scope and ordered dataset limitations; custom manifests without scope
metadata remain `unspecified`. These sample metrics demonstrate wiring and do
not validate physical tasks.

See the
[VLM runbook](../docs/workbench/cookbooks/vlm-eval-loop-runbook.md#outputs).

Token Factory captions accept `--thinking` and `--no-thinking`; omitting both
preserves the selected model's defaults. The SDK's `thinking` argument accepts
a literal boolean or `None`. See the
[Token Factory guide](../docs/workbench/token-factory.md) for model-specific
controls and reasoning-only failures.

For GPU VLM provenance, use the
[operator verification lane](../docs/workbench/cookbooks/vlm-eval-loop-runbook.md#live-provenance-verification).
It requires `NPA_INTEGRATION_E2E=1`, an owner-only JSON file selected by
`NPA_VLM_PROVENANCE_LIVE_CONFIG`, local rollout fixtures, and the endpoint key in
`VLM_EVAL_API_KEY` (or the file's `api_key_env`). Run
`npa/.venv/bin/python npa/scripts/vlm_provenance_live_recheck.py --evidence-dir "$NPA_PRIVATE_EVIDENCE_DIR"`
with a fresh private directory outside the checkout. The lane fails on missing
configuration or skipped inference and leaves endpoint provisioning and cleanup
to the operator. Hosted Kimi-K3 visual inference runs in the separate
`token_factory_live_recheck.py` lane with `NEBIUS_TOKEN_FACTORY_KEY`.

The `vlm-eval benchmark --dataset isaac-agency` alias packages six stylized
frames with a positive elevated-object claim and a negative grasp-and-lift
claim. Its structural preflight checks the exact bytes before model inference;
it is an illustrative calibration, not Isaac rendering or policy qualification.
Use sequence selection with six frames. The
[agency calibration record](../docs/workbench/evidence/vlm-isaac-agency-calibration.md)
describes the fixed labels, measurements and limits.

The hosted live test `npa/tests/e2e/test_vlm_agency_calibration_live.py` executes
both claims once per model and retains the measured confusion counts. It uses
the configured Token Factory key and defaults to the hosted vision model.
`NPA_VLM_AGENCY_LIVE_MODELS` accepts comma-separated model IDs;
`NPA_VLM_AGENCY_EVIDENCE_DIR` selects a new private evidence directory for the
raw provider reports, defaulting to the test's temporary directory. A passing
test proves complete, traceable execution; label disagreement remains visible
in the report and does not establish calibrated model quality.

After committing, run `git fetch origin main` and `make merge-precheck` before
pushing. This checks committed HEAD's merge with current main for conflicts and
inconsistent dependency fingerprints without modifying your index. It does not
run the full suite. Queue rejections receive a PR comment with failed jobs/steps
or timeout details; see the [merge-readiness guide](../CONTRIBUTING.md#merge-readiness-and-queue-rejections).

For the **full unit suite**, use CPython 3.12 on Linux with `ffmpeg` and `ffprobe` available.
Some runtime tests exercise Linux `/proc` and filesystem semantics, so macOS
can run the focused checks above but does not reproduce the full Linux gate.
The interpreter must provide `os.memfd_create`; some Conda builds omit it.
Install CI's CPU checkpoint/export dependencies in this same environment:

```bash
npa/.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0
npa/.venv/bin/python -m pip install -e "npa[sonic]"
umask 077  # Private files are required by publication handoff tests.
PATH="$PWD/npa/.venv/bin:$PATH" NPA_REQUIRE_FFMPEG=1 \
  make test PYTHON="$PWD/npa/.venv/bin/python" PYTEST_ADDOPTS='-n auto'
```

To recheck checkpoint selection from a completed GPU validation job, set
`NPA_E2E_CHECKPOINT_SELECTION_EVIDENCE_CONFIG` to an owner-only JSON file and run:

```bash
NPA_INTEGRATION_E2E=1 npa/.venv/bin/python -m pytest \
  npa/tests/e2e/test_checkpoint_selection_provider_evidence_live_e2e.py -q
```

There is no default evidence target; the live check skips without the variable.
The [test module](tests/e2e/test_checkpoint_selection_provider_evidence_live_e2e.py)
documents the required provider identity, digest-pinned image, source archive,
GPU platform/count, training-output prefix, and minimum episode count. It reads
existing resources, verifies checkpoint and source bytes, recomputes distances
from recorded final positions, and reruns selection in both candidate orders.
The input bundle must come from real policy rollouts; this check does not launch
training, establish policy quality, or claim a complete Sim2Real pipeline run.
Use `NPA_CONFIG_DIR` to select an isolated operator configuration.

Paired hosted VLM audits have a separate executable lane. Configurations select
exactly one supported case family; optional `audit_kind: paired` must match it.
Generated controls require that kind and the exact inside/outside/blank panel:
`npa/.venv/bin/python npa/scripts/vlm_audit_live_recheck.py --evidence-dir "$NPA_PRIVATE_EVIDENCE_DIR"`.
Set `NPA_VLM_AUDIT_LIVE_CONFIG` to an owner-only JSON file with the two exact
model IDs, input fixture, credential environment-variable name, task/rubric, and
frozen score-gate expectations. The runner sets `NPA_INTEGRATION_E2E=1`, requires
every audit to execute without skips, and retains reports in a new private
evidence directory. See [configured audit checks](../docs/testing/vlm-audit-live-contracts.md)
for configuration, credential checks, fixture preparation, and lifecycle.
The existing protected nightly workflow also runs this entrypoint with
`--generated-controls`: three frozen local visual controls and two hosted judges,
using only its Token Factory key. Receipt acceptance rechecks retained request,
rubric, response hashes, exact model identity, bare-JSON completion and positive
integer token usage after test execution; passing test counts alone are insufficient.
Before child execution, the runner freezes actual normalized inputs and effective
request settings. Acceptance binds paired judges to the same configured request,
and preference orders to distinct source identities and exact neutral A/B reversals.
Changed inputs, internally rehashed requests, or non-audit metadata fail closed.
The preference lane also reparses both retained responses with its strict five-field
schema and requires equality with the recorded verdicts. These checks establish
internal evidence integrity, not provider authentication or promotion.
It uploads sanitized receipts, not raw visuals
or provider responses. This lane does not provision a GPU or replace the existing
hosted nightly suites; registration alone is not a successful live-run claim.

The CPU wheel exercises real checkpoint loading without a GPU. See
[the CI environment](../.github/workflows/test.yml) for the complete coverage
gate; some optional checks also use Node, tmux, or Docker.

Pull requests run the full Python 3.12 suite,
dedicated Cypress job, focused Python 3.11/3.14 checks, and security gates.
Six duration-balanced coverage shards run with xdist and cached constrained
installs, then enforce the merged coverage floor. Full suites include smoke
and CLI install checks without a duplicate subsystem job. The queue verifies
this evidence against its combined latest-main candidate. Recognized prose-only
edits retain smoke, documentation, lint, guardrail, and security checks while
skipping runtime suites.
The five-minute `pr-precheck` checks dependency inputs, lint/format, guardrails, smoke and
full collection before expensive validation. The merge queue verifies fresh,
successful PR evidence for its identical Git tree and repeats secret,
confidentiality, source and dependency scans. Changed combined trees rerun
all tests, lint, guardrails and hostile-input checks; image checks rerun when
their inputs changed. Missing, failed or stale proof restores full queue
validation, so older PRs can adopt the policy without a forced branch refresh. The queue target
is ten minutes; hosted runner waiting can add delay.

See the [contributor CI guide](../CONTRIBUTING.md) for the conservative selection
rules and local inspection command. Scheduled/manual audits run the full suite
on all three supported versions. Every full Python 3.12 run publishes module
timings, with merged profiles from successful runs for reviewed rebalancing.
The focused compatibility check runs before CPU tensor dependencies are
installed, so async cancellation and isolated SkyPilot fixture regressions
surface before merge. The existing browser compatibility job also checks
portable checksums and exception notes, SQLite failure fixtures, and VLM path
errors on Python 3.11 and 3.14. These focused regressions keep the full
compatibility matrix in scheduled audits without adding queue shards.
Run the stdlib compatibility guard locally with:

```bash
npa/.venv/bin/python -m pytest npa/tests/test_python_compatibility.py -q
```

Run the early compatibility checks locally with:

```bash
npa/.venv/bin/python -m pytest \
  npa/tests/guardrails/test_ci_workflows.py \
  npa/tests/docker/test_base_image_scan.py \
  npa/tests/orchestration/skypilot/test_workflow_logs.py \
  npa/tests/workbench/test_cosmos3_nano_video_server.py -q
```

Mocked browser checks require Google Chrome and run with
`bash npa/scripts/run_agent_cypress.sh --mock` from the repository root.
The wrapper installs the locked browser and native Codex adapter dependencies
when absent, then runs the native protocol tests and mocked desktop/agent specs.
For direct npm invocation, first run `npm ci --prefix npa/tests/browser` and
`npm ci --prefix npa/src/npa/tools/desktop/native`.
They use Chrome's software WebGL renderer for real canvas capture coverage;
Cypress 16's deprecated Electron browser cannot provide that context in CI.

CI uses cached uv installs constrained by `npa/ci/requirements.txt`. After changing
CI dependency inputs, run `npa/.venv/bin/python npa/scripts/ci_requirements.py
--update` with uv 0.13.4 and commit the refreshed pins. Add `--upgrade` only for an
intentional version refresh. The [contributor CI guide](../CONTRIBUTING.md#ci-dependency-setup-and-timing-reports)
also explains the automatic `ci-timing-report` job, whose summary and
JSON artifact separate runner waiting, setup, and execution for completed runs.
For queue rejections, follow the
[merge-readiness guide](../CONTRIBUTING.md#merge-readiness-and-queue-rejections).
The [validation concurrency policy](../CONTRIBUTING.md#validation-concurrency)
lets independent jobs use available GitHub runner capacity without shared
repository-wide job queues. Newer commits still cancel older checks of the same
PR. The final image-inventory check reports failed scans but stops when a run
is cancelled, so it cannot hold the replacement run behind an obsolete job.
Organization runner limits can cause waiting; already queued runs retain
their original workflow configuration until their branches are refreshed.
Full-suite PRs retain smoke coverage in their shards; the early precheck runs
guardrails once before those shards, and unsuccessful or cancelled shards no longer queue a coverage job.

Application and CI dependency scans reject known vulnerabilities even when the
same pin is already on `main`. Keep the AnyIO security floor at 4.14.2 and the
certifi trust-store floor at 2026.10.19 or newer;
update `npa/requirements-lock.txt` and regenerate CI pins when changing package
requirements. `.github/dependabot.yml` checks Python, browser-test npm, and
GitHub Actions dependencies daily and groups version updates into one
`dependencies` PR. Review package declarations and generated locks together,
regenerate CI pins after Python input changes, and validate the combined batch. Reproduce the scan
with the [security gate instructions](../docs/security/merge-security-gate.md#reproduce-locally).

FiftyOne's LeRobot importer and the policy container's Hub checkpoint downloader
require custom Hub sources as `owner/repository@<full lowercase commit SHA>`.
Bundled `lerobot/pusht` and `lerobot/diffusion_pusht` examples have fixed reviewed
commits. Each download verifies the requested commit against Hub metadata and
records its repository, type and commit in `.npa-hf-source.json`.
Model checkpoints use a directory per commit so files removed from a later
revision cannot survive from an older download. Invalid resolved commits stop
before downloading or replacing the existing dataset cache. This freezes each
transfer and repeat selection; it does not establish trust in an operator-selected repository.

Dependabot excludes `ci/**` relative to `/npa`: omitting `/npa/ci` from the
directory list does not exclude its nested manifests. Generated CI pins must
still be refreshed with `ci_requirements.py --update` after a Python input
change; a stale fingerprint intentionally blocks admission. Torch and MuJoCo
updates require manual qualification. Keep Torch aligned with the CPU security
gate and supported interpreter wheels, and keep MuJoCo on the tested Gymnasium
Robotics engine until its enum compatibility issue is resolved.

The base-image scanner uses Docker with Buildx and the checksum-verified Trivy
binary. From the repository root, `npa/.venv/bin/python
npa/scripts/scan_base_images.py --inventory
npa/docker/workbench/base-image-security.json --cache-dir <private-directory>`
scans the full inventory. `--matrix` emits every validated entry name without
starting a scan; `--entry-name <name>` scans exactly that existing entry and
rejects unknown names. These options are mutually exclusive. CI isolates each
entry on its own runner and requires every applicable result. See
[base-image scan storage and cleanup](../docs/security/image-reproducibility.md#cve-scanning).

The required [security check](../docs/security/merge-security-gate.md) is the
single automatic candidate workflow. It runs secrets, confidentiality, source,
runtime, lint, guardrail, and test gates, and calls an always-reporting image
security workflow. Image-affecting candidates receive the deep image checks;
unrelated candidates take a verified fast path. Main and weekly audits always
scan the full image inventory.
The image security workflow scans the pinned Python base after the same OS
update and upgrade used by FiftyOne's Dockerfile. It rebuilds this local scan
target without cache so newly published security fixes are included, then fails
on fixable CRITICAL OS findings. Each base has its own runner, temporary archive,
cache, and isolated builder. Owned build state is removed before the archive
scan; archives and temporary scan data are cleaned after each entry. The required
inventory aggregate fails when any applicable entry fails or does not finish.
This baseline check does not replace complete image scans before publication.

The Cosmos3 Ray payload scanner records archive/config and blocked-member
hashes, sizes, layer locations, and rule kinds in its JSON report while
preserving blocking verdicts. Stdout is redacted by default, and `--json` writes
the full report to the requested file, so a publication log cannot expose member
commitments; `--full-stdout` is only for local operator attribution. See the
[payload finding evidence](../docs/workbench/container-packaging.md#cosmos3-ray-payload-finding-evidence)
contract. It exits 0 for clean, 1 for blocked findings or scan/archive errors,
or 2 when the private report cannot be written (including a symlink target) or
command-line usage is invalid. On a report-write failure, stderr has a safe
errno-class diagnostic; any nonzero is blocking, including 2 after a blocked
scan.
A metadata report does not accept the image or its GPU capability.

Use an **absolute** interpreter path: the recipes change into `npa/` before
running. Without an override, Make prefers the contributor environment
`npa/.venv/bin/python`, then `python3` on `PATH`. Live and GPU tests are
deselected from `make test`; `make test-e2e` is the explicit live-infrastructure
target and needs the relevant credentials and resources.
The VLM terminal-evidence live lane requires `NPA_INTEGRATION_E2E=1` and
`NPA_VLM_TERMINAL_LIVE_CONFIG`, an owner-only JSON file defining frozen real
complete, truncated, ambiguous, and blank controls and a new private output
directory. There is no default config: without the lane-specific configuration,
this lane skips even under global integration. A supplied missing, malformed or
invalid config fails closed. Skips are not live evidence; configured acceptance
requires all four cases with zero skips or deselections. See the [terminal-evidence live
check](../docs/workbench/cookbooks/vlm-eval-loop-runbook.md#terminal-evidence-live-check)
for preparation, credential preflight, execution, and evidence review.
For the real Cosmos Ray batch check, set `NPA_COSMOS3_RAY_LIVE_OUTPUT_URI`
to an operator-owned S3 prefix; it has no default. The check requires an existing
authenticated GPU service and writes two synthetic images plus their provenance.
See the [Cosmos Ray live-check instructions](../docs/workbench/cosmos3-ray-serve.md)
for the remaining environment variables and the exact test command.

The negative BEHAVIOR specialist-report admission check uses
`NPA_BEHAVIOR_SPECIALIST_ADMISSION_LIVE_CONFIG` to select an owner-only JSON
file containing real panel and partition URIs, a fresh empty output prefix, and
the pinned BEHAVIOR source root. It downloads only those declarations and proves
missing or malformed authorization exits before runtime identity, case claims,
or policy startup. See the
[campaign evidence instructions](../docs/workbench/behavior-campaign.md) for the
config schema and focused command.

For the real storage-cleanup deletion check, set `NPA_STORAGE_CLEANUP_LIVE_E2E=1`
plus `NPA_E2E_PROJECT`, a private `NPA_CONFIG_DIR`, and
`NPA_STORAGE_CLEANUP_LIVE_E2E_EVIDENCE_DIR`; it has no default and deletes the
configured bucket and storage service account for real. See
[`tests/e2e/test_config_storage_cleanup_live_e2e.py`](tests/e2e/test_config_storage_cleanup_live_e2e.py)
for the full env contract and safety preconditions.

For the CPU agent credential lifecycle, set `NPA_AGENT_METADATA_LIVE_CONFIG`
to an owner-only JSON file containing `deploy_args` (starting with `agent`,
`deploy`, exactly one unused `--name`, exactly one selected `--project`,
`--agent-only`, and explicit ingress settings) and `evidence_dir` outside the
checkout. Use private
`NPA_CONFIG_DIR` and `NPA_OPERATION_JOURNAL_DIR` directories and complete the
credential and exact-name capacity preflights first. Run:

```bash
NPA_INTEGRATION_E2E=1 npa/.venv/bin/python -m pytest \
  npa/tests/e2e/test_agent_metadata_live.py -q
```

The check deploys a real CPU agent, verifies metadata-backed access and resource
inventory with successful project and tenant discovery, rejects anonymous
requests, and compares deployed Python sources with the tested checkout. It
also captures the backend bytes rendered by the actual local deploy call and
requires the deployed backend SHA-256 to match. HTTPS verifies the hostname and
the server certificate retrieved through provider-pinned SSH, and rejects an
untrusted certificate. It retains the certificate, deployment manifest and
matched backend hashes privately, then destroys only the test agent with shared
IAM preserved. The configuration has no default; without it the test skips.

The deployed agent supports the attached service-account `instance_metadata`
credential source staged by bootstrap. `configured_profile` is not a deployed
agent credential mode: inventory and cloud commands reject it, missing markers
and unknown markers before starting a process. The selected metadata profile and
configuration are explicit; operator bearer tokens, profile choices and token
files are not inherited as an alternate identity.

`GET /api/infra/k8s` separates `cloud_discovery.status: available` (including a
verified empty `cloud_clusters` list) from `unavailable`, with a safe
`error.kind`. A cluster's `raw.accelerator_discovery` makes the same distinction
for node-group lookup. Timeout, cleanup-in-progress, missing provenance,
permission denial and invalid responses do not establish resource absence.
Without another configured or cached backend, `has_infra` is null and the agent
refuses absence-based provisioning until discovery succeeds. Configured
backends remain available for their ordinary target validation.
If node-group discovery fails for the selected backend, workflow drafts report
accelerator availability as unverified and remain non-runnable, including when
the request names an accelerator. Failed cloud discovery does not override an
independently configured backend.

A timed-out child keeps new cloud commands blocked until its owned process
group is proven absent and its leader reaped. If procfs visibility or child
ownership is uncertain, cleanup retains that block and backs off its inspection
cadence instead of repeatedly scanning at ten times per second. Restored procfs
visibility permits recovery; lost process ownership needs operator diagnosis
and a service restart after verifying cleanup. The agent never releases the
block or signals a reusable PID based on uncertain evidence.
Reaping the leader alone is insufficient: descendants can outlive it. Missing
procfs (an unsupported host or missing mount) and denied procfs access retain the
same safety block but emit distinct `procfs_unavailable` and
`procfs_permission_denied` diagnostics once per process, without repetitive logs.

See [CONTRIBUTING.md](../CONTRIBUTING.md) for the full test layout and PR
conventions (branch → PR → squash, one approval, never self-approve).

## Workbench specialists

Named operations can opt into `handoff_on_failure` (default `false`) to pass a
recorded terminal verification failure to the next configured model, retaining
the failed receipt and existing grants. It never retries an uncertain operation;
see the [specialist recovery guide](../docs/workbench/specialists.md).

For independently running GLM/DeepSeek agents, install `npa[agent-specialists]`
and run `npa workbench specialists --config <operator-team.json> serve`.
The [specialist guide](../docs/workbench/specialists.md) covers explicit model
endpoints, optional Jev routing, scoped workspaces, durable restart, task controls,
and the required `NPA_SPECIALISTS_TOKEN` service credential. `NEBIUS_TOKEN_FACTORY_KEY`
supplies hosted inference; `TYPESAFE_API_KEY` is needed only for optional Jev.
Configuration contains credential environment names, never credential values.
Profile `model_router: "token_factory"` uses a declared `routing_model` for one
structured classification call among `model_criteria` endpoints. It uses the
existing inference credential and requires no TypeSafe service. Set
`require_model_route: true` to block generation on unavailable or invalid routing;
default `false` records a primary-endpoint fallback. Routing usage and durable
attempts are retained separately. See [model-driven routing](../docs/workbench/specialists.md#model-driven-routing-through-token-factory).
Profile `model_router: "jev"` chooses among that profile's declared model endpoints
without changing its workspace or tool grants. Add `require_model_route: true`
to stop before generation when Jev is unavailable or abstains; the default
`false` preserves advisory fallback. See the [required Jev stack setup](../docs/workbench/specialists-jev-stack.md).
Optional `compact_context: true`
omits superseded observations from inference requests while preserving full
receipts. Observation operations can declare `wait_for` JSON states so workers
poll without routine model calls; `SpecialistTeam.wait_for_attention` lets a
coordinator wait outside its model turn and consume compact evidence reports.
The [workflow experiment runner](examples/specialists/workflows/README.md) also
offers `--coordination specialists-first` for predefined assignments with required
checks: it dispatches those workers directly and invokes Astra only for recovery
or evidence review. The default `completion` mode retains Astra planning.

## Workbench Studio

Studio `preview` and `final` can also deliver the finished MP4 with
`--output-path s3://<your-bucket>/<your-key>.mp4`. Optional `--storage-project`
selects an external NPA project alias. Uploads are verified by SHA-256 readback;
local renders and caches remain available.

`npa studio init --directory ./my-studio` creates a portable local film editor
using the installed renderer. Create a project from your own media with
`npa studio create`, author its storyboard, then draft, narrate and render it.
Install `npa[studio]` for optional speech generation and FFmpeg separately.
See the [Studio developer flow](../docs/demos/workbench-studio/README.md) for
configuration, offline narration, artifact search and privacy boundaries.

### MJLab

Install optional simulator packages with `pip install -e '.[mjlab]'` on Python
3.11–3.13, or use the dedicated MJLab GPU container recipe. `npa workbench mjlab`
provides `train`, `eval`, `export`, `list`, `status`, `system-info`, `deploy`, and
`workflow`; use `--help` for their options. Training preserves upstream defaults
unless overridden. Public handoffs are S3 URIs; `--dry-run` plans without metrics
or writes. The service requires `MJLAB_TOKEN` and `MJLAB_ALLOWED_S3_ROOTS` and
uses existing storage credentials. See the [MJLab guide](../docs/workbench/mjlab.md)
for request schemas, deployment Secrets, environment variables, validation and
image publication status.
`eval --video` also publishes `rollout.mp4` and a self-contained `rollout.html`
page alongside the measured evaluation manifest, using native 1920 × 1080
capture at the simulator step rate (50 fps for G1). `--video-width` and
`--video-height` select other even dimensions; SDK/API fields are `video_width`
and `video_height`. The page reports decoded video properties and the active
OpenGL renderer, preserves aspect ratio and starts muted with controls.
The SDK and service expose the same behavior with `video=True`.
The supplied `mjlab-train-eval.yaml` and `mjlab-render.yaml` workflows select
RTX PRO 6000 and pin the qualified public development image. Training produces
the video and HTML before ONNX export and an independent-seed evaluation.

### Live MK8s attachment matching

After provisioning an owned GPU-cluster-attached pool through `npa cluster up`,
run `tests/e2e/test_mk8s_tainted_matching_live.py` with
`NPA_INTEGRATION_E2E=1` and `NPA_MK8S_MATCH_LIVE_CONFIG` pointing to a private JSON
file. Without that file the test skips. The file supplies `terraform_state`,
`node_group_id`, `cluster_id`, `subnet_id`, `profile`, and a private `evidence_dir`,
plus `pool` (`MK8sNodePool` fields) and `cluster` (`MK8sDesired` fields excluding
`gpu_nodes`) from the provisioning request. The read-only test fetches the exact
live CLI response, proves it matches Terraform state and desired attachment,
and rejects a changed GPU-cluster ID. It does not replace provisioning's GPU
health and CUDA validation. Keep configuration, state, and provider responses
outside Git.

### Blinded VLM preference audits

For a blinded image audit, run `npa workbench vlm-eval compare-preference`
with `--baseline-path`, `--candidate-path`, `--output-path`, and `--task`.
It sends metadata-free RGB images under neutral labels in both orders, stores
complete private evidence, and reports only a bounded console summary. See the
[VLM evaluation runbook](../docs/workbench/cookbooks/vlm-eval-loop-runbook.md)
for credentials, rubric options, and recovery without another provider call.
This hosted API command needs no local GPU and never emits an acceptance gate.

Preference audits default to Nebius Token Factory only when no ambient API base
URL is set. If `VLM_EVAL_API_BASE_URL`, `OPENAI_BASE_URL`,
`NEBIUS_TOKEN_FACTORY_BASE_URL`, or `NEBIUS_BASE_URL` is set, supply an explicit
`--endpoint-url`; these variables never silently redirect preference images.
Custom endpoints require the key in the exact `--api-key-env` variable (default
`VLM_EVAL_API_KEY`), with no credential fallback. A custom key variable also
requires an explicit endpoint. The default Nebius route accepts
`VLM_EVAL_API_KEY`, or `NEBIUS_TOKEN_FACTORY_KEY` from the environment or the
configured credentials file. `OPENAI_API_KEY` is never an automatic fallback;
use an explicit endpoint and `--api-key-env OPENAI_API_KEY` for that route.
Routing refusals report a fixed reason code and corrective guidance in text or
JSON output. They happen before transport or journal creation; they do not
imply that a private evidence bundle exists.
