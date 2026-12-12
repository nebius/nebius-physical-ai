# SkyPilot Isolated Venv Setup

[Docs](../README.md)

SkyPilot is an external CLI dependency for NPA orchestration. NPA calls the
`sky` CLI through subprocess and does not install or import SkyPilot in NPA's
Python environment.

For the shared Workbench control plane, run
[`npa workbench access setup`](../workbench/team-access.md#deploy-and-qualify-the-service).
Server setup creates or reuses its persistent HTTPS LoadBalancer automatically,
using operator infrastructure credentials without a desktop client or tunnel.
Workbench exposes its authenticated API and keeps native SkyPilot private.
The [upstream SkyPilot Helm recipe](skypilot-api-loadbalancer.md) is an optional,
separate service for direct upstream clients; it does not replace Workbench's
identity and execution controls.

Isolated workflow execution requires a **Linux operator host with `/proc`**.
NPA verifies the local API's process lifetime, environment, session, and socket
ownership through Linux procfs. macOS can install NPA and validate or plan a
workflow, but cannot run this isolated API. Use a Linux workstation or VM for
setup, submission, monitoring, recovery, and cleanup, keeping its credentials
and run state there. The GPU workload still runs on the selected Nebius cluster.
An unsupported host fails before the isolated API creates state or processes;
removing isolation does not provide an equivalent supported workflow path.

### Native result boundary for submission cleanup

Submissions with a cleanup callback use a private bridge in the **existing
isolated SkyPilot interpreter**, pinned to 0.12.2. It loads the complete rendered
chain or JobGroup and retains the full request ID returned by that invocation
of `sky.jobs.launch`. Only `sky.get` of that exact ID can supply its successful
job-ID list and controller handle. Local IPC records transport those observations;
they are not provider attestations or customer authorization. The older queue
reconciliation result remains distinct and never grants this cleanup authority.

This narrow path requires an existing verified owned local API and running
Kubernetes controller, explicitly rendered Kubernetes resources, stable API
process/configuration/request-store identity and stable controller pod/container
identity. It refuses other contexts instead of falling back to CLI prose or
selecting an ambient API. Before cancellation it rechecks the exact job ID and
complete expected task-ID set; all tasks must be terminal before cleanup is
verified. It never deletes a shared controller or a name-pattern cluster.

A signal, missing initial request ID, partial IPC, failed or expired request,
allocation-before-error, malformed result, changed context or incomplete task
set preserves private recovery state and refuses automatic resubmission and
cleanup. Never recover ownership by name, timestamp, numeric proximity, latest
request or a request-ID prefix. SkyPilot's default completed-request retention
is 24 hours and is configurable; it is not a durable receipt guarantee.

The source contract is pinned to upstream commit
`158acd60038fb714e70b099038454bb23ce9ade7`. The bridge checks the inspected source
chain and declared version, but these are not whole-distribution, dependency or
remote-controller provenance proofs. Upstream's supported internal allocation
fallback can itself parse controller output; this is not an all-hops-prose-free
claim. Positive cleanup remains **unqualified** until separately authorized exact
distribution/controller and native/live compatibility validation. Mock bridge
tests cannot establish that qualification, and do not qualify RoboTwin's image,
runtime delivery, rendered capability or RTX workload.

## Authoritative GPU product aliases

Existing-capacity workflow preflight now uses `nvidia.com/gpu.product` as the
authority for explicit accelerator aliases when that label is present. This is
a breaking change for all affected submissions, not only SeedVR2: a provider
nickname such as `nebius.com/gpu-name: H100` cannot override a different GFD
product. Missing authoritative labels retain the existing product-list match.

Matching ignores punctuation and case. The accepted normalized H100 spellings
are `h100`, `h10080gb`, and `nvidiah10080gbhbm3` (for example,
`NVIDIA-H100-80GB-HBM3`). B200 accepts `b200`, `nvidiab200`, and
`nvidiab200180gb` (for example, `NVIDIA-B200-180GB`). `NVIDIA-H100-PCIe`,
`NVIDIA-H100-NVL`, and `NVIDIA-HGX-B200` are not implicitly equivalent.

For a preflight refusal, inspect the product labels reported by the scoped
GPU inventory and the diagnostic's requested accelerator; do not relabel a
different GPU to bypass the check. To qualify an additional spelling, establish
its actual SKU, memory and workload compatibility, then add the reviewed alias
to `_EXPLICIT_ACCELERATOR_ALIASES` in `k8s_gpu_catalog.py` with positive and
conflicting-label tests. Image/kernel and tool-specific hardware qualification
remain separate from recognizing a scheduler label.

## Install SkyPilot

Create or reuse the dedicated virtualenv with the validated SkyPilot pin:

```bash
npa skypilot bootstrap
```

By default this installs `skypilot[nebius,kubernetes]==0.12.2` into
`~/.npa/skypilot-venv`. Use `--path` or `NPA_SKYPILOT_VENV_PATH` when an
operator-managed location is required.

Bootstrap also constrains FastAPI below `0.145`, whose removal of unused
constructor arguments prevents SkyPilot 0.12.2's API from starting. See the
[FastAPI release notes](https://fastapi.tiangolo.com/release-notes/#01450).
It tests the server's application constructor before reusing an existing
environment and before activating a new one. If an earlier bootstrap installed
an incompatible FastAPI, rerun `npa skypilot bootstrap` after updating NPA;
it prepares and checks a replacement while preserving the previous runtime on
failure. Finish active runs using that environment before upgrading it.

Worker source setup requires Python 3.11 or later. It prefers the image's
declared NPA interpreter, then compatible `python3`, `python3.12`, or
`python3.11` executables. If the worker supplies only an older Python, setup
uses its available `uv` to create a separate Python 3.12 environment under
`/tmp/npa-setup-venv.*`, with pip for subsequent tool setup. uv downloads Python
when needed, so this fallback requires access to its Python distribution and
package sources. Setup records the selected interpreter for the stage command.
If uv or its downloads are unavailable, supply a worker image with a compatible
NPA interpreter; setup stops before attempting the NPA source install.

## Point NPA At It

Set `NPA_SKYPILOT_BIN` to the venv's `sky` executable:

```bash
export NPA_SKYPILOT_BIN="$(npa skypilot status --bin-path)"
```

Python callers can also pass `sky_bin=` directly to
`npa.orchestration.skypilot` wrapper functions. If neither is set, NPA exits
with setup guidance rather than importing SkyPilot into NPA's Python
environment.

## PATH Alternative

You can put the isolated venv on `PATH` instead of setting
`NPA_SKYPILOT_BIN`:

```bash
export PATH="$(dirname "$(npa skypilot status --bin-path)"):$PATH"
```

## Verify

```bash
test -x "$NPA_SKYPILOT_BIN"
npa skypilot verify --cluster "<npa-cluster-context>" --kubeconfig "<selected-kubeconfig>"
```

Passing the NPA cluster context is important on workstations that already use
SkyPilot with another Kubernetes cluster. NPA pins the check to that exact
context and requires SkyPilot to report `Kubernetes: enabled`; a zero exit code
with Kubernetes disabled is a failed verification. A bare `npa skypilot verify`
remains a legacy runtime/dependency check and does not require Kubernetes merely
because Kubernetes is the default controller backend; `--cluster`,
`--kubeconfig`, or an explicit `--controller-backend kubernetes` opts into the
strict Kubernetes gate.

An explicit Kubernetes `--cluster` or `--kubeconfig` selects a durable owned API
session using that pinned SkyPilot interpreter and one validated kubeconfig
file. The selected context and its cluster/user references must exist uniquely;
a multi-file `KUBECONFIG` must be reduced to one selected file for targeted
checks. No authentication method is substituted. The check uses its own durable
working directory, stops only that session's API, and reports success after
local shutdown is verified. Bare legacy checks and native Nebius verification
retain their existing behavior.

Targeted `npa workbench workflow gpus --context <context>` (also `--cluster` or
`KUBECONTEXT`) uses the same owned check-only lifecycle. Its optional
`--isolated-config-dir` precedes the environment/saved root, and `--project`
checks local project/cluster identity without consulting a shared controller.
Discovery passes its selected kubeconfig directly and does not alter the shell
or process environment. An omitted target retains legacy all-context discovery.
A nested check leaves the existing owned session to its outer caller.

These check-only commands cannot take over a pending GPU smoke. Keep its private
session records and original settings, then recover with the original
cluster/provision command. If only local API shutdown is unverified, retain the
session records and rerun the same targeted check with unchanged settings; NPA
must verify that prior cleanup before creating another session. A failed check
remains a failure when cleanup also fails.

To prove GPU execution without creating a managed-jobs controller, use NPA's
built-in smoke task:

```bash
npa provision-if-absent \
  --project "<project-alias>" \
  --cluster-name "<npa-cluster-context>" \
  --context "<npa-cluster-context>" \
  --kubeconfig "<kubeconfig>" \
  --skip-s3 \
  --sky-smoke \
  --sky-bin "$NPA_SKYPILOT_BIN"
```

Omitting `--accelerator` makes the smoke discover a compatible GPU from the
selected cluster; pass (for example) `--accelerator RTXPRO6000:1` to require a
specific family. The smoke also runs when the cluster kubeconfig is already
cached. Before either cached or fresh smoke, NPA explicitly reports and performs
an idempotent node-label repair only for its reviewed GPU aliases, then waits for
SkyPilot discovery. This mutation requires Kubernetes `get/list` on nodes plus
`patch/update` when a label is absent; an RBAC failure is reported immediately.
Every SkyPilot check, GPU discovery, launch, status poll, and cleanup remains
scoped to the selected context, and the command succeeds only after the GPU task
completes and its ephemeral SkyPilot cluster is removed.

Replacement GPU nodes may be Ready and report allocatable GPUs while lacking
the SkyPilot label installed during setup. For reviewed RTX PRO 6000 Blackwell
and B200 products, GPU submission preflight checks the lowercase
`skypilot.co/accelerator` value against the effective task request when that
formatter is selected, in addition to native hardware and free capacity.
An exact supported native GFD/Nebius accelerator name remains usable when no
SkyPilot label formatter is selected. It checks each GPU wave again, so a
replacement after CPU stages cannot pass a canonical bridge request solely
on its native product label.
Correctly labelled fitting nodes in a mixed pool remain eligible. This gate
does not label nodes; rerun the exact-context GPU setup above, or explicitly
invoke `wait_for_kubernetes_accelerators(..., label_known_gpus=True)` through
the SDK, before resuming the same workflow.

Cluster validation uses one owned local API session for the credential check,
GPU discovery, launch, and cleanup. It selects the requested SkyPilot interpreter
and a durable working directory even when another SkyPilot API is already
running on the host. Concurrent validation using the same state is serialized.
After confirming removal of the smoke workload, NPA stops the session's API.
When removal cannot be verified, keep the reported validation state and the
original environment for recovery. Rerun the original validation command with
that environment: NPA removes its recorded smoke before launching another.
NPA preserves the existing shared API.

Validation state lives under `cluster-validation/` in the selected NPA
configuration directory, or under the configured SkyPilot isolated directory
when one is selected. Keep `current-session.json` and its referenced
`session-*/` directory together. Completed sessions retain their evidence;
the next invocation creates a new session so it can use newly selected
credentials or an updated interpreter without changing an active session.

The owned API follows Nebius CLI `0.12.298` authentication selection: `--config`
selects the profile file, `--profile` overrides `NEBIUS_PROFILE` and the saved
default, and the renewable token cache remains `HOME/.nebius/credentials.yaml`.
`NEBIUS_CONFIG_DIR` does not redirect either CLI file. Isolated SkyPilot homes
retain the incoming CLI home configuration. For a verified RSA service-account
profile, normal cache refresh, creation, and pruning preserve API identity;
the effective profile file, account, key, and explicit credential sources remain
bound. Both split RSA-key profiles and the CLI's
`service-account-credentials-file-path` profile are supported. The latter binds
the absolute JSON file path and its complete bytes, verifies the native
`subject-credentials` RSA/RS256 format, and binds the account and public-key
identity. An optional profile `name` remains part of the bound configuration.
No token is fetched to calculate this identity. Unknown cache entries, OAuth,
mixed authentication settings, relative credential paths, and explicit bearer
aliases retain full-byte verification.
To verify this route with the actual CLI, run
`npa/tests/e2e/test_nebius_json_sa_identity.py` with `NPA_INTEGRATION_E2E=1`,
`NPA_E2E_NEBIUS_JSON_SA_CONFIG` set to the absolute owner-only CLI configuration,
and `NPA_E2E_NEBIUS_JSON_SA_PROFILE` set to its selected JSON service-account
profile. `NPA_E2E_NEBIUS_CLI` optionally selects an absolute CLI executable;
otherwise the test uses `nebius` from `PATH`. The contract targets CLI
`0.12.298`. It reads the selected config and credentials without changing them,
mints into a fresh private test home, verifies the full durable binding before
and after native cache creation, and starts no API, controller, or cloud job.
The native attached-VM profile is also supported when it contains exactly
`endpoint`, `parent-id`, `tenant-id`, and the provider's standard metadata
`token-endpoint`. Its unchanged profile selects the attached identity while
the CLI refreshes or prunes its service-account cache, including an empty or
null token map. Custom token endpoints, extra authentication settings, and
explicit credential-file aliases retain full-byte verification.
Existing API ownership records are never silently rebound to a new file model.
Preserve the original environment and exact controller records when an older
session reports a credential mismatch; do not edit its ownership record.
After an owned idle validation API is retired, NPA recreates its verified
client configuration before restarting discovery. A workflow that loses status
access with `block_relaunch` remains unresolved: resuming reconciles the recorded
managed job instead of submitting a second copy.

Pending GPU pods block gang admission only when their exact Kubernetes node
selectors can match a candidate node. Demand pinned to a different GPU or pool
is excluded without translating product labels into marketing-name aliases.
Unconstrained demand, unavailable candidate labels, and incomplete pending-pod
inventory remain blocking. This is an admission snapshot, not a reservation;
Kubernetes still owns final scheduling.

## Managed-Jobs Controller

NPA defaults SkyPilot managed jobs to a Kubernetes controller:

```yaml
jobs:
  controller:
    resources:
      cloud: kubernetes
      cpus: 4
      memory: 16
      autostop: false
```

`autostop: false` is deliberate. Workbench and SONIC submissions generate a
per-submit `SKYPILOT_GLOBAL_CONFIG`, so the generated config must carry the
jobs-controller resource autostop policy instead of relying on the runner's
default `~/.sky/config.yaml`. This keeps fresh managed-job submits from racing a
shared controller that is already entering `AUTOSTOPPING`.

Do not set `disk_size` for this controller mode. SkyPilot 0.12.2's Kubernetes
backend does not apply custom controller disk sizing; it uses the cluster's
pod storage behavior.

For declarative Kubernetes `npa.workflow` resource profiles, `disk_size` has one
explicit contract: the NPA renderer translates it to SkyPilot
`ephemeral_storage`. This requests pod `ephemeral-storage` capacity instead of
silently emitting the Kubernetes-ignored boot-disk field. Non-Kubernetes
profiles preserve the renderer's prior behavior and do not forward this field.
Raw SkyPilot YAMLs, including the controller configuration above, are not
translated and should use `ephemeral_storage` directly when they need a
Kubernetes storage request.

The Kubernetes controller requires an MK8s node that can fit a 4 vCPU, 16 GiB
pod. The validated `npa-workbench-eu-north1` pattern uses a dedicated CPU node
group such as `cpu-e2/8vcpu-32gb` so the controller does not compete with GPU
workloads.

The previous Nebius VM controller remains available as a fallback from Python
callers:

```python
submit_workflow(yaml_path, run_id, controller_backend="nebius")
```

Use VM controller mode only if the Kubernetes cluster cannot host the
controller pod. It is not the default and should not be required for
properly-sized clusters.

## Kubernetes pod runtime pins

NPA constrains Kubernetes pod bootstrap to SkyPilot `0.12.2` and Ray `2.9.3`
for cluster validation, GPU smoke jobs, workflow workers, and managed-jobs
controllers. Pods also inherit the isolated client's compatibility constraints,
including Kubernetes client `<36` and the validated FastAPI server pin. This
keeps a fresh controller from resolving dependencies that cannot launch workers.
SkyPilot's Kubernetes startup installs packages before uploading
the client wheel; pinning the operator's virtualenv alone does not constrain
that early install. A newer SkyPilot package can otherwise apply incompatible
Ray patches and fail with `Hunk #2 FAILED at 149` in `command_runner.py`.

Generated SkyPilot configurations project the pins from a pod annotation into
a read-only Downward API volume at `/etc/npa-sky-runtime-pins`. The `ray-node`
container receives its constraints file through `UV_CONSTRAINT`, available
before startup. A second projected file is mounted read-only at
`/etc/profile.d/zz-npa-sky-runtime-pins.sh`. SkyPilot starts bootstrap in a
non-login shell and saves its pod environment in `container_env_var.sh`;
subsequent login shells source the NPA file after that environment replay and
remove only NPA's bootstrap constraint path. After validating the original task
inputs, NPA also prefixes user setup/run commands to source this profile: Ray
uses a non-login shell for run commands. Application setup/run commands can
therefore install NPA or use different dependencies in their own environments.
Operator constraint paths remain active. Signed LIBERO profiles keep their
original command bytes and customer-bound digests; their fixed runtime installs
use pip, which does not consume `UV_CONSTRAINT`. No ConfigMap, init container,
additional image, or broader IAM permission is required. Existing pod settings and literal constraint paths are
preserved. Conflicting versions in an existing constraints file fail dependency
resolution rather than silently upgrading the runtime. A `UV_CONSTRAINT` using
`valueFrom` must be changed to a literal path so NPA can preserve both files.

The change applies to newly created pods through NPA; raw `sky` invocations do
not receive NPA's generated configuration automatically. Existing pods and
controllers are not restarted or deleted. Reconcile their recorded jobs before
using the owned controller cleanup/recovery path and retry the GPU smoke before
submitting a workflow. Keep the Kubernetes controller as the default; changing
to a Nebius VM controller does not repair the Kubernetes bootstrap mismatch.

## Upgrade

The validated version is SkyPilot `0.12.2` with the `nebius` and `kubernetes`
extras. To upgrade, create a new venv at a separate path, install the candidate
SkyPilot version, run `sky check`, and replay the NPA SkyPilot e2e before
switching `NPA_SKYPILOT_BIN`.

### Upgrade checklist

The `0.12.2` pin is coupled to every site below. When bumping the version,
update all of them together and re-run the SkyPilot guardrail tests:

1. `npa/src/npa/orchestration/skypilot/_bin.py` — `REQUIRED_SKYPILOT_VERSION`
   (canonical pin; `npa skypilot bootstrap` and `_bin` fail closed on mismatch).
   `npa/src/npa/cli/skypilot/__init__.py` aliases it as `SKYPILOT_VERSION`.
2. `npa/src/npa/cli/skypilot/skypilot-constraints.txt` — re-resolve the
   SkyPilot-compatible dependency set, including its exact local API server pin.
3. `npa/src/npa/orchestration/skypilot/local_api.py` — health-check version
   assertion against the isolated API daemon (`health.get("version")`).
4. `npa/src/npa/orchestration/skypilot/native_preflight.py` —
   `sky.__version__` assertion in the native preflight.
5. `npa/src/npa/orchestration/skypilot/controller_clone.py` —
   `sky.__version__` assertion when cloning controller state.
6. `npa/src/npa/orchestration/skypilot/image_bootstrap_contract.py` —
   `CONTRACT_VERSION` (e.g. `skypilot-0.12.2-v1`); bump the `-vN` suffix and
   re-attest images.
7. `npa/src/npa/deploy/images.py` — attestation label values referencing the
   contract version (e.g. `org.nebius.npa.skypilot-bootstrap-contract=
   skypilot-0.12.2-v1`); rebuilt images must be re-attested.
8. Behavior mirrors of SkyPilot 0.12.2 internals — re-verify each against the
   new version and update the versioned comments:
   - `orchestration/skypilot/resource_quantities.py` (memory-suffix normalization)
   - `orchestration/skypilot/k8s_gpu_catalog.py` (GFD label handling)
   - `orchestration/skypilot/launch_transaction.py` (`jobs launch --name` idempotency)
   - `orchestration/skypilot/workflow_state.py` (S3 mount env vars)
9. `docs/orchestration/skypilot-setup.md` — this section (validated version).
10. `npa/src/npa/orchestration/skypilot/pod_runtime.py` — the Kubernetes
    bootstrap's Ray pin and pod constraints, qualified against the new client.

Controller cleanup uses the originating isolated runtime's user and controller
identity. It snapshots controller metadata into a temporary owned API, without
replaying the original API's pending requests, and verifies remote absence before
removing the original local metadata. The temporary API and queue must stop
before their directory is deleted. If process cleanup cannot be verified, keep
`<isolated-config-dir>/controller-transactions/` and the original runtime for
recovery; do not remove their ownership records or use a shared API as a fallback.

The original workflow API remains running after controller cleanup. For a
unique per-run API, wait for the submit driver and other clients to exit,
retain verified cancellation/controller receipts, then use the existing
`stop_isolated_api(Path(owned_run_directory))` helper and verify its stopped
daemon record. The helper stops local processes only and retains run data.
Follow the [owned API teardown contract](../teardown.md#owned-local-workflow-api)
and [receipt-checked PAIDF example](../../workflows/guides/paidf-cosmos3.md#r7-finish-owned-cleanup).
Its final local-stop block can recover from successful saved receipts without
repeating cloud deletion. Do not stop a shared API or use `sky api stop`.
