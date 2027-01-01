# Managed Kubernetes GPU driver strategy

[Workbench docs](README.md)

NPA uses one GPU driver policy for both direct `npa cluster` provisioning and
`npa fleet`: GPU node groups use a Nebius managed-driver image by default, while
CPU-only node groups and clusters receive no GPU driver settings. The policy is
topology-independent; it derives expected capacity from the requested node
count and GPU preset instead of naming a GPU SKU or assuming eight devices.

## Modes

GPU reservations and driver selection do not supply worker boot-disk quota.
When tenant quota preflight refuses a deployment, NPA retains the exact byte
quantities and also reports required, available, and missing capacity in GiB.
Increase that tenant allowance, release resources you own, or revise the
declared requirements, then rerun with preflight enabled. Object storage and
preemptible GPU placement do not increase network-SSD boot-disk allowance.

| Mode | GPU behavior | Intended use |
| --- | --- | --- |
| `auto` | Select the managed-driver image whenever the active recipe/provider supports it. | Safe default. |
| `managed-image` | Explicitly require the managed-driver image. | Pin the operational contract. |
| `operator` | Use the recipe's in-cluster NVIDIA GPU Operator driver path. | Supported diagnostics or a recipe-specific requirement only. |

The default managed preset is `cuda13.0`. Set `managed_driver_preset` to another
value supported by the selected recipe/provider. NPA validates the value and
does not copy it into unrelated platform-specific rules.

Operator mode is unsafe on an NVSwitch topology when Fabric Manager can start
before Network Operator/MOFED exposes the host InfiniBand management devices.
That failure presents as `NebiusGPUError=True`, Fabric `In Progress`/`N/A`, CUDA
`system not yet initialized`, and Fabric Manager/NVLSM `umad_open_port()` or
`IB_ERROR` failures. NPA identifies an NVSwitch-risk topology from an explicit
GPU cluster or a multi-GPU SXM/NVL preset and rejects operator mode unless the
operator sets `allow_unsafe_nvswitch_operator` deliberately.

Direct configuration:

```hcl
gpu_driver_mode                  = "auto"
managed_driver_preset            = "cuda13.0"
allow_unsafe_nvswitch_operator   = false
```

The same values can be supplied with `npa cluster up --gpu-driver-mode ...`
and `--managed-driver-preset ...`. Fleet puts them in `defaults` or an
individual cluster:

```yaml
defaults:
  gpu_driver_mode: auto
  managed_driver_preset: cuda13.0
  allow_unsafe_nvswitch_operator: false
```

## Driver-version compatibility trials

A workload's minimum driver requirement does not qualify a newer branch for
every tool on the node. NVIDIA's [OptiX 9.1 download requirements](https://developer.nvidia.com/designworks/optix/download)
require R590 or newer. A successful CUDA or GLX/EGL/Vulkan health check alone
does not prove that the workload actually rendered through OptiX.

The current NPA MJLab image locks MuJoCo Warp 3.11.0 and does not include the
OptiX extra. That upstream version has no OptiX backend; upgrading its host
driver alone cannot enable this feature. Run the same separately pinned,
OptiX-capable application runtime in both driver arms: Warp rendering as the
R580 baseline, OptiX rejection as the expected negative control, and both
backends on the candidate driver. Qualify that combination before proposing
any NPA image or dependency update. Keep its results separate from the
existing MJLab image's acceptance evidence.

Driver selection has three different owners in NPA:

- Managed-image nodes receive their driver through the provider's selected
  image/preset. `managed_driver_preset` is not an arbitrary NVIDIA version.
- The ordinary `rtx-rendering` profile uses the marketplace GPU Operator. Its
  exact platform/preset override does not select a driver version.
- The custom-driver/MIG path supplies the repository's component pins, including
  `GPU_DRIVER_VERSION` in `npa/src/npa/cluster_backends/mig.py`. The direct Terraform
  wrapper's `gpu_driver_version` variable also targets this custom-driver path;
  changing it does not change the ordinary marketplace profile. In particular,
  `TF_VAR_gpu_driver_version` does not select a new version on that profile.

Inspect the actual node and its owning image, release, driver resources, and
private Terraform inputs before deciding where to make an upgrade. An
out-of-band driver replacement may be reconciled away by its owner or lost on
node replacement. Do not change shared MIG pins merely to trial an OptiX
workload on an independent RTX node. NPA currently exposes no per-node driver
canary operation; `cluster up` is a provisioning/apply path, not that operation.

Use this acceptance sequence for a proposed R580-to-R595 trial:

1. Allocate a task-owned RTX PRO 6000 environment. Match the intended GPU
   edition, operating system, kernel, container runtime, driver delivery method,
   and workload image. A single-GPU test is preliminary evidence for an
   eight-GPU node; it does not establish full-node or multi-node compatibility.
2. Verify the exact candidate and rollback artifacts are retrievable from the
   registry used by that delivery method. A public NVIDIA image being available
   does not establish its presence in a private mirror or Nebius support for
   the version. Record immutable image digests and package versions privately.
3. Capture the R580 baseline: driver version on every visible GPU, CUDA
   vectorAdd, GLX/EGL/Vulkan readiness, and the customer's actual rendering
   workload. Pin the application, MuJoCo Warp, Warp, OptiX bindings, and assets
   so the candidate test changes only the driver. Record the OptiX 9.1 ABI
   rejection on R580 as an expected negative control, rather than a failing
   CUDA/graphics baseline or an OptiX success through fallback.
4. Put the control in a separate cluster, or under a separately owned driver
   resource with verified, non-overlapping node selectors. The ordinary NPA
   RTX profile selects by platform and preset, so identical nodes in its one
   release are not independent driver arms. Neither `OnDelete` nor a taint
   isolates driver versions when a control pod is later recreated.
   Before an approved node disruption, inspect pods in **all namespaces** and
   host GPU processes. Confirm the maintenance window and a named engineer who
   can restore the baseline. Cordon the candidate during driver replacement;
   restore its prior scheduling state only after its GPU stack is ready.
   Keep the test cluster dedicated and explicitly target test workloads;
   exclude jobs spanning the two driver versions. If a dedicated `NoSchedule`
   trial taint is also needed, verify replacement operator DaemonSets and test
   pods tolerate it before using it. Reusing `nvidia.com/gpu:NoSchedule` does
   not isolate the trial from other GPU workloads that already tolerate it.
   The built-in NPA health pods bind directly with `spec.nodeName`, bypassing
   scheduler `NoSchedule` checks; their success does not prove that scheduled
   test workloads or replacement driver pods tolerate a custom taint. Do not
   use `NoExecute` to isolate a driver trial or treat a label alone as
   scheduling isolation.
5. Install the exact candidate through its owning delivery method. A marketplace
   driver DaemonSet may use `OnDelete`, leaving the old driver pod running after
   a successful release update. Follow the [Fleet maintenance guidance](../../skills/tools/fleet/SKILL.md)
   for stale driver pods; replacing one is disruptive maintenance. After the
   required GPU-stack restart or reboot, confirm the loaded version on every
   GPU and repeat the same health and workload checks. The existing health gate
   does not assert an expected candidate version. For MuJoCo Warp, request
   OptiX explicitly, verify that the active backend is OptiX, and retain actual
   rendered frames and native logs. A fallback to the Warp backend is a failed
   OptiX test even if rendering completes. An NPA MJLab `eval --video` result
   alone is not proof of the MuJoCo Warp OptiX backend.
6. Exercise the customer's Isaac Sim/Isaac Lab versions when used, including
   rendering or camera observations. A headless physics-only pass does not
   establish RTX rendering compatibility. Record untested tools as unverified.
7. Restore R580 through the same owner, restart as required, and repeat the
   baseline checks. Verify the intended declarative pin and replacement-node
   behavior before concluding rollback is reproducible. Retain full-node
   qualification as a separate gate when the initial test used one GPU.

For a native APT trial, a successful solver simulation is not proof that the
package transition will complete. The R595 package names differ from R580;
in a standalone trial, `libnvidia-cfg1` collided with a file still owned by
`libnvidia-cfg1-580` despite a successful APT simulation. Retain a complete,
verified package bundle for the candidate and rollback, inspect the obsolete
package's dependants, and validate the plan again after staging the transition.
Before rebooting, require a clean package audit, exact installed component
versions, and the intended open module version resolved for the next boot's
kernel. If the initramfs contains NVIDIA modules, require those to match too.
After rebooting, confirm the loaded module version. A forced
file overwrite is not evidence of a coherent driver installation. This host
package procedure does not qualify the managed-image or GPU Operator path.

Keep the evidence outside Git, including exact infrastructure identities, logs,
image digests, source revisions, rendered artifacts, and pass/fail results for
each phase. Promote only the narrowly qualified configuration after review;
passing an experiment does not establish an official support commitment.
If allocation, access, or a prerequisite fails, report the test as blocked and
leave the existing driver defaults in place.

### Standalone R595 experiment

A January 2027 standalone native-APT experiment exercised one eight-GPU
RTX PRO 6000 Blackwell Server Edition node with Ubuntu 24.04 and an NVIDIA
6.11 kernel. It compared R580.173.02 with R595.112.13 using the same frozen
MuJoCo Warp 4.2.0 development source, MuJoCo core 4.2.1 development build,
Warp 1.20.1, warp-optix 0.4.0, and pyoptix 9.1.5. This is separate evidence
from the NPA image's MuJoCo Warp 3.11.0 runtime.

| Check | R580.173.02 | R595.112.13 |
| --- | --- | --- |
| Warp RGB/depth and moving box/mesh geometry | Passed on all eight GPUs | Passed on all eight GPUs |
| Explicit native OptiX pipeline, traversal, launch, and rendered geometry | Expected unsupported-ABI rejection on all eight GPUs | Passed on all eight GPUs |
| CUDA arithmetic | Passed on all eight GPUs | Passed on all eight GPUs |
| EGL pixel rendering and GLX hardware context | Passed on one device | Passed on one device |
| Vulkan and Docker driver visibility | Enumerated eight devices; Docker exposed graphics/OptiX libraries | Same checks passed |
| Reboot persistence | Baseline boot verified | Second distinct boot, all-eight-GPU OptiX/CUDA, and rendered-output parity passed |

Actual RGB/depth comparisons passed between the two Warp driver arms and
between Warp and OptiX on R595. These checks establish this frozen standalone
rendering configuration, not throughput, multi-node operation, or a customer's
full application. Docker library visibility does not establish rendering in an
NPA workbench container or Kubernetes GPU Operator delivery.

Isaac Sim remains a separate acceptance gate. The single-camera 128×128 RTX
probe passed initially with Isaac Sim 5.1.0.0 on R580, but later readback failed
on both R595 and the R580 rollback; one R595 repeat also crashed during startup.
Those results do not isolate a driver regression and do not qualify 5.1 for the
upgrade. Isaac Sim 6.0.1.0 passed a single-camera RGB/depth and moving-geometry
smoke on both R595 and the R580.173.02 rollback using the same separate
experimental RTX camera probe. That narrow pass does not qualify Isaac Lab
integrations or establish general Isaac compatibility.

Rollback to the R580.173.02 comparison arm restored Warp output parity and
the expected OptiX ABI rejection on all eight GPUs. The node's original
R580.196.07 driver packages and APT preferences were then restored and verified
after reboot, with the original persistent services running. All-eight-GPU
Warp/CUDA, original-render comparisons, EGL/GLX, Vulkan enumeration, and Docker
driver visibility checks passed again. Managed-image availability, private operator
artifacts, Kubernetes canary selectors, and replacement-node reconciliation
remain separate unqualified gates. Keep driver and application defaults in
place until the intended owning delivery path and customer workloads pass.

## RTX rendering workload profile

RTX rendering is the deliberate exception to the managed-image default. Use the
single explicit profile instead of assembling independent platform, preset, and
driver flags:

```bash
npa cluster up --gpu-workload-profile rtx-rendering \
  --gpu-graphics-smoke-image '<reviewed-registry>/graphics@sha256:<64-hex-digest>'
# or, for additive project setup:
npa provision-if-absent --gpu-workload-profile rtx-rendering \
  --gpu-graphics-smoke-image '<reviewed-registry>/graphics@sha256:<64-hex-digest>'
```

The marketplace driver defaults may omit zonal RTX selectors. NPA supplies an
exact platform and preset override through
`nebius.nvidiaDriverCRDPatch.profiles`, with RDMA disabled. A configuration hash
makes changes to those write-only Helm values update existing releases.
Both the shared backend and the direct Terraform wrapper carry this profile.
It also sets the toolkit's `RUNTIME_CONFIG_SOURCE=file` so the generated
containerd drop-in uses the on-disk root configuration's schema. The default
`containerd config dump` path can migrate an older schema in memory and produce
a drop-in that the unchanged root configuration cannot load.
Alternate recipes must wire `gpu_operator_rtx_driver_profile` or preflight
rejects them before cloud mutation.

`rtx-rendering` selects `gpu-rtx6000`, or preserves an explicitly resolved
zonal variant such as `gpu-rtx6000-a`, and defaults to one
`1gpu-24vcpu-218gb` GPU node, and also accepts the platform's
`8gpu-192vcpu-1744gb` RTX PCIe preset when it is explicitly requested. Both
shapes select the supported NVIDIA GPU Operator mounted-driver path. The
8-GPU RTX preset is not an SXM/NVL fabric topology, so GPU-cluster/InfiniBand
settings remain disabled.
It also makes graphics readiness mandatory. After the ordinary stability and
per-node CUDA vectorAdd gates, NPA runs the selected graphics probe image
with `runtimeClassName: nvidia` and `NVIDIA_DRIVER_CAPABILITIES=all` on every
requested GPU node. The pod must dynamically load `libGLX_nvidia.so.0` and
`libEGL_nvidia.so.0`, create a Vulkan instance, and enumerate an NVIDIA physical
device. A missing runtime class, library mount, ICD, or device fails deployment.

The default `tool://sonic` follows the governed public-release policy. The
historical SONIC release remains quarantined, so a deployment requiring graphics
health must select a reviewed operator image before provisioning. Use
`--gpu-graphics-smoke-image` with either CLI, `gpu_graphics_smoke_image` in Fleet
YAML, or the matching SDK argument. Existing explicit operator tags remain
supported; prefer an immutable digest qualified for GLX/EGL/Vulkan. An image
pull and a hardware health pass do not establish image-byte acceptance.
An omitted or null Fleet image uses the governed default; other non-string
values and an empty image for an enabled graphics check are rejected.
CPU-only or disabled graphics checks do not resolve this default. Read-only
plans and the existing standalone `--skip-validate` option remain available;
skipping validation does not establish graphics readiness.

Fleet and SDK use the same contract:

```yaml
defaults:
  gpu_workload_profile: rtx-rendering
  gpu_graphics_smoke_image: '<reviewed-registry>/graphics@sha256:<64-hex-digest>'
```

```python
ClusterSpec(
    name="render",
    gpu_workload_profile="rtx-rendering",
    gpu_graphics_smoke_image="<reviewed-registry>/graphics@sha256:<64-hex-digest>",
)
```

The empty profile retains all historical defaults. Conflicting platform,
preset, zero-GPU, or managed-image selections fail closed. The existing
NVSwitch operator rejection is unchanged; this profile cannot be applied to an
SXM/NVL topology and does not enable the unsafe acknowledgement.

## Recipe compatibility

The vendored `k8s-training` recipe exposes both the managed-image selection and
configurable preset. Fleet inspects that same capability after materializing a
vendored, `--k8s-training-ref`, or `--k8s-training-dir` source:

- a compatible recipe receives the selected image flag and preset;
- a recipe with a fixed managed preset may be used only when it matches the
  requested preset;
- a GPU recipe that cannot represent the selected strategy fails before
  Terraform apply with the missing input/wiring in the error;
- CPU-only clusters do not require those GPU recipe capabilities.

An alternate recipe therefore cannot silently fall back to the operator path.

## Fail-closed deployment health

After Terraform and kubeconfig creation, both direct and Fleet paths use the
same Kubernetes health gate. For a requested GPU topology it requires:

1. At least the expected total nodes are Ready and the exact expected GPU-node
   count is observable.
2. Total `nvidia.com/gpu` allocatable equals `GPU nodes × GPUs encoded by the
   requested preset`.
3. No requested GPU node has `NebiusGPUError=True`.
4. NVSwitch Fabric is `Completed`/`Success` wherever Kubernetes node metadata,
   conditions, or `nvidia-smi -q` exposes its state.
5. The provider device-plugin components (`managed-image`) or GPU Operator
   components (`operator`) are Running and Ready.
6. Node names and boot IDs do not change during the stabilization interval.
7. When live CUDA validation is enabled, NVIDIA vectorAdd reports `Test PASSED`
   on every requested GPU node; the pod also captures `nvidia-smi -q`.
8. For `gpu_workload_profile: rtx-rendering`, GLX and EGL load through the
   operator mount and Vulkan enumerates an NVIDIA physical device on every GPU
   node.

Direct provisioning saves the local cluster state as `VALIDATING` before the
gate and `RUNNING` only afterward. Fleet records `validating-gpu-health`, then
`deployed`; failure is `deployed-validation-failed`. Fleet retains the cluster,
kubeconfig, Terraform state, and a permission-restricted `gpu-health.json`
under its per-cluster install directory so an operator can inspect evidence and
retry reconciliation. CUDA smoke pods are deleted after each attempt.

Fleet settings are `gpu_health_stabilization_seconds`,
`gpu_health_timeout_minutes`, `gpu_cuda_smoke`, `gpu_cuda_smoke_image`,
`gpu_graphics_smoke`, and `gpu_graphics_smoke_image`.
Direct equivalents are `--gpu-health-stabilization-seconds`,
`--validation-timeout`, `--gpu-cuda-smoke/--skip-gpu-cuda-smoke`, and
`--gpu-cuda-smoke-image`; graphics image selection uses
`--gpu-graphics-smoke-image`. Skipping validation is an explicit diagnostic
choice, not the success default.

## Qualifying an existing standalone RTX cluster

The operator-invoked standalone harness preserves its explicit live opt-in and
does not provision, select, or mutate a cluster beyond its short-lived health
pods. Alongside the existing exact cluster selectors, it requires
`NPA_E2E_MK8S_GRAPHICS_SMOKE_IMAGE` to be a reviewed immutable
`<registry>/<image>@sha256:<64-hex-digest>` reference. A missing, tagged, or
malformed reference is refused before the harness invokes GPU health or
`kubectl`; it never falls back to the quarantined `tool://sonic` default.

```bash
NPA_E2E_MK8S_RTX_RENDERING=1 \
NPA_E2E_MK8S_GPU_KUBECONFIG=/private/path/to/kubeconfig \
NPA_E2E_MK8S_GPU_NODES=1 \
NPA_E2E_MK8S_GPU_PLATFORM=gpu-rtx6000 \
NPA_E2E_MK8S_GPU_PRESET=1gpu-24vcpu-218gb \
NPA_E2E_MK8S_GPU_DRIVER_MODE=operator \
NPA_E2E_MK8S_GRAPHICS_SMOKE_IMAGE='<reviewed-registry>/graphics@sha256:<64-hex-digest>' \
npa/.venv/bin/python -m pytest npa/tests/e2e/test_mk8s_gpu_health_live.py -q -s
```

This selector is an operator-owned runtime input and must not be committed to
public configuration. The harness retains the CUDA, mixed-pool, and live
authorization gates; its private health evidence and short-lived pods remain
subject to the existing cleanup checks.

## Qualifying an existing RTX Fleet

Deployment runs the graphics gate before reporting a target as deployed. To
repeat that gate after a driver, node, or runtime change, use the registered
Fleet identity instead of a global Kubernetes context:

```bash
npa fleet verify-graphics \
  --spec /path/to/private-fleet.yaml \
  --concurrency 4 \
  --evidence-dir /path/outside/the/repository \
  --output json
```

The command accepts `--only-projects`, `--only-clusters`, `--project-prefix`,
and `--profile`. Every selected cluster must declare `gpu_workload_profile:
rtx-rendering`, use the operator driver path, and use a supported positive-GPU
RTX shape (the documented one-GPU default or explicit eight-GPU PCIe shape).
NPA
fresh-verifies the provider project, cluster, and registered kubeconfig before
waiting for the declared stability interval. It then runs CUDA vectorAdd and
the GLX/EGL/Vulkan probe on every RTX worker. Any missing worker or partial
evidence fails the command.

Exact node names and provider identity evidence are written with owner-only
permissions outside Git. CLI output is publication-safe and contains target
indices, counts, failure categories, and hashes. `npa.sdk.fleet.verify_graphics`
uses the same implementation for automation.

## Recovering one interrupted Fleet apply

If an MK8s Fleet apply is interrupted after the provider has created the exact
target, use the guarded recovery operation rather than rerunning Terraform or
editing its state:

```bash
npa fleet recover \
  --spec /path/to/private-fleet.yaml \
  --only-projects <project> \
  --only-clusters <cluster> \
  --yes \
  --output json
```

Recovery accepts exactly one declared MK8s target. It requires the saved Fleet
owner marker, provisioning sidecar, immutable recipe release, materialized
inputs, and Terraform cluster identity to agree with the declaration. It also
refuses an active local Terraform apply, provider/plugin child, or process
holding the target's Terraform state/lock, and freshly verifies the exact
provider project, terminal cluster state, and requested node topology before
registering ordinary Fleet and kubeconfig context state.

This operation never runs Terraform, force-unlocks it, edits Terraform state,
creates a duplicate target, or deletes the retained target. A stale lock file
is intentionally left intact. The resulting
`recovered-pending-validation` status is not readiness: the owner must complete
the normal storage, graphics, and workload qualification gates before using the
cluster.

## Migrating existing affected pools

A code upgrade changes future rendered node-group configuration; it cannot
replace the boot image or driver stack on an already-running node. Existing GPU
pools that booted with the operator driver and exhibit the recovery loop need a
controlled rolling node-group update or recreation after the spec is set to
`auto` or `managed-image`.

Plan replacement capacity and reservation binding first, cordon/drain only
within the workload's disruption policy, replace nodes in controlled batches,
and require this health gate before returning the pool to service. Do not treat
an unchanged node that was merely power-cycled as migrated. Preserve the failed
health evidence until the replacement pool has remained stable.
