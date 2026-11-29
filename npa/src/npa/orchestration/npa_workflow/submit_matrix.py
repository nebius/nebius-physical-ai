"""Live-submit matrix for npa.workflow twins.

Shared by e2e tests and the operator runner. SkyPilot-only exceptions (burst,
sim-to-real monolithic, etc.) are intentionally absent — see
``workflows/README.md``.

Parallel sweeps are no longer such an exception: ``isaac-lab-rl-sweep.yaml`` is an
``npa.workflow`` spec in this matrix, verified live on four GPUs, and the raw SkyPilot
template it was ported from has been retired.

The raw SkyPilot task catalog is being retired one live-verified twin at a time; the
remaining templates are pinned in
``npa/tests/guardrails/test_skypilot_catalog_retirement.py``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from npa.orchestration.npa_workflow.blueprints import resolve_npa_workflow_spec
from npa.orchestration.npa_workflow.spec import load_spec


@dataclass(frozen=True)
class SubmitLiveCase:
    """One npa.workflow case to render or submit through SkyPilot."""

    spec: str
    tier: str  # cpu | gpu | multi
    #: Secrets this twin's stages actually read. The live test SKIPS the case
    #: when one is missing from the operator env, so listing a secret the
    #: exercised path never consumes turns an unrelated gap in someone's env
    #: into a silently no-op day of the daily GPU rotation. List only what the
    #: twin needs to run; the render's ``SECRET_ENV_HINTS`` cover the rest.
    secret_envs: tuple[str, ...] = ()
    requires_token_factory: bool = False
    plan_only: bool = False
    #: Required, machine-checked explanation for every non-executing matrix
    #: entry. Empty for every real-submit case.
    plan_only_justification: str = ""
    #: Skip this twin in the bounded daily GPU rotation because it cannot pass as
    #: a standalone submit today (needs a prior workflow's artifact, an input not
    #: staged into the job, or infra the npa.workflow render doesn't yet wire).
    #: The twin stays in the matrix for manual/plan runs; ``skip_reason`` explains
    #: the gap so it can be re-included once fixed.
    rotation_skip: bool = False
    skip_reason: str = ""
    notes: str = ""
    #: Submit through the runtime orchestrator (``submit --runtime``) instead of
    #: the one-shot serial path. Required for specs with a ``parallel:`` group or
    #: a loop that must early-exit on the real decision artifact.
    runtime: bool = False
    #: Explicit workflow preset passed through the same CLI used by operators.
    preset: str = ""
    #: Config overrides applied at submit time (``--var k=v``), e.g. to drive a
    #: gate threshold in one live run.
    config_vars: tuple[tuple[str, str], ...] = ()
    #: Expected number of concurrent tasks in the spec's largest parallel wave
    #: (0 when the spec has no fan-out); asserted from the live job timeline.
    expected_parallel_tasks: int = 0
    #: Workbench tool whose image every task of this spec needs (resolved against
    #: the live registry at submit time). Set for specs whose stages run inside a
    #: baked image instead of the default SkyPilot image + staged npa source.
    image_tool: str = ""
    #: Exact toolRef -> image-tool mappings for workflows that require several
    #: distinct workbench images in one run.
    image_overrides: tuple[tuple[str, str], ...] = ()
    #: Per-wave deadline for this case, in seconds. 0 = use
    #: ``NPA_E2E_NPA_WORKFLOW_SUBMIT_MAX_WAIT_SECONDS``. Set it when one case is
    #: much slower than the rest (a 8 GB image pull plus GPU training) so the whole
    #: runtime tier does not have to run with the slowest case's deadline.
    max_wait_seconds: int = 0


_PLAN_ONLY_IMAGE_DIGEST = "sha256:" + "0" * 64


def plan_only_config_vars(
    case: SubmitLiveCase, registry: str
) -> tuple[tuple[str, str], ...]:
    """Return safe image pins for a render-only matrix preflight.

    Args:
        case: The matrix case being rendered without a live submission.
        registry: Registry prefix used solely for inert immutable plan fixtures.
    Returns:
        The case overrides plus one inert digest pin per declared required image.
    Raises:
        ValueError: If the matrix case no longer resolves to a shipped workflow.
    """
    values = dict(case.config_vars)
    if case.plan_only or case.spec == "sim2real.yaml":
        path = resolve_npa_workflow_spec(case.spec)
        if path is None:
            raise ValueError(f"plan-only matrix spec not found: {case.spec}")
        for key in load_spec(path).config.get("required_immutable_images", []):
            values.setdefault(
                key,
                f"{registry}/plan-only/{path.stem}-{key}@{_PLAN_ONLY_IMAGE_DIGEST}",
            )

    # Sim2Real's runtime case still renders a dry-run matrix plan with inert
    # pins from required_immutable_images, and also needs source attestation
    # plus a read-only Isaac cache fixture.
    if case.spec == "sim2real.yaml":
        values.setdefault("source_sha", "0" * 40)
        values.setdefault("isaac_cache_pvc", "plan-only-isaac-cache")
    return tuple(values.items())


def execution_config_vars(case: SubmitLiveCase) -> tuple[tuple[str, str], ...]:
    """Return only operator-declared overrides for a live matrix submission.

    Render-preflight fixtures are intentionally excluded: an inert digest is a
    valid planner input, never an execution image declaration.
    """
    return case.config_vars


SUBMIT_LIVE_MATRIX: tuple[SubmitLiveCase, ...] = (
    SubmitLiveCase(
        "marble-go1-inspection.yaml",
        "gpu",
        secret_envs=("WLT_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        preset="warehouse",
        notes="One selected situation: real hosted generation, one Go1 CUDA collector and continuous standalone HTML. All five preset commands have recorded GPU evidence.",
    ),
    SubmitLiveCase(
        "marble-warehouse-quadruped.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires an operator-owned generated Marble warehouse bundle.",
        notes="Pretrained Go1 CPU control and articulated physics; gsplat/Warp CUDA sensors and Cycles CUDA robot rendering on one RTX PRO 6000.",
    ),
    SubmitLiveCase(
        "marble-navigation-rl.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires an operator-owned generated Marble world and a qualified immutable Isaac runtime image.",
        notes="Actual collider preparation, native ANYmal GPU physics and PPO, and held-out checkpoint evaluation; acceptance is recorded separately.",
    ),
    SubmitLiveCase(
        "marble-manufacturing-pallet-detection.yaml",
        "gpu",
        secret_envs=("WLT_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires an operator-provided, group-disjoint real pallet dataset and training-only RGBA cutouts.",
        notes="Real World API generation, gsplat CUDA rendering, and matched-budget Faster R-CNN real-test comparison. No sample-world override.",
    ),
    SubmitLiveCase(
        "marble-warehouse-rover.yaml",
        "gpu",
        secret_envs=("WLT_API_KEY", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        notes=(
            "Real World API warehouse generation, PyBullet wheel dynamics, "
            "gsplat CUDA RGB and Warp CUDA depth, with a standalone HTML replay."
        ),
    ),
    SubmitLiveCase(
        "marble-world-capture.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        config_vars=(("world_source", "sample-hobbit"),),
        notes="Real imported Marble example rendered by gsplat CUDA; generation mode separately requires WLT_API_KEY.",
    ),
    SubmitLiveCase(
        "marble-spatial-scan.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        config_vars=(("world_source", "sample-hobbit"),),
        notes="Real imported Marble collider raycast by NVIDIA Warp CUDA with depth and interactive HTML artifacts.",
    ),
    SubmitLiveCase(
        "robot-policy-train-and-serve.yaml",
        "multi",
        runtime=True,
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes="Public SmolVLA/FiftyOne training, both measured retry gates, two GPU serving workers and standalone HTML proof.",
    ),
    SubmitLiveCase(
        "physical-prompt-comparison.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NEBIUS_TOKEN_FACTORY_KEY",
        ),
        runtime=True,
        requires_token_factory=True,
        expected_parallel_tasks=2,
        notes="Full Wan 2.1 physical-prompt comparison: six scenarios, two seeds, three arms, blinded video judgment.",
    ),
    SubmitLiveCase(
        "digital-twin-campus-render.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required operator runtime image has not completed current native "
            "renderer qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable operator runtime image and current RTX "
            "OptiX rendering acceptance."
        ),
        notes="RTX OptiX campus rendering, native geometry counts, four camera routes and private offline HTML.",
    ),
    SubmitLiveCase(
        "digital-twin-cuda-render.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required operator runtime image has not completed current native "
            "CUDA rendering qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable operator runtime image and compatible "
            "CUDA rendering acceptance."
        ),
        notes="Native Blender Cycles CUDA reference scene, OpenUSD/glTF export, and offline HTML with bound rendering evidence.",
    ),
    SubmitLiveCase(
        "video-variant-sweep.yaml",
        "multi",
        runtime=True,
        requires_token_factory=True,
        expected_parallel_tasks=2,
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NEBIUS_TOKEN_FACTORY_KEY",
            "NPA_LINEAGE_POSTGRES_DSN",
            "MLFLOW_TRACKING_URI",
            "MLFLOW_EXPERIMENT_ID",
        ),
        rotation_skip=True,
        skip_reason="Requires explicit source and variant manifests, an accessible reasoner, and private Postgres/MLflow services.",
        notes="Real conditioned Transfer workers, paired visual review, and tracked accepted dataset publication.",
    ),
    SubmitLiveCase(
        "video-variant-sweep-cosmos3.yaml",
        "multi",
        runtime=True,
        requires_token_factory=True,
        expected_parallel_tasks=2,
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NEBIUS_TOKEN_FACTORY_KEY",
            "NPA_LINEAGE_POSTGRES_DSN",
            "MLFLOW_TRACKING_URI",
            "MLFLOW_EXPERIMENT_ID",
        ),
        rotation_skip=True,
        skip_reason="Requires explicit source and variant manifests, an accessible reasoner, and private Postgres/MLflow services.",
        notes="Guarded native Cosmos3 full-source transfer workers, paired visual review, and tracked accepted dataset publication.",
    ),
    SubmitLiveCase(
        "rgbd-scan-to-policy-demo.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required assembly, reconstruction, and Isaac images lack a common "
            "current workload qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires qualified immutable assembly, reconstruction, and Isaac "
            "operator images for the current workflow."
        ),
        notes="Full public RGB-D sample download, measured scene, 4,000-case native training/evaluation, and HTML evidence.",
    ),
    SubmitLiveCase(
        "field-failure-reference-demo.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required navigation and reconstruction images lack current native "
            "workload qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires qualified immutable navigation and reconstruction operator "
            "images for the current workflow."
        ),
        notes="Public baseline training and office/warehouse replay; disjoint development/final evaluation and measured HTML evidence.",
    ),
    SubmitLiveCase(
        "shared-scene-navigation.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires an operator-owned Isaac task adapter, scene/reset bundle and exact BYOF image digest.",
        notes="Native Isaac training and checkpoint evaluation; dedicated opt-in runtime test. GPU acceptance unverified.",
    ),
    SubmitLiveCase(
        "field-failure-policy-improvement.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires sealed field captures, navigation policy code, and immutable operator adapter images.",
        notes=(
            "Real navigation adapter path; no GPU acceptance yet. Execute with "
            "test_field_failure_policy_live_e2e.py and the explicit operator configuration."
        ),
    ),
    SubmitLiveCase(
        "multicamera-rgbd-warehouse.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required Isaac operator image has not completed current native "
            "warehouse capture qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable Isaac operator image and current native "
            "warehouse capture acceptance."
        ),
        notes="Public runtime-fetched warehouse with full USD/MDL dependencies; four 1280x720 RGB-D streams and independently verified fused clouds.",
    ),
    SubmitLiveCase(
        "multicamera-rgbd-capture.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason=(
            "The pinned Isaac Sim 6.0.1 renderer has not completed this rig's live "
            "acceptance; requires an operator-qualified runtime and staged source."
        ),
        notes=(
            "Executable calibrated four-camera procedural room capture and separate "
            "S3 decode/geometry validation. Industrial USD and calibration are "
            "operator inputs. Dedicated opt-in live coverage verifies retained data."
        ),
    ),
    SubmitLiveCase(
        "behavior-comet-native-full-training.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        plan_only=True,
        plan_only_justification=(
            "The reference requires operator-bound source, dataset, parent, "
            "runtime and admission identities, an immutable runtime image, "
            "and a durable volume; shipped values are explicit placeholders."
        ),
        notes="Native OpenPI input preflight, full-state training and durable resume.",
    ),
    SubmitLiveCase(
        "behavior-challenge-eval.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        plan_only=True,
        plan_only_justification=(
            "Licensed BEHAVIOR asset use is unresolved; the shipped runtime image "
            "is an explicit placeholder. Dedicated live coverage requires an "
            "operator-prepared runtime, asset volume, and fixed policy service."
        ),
        notes="Official v3.9.2 RGBD evaluator; no challenge score has been measured.",
    ),
    SubmitLiveCase(
        "xr1-antioch-finetune.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason=(
            "Requires an operator-owned Antioch session, physically qualified "
            "demonstrations, pinned XR1 assets, and the verified SM120 runtime in S3."
        ),
        notes="Native eight-RTX-PRO-6000 XR1 fine-tuning; paired Antioch robot evaluation is a separate operator step.",
    ),
    SubmitLiveCase(
        "lyra-reconstruction.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason="Requires a checksummed captured-video bundle and operator-scoped internal Lyra R&D use.",
        notes="Pinned upstream Lyra reconstruction, real Gaussian render and retained depth/camera predictions.",
    ),
    SubmitLiveCase(
        "gaussian-splatting-reference.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "Reference workflow has an explicit placeholder runtime image; an "
            "operator must supply a qualified immutable COLMAP/gsplat environment."
        ),
        rotation_skip=True,
        skip_reason="Requires calibrated private images, intrinsics and a qualified operator CUDA runtime.",
        notes="Real native COLMAP and gsplat commands; no GPU execution or quality claim.",
    ),
    SubmitLiveCase(
        "lyra-scene-actions.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required Isaac operator image lacks a current qualified immutable "
            "candidate, so this workflow may render but cannot submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable Isaac operator image, matching Lyra "
            "reconstruction, metric geometry, and a calibrated robot mounting bundle."
        ),
        notes="Native RTX manipulation in the imported collision scene with a scene-matched offline HTML review.",
    ),
    SubmitLiveCase(
        "physical-augmentation.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required Isaac operator image has not completed current native "
            "physical augmentation qualification, so this case may render but not submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable Isaac operator image and current native "
            "physical augmentation acceptance."
        ),
        notes="Native RTX Franka physical variants, regenerated IK actions, verified transitions, and LeRobot/Rerun demonstrations.",
    ),
    SubmitLiveCase(
        "franka-rl-transfer.yaml",
        "gpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NEBIUS_TOKEN_FACTORY_KEY",
        ),
        runtime=True,
        requires_token_factory=True,
        plan_only=True,
        plan_only_justification=(
            "The quarantined Isaac default requires an independently qualified immutable "
            "operator image and current native RTX acceptance before live submission."
        ),
        rotation_skip=True,
        skip_reason=(
            "The Isaac Lab default is quarantined; requires an independently qualified "
            "operator image and native RTX acceptance."
        ),
        notes="Real Franka PPO with USD parts, paired physics tests, blinded Token Factory audit, and LeRobot/RRD capture.",
    ),
    SubmitLiveCase(
        "lerobot-transfer.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        expected_parallel_tasks=2,
        image_tool="lerobot",
        notes="Pinned PushT data, matched real ACT training, paired closed-loop shifts, next-demo queue and RRD.",
    ),
    SubmitLiveCase(
        "byof-mochi-1.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-cogvideox-2b.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-wan2.1-14b.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-lingbot-world.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-depth-anything-v2.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-sam2.1.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification="requires operator-authorized runtime model downloads and capability-specific input preparation",
        notes="Uses a qualified public GHCR image; exact-digest GPU evidence is recorded in the OSS solution catalog.",
    ),
    SubmitLiveCase(
        "byof-embodiedgen.yaml",
        "gpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NEBIUS_TOKEN_FACTORY_KEY",
        ),
        requires_token_factory=True,
        plan_only=True,
        plan_only_justification=(
            "The automated matrix intentionally does not replay the qualified private "
            "GPU run; each operator submission requires its own private image, "
            "credential, input/output, and fresh target preflight."
        ),
        notes=(
            "One exact private image completed TRELLIS generation, EmbodiedGen "
            "URDF/MJCF export, and PyBullet settling on RTX PRO 6000; no public "
            "image or target-wide readiness is implied."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-policy-model-factory.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="cosmos3",
        notes="Native LIBERO policy SFT, matching simulator evaluation, failure feedback, and guarded video candidates. Requires eight GPUs by default and runtime training dependency fetch.",
    ),
    SubmitLiveCase(
        "flex-pi-b200-public-training.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="flex-pi",
        notes="Four-GPU public YAM training with runtime-only immutable inputs, complete validation and fresh checkpoint resume; requires current NPA source overlay.",
    ),
    SubmitLiveCase(
        "flex-pi-b300-multinode-public-training.yaml",
        "multi",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="flex-pi",
        notes="Four one-B300 hosts, one global four-rank workload, original normalization supplied by the operator, full validation and independently restored per-rank checkpoint state.",
    ),
    SubmitLiveCase(
        "flex-pi-b200-inference.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="flex-pi",
        notes=(
            "Real single-B200 flex-pi action-only inference on a pinned public "
            "RoboTwin observation; publishes action/provenance artifacts."
        ),
    ),
    SubmitLiveCase(
        "flex-pi-b300-inference.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="flex-pi",
        notes="Real compiled single-B300 inference with the current NPA source overlay and hash-pinned runtime CUDA 12.9 assembler.",
    ),
    SubmitLiveCase(
        "flex-pi-rtxpro-inference.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="flex-pi",
        notes=(
            "Real single-RTX PRO 6000 flex-pi action-only inference on a pinned "
            "public RoboTwin observation; publishes action/provenance artifacts."
        ),
    ),
    SubmitLiveCase(
        "curobo-benchmark.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="curobo",
        notes="Complete MotionBenchMaker and MPiNets cases, kinematic and 3 kg dynamics modes, verified journal and RRD.",
    ),
    SubmitLiveCase(
        "seedvr2-video-restoration.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="seedvr2",
        notes=(
            "Pinned official SeedVR2-3B restoration on one H100, followed by "
            "independent S3 readback verification and matched review media."
        ),
    ),
    SubmitLiveCase(
        "open3d-registration.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="open3d",
        rotation_skip=True,
        skip_reason=(
            "npa-open3d is a validation candidate that has not been pushed to the "
            "shared registry, so a rotation submit has no image to pull. The same "
            "six stages have been run end to end in the built image against real "
            "S3; re-include this case in the same change that publishes the tag."
        ),
        notes=(
            "Real Open3D RANSAC/FPFH + ICP registration, multiway pose-graph "
            "optimization, Poisson reconstruction and a decode-verified RRD. "
            "CPU-only: Open3D's registration and geometry APIs have no CUDA path."
        ),
    ),
    SubmitLiveCase(
        "newton-train-teacher.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification=(
            "Newton workbench pipeline stages are stubs in this release: "
            "train-teacher raises NewtonPipelineError (not implemented), so the "
            "spec exercises config validation and the toolRef argv only."
        ),
        notes=(
            "Anchors the newton/train_teacher three-tier contract "
            "(CLI <-> SDK <-> spec); real Newton simulation lands with "
            "nebius/nebius-physical-ai#499."
        ),
    ),
    SubmitLiveCase(
        "openvla-train.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification=(
            "OpenVLA workbench pipeline stages are stubs in this release: "
            "train prints an upstream argv plan (not implemented), so the "
            "spec exercises config validation and the toolRef argv only."
        ),
        notes=(
            "Anchors the openvla/train three-tier contract "
            "(CLI <-> SDK <-> spec); real OpenVLA-OFT fine-tuning lands with "
            "nebius/nebius-physical-ai#500. Base weights resolve at runtime "
            "through the HF Hub cache."
        ),
    ),
    SubmitLiveCase(
        "molmoact-finetune.yaml",
        "gpu",
        plan_only=True,
        plan_only_justification=(
            "MolmoAct workbench pipeline stages are stubs in this release: "
            "finetune validates the config and returns a plan-only manifest "
            "(training not implemented), so the spec exercises config "
            "validation and the toolRef argv only."
        ),
        notes=(
            "Anchors the molmoact/finetune three-tier contract "
            "(CLI <-> SDK <-> spec); real MolmoAct fine-tuning lands with "
            "nebius/nebius-physical-ai#502. Base weights resolve at runtime "
            "through the HF Hub cache."
        ),
    ),
    SubmitLiveCase(
        "alpamayo2-super-inference.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="alpamayo2-super",
        notes=(
            "Real single-B200 Alpamayo 2 Super VLM + diffusion-expert inference; "
            "publishes calibrated trajectory JSON/PNG and provenance. Requires "
            "operator-side PhysicalAI-AV dataset acceptance."
        ),
    ),
    SubmitLiveCase(
        "antioch-offline-policy-train.yaml",
        "gpu",
        secret_envs=(
            "ANTIOCH_WORKBENCH_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        image_overrides=(("workbench.lerobot.policy_train", "lerobot"),),
        notes=(
            "Requires the operator's separately deployed Antioch adapter and a synthetic "
            "immutable project; trains an offline ACT checkpoint from the collected dataset."
        ),
    ),
    SubmitLiveCase(
        "isaac-arena-evaluation-b200.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="isaac-arena",
        notes=(
            "Real completed-episode, state-only Isaac Lab-Arena policy_runner "
            "evaluation on one B200; publishes scored JSONL and HTML report."
        ),
    ),
    SubmitLiveCase(
        "isaac-arena-evaluation-rtxpro.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="isaac-arena",
        notes=(
            "Real completed-episode Isaac Lab-Arena policy_runner evaluation "
            "on RTX PRO 6000; additionally requires a recorded viewport MP4."
        ),
    ),
    SubmitLiveCase(
        "alpamayo2-ray-sweep.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="alpamayo2-super",
        notes="Real Ray scenario/seed/diffusion sweep; requires current staged NPA source and gated PhysicalAI-AV access.",
    ),
    SubmitLiveCase(
        "alpamayo2-ray-hardcases.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="alpamayo2-super",
        notes="Ray baseline followed by error-threshold selection and matched-seed refinement; requires current staged NPA source.",
    ),
    # --- CPU / zero-GPU (Token Factory hosted) ---
    SubmitLiveCase(
        "encord-labeling-demo.yaml",
        "cpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "ENCORD_SSH_KEY_B64",
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires operator-selected media and content-bound prelabels; creates "
            "an Encord dataset, ontology, project, and unreviewed annotations."
        ),
    ),
    SubmitLiveCase(
        "encord-push.yaml",
        "cpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "ENCORD_SSH_KEY_B64",
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires an operator-selected Encord integration, folder, and source "
            "prefix; keep it available for an explicitly configured live run."
        ),
    ),
    SubmitLiveCase(
        "encord-pull.yaml",
        "cpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "ENCORD_SSH_KEY_B64",
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires an operator-selected existing Encord source; the shared "
            "rotation must not guess or mutate third-party state."
        ),
    ),
    SubmitLiveCase(
        "encord-roundtrip-smoke.yaml",
        "cpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "ENCORD_SSH_KEY_B64",
        ),
        rotation_skip=True,
        skip_reason=(
            "Creates run-scoped Encord folder and dataset state whose exact cleanup "
            "contract is not yet automated; run only with explicit live approval."
        ),
    ),
    SubmitLiveCase(
        "token-factory-caption.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        notes="Cheapest live path; validates render→submit without a GPU.",
    ),
    SubmitLiveCase(
        "token-factory-generate.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
    ),
    SubmitLiveCase(
        "token-factory-robot-sdg.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        notes="Runs real MuJoCo pick-and-place with two cameras and LeRobot export; requires current staged source and OSMesa setup.",
    ),
    SubmitLiveCase(
        "token-factory-sdg.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        notes="Exercises hosted routing, generation, review and real dataset publication; requires current staged NPA source.",
    ),
    SubmitLiveCase(
        "token-factory-batch-generate.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        notes=(
            "Batch inference is a separate model entitlement from real-time chat, "
            "and the stage waits out a completion window, so this case takes far "
            "longer than the generate case it mirrors."
        ),
    ),
    SubmitLiveCase(
        "token-factory-cosmos-reason.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
    ),
    SubmitLiveCase(
        "token-factory-parallel-fanout.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        runtime=True,
        expected_parallel_tasks=3,
        notes=(
            "Cheapest live PARALLEL path: three caption shards launch as one "
            "SkyPilot JobGroup, then an insights barrier. Needs --runtime."
        ),
    ),
    SubmitLiveCase(
        "token-factory-gate-loop.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        runtime=True,
        config_vars=(("grade_threshold", "0.0"),),
        notes=(
            "Cheapest live RUNTIME-GATE path: the loop reads the real decision "
            "artifact and early-exits on iteration 1 with grade_threshold=0.0 "
            "(raise it above the achievable score to run the full budget)."
        ),
    ),
    SubmitLiveCase(
        "token-factory-trigger-watch.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        runtime=True,
        notes=(
            "Trigger/watch reference: the driver polls the inbox prefix and only "
            "submits the stage once data lands. The live harness seeds the inbox "
            "AFTER the run starts, so the wait is real."
        ),
    ),
    SubmitLiveCase(
        "vlm-eval-token-factory.yaml",
        "cpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        notes=(
            "Zero-GPU VLM eval through the hosted `api` backend. This is the VLM eval "
            "case that can always run: vlm-eval-single asks for `self-hosted`, and "
            "nothing in that spec starts a vLLM server (pre-existing gap)."
        ),
    ),
    SubmitLiveCase(
        "scenario-gen-smoke.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Adversarial scenario mining + ranking on the default heuristic adversary "
            "backend, which is GPU-free and needs no seeded inputs: the policy/base-config "
            "URIs are recorded in lineage, not read. The rank stage consumes the manifest "
            "the generate stage wrote."
        ),
    ),
    SubmitLiveCase(
        "sonic-b300-routing-evidence.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "CPU-only fail-closed execution of the installed SONIC accelerator "
            "resolver; publishes a manifest, test report, and time-structured RRD. "
            "Provider recognition and GPU execution remain separate assertions."
        ),
    ),
    SubmitLiveCase(
        "lerobot-subtask-proof.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "CPU-only post-review gate over real LeRobot v3 Parquet rows. The "
            "harness seeds complete approach/grasp labels; the workflow publishes "
            "a grasp proof bound to the source data-file digest."
        ),
    ),
    SubmitLiveCase(
        "dataset-of-record-smoke.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Dataset-of-record smoke: ingest -> validate -> quality gate -> curate -> "
            "query. CPU-only; the harness seeds real raw sensor records. Dynamic gate, "
            "so it is also in DYNAMIC_SPECS."
        ),
    ),
    SubmitLiveCase(
        "dataset-ingest-curate.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Stricter dataset-of-record variant (completeness_min 0.5, max_corruption_rate "
            "0.1, location filter). Its `register` stage writes to the in-cluster LanceDB "
            "service at http://npa-lancedb.workbench.svc.cluster.local:8686 — deploy it with "
            "`npa workbench lancedb deploy --runtime kubernetes --namespace workbench`."
        ),
    ),
    SubmitLiveCase(
        "insights-smoke.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Insights lineage + metrics store: ingest a run prefix, compare two runs, "
            "render a dashboard. CPU-only. The harness seeds a real dataset manifest and "
            "a decision artifact, the two shapes the ingester recognises."
        ),
    ),
    SubmitLiveCase(
        "insights-aggregate.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes="Insights ingest + dashboard over one run prefix. CPU-only.",
    ),
    SubmitLiveCase(
        "cosmos3-text-to-image.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="cosmos3-reason",
        notes=(
            "Clones the Cosmos framework, syncs its uv environment, anonymously downloads "
            "public Cosmos3-Nano with guardrails disabled, and generates an image. Needs the "
            "Cosmos image rather than SkyPilot's default: "
            "transformer_engine links against glibc >= 2.32 (job 301), which no LD_LIBRARY_PATH "
            "can supply."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-generate.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="cosmos3",
        notes=(
            "Runs the real Cosmos 3 omni-model generate path in the npa-cosmos3 image. "
            "The image contains the framework but no weights. Cosmos3-Nano is public; "
            "HF_TOKEN is required here only because this workflow keeps gated guardrails on."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-super-b200-benchmark.yaml",
        "gpu",
        secret_envs=(
            "HF_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        notes=(
            "Real full-node 8xB200 primary sweep in the immutable public vLLM-Omni "
            "image: 1x8, 2x4, 4x2, and 8x1 services, 24 validated requests per "
            "arrangement, and durable MP4/timing/hash evidence."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-super-h200-benchmark.yaml",
        "gpu",
        secret_envs=(
            "HF_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        notes=(
            "Real full-node 8xH200 primary sweep in the same immutable vLLM-Omni "
            "image: 1x8, 2x4, 4x2, and 8x1 services, 24 validated requests per "
            "arrangement, and durable MP4/timing/hash evidence."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-super-h200-single-gpu.yaml",
        "gpu",
        secret_envs=(
            "HF_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        notes=(
            "Real isolated one-H200 TP-1 validation in the immutable vLLM-Omni "
            "image: one strict warmup followed by 24 sequential validated requests. "
            "This is not the paper's eight-replica 8x1 node cell."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-super-b200-single-gpu.yaml",
        "gpu",
        secret_envs=(
            "HF_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        notes=(
            "Real isolated one-B200 TP-1 validation in the immutable vLLM-Omni "
            "image: one strict warmup followed by 24 sequential validated requests. "
            "This is not the paper's eight-replica 8x1 node cell."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-ray-batch.yaml",
        "cpu",
        secret_envs=(
            "NPA_COSMOS3_RAY_TOKEN",
            "HF_TOKEN",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        image_tool="cosmos3-ray-serve",
        notes=(
            "Submits a real prepared batch to a separately deployed persistent "
            "Cosmos3-Nano native Ray Serve service and publishes its structured "
            "outputs and media through S3. The dedicated B200/RTX validation "
            "starts the model-backed service before this client path runs."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-checkpoint-eval.yaml",
        "gpu",
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="cosmos3",
        plan_only=True,
        plan_only_justification=(
            "operator-driven gated benchmark is covered by its dedicated live B200 "
            "campaign; the generic rotation cannot supply task-scoped license "
            "acceptance or intentionally launch a 40-image checkpoint matrix"
        ),
        notes=(
            "B200-only guarded checkpoint comparison. The dedicated campaign executes "
            "the primary and consistency phases through this spec with an accepted, "
            "versioned config staged to operator-owned S3."
        ),
    ),
    SubmitLiveCase(
        "cosmos2-transfer.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        image_tool="cosmos2-transfer",
        notes=(
            "The REAL Cosmos-Transfer2.5 model, not a manifest: transfer_execute "
            "conditions on a repository-authored procedural MP4, and --execute makes a "
            "missing runtime a hard error rather than a silent fallback. Replaces a "
            'template that held a GPU to print `"status": "contract_ready"`.'
        ),
    ),
    SubmitLiveCase(
        "isaac-franka-capture-reason.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        image_tool="isaac-lab",
        notes=(
            "Isaac Lab renders Franka frames on a GPU, then hosted MiniMax-M3 through "
            "Token Factory plans from them on CPU. Needs no seeded input: the first stage "
            "produces the second's."
        ),
    ),
    SubmitLiveCase(
        "tokenfactory-scene-to-rollout-judge.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        image_tool="lerobot",
        notes=(
            "Three stages, one chain: a hosted reasoner plans from a seeded scene, a GPU rolls "
            "out a policy, and a hosted VLM judges that rollout AGAINST THAT PLAN "
            "(`--task-from` reads the reasoner's artifact). Only the middle stage holds a GPU. "
            "Same LeRobot image requirement as the rollout-judge combo."
        ),
    ),
    SubmitLiveCase(
        "tokenfactory-rollout-judge-combo.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        image_tool="lerobot",
        notes=(
            "The real rollout-judge twin: the GPU stage rolls out a public LeRobot policy in its "
            "own pod and publishes the rendered episodes, then a hosted VLM scores exactly that "
            "prefix with no GPU. Needs a hostable LeRobot image whose torch and torchcodec agree "
            "(NPA_E2E_IMAGE_OVERRIDE_LEROBOT=<registry>/npa-lerobot:0.6.0-k8s-runtime)."
        ),
    ),
    SubmitLiveCase(
        "tokenfactory-train-triage.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        image_tool="lerobot",
        notes=(
            "The producer/consumer combo: LeRobot trains in the stage's own pod (the vendor "
            "image's LeRobot, one step) and publishes the run's checkpoint AND textual "
            "artifacts, then a hosted text model triages that run with no GPU. The train stage "
            "materialises its own dataset from `--dataset-repo-id`, because stages do not share "
            "a filesystem. Requires a SkyPilot-hostable LeRobot image AND one whose torch and "
            "torchcodec agree: run with "
            "NPA_E2E_IMAGE_OVERRIDE_LEROBOT=<registry>/npa-lerobot:0.6.0-k8s-runtime. The 0.5.1 "
            "image fails at training step 0 with a torchcodec ABI mismatch. Six live iterations "
            "and five engine gaps to get here - see EVIDENCE.md \u00a7R32-R33."
        ),
    ),
    SubmitLiveCase(
        "cosmos-fetch.yaml",
        "cpu",
        # setup stages the npa source from S3 with boto3, so the keys are needed even
        # though nothing in this plan touches object storage.
        secret_envs=("HF_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        config_vars=(
            # The spec's defaults name Cosmos3 assets that are gated behind early access and
            # a licence acceptance. Substituting public ones exercises the identical code
            # path — a real git clone and a real Hugging Face download into the cache — which
            # is what a live run of this twin is meant to prove.
            (
                "cosmos_source_repo",
                "https://github.com/githubtraining/hellogitworld.git",
            ),
            ("cosmos_model_id", "hf-internal-testing/tiny-random-gpt2"),
        ),
        notes=(
            "Cosmos access check then fetch. CPU. Run with public substitutes for the gated "
            "Cosmos3 source repo and checkpoint; the commands, flags and cache layout are "
            "the same ones the retired template invoked."
        ),
    ),
    SubmitLiveCase(
        "sim2real-envgen-shards.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        expected_parallel_tasks=2,
        notes=(
            "Shard fan-out: two raw env shards as one JobGroup, then a barrier that splits "
            "the combined catalog 80/20. Replaces a template that read its shard index from "
            "a Kubernetes Job completion index. CPU — generation writes env descriptors, it "
            "does not render. Needs the runtime tier so the group really is concurrent."
        ),
    ),
    SubmitLiveCase(
        "multi-node-probe.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Multi-node reference: `resources.gang.num_nodes` gang-schedules a real "
            "2-node stage, then a single-node stage verifies one report per rank landed "
            "on a distinct host. CPU on purpose — the property is the node count."
        ),
    ),
    SubmitLiveCase(
        "retargeting.yaml",
        "cpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes="CPU resources in spec; still needs cluster image pull.",
    ),
    # --- Single-tool GPU ---
    SubmitLiveCase(
        "vlm-eval-single.yaml",
        "gpu",
        # No HF_TOKEN: the served 2B Qwen2-VL is public, so requiring one would
        # skip the twin on an operator env that simply never set it.
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        # A self-hosted VLM cold start is dominated by the vLLM wheel set and the
        # engine's own warmup, both of which land outside the other twins' range.
        max_wait_seconds=2400,
        notes=(
            "Self-hosted vLLM on the job's own GPU. Bounded by serving the 2B "
            "Qwen2-VL (config.vlm_model), installing vLLM with uv, pre-fetching "
            "weights in setup, and having the run script wait for readiness so a "
            "server that dies during startup fails immediately with its log."
        ),
    ),
    SubmitLiveCase(
        "vlm-eval-benchmark.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Labeled sweep on the self-hosted backend, like the template it replaces. The "
            "harness seeds two rollouts with known outcomes plus an S3 benchmark manifest."
        ),
    ),
    SubmitLiveCase(
        "vlm-eval-loop.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        notes=(
            "Rollout-SET scoring plus the aggregate task_success report. `run` scores one "
            "rollout, so this is the capability that let sim-to-real-loop.yaml retire: the "
            "harness seeds several rollout directories and the report must count them all."
        ),
    ),
    SubmitLiveCase(
        "mjlab-eval.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason="Requires an operator-provided native MJLab checkpoint and a built MJLab image.",
    ),
    SubmitLiveCase(
        "mjlab-render.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="mjlab",
        rotation_skip=True,
        skip_reason="Requires a trained native checkpoint and an explicit built MJLab image override.",
        notes="Rendering GPU evaluation publishes measured episodes, MP4 and self-contained HTML.",
    ),
    SubmitLiveCase(
        "sonic-train.yaml",
        "gpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NGC_API_KEY",
        ),
        notes=(
            "Trains in-job (`sonic_runtime: local`). The serverless/vm/container "
            "runtimes delegate to more infrastructure, which a stage that already "
            "holds a GPU cannot provision."
        ),
    ),
    SubmitLiveCase(
        "sonic-export.yaml",
        "gpu",
        # No NGC_API_KEY: the in-job trainer pulls nothing from NGC, and gating
        # on it would skip the twin instead of running it.
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        notes="train (in-job runtime) -> export; self-contained.",
    ),
    SubmitLiveCase(
        "sonic-eval.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        rotation_skip=True,
        skip_reason=(
            "Consume-only by design: a single stage that evaluates an ONNX a "
            "previous `sonic export` wrote, so a standalone submit has nothing "
            "to read ('ONNX policy not found'). SONIC eval IS in the rotation "
            "through sonic-export-eval, which chains train -> export -> eval and "
            "hands each stage the previous one's S3 artifact."
        ),
    ),
    SubmitLiveCase(
        "cosmos3-reason.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
    ),
    SubmitLiveCase(
        "nurec-colmap-reconstruct.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "NGC_API_KEY"),
        image_overrides=(
            ("workbench.nurec.convert_colmap", "ncore"),
            ("workbench.nurec.audit_colmap", "ncore"),
            ("workbench.nurec.visualize", "rerun-viewer"),
        ),
        notes=(
            "Full pinned public struktur28 COLMAP source (518 images, 3 cameras) "
            "is seeded before submit. CPU Apache-2.0 NCore conversion feeds the "
            "existing separately licensed NRE full-default recipe on RTX PRO "
            "6000, render, Rerun and finalize stages. Select the development "
            "NCore digest with NPA_E2E_IMAGE_OVERRIDE_NCORE. Not yet live validated."
        ),
    ),
    SubmitLiveCase(
        "nurec-reconstruct-render.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "NGC_API_KEY"),
        image_overrides=(("workbench.nurec.visualize", "rerun-viewer"),),
        rotation_skip=True,
        skip_reason=(
            "Requires an independently audited NCore sequence from the separate "
            "local immutable-image conversion before this downstream submit."
        ),
        notes=(
            "Qualification downstream route: native NRE reconstruction and novel "
            "views on RTX PRO 6000, followed by factual Rerun and finalize stages. "
            "Uses the supplied audited ncore_sequence_uri; it does not pull or "
            "execute the candidate NCore converter. No live acceptance implied."
        ),
    ),
    SubmitLiveCase(
        "nurec-reconstruct.yaml",
        "gpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NGC_API_KEY",
        ),
        # No image_tool: the runtime is NVIDIA's vendor NRE container supplied via
        # resources.image / image_id, not an NPA-built workbench image.
        runtime=True,
        notes=(
            "NuRec/NRE reconstruction on an RT-core GPU: real NCore V4 capture -> "
            "3DGUT Gaussians -> renderable USDZ -> rig-offset novel views -> "
            "reports/sim2real.rrd. Needs NGC_API_KEY for the nre-ga container and "
            "the public PhysicalAI capture works anonymously."
        ),
    ),
    SubmitLiveCase(
        "living-lab-nurec-fanout.yaml",
        "gpu",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NGC_API_KEY",
        ),
        runtime=True,
        expected_parallel_tasks=16,
        rotation_skip=True,
        skip_reason=(
            "16-way parallel fan-out needs the operator's dedicated 16 x RTX PRO "
            "6000 reserved fleet (two eight-GPU workers), which is not part of the "
            "bounded daily GPU rotation; exercised as its own live 16-GPU run."
        ),
        notes=(
            "Living-lab digital twin: sixteen independent NuRec/NRE reconstructions "
            "(8 real PPISP sequences x 2 view sectors), one RTX PRO 6000 each, "
            "then a CPU barrier join that requires 16/16 real zone manifests + "
            "USDZ + GPU identity and publishes digital_twin.json + panorama.png. "
            "Needs NGC_API_KEY and the dedicated 16-GPU RTX capacity."
        ),
    ),
    SubmitLiveCase(
        "rgbd-scan-to-isaac.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required Isaac operator image lacks a current qualified immutable "
            "candidate, so this workflow may render but cannot submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable Isaac operator image plus a complete "
            "hash-bound calibrated metric RGB-D capture with measured poses and "
            "held-out depth frames; use the scan reference runbook."
        ),
        notes=(
            "Real Open3D TSDF reconstruction and held-out geometry qualification on "
            "CPU, portable derived USD colliders, then native Isaac PhysX on RTX. "
            "No navigation-policy or industrial-scene qualification is implied."
        ),
    ),
    SubmitLiveCase(
        "scan-to-isaac-navigation.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "The required Isaac operator image lacks a current qualified immutable "
            "candidate, so this workflow may render but cannot submit."
        ),
        rotation_skip=True,
        skip_reason=(
            "Requires a qualified immutable Isaac operator image plus an "
            "operator-supplied reconstructed visual USD, static collision mesh, "
            "measured coordinate transforms, capture lineage, and ray probes. Use "
            "the dedicated opt-in scene handoff live test with these inputs."
        ),
        notes=(
            "Real USD scene assembly and portable packaging on CPU, then native "
            "Isaac Sim PhysX ray probes on RTX. No navigation-policy success claim."
        ),
    ),
    SubmitLiveCase(
        "content-agents-rigid-object.yaml",
        "gpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
        image_tool="content-agents",
        notes=(
            "Public zero-vendor-payload NVIDIA Content Agents v0.5.2 adapter: "
            "generated/customer USD -> real OVRTX material + physics pipelines -> "
            "Validation Agent profiles -> rigid-ready USD/USDZ and Isaac Stage-2 manifest."
        ),
    ),
    SubmitLiveCase(
        "tokenfactory-rollout-judge.yaml",
        "gpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        requires_token_factory=True,
    ),
    # --- Multi-stage multi-GPU training and visualization ---
    SubmitLiveCase(
        "groot-1-7-finetune.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        image_tool="groot",
        notes=(
            "Runs deterministic offline held-out baseline inference, configurable "
            "one-to-many-GPU GR00T training (live evidence used two GPUs), and "
            "post-training inference on the identical split. It emits RRD/MCAP "
            "diagnostics and reports learning outcome separately from pipeline "
            "status; it is not closed-loop or physical-robot task evidence."
        ),
    ),
    SubmitLiveCase(
        "groot-n15-offline-rl.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason=(
            "A complete custom-code/data, mixed-outcome native N1.5 control/candidate "
            "run needs an explicitly owned RTX PRO 6000 placement plus fresh "
            "model/storage and immutable operator-input preflight."
        ),
        notes=(
            "Experimental one-GPU custom LeRobot pipeline: content-addressed trusted "
            "adapter/data -> H.264/decord derivative and collection-group split -> "
            "complete native N1.5 matched ordinary-BC/control and feedback-weighted "
            "candidate training with durable resume -> full held-out foundation/control/"
            "candidate get_action comparison -> decoded labelled recorded-observation "
            "gallery and standalone HTML. It is not a simulator, closed-loop rollout, "
            "or physical-robot task-success claim."
        ),
    ),
    SubmitLiveCase(
        "groot-n15-recap.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        rotation_skip=True,
        skip_reason=(
            "A native N1.5 RECAP value/control/conditioned-candidate run needs an "
            "explicitly owned RTX PRO 6000 placement plus fresh model/storage "
            "preflight; add HF_TOKEN as a secret only for a private checkpoint."
        ),
        notes=(
            "Experimental one-GPU RECAP-style round one: offline prepare contract -> "
            "outcome rewards and return-to-go -> frozen native N1.5 features and "
            "cross-fitted distributional value -> one advantage per action chunk with "
            "train-only thresholds -> matched ordinary-BC/control and explicit "
            "positive/negative text-conditioned candidate -> held-out recorded-action "
            "comparison, positive-conditioned export, and fresh-process reload -> "
            "independent readback. It is not a simulator, closed-loop rollout, or "
            "physical-robot task-success claim."
        ),
    ),
    SubmitLiveCase(
        "mjlab-train-eval.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason="MJLab image awaits the complete public release gates after private GPU qualification.",
        notes="Native train -> eval -> export -> independent-seed eval; requires an explicit built image override.",
    ),
    # --- Multi-stage GPU ---
    SubmitLiveCase(
        "sonic-export-eval.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        notes=(
            "train -> export -> eval, self-contained: the in-job train runtime "
            "writes checkpoint.pt to S3 and each stage reads the previous "
            "stage's artifact from there."
        ),
    ),
    SubmitLiveCase(
        "sonic-locomotion-finetuning.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NGC_API_KEY",
        ),
        notes=(
            "retarget → train → export → native SONIC eval. Retargeting consumes the SOMA/G1 motion "
            "clips staged in the run bucket (see SONIC_MOTION_FIXTURE_PREFIX in "
            "the live helpers, overridable with NPA_E2E_SONIC_MOTION_SRC); train "
            "uses the in-job runtime."
        ),
    ),
    SubmitLiveCase(
        "isaac-lab-rl-sweep.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        runtime=True,
        expected_parallel_tasks=4,
        image_tool="isaac-lab",
        # The Isaac Lab image is ~8 GB per node and the variants train on GPU.
        max_wait_seconds=5400,
        # Cost control for the live tier: hold two GPUs at a time instead of four.
        # This also exercises the multi-batch path (4 members / maxConcurrency 2).
        config_vars=(("max_concurrency", "2"),),
        notes=(
            "Parallel GPU reference case (port of the execution:parallel SkyPilot "
            "template): four RSL-RL variants as one JobGroup + ranking barrier. "
            "Needs --runtime and the Isaac Lab image (run branch code on top with "
            "NPA_SRC_OVERLAY=1); cap GPUs with --var max_concurrency=N."
        ),
    ),
    SubmitLiveCase(
        "bdd100k-pipeline.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason=(
            "The standalone submit rotation does not deploy the required in-cluster "
            "LanceDB and detection-training services or stage the BDD100K subset. "
            "Run it manually after those prerequisites are reachable."
        ),
        notes=(
            "Ten-stage AV pipeline over in-cluster services; completion means all "
            "three detector metrics artifacts were written. FiftyOne inspection is "
            "a post-run operator activity."
        ),
    ),
    SubmitLiveCase(
        "tokenfactory-cosmos-gate.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        notes=(
            "Dynamic gate; the harness seeds the scene frames and passes "
            "--assume-decision (see DYNAMIC_SPECS in the live helpers)."
        ),
    ),
    # --- Phase 4.1 coverage backfill: executable conditioned Cosmos paths ---
    SubmitLiveCase(
        "sim2real-two-step.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        image_tool="cosmos2-transfer",
        notes=(
            "Real conditioned Cosmos-Transfer2.5 path is wired: the dedicated toolRef "
            "fails closed without the vendor runtime or seeded MP4, and envgen resolves "
            "the durable manifest's exact non-empty frames list."
        ),
    ),
    SubmitLiveCase(
        "sim2real-two-step-agent.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        image_tool="cosmos2-transfer",
        notes=(
            "Agent-authored sibling on the dedicated conditioned execute path: the seeded "
            "MP4 drives generation and envgen cycles only over frame URIs in the durable "
            "npa.cosmos2.transfer.v1 manifest."
        ),
    ),
    # --- Plan-only: incomplete hardening blueprints ---
    SubmitLiveCase(
        "adversarial-scenario-hardening.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        plan_only=True,
        plan_only_justification="three execution-contract gaps: missing VM config, disconnected decision, and local-only publish",
        notes=(
            "Plan-only: Isaac Lab train/eval default to a VM config absent on a fresh "
            "worker, the decision stage does not consume the evaluation report, and "
            "publish writes only a local /tmp file instead of release_uri."
        ),
    ),
    SubmitLiveCase(
        "hardening-with-insights.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        plan_only=True,
        plan_only_justification="inherits the hardening workflow's missing VM config, disconnected decision, and local-only publish",
        notes=(
            "Plan-only: the inherited Isaac Lab train/eval needs a VM config missing on "
            "fresh workers, its decision ignores evaluation, and publish writes only "
            "under /tmp rather than release_uri; later insights stages do not repair "
            "those gaps."
        ),
    ),
    # --- Real PAIDF GPU-daily acceptance ---
    SubmitLiveCase(
        "physical-ai-data-factory.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        runtime=True,
        config_vars=(("n_augmentations", "1"),),
        image_overrides=(
            ("workbench.cosmos2.transfer_execute", "cosmos2-transfer"),
            ("workbench.cosmos_evaluator.evaluate", "cosmos-evaluator"),
            ("workbench.cosmos_curate.curate", "cosmos-curate"),
            ("workbench.fiftyone.curate_augmented", "fiftyone"),
        ),
        max_wait_seconds=7200,
        notes=(
            "Authorized GPU-daily PAIDF acceptance. Uses the pinned real RoboPro "
            "starter input, runs the dynamic gate through the runtime orchestrator, "
            "and asserts real Cosmos Transfer/Evaluator/Curator/FiftyOne and Rerun "
            "artifacts. One augmentation keeps the daily proof decisive."
        ),
    ),
    SubmitLiveCase(
        "nvidia-paidf-vda-cosmos-transfer25.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        runtime=True,
        config_vars=(("n_augmentations", "1"),),
        image_overrides=(
            ("workbench.cosmos2.transfer_execute", "cosmos2-transfer"),
            ("workbench.cosmos_evaluator.evaluate", "cosmos-evaluator"),
            ("workbench.cosmos_curate.curate", "cosmos-curate"),
            ("workbench.fiftyone.curate_augmented", "fiftyone"),
        ),
        notes=(
            "Authorized GPU-daily acceptance for the separately named, direct "
            "NVIDIA-derived VDA translation. Proves the pinned upstream contract, "
            "conditioned Cosmos Transfer 2.5, Evaluator, Curator, FiftyOne and Rerun "
            "artifacts without changing the established PAIDF workflows."
        ),
    ),
    SubmitLiveCase(
        "paidf-cosmos3.yaml",
        "multi",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        runtime=True,
        config_vars=(("variant_count", "1"), ("variant_parallelism", "1")),
        image_overrides=(
            ("workbench.cosmos3.prepare_video_input", "cosmos3"),
            ("workbench.cosmos3.generate_variants", "cosmos3"),
            ("workbench.cosmos_evaluator.evaluate", "cosmos-evaluator"),
            ("workbench.cosmos_curate.curate", "cosmos-curate"),
            ("workbench.fiftyone.curate_augmented", "fiftyone"),
            ("workbench.nurec.visualize", "rerun-viewer"),
        ),
        notes=(
            "Real dynamic PAIDF Cosmos 3 acceptance using only the repository-owned "
            "synthetic MP4 fixture. Proves source-video-conditioned framework output, "
            "Cosmos Evaluator, Cosmos Curator, FiftyOne Brain, and Rerun evidence."
        ),
    ),
    SubmitLiveCase(
        "paidf-aloha-cups-fanout.yaml",
        "gpu",
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        requires_token_factory=True,
        runtime=True,
        rotation_skip=True,
        skip_reason=(
            "Requires a fresh hash-verified pinned ALOHA dataset upload; select "
            "this case with NPA_E2E_PAIDF_ALOHA_DATASET_URI after source staging."
        ),
        notes=(
            "Twelve full-episode Nano appearance candidates, real evaluation and "
            "strict terminal review evidence. Public defaults, no refinement or "
            "training promotion; completed live qualification remains unverified."
        ),
    ),
    SubmitLiveCase(
        "paidf-defect-image-generation.yaml",
        "gpu",
        runtime=True,
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
        ),
        notes=(
            "Direct DIG Day-1 manual-ROI acceptance in the restricted, "
            "operator-built AnomalyGen compatibility image; requires "
            "operator-authorized upstream sample data."
        ),
    ),
    SubmitLiveCase(
        "paidf-image-attribute-augmentation.yaml",
        "multi",
        runtime=True,
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NGC_API_KEY",
        ),
        requires_token_factory=True,
        notes=(
            "Direct IAA DAG acceptance with Qwen Image Edit, the real PAIDF "
            "augmentation verifier, and the real Person Attribute Search service."
        ),
    ),
    SubmitLiveCase(
        "paidf-event-video-generation.yaml",
        "multi",
        runtime=True,
        secret_envs=(
            "NEBIUS_TOKEN_FACTORY_KEY",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NGC_API_KEY",
        ),
        requires_token_factory=True,
        notes=(
            "Direct EVG DAG acceptance with Cosmos3 Super and the published "
            "detection, captioning, dual Visual-QA, and PAS service chain."
        ),
    ),
    # --- Plan-only: stubs or separately covered BYOF onboarding flows ---
    SubmitLiveCase(
        "sim2real.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NEBIUS_TOKEN_FACTORY_KEY",
        ),
        runtime=True,
        preset="public-franka-lift",
        expected_parallel_tasks=8,
        rotation_skip=True,
        skip_reason=(
            "The canonical live case requires five immutable component image "
            "digests, a prewarmed Isaac cache PVC, and task-aligned trigger data."
        ),
        notes=(
            "Canonical compositional 14-stage Sim2Real runtime using the explicit "
            "public-franka-lift preset. Repository CI validates the dynamic plan; "
            "an operator live run first stages the pinned public seed and supplies five "
            "immutable component images, an Isaac cache PVC, "
            "and task-aligned trigger data. The reduced real-GPU proof is archived "
            "separately because the component images are project-local."
        ),
    ),
    SubmitLiveCase(
        "sim2real-smolvla-franka-cube-eval.yaml",
        "multi",
        runtime=True,
        plan_only=True,
        plan_only_justification=(
            "Live execution requires operator-owned immutable Franka/cube profile, "
            "gold cohort, checkpoint and exact development image digests."
        ),
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason=(
            "Requires an operator-owned qualified Franka/cube gold cohort, "
            "SmolVLA checkpoint/profile and three exact development image digests."
        ),
        image_overrides=(
            ("workbench.sim2real.policy_interchange_prepare", "lerobot"),
            ("workbench.sim2real.runtime_prerequisites_apply", "lerobot"),
            ("workbench.lerobot.smolvla_adapted_service_start", "lerobot"),
            ("workbench.sim2real.smolvla_adapted_gold", "isaac-lab"),
            (
                "workbench.sim2real.policy_interchange_experimental_eval_finalize",
                "lerobot",
            ),
        ),
        notes=(
            "Evaluation-only Franka/fixed-cube SmolVLA path with an existing "
            "checkpoint, uniform temporal ensembling, 24 wrist-intervention "
            "trials, native offline evidence and exact-owned cleanup."
        ),
    ),
    SubmitLiveCase(
        "byof.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="Delegates to run_byof_repo.py; covered by byof live e2e.",
    ),
    SubmitLiveCase(
        "habitat-sim-smoke.yaml",
        "multi",
        plan_only=True,
        plan_only_justification=(
            "Habitat-Sim supported image selection remains quarantined; the separately "
            "recorded development digest is not this workflow default"
        ),
        notes=(
            "One-state pinned Skokloster Castle RGB/depth traversal with Bullet "
            "and headless NVIDIA EGL; never schedule this renderer on B200."
        ),
    ),
    SubmitLiveCase(
        "byof-libero.yaml",
        "multi",
        plan_only=True,
        plan_only_justification=(
            "LIBERO's public-neutral candidate remains quarantined and unbuilt; a "
            "separately authorized exact-digest one-B200 gate owns qualification"
        ),
        notes=(
            "Managed prebuilt LIBERO-Spatial BC-RNN train/reload/heldout path with "
            "manifest-bound runtime fetch; this matrix neither builds nor submits it, "
            "and the report validator never proves infrastructure execution by itself."
        ),
    ),
    SubmitLiveCase(
        "byof-maniskill.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="BYOF onboarding flow; covered by test_byof_onboarding_live_e2e.py.",
    ),
    SubmitLiveCase(
        "byof-mujoco-playground.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="BYOF onboarding flow; covered by test_byof_onboarding_live_e2e.py.",
    ),
    SubmitLiveCase(
        "byof-gymnasium-robotics.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated exact-digest RTX PRO live onboarding tier",
        notes=(
            "Gymnasium-Robotics Shadow Hand BYOF hard gate: one strictly reserved "
            "RTX PRO 6000 Blackwell, real MuJoCo touch/contact physics and EGL RGB; "
            "covered by test_byof_onboarding_live_e2e.py."
        ),
    ),
    SubmitLiveCase(
        "byof-robocasa.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="BYOF onboarding flow; covered by test_byof_onboarding_live_e2e.py.",
    ),
    SubmitLiveCase(
        "byof-robotwin.yaml",
        "multi",
        plan_only=True,
        plan_only_justification=(
            "RoboTwin's public worker bridge is disabled pending independently "
            "attested customer authorization; the separate operator runner owns "
            "exact-digest RTX qualification"
        ),
        secret_envs=(
            "NPA_BYOF_ROBOTWIN_RUNTIME_CONTEXT",
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        notes=(
            "The workflow validates and plans, but normal submit refuses before "
            "provider calls. Operator-only evidence covers SAPIEN/Vulkan, task "
            "success, HDF5 actions, decoded MP4 frames, immutable runtime assets, "
            "and the exact pod image digest. It does not enable this worker path."
        ),
    ),
    SubmitLiveCase(
        "robocasa-smoke.yaml",
        "gpu",
        secret_envs=("ROBOCASA_TOKEN",),
        plan_only=True,
        plan_only_justification="npa-robocasa is a validation candidate; its image is not yet built or GPU-validated, so the native RoboCasa smoke cannot submit until the accepted digest and GPU evidence are recorded",
        notes="Native RoboCasa workbench smoke: task registration, asset availability, EGL reset, random rollout.",
    ),
    SubmitLiveCase(
        "robocasa-data-policy.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "ROBOCASA_TOKEN"),
        plan_only=True,
        plan_only_justification="the workflow requires a separately deployed RoboCasa service plus its accepted exact source SHA and manifest digest; the generic rotation cannot safely synthesize either identity",
        notes="Production PandaOmron RoboCasa data->policy pipeline: multi-task trajectory export, LeRobotDataset materialization, real ACT training, disjoint RoboCasa exact-checkpoint evaluation, insights lineage.",
    ),
    SubmitLiveCase(
        "openarm-simulators.yaml",
        "gpu",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        image_tool="openarm",
        notes=(
            "Real Enactic OpenArm v2 MuJoCo control/render rollout followed by "
            "runtime-fetched Isaac Sim/Lab reach rollout and upstream RSL-RL training."
        ),
    ),
    SubmitLiveCase(
        "byof-openpi.yaml",
        "multi",
        secret_envs=("NPA_OPENPI_ACCEPT_GEMMA_TERMS",),
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="OpenPI Polaris B200 inference; covered by test_byof_openpi_polaris_live_e2e.py.",
    ),
    SubmitLiveCase(
        "openpi-pi05-full-droid-finetune.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NPA_OPENPI_ACCEPT_GEMMA_TERMS",
        ),
        plan_only=True,
        plan_only_justification=(
            "the upstream 1.8-TB 100,000-step production recipe runs only in its dedicated live qualification"
        ),
        notes=(
            "Exactly eight RTX PRO 6000 GPUs across eight one-GPU nodes, FSDP=8, batch 256, "
            "DROID RLDS 1.0.1, and 100,000 upstream steps."
        ),
    ),
    SubmitLiveCase(
        "openpi-pi05-four-mode.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "NPA_OPENPI_ACCEPT_GEMMA_TERMS",
        ),
        plan_only=True,
        plan_only_justification=(
            "the immutable runtime digest is produced by the connected BYOF build and "
            "the dedicated OpenPI live E2E submits the complete graph"
        ),
        notes=(
            "Real direct, cross-pod ClusterIP serve, LoRA optimizer, checkpoint reload, "
            "and held-out evaluation; dedicated E2E uses top-level workflow submit."
        ),
    ),
    SubmitLiveCase(
        "byof-apriltag.yaml",
        "cpu",
        plan_only=True,
        plan_only_justification=(
            "standard workflow submit would nest the BYOF builder and its inner "
            "SkyPilot launch inside an outer Kubernetes stage"
        ),
        notes=(
            "The direct BYOF runner owns real build/push/pull execution. This "
            "operator-built candidate passed retained digest-pinned CPU "
            "qualification; visual acceptance remains explicitly unclaimed."
        ),
    ),
    SubmitLiveCase(
        "byof-droid-policy-learning.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated BYOF execution is covered by its dedicated live onboarding tier",
        notes="BYOF onboarding flow; covered by test_byof_onboarding_live_e2e.py.",
    ),
    SubmitLiveCase(
        "byof-evo.yaml",
        "cpu",
        plan_only=True,
        plan_only_justification=(
            "standard workflow submit would nest the BYOF builder and its inner "
            "SkyPilot launch inside an outer Kubernetes stage"
        ),
        notes=(
            "The direct BYOF runner owns real build/push/pull execution. The "
            "operator-built GPL candidate passed a retained digest-pinned CPU "
            "Kubernetes qualification; it is not a published matrix image."
        ),
    ),
    SubmitLiveCase(
        "byof-robomimic.yaml",
        "multi",
        plan_only=True,
        plan_only_justification=(
            "the neutral image is quarantined and the dependent CUDA runtime-use "
            "decision plus exact one-B200 training gate remain deferred"
        ),
        notes=(
            "Plans pinned robomimic Lift PH low-dimensional BC training, disjoint "
            "held-out validation, checkpoint reload, and held-out action inference; "
            "no live acceptance is claimed."
        ),
    ),
    SubmitLiveCase(
        "byof-open-dreamer.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="delegated multi-GPU BYOF execution is covered by its dedicated Open Dreamer live tier",
        notes=(
            "BYOF onboarding flow; the real multi-GPU path is covered by "
            "test_byof_open_dreamer_live_e2e.py."
        ),
    ),
    SubmitLiveCase(
        "byof-ltx2.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "HF_TOKEN",
            "NPA_LTX_ACCEPT_NVIDIA_RUNTIME_TERMS",
        ),
        plan_only=True,
        plan_only_justification=(
            "the shared submit harness cannot establish that its HF token has the "
            "operator-specific gated Lightricks entitlement required at runtime"
        ),
        notes=(
            "The accepted zero-payload digest has passed a real RTX PRO 6000 "
            "text-to-video run. This shared matrix remains plan-only because both "
            "runtime fetches require the submitting operator's gated "
            "Lightricks/LTX-2.5 entitlement; test_ltx2_live_e2e.py owns that live path."
        ),
    ),
    SubmitLiveCase(
        "byof-wan2.2.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        plan_only=True,
        plan_only_justification=(
            "the dedicated RTX PRO live E2E owns the large public model run"
        ),
        notes=(
            "BYOF Wan 2.2 TI2V-5B candidate. Plan-only in the shared matrix: "
            "the real pushed-image RTX PRO generation, decoded MP4, verified RRD, "
            "and S3 evidence gate is test_byof_wan22_live_e2e.py."
        ),
    ),
    SubmitLiveCase(
        "byof-wan2.2-multigpu.yaml",
        "multi",
        secret_envs=(
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
        ),
        plan_only=True,
        plan_only_justification=(
            "the dedicated four-B200 live E2E owns the multi-GPU public model run"
        ),
        notes=(
            "Plan-only in the shared submit matrix: the dedicated Wan live E2E "
            "runs the four-B200 TI2V-5B torchrun path and verifies immutable-image reuse, all four NCCL "
            "ranks, FULL_SHARD T5/DiT, Ulysses collectives, S3 topology JSON, "
            "decoded H.264 MP4, and the remotely verified RRD manifest."
        ),
    ),
    SubmitLiveCase(
        "cosmos-synth-fanout-curation.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "HF_TOKEN"),
        runtime=True,
        expected_parallel_tasks=2,
        plan_only=True,
        plan_only_justification=(
            "downstream merge-index and workbench.fiftyone.launch_app stages remain stubs"
        ),
        notes=(
            "The two Cosmos Transfer producers form a collision-free runtime parallel "
            "wave. merge-index and workbench.fiftyone.launch_app remain stubs, so no "
            "merged index, human review, or successful curation is claimed."
        ),
    ),
    SubmitLiveCase(
        "av-night-scene-hardening.yaml",
        "multi",
        secret_envs=("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
        rotation_skip=True,
        skip_reason=(
            "The standalone submit rotation does not deploy the required in-cluster "
            "LanceDB and detection-training services or stage the BDD100K night subset. "
            "Run it manually after those prerequisites are reachable."
        ),
        notes=(
            "Eight-stage AV night-scene pipeline over in-cluster services; completion "
            "means both detector metrics artifacts were written. FiftyOne inspection "
            "is a post-run operator activity."
        ),
    ),
    SubmitLiveCase(
        "rl-policy-training-sim-success.yaml",
        "multi",
        plan_only=True,
        plan_only_justification="partial Isaac twin lacks the required Hydra execution parity",
        notes="Partial Isaac twin; plan-only until Hydra parity.",
    ),
)


def selected_submit_cases() -> list[SubmitLiveCase]:
    """Filter SUBMIT_LIVE_MATRIX by env tier / spec allowlists."""

    tiers_env = "NPA_E2E_NPA_WORKFLOW_SUBMIT_TIERS"
    specs_env = "NPA_E2E_NPA_WORKFLOW_SUBMIT_SPECS"
    tiers_raw = os.environ.get(tiers_env, "cpu,gpu,multi")
    tiers = {t.strip().lower() for t in tiers_raw.split(",") if t.strip()}
    specs_raw = os.environ.get(specs_env, "")
    specs = {s.strip() for s in specs_raw.split(",") if s.strip()}
    cases = [
        case
        for case in SUBMIT_LIVE_MATRIX
        if case.tier in tiers and (not specs or case.spec in specs)
    ]
    if not cases and (tiers_env in os.environ or specs_raw.strip()):
        known_specs = ", ".join(sorted({case.spec for case in SUBMIT_LIVE_MATRIX}))
        known_tiers = ", ".join(sorted({case.tier for case in SUBMIT_LIVE_MATRIX}))
        raise ValueError(
            "live submit filters selected no npa.workflow cases: "
            f"{tiers_env}={tiers_raw!r}, {specs_env}={specs_raw!r}. "
            f"Known tiers: {known_tiers}. Known specs: {known_specs}."
        )
    return cases


def gpu_submit_cases(
    *, include_plan_only: bool = False, include_skipped: bool = False
) -> list[SubmitLiveCase]:
    """Real-GPU-launching twins, sorted by spec for a deterministic rotation.

    Excludes ``plan_only`` cases (they never launch a GPU) and
    ``rotation_skip`` twins (they cannot pass as a standalone submit today — see
    each ``skip_reason``), unless asked, so the daily rotation only ever picks a
    case that actually exercises a GPU and can succeed on its own.
    """

    cases = [
        case
        for case in SUBMIT_LIVE_MATRIX
        if case.tier in {"gpu", "multi"}
        and (include_plan_only or not case.plan_only)
        and (include_skipped or not case.rotation_skip)
    ]
    return sorted(cases, key=lambda c: c.spec)


def rotating_gpu_submit_case(day_index: int) -> SubmitLiveCase | None:
    """Pick one real-GPU twin for ``day_index`` (round-robins over days).

    Lets the daily runner exercise a *different* real GPU workflow E2E each day
    at bounded cost (one managed job) instead of the whole ``gpu and e2e`` blast,
    cycling through every GPU twin over the rotation window.
    """

    cases = gpu_submit_cases()
    if not cases:
        return None
    return cases[day_index % len(cases)]


def runtime_submit_cases() -> list[SubmitLiveCase]:
    """Selected cases that must be driven by the runtime orchestrator.

    These are the specs with a ``parallel:`` group or a loop that has to
    early-exit on the real decision artifact; they are submitted with
    ``submit --runtime``.
    """

    return [
        case for case in selected_submit_cases() if case.runtime and not case.plan_only
    ]


def one_shot_submit_cases() -> list[SubmitLiveCase]:
    """Selected cases for the classic one-shot submit path.

    Runtime cases are excluded on purpose: submitting them one-shot would render
    the flattened serial plan, which is valid but proves nothing about
    concurrency or early-exit — and would run a GPU sweep serially. They are
    still covered by the plan-only matrix and by the runtime live test.
    """

    return [case for case in selected_submit_cases() if not case.runtime]
