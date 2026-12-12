"""Every opt-in E2E gate must have a declared runner or a reviewed manual reason."""

from __future__ import annotations

import ast
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[3]
E2E = ROOT / "npa" / "tests" / "e2e"
RUNNER_FILES = (
    ROOT / "scripts" / "dev-vm-daily-tests.sh",
    ROOT / ".github" / "workflows" / "dev-vm-daily-tests.yml",
)


@pytest.fixture(scope="module")
def metadata_live_contract() -> dict[str, object]:
    return runpy.run_path(str(E2E / "test_agent_metadata_live.py"))


# These specialized suites intentionally remain operator-invoked. The reason is
# machine-reviewed here instead of letting an environment gate silently rot.
MANUAL_GATES = {
    "NPA_SPOT_PRICING_LIVE": (
        "provider create-request dry-runs require an operator-selected project and subnet; "
        "run the resource-free upgrade verification in docs/install.md"
    ),
    "NPA_SIM2REAL_EVALUATION_LIVE_S3_PREFIX": (
        "paid hosted rollout evaluation and durable replay require operator-owned "
        "Token Factory credentials and a private writable S3 prefix; "
        "run with npa/tests/e2e/README.md"
    ),
    "NPA_LEISAAC_CERTIFICATE_LIVE_PROJECT": (
        "read-only TLS identity verification requires an operator-selected existing agent project "
        "and verified SSH host key; run with npa/README.md"
    ),
    "NPA_LEISAAC_CERTIFICATE_LIVE_AGENT": (
        "read-only TLS identity verification requires an operator-selected existing agent name "
        "and verified SSH host key; run with npa/README.md"
    ),
    "NPA_PROJECT_SETUP_LIVE_CONFIG": (
        "requires a real project-only principal denied tenant quota reads, a private "
        "isolated project configuration, and optional owned CPU cluster creation/cleanup; "
        "run the command in docs/testing/e2e.md"
    ),
    "NPA_PROJECT_QUOTA_LIVE_CONFIG": (
        "read-only default quota verification requires an operator-selected project "
        "without explicit caps; run the command in docs/testing/e2e.md"
    ),
    "NPA_TEAM_SETUP_FRESH_LIVE": (
        "requires private server/TLS prerequisites in an operator-selected isolated CPU test namespace; "
        "creates and removes owned server resources and a retained allocation as documented in docs/workbench/team-access.md"
    ),
    "NPA_TEAM_SETUP_LIVE": (
        "requires operator credentials and a private input selecting an existing HTTPS installation; "
        "qualifies real LB adoption and retries without a personal client as documented in docs/workbench/team-access.md"
    ),
    "NPA_POLICY_PUBLIC_RESULTS": (
        "verifies same-run training, both gates, independent GPU serving and standalone HTML; "
        "collect the standard runtime artifacts with the public policy workflow cookbook"
    ),
    "NPA_PUBLIC_VLA_RESULTS": (
        "verifies collected artifacts from an operator-launched real SmolVLA GPU training "
        "and LIBERO evaluation run; use the public VLA cookbook"
    ),
    "NPA_E2E_POLICY_DEMO": (
        "local policy contract demo requires FiftyOne, Playwright Chromium, ffmpeg, "
        "and an isolated artifact directory; run the cookbook's documented E2E command"
    ),
    "NPA_PAIDF_VARIANT_RECOVERY_LIVE_CONFIG": (
        "read-only immutable native variant verification requires an owner-selected "
        "completed candidate-source PAIDF run and private fresh-run configuration"
    ),
    "NPA_LINEAGE_POSTGRES_DSN": "requires operator-selected private Postgres and MLflow tracking services",
    "NPA_VIDEO_SWEEP_FULL_GPU": "requires real Transfer runtime, licensed model access, inputs and tracking services",
    "NPA_VIDEO_SWEEP_REASONER_MODEL": "requires an explicit available model for live paid hosted inference",
    "NPA_STAGE14_PUBLICATION_LIVE": (
        "real conditional S3 publication controls mutate only unique fixture prefixes in an "
        "operator-selected project; run with npa/tests/e2e/README.md"
    ),
    "NPA_ROS2_PREFLIGHT_LIVE": (
        "requires an explicitly selected, sourced ROS 2 Jazzy runtime; "
        "run with skills/tools/ros2/SKILL.md; no robot or cloud mutation"
    ),
    "NPA_SPECIALISTS_LIVE": (
        "uses paid Token Factory inference with independent GLM and DeepSeek workers; "
        "run the restart and workflow-repair proof in docs/workbench/specialists.md"
    ),
    "NPA_AGENT_PROVISION_BOOLEAN_LIVE_CONFIG": (
        "requires private connection credentials for an operator-selected isolated CPU agent; "
        "run with npa/tests/e2e/README.md"
    ),
    "NPA_E2E_RUNTIME_STORAGE": (
        "CPU control-storage execution requires an operator-selected project, "
        "fresh science/control prefixes, and an owned isolated controller"
    ),
    "NPA_BEHAVIOR_RUNTIME_CACHE_LIVE_CONFIG": (
        "CPU runtime cache transport checks write temporary objects in an operator-selected private storage prefix"
    ),
    "NPA_LIVE_MANAGED_JOB_POD_DIAGNOSTICS": (
        "read-only pod identity checks require an operator-selected existing controller, "
        "job, task, context, kubeconfig, and SkyPilot binary"
    ),
    "NPA_TEAM_LIVE_E2E": (
        "requires two operator-selected enrolled team allocations and private storage credentials; "
        "runs admission dry-runs and writes temporary isolation probe objects as documented in docs/workbench/team-access.md"
    ),
    "NPA_NAMESPACE_LIVE_E2E": (
        "requires an explicitly selected disposable cluster with administrator access; "
        "creates namespaces, temporary client contexts, and CPU pods"
    ),
    "NPA_FIELD_FAILURE_LIVE": "Navigation acceptance requires operator-owned failure captures, policy code, and immutable adapters",
    "NPA_NAVIGATION_LIVE": (
        "requires the operator's exact Isaac BYOF navigation task image, scene/reset bundle, RT-core GPU and private S3 output; "
        "run with docs/workbench/guides/shared-scene-navigation.md"
    ),
    "NPA_SCAN_TO_ISAAC_LIVE": (
        "requires operator-supplied scene, calibrated collision geometry, ray probes, "
        "and an immutable Isaac image; run with docs/workbench/guides/scan-to-isaac-navigation.md"
    ),
    "NPA_TOKEN_FACTORY_ROBOT_SDG_LIVE": (
        "requires Token Factory credentials, MuJoCo rendering, and an isolated native LeRobot reader; "
        "run with docs/workbench/token-factory-robot-sdg.md"
    ),
    "NPA_TOKEN_FACTORY_SDG_LIVE": (
        "requires operator-owned Token Factory credentials for paid synthetic-data routing, generation and review; "
        "run with the command in docs/workbench/token-factory-sdg.md"
    ),
    "NPA_JEV_ROUTING_LIVE": (
        "uses operator-owned TypeSafe and Token Factory credentials for paid routing/cache experiments; "
        "run with the documented command in docs/workbench/jev-routing.md"
    ),
    "NPA_ALPAMAYO_RAY_REPORT_URI": (
        "read-only artifact verification requires an operator-selected completed Alpamayo Ray report in private storage"
    ),
    "NPA_RAY_FAST_SYNC_LIVE_CONFIG": (
        "native working-directory source delivery requires an operator-selected Ray Jobs endpoint and private evidence"
    ),
    "NPA_AGENT_RECOVERY_LIVE_CONFIG": "creates and destroys an isolated operator-selected agent VM while injecting a credential staging failure",
    "NPA_AGENT_METADATA_LIVE_CONFIG": "creates and destroys an isolated operator-selected CPU agent with private configuration and authenticated metadata evidence",
    "NPA_RAY_CLIP_RESULTS": "requires operator-selected downloaded native Ray CLIP CUDA result artifacts",
    "NPA_FLEET_KUBERAY_LIVE_CONFIG": (
        "native Ray worker execution requires an operator-selected CPU Fleet, exact kubeconfig and private evidence"
    ),
    "NPA_RAY_TRAIN_LIVE_CONFIG": (
        "native Train CUDA recovery/cancellation requires an isolated operator-preflighted Ray Jobs runtime and S3 prefix"
    ),
    "NPA_RAY_CLIP_ARCHIVE_LIVE_CONFIG": (
        "completed public CLIP result provenance and exact owned workload storage require private operator selection"
    ),
    "NPA_RAY_CLIP_CHECKPOINT_LIVE_CONFIG": (
        "native Ray Jobs stop/resume requires two preflighted owned GPUs and private SSH/evidence configuration"
    ),
    "NPA_VM_SECURITY_LIVE": (
        "mutates credentials and services on an operator-selected dedicated VM or UID-verified isolated CPU Pod"
    ),
    "NPA_SONIC_IMAGE_WORKLOAD_LIVE": (
        "real checkpoint dynamics requires an operator-preflighted owned GPU container and private evidence directory"
    ),
    "NPA_DETECTION_RUNTIME_LIVE": "real detector training and service restart require an operator-selected deployment",
    "NPA_EXECUTION_PREFLIGHT_LIVE_CONFIG": "exact-prefix write verification requires an operator-selected private execution target",
    "NPA_SKYPILOT_GPU_LABEL_LIVE_CONFIG": (
        "read-only GPU label and free-placement checks require an operator-selected exact kubeconfig, "
        "context and private evidence; run with npa/tests/e2e/README.md"
    ),
    "NPA_AGENT_IMPROVEMENT_LIVE": (
        "requires a dedicated operator-selected queue, protected actual-check receipts "
        "and independently obtained review evidence; shared-agent runners cannot synthesize these"
    ),
    "NPA_E2E_SKYPILOT_POD_RUNTIME": (
        "requires the separately bootstrapped SkyPilot 0.12.2 interpreter because its "
        "dependencies are isolated from NPA; CPU-only merge validation starts no API "
        "and needs no cloud access; run with npa/tests/e2e/README.md"
    ),
    "NPA_E2E_SKYPILOT_LOCAL_DAEMON": (
        "restarts a real local API daemon in an isolated CPU-only PID/network namespace"
    ),
    "NPA_FLEET_RTX_RUN_WORKLOADS": (
        "creates real driver qualification Jobs on every explicitly selected Fleet cluster"
    ),
    "NPA_ISAAC_EVAL_VERIFY_CONFIG": (
        "read-only policy evaluation checks require owner-private project artifact references"
    ),
    "NPA_FLEET_QUOTA_VERIFY_SPEC": (
        "read-only Fleet storage quota checks require an owner-private planned spec"
    ),
    "NPA_FLEET_PROJECT_VERIFY_SPEC": (
        "read-only Fleet identity checks require an owner-private exact project spec"
    ),
    "NPA_FLEET_RTX_VERIFY_SPEC": (
        "read-only RTX configuration checks require an owner-private Fleet spec"
    ),
    "NPA_FLEET_RTX_KUBECONFIGS": (
        "read-only RTX checks require exact operator-selected cluster kubeconfigs"
    ),
    "NPA_BURST_E2E_IMAGE": "operator supplies the exact immutable burst validation image",
    "NPA_E2E_BURST": "full burst GPU coverage is an explicitly selected live suite",
    "NPA_BYOF_ROBOMIMIC_LIVE_B200": (
        "robomimic B200 training requires operator runtime approval and exact private selectors"
    ),
    "NPA_BYOF_LIVE_CONTAINER": "BYOF executes third-party source only after operator review",
    "NPA_BYOF_LIVE_GPU": "BYOF GPU mutation requires a reviewed onboarding target",
    "NPA_BYOF_GYMNASIUM_ROBOTICS_LIVE_GPU": (
        "Gymnasium-Robotics MuJoCo EGL acceptance requires manager-reserved RTX PRO capacity and private evidence"
    ),
    "NPA_BYOF_OD_VERIFY_RUN": "Open Dreamer verification requires an explicitly selected run",
    "NPA_BYOF_OPEN_DREAMER_LIVE_GPU": "Open Dreamer GPU mutation remains an operator acceptance test",
    "NPA_BYOF_LIBERO_LIVE_B200": (
        "LIBERO qualification consumes an accepted immutable candidate image and one reserved B200"
    ),
    "NPA_BYOF_OPENPI_LIVE_B200": "OpenPI B200 validation requires live GPU and registry access",
    "NPA_BYOF_ROBOTWIN_LIVE": (
        "RoboTwin mutation requires the manager-owned STRICT RTX PRO runtime context and operator license decisions"
    ),
    "NPA_ANTIOCH_ACCEPT_TERMS": (
        "Antioch live validation requires the operator's own runtime terms acceptance"
    ),
    "NPA_OPENPI_ACCEPT_GEMMA_TERMS": (
        "OpenPI live validation requires the operator's own Gemma terms acceptance"
    ),
    "NPA_BYOF_WAN22_LIVE_GPU": "Wan single-GPU BYOF mutation requires an explicitly selected validation run",
    "NPA_BYOF_WAN22_MULTIGPU_LIVE_GPU": "Wan multi-GPU BYOF mutation requires an explicitly selected validation run",
    "NPA_BYOF_WAN22_WORKER_VERIFY": (
        "read-only completed Wan worker verification requires operator-selected private run artifacts and generation controls"
    ),
    "NPA_BYOF_LIVE_UBUNTU": "BYOF Ubuntu mutation is a dedicated onboarding acceptance",
    "NPA_HABITAT_SIM_IMAGE_LIVE": (
        "the dedicated Habitat renderer requires an operator-authorized exact image and RTX run"
    ),
    "NPA_HABITAT_SIM_IMAGE_LIVE_RECEIPT": (
        "an owner-only receipt binds the exact image, pod, workflow, storage, and STRICT RTX target"
    ),
    # Not merely operator-selected: an automated runner *must not* reach this
    # suite. It needs a token entitled to the gated Lightricks/LTX-2.5
    # repository, which Lightricks grants only after a human accepts its terms
    # there — so a runner that supplied one would be running under an acceptance
    # nobody in this repository made.
    "NPA_LTX2_LIVE_GPU": "LTX-2.5 requires the operator's own gated-repository token",
    "NPA_E2E_BYOVM_SELF_HEAL": "targets an explicitly selected existing BYOVM service",
    "NPA_CONFIGURE_E2E": "creates storage configuration and needs exact project selectors",
    "NPA_PROJECT_SCOPED_STORAGE_E2E": (
        "requires an explicitly selected non-production project for its tenant/project scope matrix"
    ),
    "NPA_E2E_S3_ACCESS_KEY_ID": "runtime prerequisite, not an authorization gate",
    "NPA_E2E_S3_SECRET_ACCESS_KEY": "runtime prerequisite, not an authorization gate",
    "NPA_E2E_SERVERLESS_PROJECT": "serverless suite is reachable through e2e-serverless",
    "NPA_E2E_FORCE_NER": "optional fallback knob inside the reachable serverless tier",
    "NPA_E2E_MK8S_GPU_HEALTH": "fresh reserved mk8s GPU validation requires explicit operator authorization",
    "NPA_E2E_MK8S_MIXED_GPU_HEALTH": (
        "targets an operator-selected fresh mixed GPU cluster with an explicit per-node capacity plan"
    ),
    "NPA_E2E_MK8S_FRESH_CLUSTER": "prevents accidentally targeting an existing or production-adjacent cluster",
    "NPA_E2E_MK8S_RESERVED_CAPACITY": "prevents silent fallback from reviewed reserved GPU capacity",
    "NPA_E2E_MK8S_RTX_RENDERING": (
        "targets an operator-selected retained RTX cluster and creates live graphics validation pods"
    ),
    "NPA_TEST_GROOT_NGC_E2E": "gated NGC model access remains a product-specific manual test",
    "NPA_E2E_INSIGHTS_BUCKET_ROOT": (
        "bucket-root metadata listing requires an explicitly selected operator-owned validation bucket"
    ),
    "NPA_E2E_CLEAR_WORKBENCH_IMAGES": "optional negative-path knob, not a suite gate",
    "NPA_SRC_S3_URI": "runtime source-staging prerequisite, not an authorization gate",
    "NPA_PREEMPTIBLE_E2E": "destructive preemptible VM suite remains operator-selected",
    "NPA_DRY_RUN": "test-mode selector used by specialized workflow durability suites",
    "NPA_FLEET_MIG_RUN_WORKLOAD_MATRIX": (
        "destructive all-slice MIG qualification requires an operator-selected cluster"
    ),
}


def _skip_gates(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    gates: set[str] = set()
    for node in ast.walk(tree):
        relevant = False
        expression: ast.AST | None = None
        if isinstance(node, ast.If):
            relevant = any(
                isinstance(item, ast.Call)
                and isinstance(item.func, ast.Attribute)
                and item.func.attr == "skip"
                for statement in node.body
                for item in ast.walk(statement)
            )
            expression = node.test
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "skipif"
        ):
            relevant = True
            expression = node
        if not relevant or expression is None:
            continue
        gates.update(
            str(item.value)
            for item in ast.walk(expression)
            if isinstance(item, ast.Constant)
            and isinstance(item.value, str)
            and item.value.startswith("NPA_")
        )
    return gates


def test_every_e2e_environment_gate_is_reachable_or_explicitly_manual() -> None:
    declared = set().union(*(_skip_gates(path) for path in E2E.glob("test_*.py")))
    runner_text = "\n".join(path.read_text(encoding="utf-8") for path in RUNNER_FILES)
    unreachable = sorted(
        gate
        for gate in declared
        if gate not in runner_text and gate not in MANUAL_GATES
    )
    stale_allowlist = sorted(set(MANUAL_GATES) - declared)
    assert not unreachable, (
        f"E2E gates have no runner mapping or manual reason: {unreachable}"
    )
    assert not stale_allowlist, f"manual E2E gate reasons are stale: {stale_allowlist}"
    assert all(len(reason.split()) >= 5 for reason in MANUAL_GATES.values())


def test_metadata_live_uses_one_exact_deploy_and_cleanup_identity(
    metadata_live_contract,
) -> None:
    exact_value = metadata_live_contract["_exact_option_value"]
    assert callable(exact_value)
    args = [
        "agent",
        "deploy",
        "--project",
        "project-alias",
        "--name",
        "fresh-agent",
    ]
    assert exact_value(args, "--project") == "project-alias"
    assert exact_value(args, "--name") == "fresh-agent"


@pytest.mark.parametrize(
    ("args", "flag"),
    [
        (["--project", "one", "--project", "two"], "--project"),
        (["--project=one"], "--project"),
        (["--project", " project-alias "], "--project"),
        (["--name", "\tfresh-agent"], "--name"),
        (["--name"], "--name"),
        (["--name", "--project"], "--name"),
    ],
)
def test_metadata_live_rejects_ambiguous_or_non_exact_selectors(
    metadata_live_contract,
    args: list[str],
    flag: str,
) -> None:
    exact_value = metadata_live_contract["_exact_option_value"]
    assert callable(exact_value)
    with pytest.raises(AssertionError):
        exact_value(args, flag)


def test_metadata_live_evidence_stays_private_and_outside_checkout(
    metadata_live_contract,
    tmp_path: Path,
) -> None:
    evidence_directory = metadata_live_contract["_private_evidence_directory"]
    assert callable(evidence_directory)

    private = tmp_path / "private"
    assert evidence_directory(str(private)) == private.resolve()
    assert private.stat().st_mode & 0o077 == 0

    with pytest.raises(AssertionError, match="outside the checkout"):
        evidence_directory(str(ROOT / "never-create-live-evidence"))

    checkout_link = tmp_path / "checkout-link"
    checkout_link.symlink_to(ROOT, target_is_directory=True)
    with pytest.raises(AssertionError, match="outside the checkout"):
        evidence_directory(str(checkout_link / "evidence"))

    public = tmp_path / "public"
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    with pytest.raises(AssertionError, match="owner-only"):
        evidence_directory(str(public))


def test_pr218_mutation_gates_are_runner_reachable_not_manual() -> None:
    runner_text = "\n".join(path.read_text(encoding="utf-8") for path in RUNNER_FILES)
    for gate in (
        "NPA_PR218_LIVE_LIFECYCLE",
        "NPA_LIVE_CONTROLLER_LAUNCH_TRANSACTION",
    ):
        assert gate in runner_text
        assert gate not in MANUAL_GATES


def test_robotwin_hard_gate_reaches_the_workload_only_through_normal_submit() -> None:
    path = E2E / "test_byof_onboarding_live_e2e.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "test_live_robotwin_build_push_run_and_artifacts"
    )
    assignments = {
        target.id: value
        for node in function.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        for value in (node.value,)
    }
    base_command = assignments.get("base_cmd")
    assert isinstance(base_command, ast.List)
    constant_argv = [
        item.value
        for item in base_command.elts
        if isinstance(item, ast.Constant) and isinstance(item.value, str)
    ]
    command_index = constant_argv.index("workbench")
    assert ["workbench", "workflow", "submit"] == constant_argv[
        command_index : command_index + 3
    ]
    assert constant_argv.count("--secret-env") == 3
    assert not any(
        isinstance(node, ast.Name) and node.id == "BYOF_RUNNER"
        for node in ast.walk(function)
    )
    launch_calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "subprocess"
        and node.func.attr == "run"
    ]
    assert len(launch_calls) == 1
    assert launch_calls[0].args
    assert isinstance(launch_calls[0].args[0], ast.Name)
    assert launch_calls[0].args[0].id == "base_cmd"


def test_fleet_storage_verification_has_an_opt_in_daily_runner() -> None:
    runner = RUNNER_FILES[0].read_text(encoding="utf-8")
    for gate in (
        "NPA_FLEET_STORAGE_VERIFY",
        "NPA_FLEET_STORAGE_VERIFY_SPEC",
        "NPA_FLEET_STORAGE_EVIDENCE_DIR",
    ):
        assert gate in runner
        assert gate not in MANUAL_GATES
    assert 'if [[ "${NPA_FLEET_STORAGE_VERIFY:-0}" != "1" ]]; then' in runner
    assert 'run_fleet_storage_verification "$py"' in runner
    assert "tests/e2e/test_fleet_storage_verification_live.py" in runner
