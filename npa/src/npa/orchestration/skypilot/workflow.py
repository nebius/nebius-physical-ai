"""Workflow submission helpers for NPA's SkyPilot orchestration layer."""

from __future__ import annotations

import json
import os
import re
import hashlib
import fcntl
import signal
import stat
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, NoReturn, Sequence
from urllib.parse import urlsplit

import yaml

from npa.orchestration.skypilot._bin import (
    SkyBin,
    SkyPilotConfigError,
    SkyPilotNotInstalledError,
    SkyPilotVersionError,
    ensure_skypilot_version,
    resolve_config,
)
from npa.orchestration.skypilot.cleanup import CleanupResult, sky_environment
from npa.orchestration.skypilot.controller import (
    DEFAULT_CONTROLLER_BACKEND,
    ControllerBackend,
    apply_controller_override,
)
from npa.orchestration.skypilot.diagnostics import (
    SkyPilotDiagnosis,
    diagnose_skypilot_output,
)
from npa.orchestration.skypilot.json_output import (
    is_verified_empty_queue_result,
    parse_single_json_document,
    queue_rows_from_output,
    verified_structured_queue_rows,
)
from npa.orchestration.skypilot.launch_transaction import (
    CommandEvidence,
    ControllerState,
    EvidenceState,
    FailureCategory,
    KubectlApiProbe,
    LaunchState,
    LaunchTransactionError,
    LaunchTransactionResult,
    ProbeObservation,
    ReconciliationEvidence,
    ReconciliationState,
    RecoveryPolicy,
    StabilityPolicy,
    classify_failure,
    is_terminal_failure_job_status,
    normalize_native_job_status,
    logical_launch_identity,
    run_launch_transaction,
    wait_for_api_stability,
)
from npa.orchestration.skypilot.workflow_state import redact_text


JOBS_CONTROLLER_PREFIX = "sky-jobs-controller-"
HEALTHY_CONTROLLER_STATUS = "UP"
# A managed-jobs controller may be UP or autostopped (STOPPED). Both are safe to
# launch against: `sky jobs launch` restarts a STOPPED controller on demand.
# Only genuinely transient states (e.g. INIT / provisioning) should block a
# concurrent launch. Treating STOPPED as unhealthy made a stale/autostopped
# controller wait for a status ("UP") it never reaches without a launch, so the
# preflight burned the whole timeout and failed a submit that would have worked.
READY_CONTROLLER_STATUSES = frozenset({HEALTHY_CONTROLLER_STATUS, "STOPPED"})
LIBERO_OWNER_BINDING_SCHEMA = "npa.libero.owner-binding.v1"
LIBERO_PENDING_SUBMISSION_TIME = (
    "LIBERO exact managed job is PENDING; awaiting provider submission timestamp"
)
_STORAGE_CREDENTIAL_ENV_NAMES = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)


@dataclass(frozen=True)
class ControllerExecutionProbe:
    """Structured proof that an existing controller can execute from a live cwd."""

    healthy: bool
    outcome: str
    pod_count: int = 0
    error: str = ""
    identity: str = field(default="", repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "outcome": self.outcome,
            "pod_count": self.pod_count,
            "error": redact_text(self.error)[:1000],
        }


@dataclass(frozen=True)
class ControllerHealthResult:
    """Durable controller status plus execution-health evidence."""

    state: ControllerState
    name: str = ""
    execution_probe: ControllerExecutionProbe | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"state": self.state.value, "name": self.name}
        if self.execution_probe is not None:
            payload["execution_probe"] = self.execution_probe.to_dict()
        return payload


def _stable_sky_cwd(isolated_config_dir: Path | None) -> str:
    """Return a durable directory to run the ``sky`` CLI from.

    SkyPilot runs a long-lived local API server daemon that performs all
    provisioning and file sync, and it inherits the working directory of the
    process that first starts it. NPA workflows frequently execute from
    short-lived temp directories (e.g. ``tempfile.mkdtemp``). If the daemon
    auto-starts with such a cwd and that directory is later cleaned up, every
    later operation fails with ``getcwd() failed: No such file or directory``
    and ``rsync`` exits with code 3 ("Failed to set up SkyPilot runtime").
    Pinning sky invocations to a durable directory keeps the daemon's cwd valid.
    """

    for candidate in (isolated_config_dir, Path.home()):
        if candidate is None:
            continue
        try:
            path = Path(candidate)
            if path.is_dir():
                return str(path)
        except OSError:
            continue
    return str(Path.home())


@dataclass
class WorkflowResult:
    """Result of submitting or querying a SkyPilot managed workflow."""

    status: str
    job_id: str = ""
    log_paths: dict[str, str] = field(default_factory=dict)
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    submitted_yaml_path: str = ""
    error: str = ""
    launch_transaction: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.error


@dataclass(frozen=True)
class ManagedJobEvidence:
    """One exact managed-job lookup through NPA's pinned SkyPilot runtime."""

    outcome: str
    job_id: str = ""
    status: str = ""
    task_rows: tuple[dict[str, Any], ...] = ()
    workload_observable: bool = True
    workload_evidence: str = ""
    error: str = ""
    job_name: str = ""


def _managed_job_workload_markers(row: Mapping[str, Any]) -> set[str]:
    """Return scheduler/runtime fields that cannot exist in a pre-sync row."""

    markers: set[str] = set()
    status = str(row.get("status") or "UNKNOWN").upper()
    if status not in {"", "PENDING", "UNKNOWN"}:
        markers.add(f"status:{status.lower()}")
    schedule_state = str(row.get("schedule_state") or "").upper()
    if schedule_state and not schedule_state.endswith("INACTIVE"):
        markers.add("scheduler_state")
    for marker_field in (
        "submitted_at",
        "start_at",
        "end_at",
        "controller_pid",
        "controller_pid_started_at",
    ):
        if row.get(marker_field) not in (None, "", 0, 0.0):
            markers.add(marker_field)
    return markers


class SkyPilotSubmitError(RuntimeError):
    """A workflow submission failure with optional proof of launch activity.

    Args:
        message: Submission failure description.
        transaction: Authoritative launch reconciliation, when available.
        launch_attempted: False for a verified preflight failure; None is unknown.
            Transaction evidence takes precedence over this hint.
    Returns:
        None.
    Raises:
        None.
    """

    def __init__(
        self,
        message: str,
        *,
        transaction: LaunchTransactionResult | None = None,
        launch_attempted: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.transaction = transaction
        self.launch_attempted = launch_attempted


@dataclass(repr=False)
class _SubmissionCleanup:
    """Retain the authorized runtime unless cleanup ownership is independently proven.

    Only the native request/result path can bind ``job_id``. Launch prose,
    local argv and same-name queue reconciliation never grant cancellation
    authority. Unknown or interrupted results retain the private context.
    This does not authorize deleting the shared managed-jobs controller.
    """

    run_id: str
    environment: dict[str, str]
    sky_executable: str
    cwd: str | None
    timeout: float
    config_path: Path
    redactions: Sequence[str] = ()
    job_id: str = ""
    active: bool = False
    submitting: bool = True
    requested: bool = False
    cleanup_on_failure: bool = False
    verified: bool = False
    busy: bool = False
    result: CleanupResult = field(default_factory=CleanupResult)
    native_result: Any = field(default=None, repr=False)
    context_check: Callable[[], str] | None = field(default=None, repr=False)
    native_verified: bool = False

    def request(self) -> CleanupResult:
        self.requested = True
        # Signal handlers must not cancel while a launch POST can still land.
        if self.active and not self.submitting and not self.busy and not self.verified:
            self.busy = True
            try:
                self.result = self._cancel_exact()
                self.verified = self.result.verified
            except BaseException:  # Cleanup cannot replace the original failure.
                self.result = CleanupResult(
                    errors=["exact managed-job cleanup unavailable"]
                )
            finally:
                self.busy = False
        return self.result

    def finish_submit(self, *, failed: bool) -> None:
        self.submitting = False
        if self.requested or (failed and self.cleanup_on_failure):
            self.request()

    def _lookup(self) -> ReconciliationEvidence:
        if self.native_result is not None:
            if (
                self.context_check is None
                or self.context_check() != self.native_result.context
            ):
                return ReconciliationEvidence(ReconciliationState.AMBIGUOUS)
        return _reconcile_managed_job_env(
            self.run_id,
            env=self.environment,
            sky_executable=self.sky_executable,
            cwd=self.cwd,
            redactions=self.redactions,
            require_all_terminal=True,
            expected_job_id=self.job_id if self.native_result is not None else "",
            expected_task_ids=self.native_result.task_ids
            if self.native_result is not None
            else (),
        )

    def _same_job(self, evidence: ReconciliationEvidence) -> bool:
        return (
            evidence.state is ReconciliationState.FOUND
            and evidence.job_id == self.job_id
            and str(evidence.job_id).isdigit()
        )

    def _cancel_exact(self) -> CleanupResult:
        if self.native_result is not None and not self.native_verified:
            return CleanupResult(
                errors=["native transaction incomplete; recovery state retained"]
            )
        if not self.job_id.isdigit():
            return CleanupResult(
                errors=["owned launch receipt unavailable; recovery state retained"]
            )
        evidence = self._lookup()
        if evidence.state is not ReconciliationState.FOUND:
            return CleanupResult(
                errors=["exact job identity unavailable; recovery state retained"]
            )
        if not self._same_job(evidence):
            return CleanupResult(
                errors=["managed-job identity conflict; recovery state retained"]
            )
        if _cleanup_job_terminal(evidence.status):
            return CleanupResult(verified=True, no_op=True)
        if evidence.status.upper() not in {
            "PENDING",
            "STARTING",
            "RUNNING",
            "RECOVERING",
            "CANCELLING",
        }:
            return CleanupResult(
                errors=["managed-job status unknown; recovery state retained"]
            )
        # Recheck the immutable ID immediately before mutation; never cancel by name.
        if not self._same_job(self._lookup()):
            return CleanupResult(
                errors=["managed-job identity changed before cancellation"]
            )
        command = [self.sky_executable, "jobs", "cancel", "--yes", self.job_id]
        cancelled = subprocess.run(
            command,
            env=dict(self.environment),
            cwd=self.cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout,
            check=False,
        )
        if cancelled.returncode:
            return CleanupResult(
                commands=[command], errors=["exact managed-job cancellation failed"]
            )
        return self._verify_cancelled(command)

    def _verify_cancelled(self, command: list[str]) -> CleanupResult:
        deadline = time.monotonic() + self.timeout
        while True:
            evidence = self._lookup()
            if self._same_job(evidence) and _cleanup_job_terminal(evidence.status):
                # Managed-job cancellation owns worker destruction. Never down a
                # name-pattern cluster or shared controller from this wrapper.
                return CleanupResult(commands=[command], verified=True)
            if not self._same_job(evidence) or time.monotonic() >= deadline:
                return CleanupResult(
                    commands=[command],
                    errors=["cancellation not verified; recovery state retained"],
                )
            time.sleep(min(10.0, max(0.0, deadline - time.monotonic())))


def _cleanup_job_terminal(status: str) -> bool:
    return status.upper() in {
        "SUCCEEDED",
        "CANCELLED",
        "FAILED",
        "FAILED_SETUP",
        "FAILED_PRECHECKS",
        "FAILED_CONTROLLER",
    }


def _finish_failed_submission(
    path: Path | None, cleanup: _SubmissionCleanup | None
) -> None:
    if cleanup is not None:
        cleanup.finish_submit(failed=True)
        if cleanup.active and not cleanup.verified:
            return
    _cleanup_owned_submission_dir(path)


@dataclass(frozen=True)
class ApiDaemonCwdProbe:
    """Process-level health of the local SkyPilot API server tree."""

    healthy: bool
    outcome: str
    process_count: int = 0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "outcome": self.outcome,
            "process_count": self.process_count,
            "error": redact_text(self.error)[:1000],
        }


def _api_server_port(command: Sequence[str]) -> str:
    for index, value in enumerate(command):
        if value.startswith("--port="):
            return value.split("=", 1)[1]
        if value == "--port":
            if index + 1 < len(command):
                return command[index + 1]
    return "46580"


def _probe_local_api_daemon_cwd(
    sky_executable: str,
    *,
    proc_root: Path = Path("/proc"),
    uid: int | None = None,
    expected_home: str = "",
    expected_user_id: str = "",
    expected_kubeconfig: str = "",
    expected_endpoint: str = "",
    expected_runtime_dir: str = "",
) -> ApiDaemonCwdProbe:
    """Inspect the actual local API daemon and descendants through procfs.

    ``sky api status`` starts a fresh client shell and cannot reveal that an
    already-running server or executor inherited a directory which was later
    deleted.  Those executor processes perform controller provisioning and
    rsync, so every cwd in the local server process tree must remain resolvable.
    """

    try:
        endpoint = urlsplit(expected_endpoint or "http://127.0.0.1:46580")
        if endpoint.scheme not in {"http", "https"} or not endpoint.hostname:
            raise ValueError("invalid API endpoint")
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    except ValueError:
        return ApiDaemonCwdProbe(False, "invalid_api_endpoint")
    if endpoint.hostname not in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        # A remote API server has no inspectable local process tree. SkyPilot's
        # authenticated API and controller checks still run during submission.
        return ApiDaemonCwdProbe(True, "remote_api_endpoint")

    expected_uid = os.getuid() if uid is None else uid
    try:
        caller_mount_namespace = os.readlink(proc_root / "self" / "ns" / "mnt")
    except OSError:
        # Hermetic procfs fixtures and restricted proc mounts may not expose
        # namespace links. Preserve the conservative legacy scan in that case.
        caller_mount_namespace = None
    # Keep the venv path lexical here: ``bin/python`` is commonly a symlink to
    # the system interpreter, while ``bin/sky`` is a script. Resolving both
    # would put them in different parent directories and miss the real daemon.
    sky_bin_dir = Path(sky_executable).expanduser().absolute().parent
    try:
        caller_network_namespace = os.readlink(proc_root / "self" / "ns" / "net")
    except OSError:
        caller_network_namespace = None
    records: dict[int, tuple[int, tuple[str, ...], Path]] = {}
    if sys.platform == "darwin" and proc_root == Path("/proc"):
        # macOS has no procfs, so the deleted-cwd poisoning this probe detects
        # cannot be inspected here. Treat the daemon as healthy rather than
        # failing closed on every macOS operator host; the Linux-specific
        # cwd_deleted recovery below remains unchanged, as do hermetic
        # non-/proc test fixtures on every platform.
        return ApiDaemonCwdProbe(True, "procfs_unavailable_darwin")
    try:
        candidates = tuple(proc_root.iterdir())
    except OSError as exc:
        return ApiDaemonCwdProbe(
            False, "procfs_unavailable", error=redact_text(str(exc))
        )
    for candidate in candidates:
        if not candidate.name.isdigit():
            continue
        try:
            raw_cmdline = (candidate / "cmdline").read_bytes()
            cmdline = tuple(
                item.decode(errors="replace")
                for item in raw_cmdline.split(b"\0")
                if item
            )
            status = (candidate / "status").read_text(
                encoding="utf-8", errors="replace"
            )
            status_fields = {
                line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                for line in status.splitlines()
                if ":" in line
            }
            process_uid = int(status_fields.get("Uid", "-1").split()[0])
            if process_uid != expected_uid:
                continue
            ppid = int(status_fields.get("PPid", "-1").split()[0])
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError) as exc:
            return ApiDaemonCwdProbe(
                False,
                "process_inspection_failed",
                process_count=len(records),
                error=redact_text(str(exc)),
            )
        records[int(candidate.name)] = (ppid, cmdline, candidate)

    daemon_roots = {
        pid
        for pid, (_ppid, cmdline, _process) in records.items()
        if cmdline and "-m" in cmdline and "sky.server.server" in cmdline
    }
    roots = {
        pid for pid in daemon_roots if _api_server_port(records[pid][1]) == str(port)
    }
    if caller_network_namespace is not None or caller_mount_namespace is not None:
        # Localhost is scoped by network namespace, not the interpreter or
        # mount namespace. Retain mount fallback for restricted procfs fixtures.
        namespace_kind = "net" if caller_network_namespace is not None else "mnt"
        expected_namespace = caller_network_namespace or caller_mount_namespace
        scoped_roots = set()
        for pid in roots:
            try:
                candidate_mount_namespace = os.readlink(
                    records[pid][2] / "ns" / namespace_kind
                )
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            except OSError as exc:
                return ApiDaemonCwdProbe(
                    False,
                    "process_inspection_failed",
                    process_count=len(scoped_roots),
                    error=redact_text(str(exc)),
                )
            if candidate_mount_namespace == expected_namespace:
                scoped_roots.add(pid)
        roots = scoped_roots
    if not roots:
        return ApiDaemonCwdProbe(True, "absent")
    foreign_roots = {
        pid
        for pid in roots
        if Path(records[pid][1][0]).expanduser().absolute().parent != sky_bin_dir
    }
    if foreign_roots == roots:
        return ApiDaemonCwdProbe(
            False,
            "foreign_api_daemon",
            process_count=len(foreign_roots),
            error=(
                "the selected SkyPilot API endpoint belongs to another "
                "executable; use an isolated runtime directory"
            ),
        )
    if foreign_roots:
        return ApiDaemonCwdProbe(
            False,
            "runtime_ownership_conflict",
            process_count=len(roots),
            error=(
                "the selected local SkyPilot API endpoint is served by "
                "a different SkyPilot executable"
            ),
        )

    def unhealthy_runtime(
        outcome: str, *, process_count: int, error: str
    ) -> ApiDaemonCwdProbe:
        # SkyPilot 0.12.2's api stop kills the first matching server process,
        # without filtering its endpoint or executable. A healthy selected
        # daemon can coexist with peers, but repairing it could stop a peer.
        if daemon_roots - roots:
            return ApiDaemonCwdProbe(
                False,
                "runtime_ownership_conflict",
                process_count=process_count,
                error=(
                    "another local SkyPilot API server exists outside the "
                    "selected endpoint/runtime; api stop is not endpoint-scoped"
                ),
            )
        return ApiDaemonCwdProbe(
            False, outcome, process_count=process_count, error=error
        )

    environments: dict[int, dict[str, str]] = {}
    for pid in roots:
        try:
            raw_environment = (records[pid][2] / "environ").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            return ApiDaemonCwdProbe(
                False,
                "process_inspection_failed",
                process_count=len(roots),
                error=redact_text(str(exc)),
            )
        environment = {
            item.split(b"=", 1)[0].decode(errors="replace"): item.split(b"=", 1)[
                1
            ].decode(errors="replace")
            for item in raw_environment.split(b"\0")
            if b"=" in item
        }
        daemon_runtime_dir = environment.get("SKY_RUNTIME_DIR", "").strip()
        if (
            expected_runtime_dir
            and daemon_runtime_dir
            and Path(daemon_runtime_dir).expanduser().resolve()
            != Path(expected_runtime_dir).expanduser().resolve()
        ):
            return ApiDaemonCwdProbe(
                False,
                "runtime_ownership_conflict",
                process_count=len(roots),
                error=(
                    "local SkyPilot API server at the selected endpoint declares "
                    "a different SKY_RUNTIME_DIR than this submission"
                ),
            )
        environments[pid] = environment

    # Check every selected daemon's explicit runtime ownership before any
    # recoverable staleness. HOME, user ID, and kubeconfig mismatches alone are
    # legacy local-environment drift, not proof of another runtime's ownership.
    runtime_roots: set[int] = set()
    for pid, environment in environments.items():
        daemon_home = environment.get("HOME", "").strip()
        if (
            expected_home
            and Path(daemon_home).expanduser().absolute()
            != Path(expected_home).expanduser().absolute()
        ):
            return unhealthy_runtime(
                "stale_runtime_environment",
                process_count=len(runtime_roots) + 1,
                error=(
                    "local SkyPilot API server inherited a different HOME than "
                    "this submission"
                ),
            )
        daemon_user_id = environment.get("SKYPILOT_USER_ID", "").strip()
        if expected_user_id and daemon_user_id != expected_user_id:
            return unhealthy_runtime(
                "stale_runtime_environment",
                process_count=len(runtime_roots) + 1,
                error=(
                    "local SkyPilot API server inherited a different user identity "
                    "than this submission"
                ),
            )
        runtime_roots.add(pid)
        daemon_kubeconfig = environment.get("KUBECONFIG", "").strip()
        if expected_kubeconfig and daemon_kubeconfig != expected_kubeconfig:
            return unhealthy_runtime(
                "stale_runtime_environment",
                process_count=len(runtime_roots),
                error=(
                    "local SkyPilot API server inherited a different Kubernetes "
                    "configuration than this submission"
                ),
            )
        inherited_config = environment.get("SKYPILOT_GLOBAL_CONFIG", "").strip()
        if inherited_config and not Path(inherited_config).is_file():
            return unhealthy_runtime(
                "stale_global_config",
                process_count=len(runtime_roots),
                error=(
                    "local SkyPilot API server inherited a global config path "
                    "which no longer exists"
                ),
            )
    roots = runtime_roots
    if not roots:
        return ApiDaemonCwdProbe(True, "absent")

    process_tree = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, (ppid, _cmdline, _process) in records.items():
            if ppid in process_tree and pid not in process_tree:
                process_tree.add(pid)
                changed = True

    unusable = []
    for pid in process_tree:
        try:
            cwd = os.readlink(records[pid][2] / "cwd")
        except (FileNotFoundError, ProcessLookupError):
            continue
        except OSError as exc:
            return ApiDaemonCwdProbe(
                False,
                "process_inspection_failed",
                process_count=len(process_tree),
                error=redact_text(str(exc)),
            )
        if cwd.endswith(" (deleted)") or not Path(cwd).is_dir():
            unusable.append(pid)
    if unusable:
        return unhealthy_runtime(
            "cwd_deleted",
            process_count=len(process_tree),
            error=(
                f"{len(unusable)} of {len(process_tree)} local SkyPilot API "
                "server processes have an unresolvable working directory"
            ),
        )
    return ApiDaemonCwdProbe(True, "cwd_live", process_count=len(process_tree))


def _ensure_local_api_daemon_cwd(
    sky_executable: str,
    *,
    env: Mapping[str, str],
    cwd: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    probe: Callable[[], ApiDaemonCwdProbe] | None = None,
    sleeper: Callable[[float], None] = time.sleep,
    attempts: int = 20,
) -> ApiDaemonCwdProbe:
    """Restart a poisoned local API daemon from NPA's durable cwd."""

    inspect = probe or (
        lambda: _probe_local_api_daemon_cwd(
            sky_executable,
            expected_home=str(env.get("HOME") or ""),
            expected_user_id=str(env.get("SKYPILOT_USER_ID") or ""),
            expected_kubeconfig=str(env.get("KUBECONFIG") or ""),
            expected_endpoint=str(env.get("SKYPILOT_API_SERVER_ENDPOINT") or ""),
            expected_runtime_dir=str(env.get("SKY_RUNTIME_DIR") or ""),
        )
    )
    before = inspect()
    if before.healthy:
        return before
    if before.outcome == "runtime_ownership_conflict":
        raise SkyPilotSubmitError(
            "SkyPilot local API server repair could affect a different endpoint "
            f"or runtime: {before.error}; "
            "no API server was stopped and no submission was attempted."
        )
    if before.outcome not in {
        "cwd_deleted",
        "stale_global_config",
        "stale_runtime_environment",
    }:
        raise SkyPilotSubmitError(
            "SkyPilot local API server cwd health could not be established: "
            f"{before.outcome}: {before.error}"
        )

    daemon_env = dict(env)
    # The per-submit config is loaded by the client request. It must not become
    # process-global state on a daemon that outlives the owner-only submission
    # directory.
    daemon_env.pop("SKYPILOT_GLOBAL_CONFIG", None)
    stop = runner(
        [sky_executable, "api", "stop"],
        env=daemon_env,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        check=False,
    )
    if stop.returncode != 0:
        raise SkyPilotSubmitError(
            "SkyPilot local API server has an unhealthy runtime environment and "
            f"could not be stopped safely: {redact_text(_command_detail(stop))}"
        )
    for _ in range(max(attempts, 1)):
        stopped = inspect()
        if stopped.healthy and stopped.outcome == "absent":
            break
        sleeper(0.25)
    else:
        raise SkyPilotSubmitError(
            "SkyPilot local API server stop completed but poisoned processes "
            "remain; no controller submission was attempted."
        )

    start = runner(
        [sky_executable, "api", "start"],
        env=daemon_env,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120,
        check=False,
    )
    if start.returncode != 0:
        raise SkyPilotSubmitError(
            "SkyPilot local API server was stopped after a deleted-cwd failure "
            f"but did not restart from the durable cwd: {redact_text(_command_detail(start))}"
        )
    for _ in range(max(attempts, 1)):
        restarted = inspect()
        if restarted.healthy and restarted.outcome == "cwd_live":
            return ApiDaemonCwdProbe(
                True,
                "restarted_from_durable_cwd",
                process_count=restarted.process_count,
            )
        sleeper(0.25)
    raise SkyPilotSubmitError(
        "SkyPilot local API server restarted but its durable cwd could not be verified; "
        "no controller submission was attempted."
    )


@contextmanager
def _api_daemon_repair_lock(runtime_dir: Path):
    """Serialize process-wide daemon repair for one isolated SkyPilot runtime."""

    runtime_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = runtime_dir / ".npa-api-daemon-repair.lock"
    with lock_path.open("a+", encoding="utf-8") as handle:
        lock_path.chmod(0o600)
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _ensure_local_api_daemon_cwd_locked(
    sky_executable: str,
    *,
    env: Mapping[str, str],
    cwd: str,
    runtime_dir: Path,
) -> ApiDaemonCwdProbe:
    """Run the daemon health/repair transaction under its runtime identity lock."""

    isolated_api_dir = env.get("NPA_SKYPILOT_ISOLATED_API_DIR")
    if isolated_api_dir:
        # ``env`` is also the SkyPilot *client* environment.  Its generated
        # per-submit config is intentionally different from the durable local
        # API server config, so passing it into the server health check would
        # make a live, owned daemon reject its own client as a changed identity.
        # Retain unverified client bindings for the fail-closed helper, but
        # when every server-only binding matches the recorded API receipt,
        # check the daemon with the receipt's own durable configuration.
        from npa.orchestration.skypilot import local_api

        daemon_env = local_api.owned_api_health_environment(Path(isolated_api_dir), env)
        return _ensure_isolated_api(
            isolated_dir=Path(isolated_api_dir),
            sky_executable=sky_executable,
            environment=daemon_env,
            cwd=cwd,
        )

    # SkyPilot 0.12 exposes one local API server on a fixed loopback port per
    # executable, even when callers isolate HOME/SKY_RUNTIME_DIR.  Serialize
    # repairs at that real process-global boundary; a per-run lock can race two
    # submissions into stopping and starting the same daemon concurrently.
    daemon_lock_root = (
        Path.home()
        / ".npa"
        / "skypilot-api-daemon-locks"
        / hashlib.sha256(str(Path(sky_executable).absolute()).encode()).hexdigest()[:16]
    )
    with _api_daemon_repair_lock(daemon_lock_root):
        return _ensure_local_api_daemon_cwd(
            sky_executable,
            env=env,
            cwd=cwd,
        )


def _ensure_isolated_api(**kwargs) -> ApiDaemonCwdProbe:
    from npa.orchestration.skypilot.local_api import (
        IsolatedApiError,
        ensure_isolated_api,
    )

    try:
        return ApiDaemonCwdProbe(**ensure_isolated_api(**kwargs))
    except IsolatedApiError as exc:
        raise SkyPilotSubmitError(str(exc)) from None


def ensure_local_api_daemon_health(
    *,
    sky_bin: SkyBin = None,
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
) -> ApiDaemonCwdProbe:
    """Run the shared local-daemon repair gate before SkyPilot preflights."""

    runtime_config = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    # This gate runs before accelerator discovery's normal version validation.
    # It only needs the exact configured executable to identify an already-live
    # daemon; an absent daemon is left for the regular pinned-version path.
    sky_executable = str(runtime_config.sky_bin)
    env = sky_environment(
        runtime_config.isolated_config_dir,
        recover_isolated_api=False,
    )
    if runtime_config.isolated_config_dir is not None:
        # Environment preparation validates any owned listener. Startup waits
        # until the exact workload/project configuration has passed preflight.
        return ApiDaemonCwdProbe(True, "isolated_api_pending")
    stable_cwd = _stable_sky_cwd(runtime_config.isolated_config_dir)
    runtime_dir = runtime_config.isolated_config_dir or Path(stable_cwd)
    return _ensure_local_api_daemon_cwd_locked(
        sky_executable,
        env=env,
        cwd=stable_cwd,
        runtime_dir=runtime_dir,
    )


class _SkyPilotLaunchCommandError(RuntimeError):
    """Preserve launch command evidence for the central failure classifier."""

    def __init__(
        self,
        message: str,
        result: subprocess.CompletedProcess[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.result = result


def _controller_region_from_infra(
    infra: str,
    controller_backend: ControllerBackend,
) -> str | None:
    """Derive a Kubernetes controller context from a ``k8s/<context>`` infra.

    Co-locating the managed-jobs controller with the job's kube context keeps
    the controller in the same region as its tasks, so launch-time bucket mounts
    resolve against the matching object-storage endpoint instead of falling back
    to a different region. Returns ``None`` for non-Kubernetes backends or when
    ``infra`` does not name a context.
    """

    if controller_backend != "kubernetes":
        return None
    value = (infra or "").strip()
    for prefix in ("k8s/", "kubernetes/"):
        if value.startswith(prefix):
            context = value[len(prefix) :].strip()
            return context or None
    return None


def _selected_kube_context(
    infra: str,
    *,
    env: Mapping[str, str],
    controller_backend: ControllerBackend,
) -> str:
    """Resolve the exact context SkyPilot will use without changing it."""

    explicit = _controller_region_from_infra(infra, controller_backend)
    if explicit:
        return explicit
    if controller_backend != "kubernetes":
        return ""
    kubectl = shutil.which("kubectl")
    if kubectl is None:
        return ""
    try:
        result = subprocess.run(
            [kubectl, "config", "current-context"],
            env=dict(env),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


@dataclass
class _PreparedWorkflowSubmission:
    runtime_config: Any
    docs: list[dict[str, Any]]
    submission_dir: Path
    yaml_path: Path
    config_path: Path
    sky_executable: str
    global_config: dict[str, Any]
    libero_submission: bool = False
    env: dict[str, str] = field(default_factory=dict)
    control_env: dict[str, str] = field(default_factory=dict)


def _submission_global_config(
    runtime, controller_backend, infra, *, documents=(), extra_env=None
):
    from npa.workflows.byof.libero_customer import (
        controller_context,
        selected,
        validate_profile,
    )

    context = _controller_region_from_infra(infra, controller_backend)
    controller = None
    if selected(documents):
        validate_profile(documents)
        controller = controller_context(
            {**os.environ, **(extra_env or {})}, context or ""
        )
    config = _controller_config_for_execution(
        _load_base_config(runtime.global_config_path),
        controller_backend=controller_backend,
        infra="k8s/" + controller if controller else infra,
    )
    if controller:
        # Credential mounts are gathered even for disabled clouds. This path
        # uses Kubernetes only and must never transport Nebius credentials.
        config["allowed_clouds"] = ["kubernetes"]
        config.setdefault("nebius", {})["remote_identity"] = "NO_UPLOAD"
    if context:
        kubernetes = config.setdefault("kubernetes", {})
        if not isinstance(kubernetes, dict):
            raise ValueError(
                "SkyPilot global config kubernetes section must be a mapping"
            )
        # Customer LIBERO separates namespaces through verified same-cluster
        # aliases. Ordinary submissions retain their single exact context.
        kubernetes["allowed_contexts"] = (
            [context, controller] if controller else [context]
        )
        if controller:
            contexts = kubernetes.setdefault("context_configs", {})
            # Only the controller receives the private two-context kubeconfig.
            contexts.setdefault(controller, {})["remote_identity"] = "LOCAL_CREDENTIALS"
            contexts.setdefault(context, {})["remote_identity"] = "NO_UPLOAD"
            # SkyPilot 0.12.2 reads this hook from the effective region config,
            # without task overrides. Project the validated signed worker hook
            # into its exact context; never apply it to the CPU controller.
            task = next(item for item in documents if item.get("resources"))
            worker_config = (task.get("config") or {}).get("kubernetes") or task[
                "resources"
            ]["kubernetes"]
            commands = worker_config["post_provision_runcmd"]
            worker = contexts[context]
            if worker.get("post_provision_runcmd", commands) != commands:
                raise ValueError(
                    "LIBERO worker startup hook differs from the signed profile"
                )
            worker["post_provision_runcmd"] = list(commands)
        config["allowed_clouds"] = ["kubernetes"]
        if not controller:
            # Ordinary Kubernetes workflows need Nebius storage discovery. The
            # customer controller path above must never transport its credentials.
            config["allowed_clouds"] = ["kubernetes", "nebius"]
            nebius = config.setdefault("nebius", {})
            if not isinstance(nebius, dict):
                raise ValueError(
                    "SkyPilot global config nebius section must be a mapping"
                )
            nebius["capabilities"] = ["storage"]
    return config


def _preflight_prepared_submission(
    runtime,
    docs,
    global_config,
    sky_executable,
    run_id,
    submission_backend,
    *,
    project,
    infra,
    extra_env,
    target,
):
    from npa.execution_preflight import (
        ExecutionPreflightError,
        libero_executable_profile_sha256,
    )

    executable_profile_sha256 = libero_executable_profile_sha256(docs)
    env = sky_environment(runtime.isolated_config_dir, recover_isolated_api=False)
    for key, value in (extra_env or {}).items():
        if value or key in {"NPA_S3_BUCKET", "NPA_S3_PREFIX"}:
            env[key] = value
    isolated_endpoint = str(env.get("SKYPILOT_API_SERVER_ENDPOINT") or "").strip()
    if env.get("NPA_SKYPILOT_ISOLATED_API_DIR") and isolated_endpoint:
        api_server = global_config.setdefault("api_server", {})
        if not isinstance(api_server, dict):
            raise ValueError(
                "SkyPilot global config api_server section must be a mapping"
            )
        api_server["endpoint"] = isolated_endpoint
    try:
        selected, _report, injected = _execution_preflight(
            docs,
            project=project,
            infra=infra,
            extra_env=env,
            target=target,
            global_config=global_config,
            submission_backend=submission_backend,
            run_id=run_id,
            executable_profile_sha256=executable_profile_sha256,
            sky_bin=sky_executable,
            cwd=_stable_sky_cwd(runtime.isolated_config_dir),
        )
    except (ExecutionPreflightError, ValueError) as exc:
        raise SkyPilotSubmitError(str(exc), launch_attempted=False) from exc
    # This marker means only that the customer-runtime evidence was
    # cryptographically validated and bound to this run.  It is not an
    # acceptance decision and is never issued by the manager/control plane.
    libero_submission = (_report.get("checks") or {}).get(
        "libero_customer_authorization_validated"
    ) == "validated"
    env.update(injected)
    _remove_inline_storage_credentials(docs)
    if (_report.get("checks") or {}).get("libero_customer_run"):
        from npa.execution_preflight import LIBERO_SKYPILOT_SECRET_ENV_NAMES
        from npa.workflows.byof.libero_customer import SECRET_NAMES

        # Keep operator Kubernetes access on the controller, while removing the
        # extra hosted-path secrets from automatic workload secret forwarding.
        for key in set(LIBERO_SKYPILOT_SECRET_ENV_NAMES) - set(SECRET_NAMES):
            env.pop(key, None)
    if selected is not None:
        env["NPA_SKYPILOT_PROJECT"] = selected.project
    if (
        libero_submission
        and libero_executable_profile_sha256(docs) != executable_profile_sha256
    ):
        raise SkyPilotSubmitError("LIBERO executable profile changed after preflight")
    return env, libero_submission


def _remove_inline_storage_credentials(documents: Sequence[Mapping[str, Any]]) -> None:
    """Keep storage credentials in SkyPilot's secret channel, never task YAML."""

    for document in documents:
        environment = document.get("envs")
        if not isinstance(environment, dict):
            continue
        for name in _STORAGE_CREDENTIAL_ENV_NAMES:
            environment.pop(name, None)


def _prepare_workflow_submission(
    yaml_path,
    run_id,
    *,
    submission_id=None,
    isolated_config_dir=None,
    config_path=None,
    sky_bin=None,
    controller_backend=DEFAULT_CONTROLLER_BACKEND,
    infra="",
    extra_env=None,
    project="",
    execution_target=None,
):
    runtime = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    _, docs = _load_yaml_documents(Path(yaml_path))
    if not docs:
        raise ValueError("SkyPilot YAML is empty")
    from npa.workflows.byof.libero_customer import selected as customer_selected

    if customer_selected(docs):
        for document in docs:
            resources = document.get("resources") or {}
            if "kubernetes" in resources:
                kubernetes = resources.pop("kubernetes")
                config = document.setdefault("config", {})
                if "kubernetes" in config and config["kubernetes"] != kubernetes:
                    raise ValueError("LIBERO customer pod declarations differ")
                config["kubernetes"] = kubernetes
    executable = str(ensure_skypilot_version(runtime.sky_bin))
    global_config = _submission_global_config(
        runtime, controller_backend, infra, documents=docs, extra_env=extra_env
    )
    from npa.orchestration.skypilot.pod_runtime import (
        isolate_task_runtime_dependencies,
        pin_task_runtime_constraints,
    )

    pin_task_runtime_constraints(docs)
    env, libero_submission = _preflight_prepared_submission(
        runtime,
        docs,
        global_config,
        executable,
        run_id,
        controller_backend,
        project=project,
        infra=infra,
        extra_env=extra_env,
        target=execution_target,
    )
    if not libero_submission:
        isolate_task_runtime_dependencies(docs)
    # Refuse and sanitize before any submission artifact exists.
    directory = _submission_dir(
        submission_id if submission_id is not None else run_id,
        runtime.isolated_config_dir,
    )
    try:
        rendered = directory / "workflow.yaml"
        rendered.write_bytes(yaml.safe_dump_all(docs, sort_keys=False).encode())
        _chmod_owner_only(rendered)
        generated = directory / "skypilot-config.yaml"
        generated.write_text(
            yaml.safe_dump(global_config, sort_keys=False), encoding="utf-8"
        )
        _chmod_owner_only(generated)
        # The persistent API owns the stable server configuration selected by
        # ``sky_environment``.  The generated config is submission-specific and
        # must be used only by the launch command; binding the daemon check to
        # it makes every isolated submission look like an identity change.
        control_env = dict(env)
        env["SKYPILOT_GLOBAL_CONFIG"] = str(generated)
        if libero_submission:
            generated.chmod(0o400)
            rendered.chmod(0o400)
        return _PreparedWorkflowSubmission(
            runtime,
            docs,
            directory,
            rendered,
            generated,
            executable,
            global_config,
            libero_submission=libero_submission,
            env=env,
            control_env=control_env,
        )
    except BaseException:
        if runtime.isolated_config_dir is None:
            _cleanup_owned_submission_dir(directory)
        raise


def _refresh_workflow_preflight(yaml_path, run_id, **kwargs):
    """Use the normal SDK gate without starting a controller or submitting a job."""
    from uuid import uuid4

    # Failed-attempt files are immutable evidence. A refresh prepares a separate
    # local document; its name is never submitted as a provider job.
    preparation_id = f"{run_id}-recovery-preflight-{uuid4().hex}"
    prepared = _prepare_workflow_submission(
        yaml_path, run_id, submission_id=preparation_id, **kwargs
    )
    try:
        # Recovery must bind to the exact bytes that were preflighted and would
        # be submitted, not the author's source formatting/comments.
        return hashlib.sha256(Path(prepared.yaml_path).read_bytes()).hexdigest()
    finally:
        if prepared.runtime_config.isolated_config_dir is None:
            _cleanup_owned_submission_dir(prepared.submission_dir)


def _redact_private_text(value: object, redactions: Sequence[str]) -> str:
    """Remove exact validated private values from a diagnostic string."""

    text = str(value or "")
    for private in sorted({item for item in redactions if item}, key=len, reverse=True):
        text = text.replace(private, "<redacted>")
    return redact_text(text)


def _raise_sanitized_submit_error(
    message: str, *, transaction: LaunchTransactionResult | None = None
) -> NoReturn:
    """Raise without retaining the exception currently handled by the caller."""

    try:
        raise SkyPilotSubmitError(message, transaction=transaction) from None
    except SkyPilotSubmitError as failure:
        failure.__cause__ = None
        failure.__context__ = None
        raise


def _load_validated_robotwin_config(raw: bytes) -> dict[str, Any]:
    """Load the already validated SkyPilot bytes without reopening their source."""

    config: Any = None
    invalid = False
    try:
        config = yaml.safe_load(raw.decode("utf-8")) or {}
    except (UnicodeDecodeError, yaml.YAMLError):
        invalid = True
    if invalid:
        raise ValueError("validated RoboTwin SkyPilot config is unreadable")
    if not isinstance(config, dict):
        raise ValueError("validated RoboTwin SkyPilot config is not a mapping")
    config.pop("name", None)
    return config


def _write_owner_bytes(path: Path, raw: bytes) -> None:
    """Create one owner-only file in a newly allocated submission directory."""

    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
        0o600,
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            descriptor = -1
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _strip_confidential_task_context(
    documents: Sequence[dict[str, Any]],
    context: str,
    redactions: Sequence[str],
    *,
    summary_uri: str = "",
    secret_placeholders: Mapping[str, str] | None = None,
    allowed_rendered_values: Sequence[str] = (),
) -> None:
    """Remove preflight-only context injection before persisting task YAML."""

    for document in documents:
        resources = document.get("resources")
        if isinstance(resources, dict) and resources.get("region") == context:
            resources.pop("region")
        environment = document.get("envs")
        if isinstance(environment, dict):
            for name in (
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "AWS_SECURITY_TOKEN",
                "AWS_ENDPOINT_URL_S3",
                "AWS_ENDPOINT_URL",
                "NEBIUS_S3_ENDPOINT",
                "NPA_STORAGE_ENDPOINT",
                "S3_ENDPOINT_URL",
            ):
                environment.pop(name, None)
            environment.update(secret_placeholders or {})
        if summary_uri and isinstance(environment, dict):
            expected = json.dumps([{"uri": summary_uri, "kind": "file"}])
            if environment.get("NPA_EXECUTION_OUTPUTS") != expected:
                raise ValueError("confidential output binding changed during preflight")
            environment.pop("NPA_EXECUTION_OUTPUTS")
    allowed = tuple(value for value in allowed_rendered_values if value)
    if any(value != "${NPA_SRC_S3_URI}" for value in allowed):
        raise ValueError("confidential source binding changed during preflight")
    observed: list[str] = []
    for document in documents:
        environment = document.get("envs")
        if not isinstance(environment, dict):
            continue
        source_uri = environment.get("NPA_SRC_S3_URI")
        if source_uri in allowed:
            observed.append(source_uri)
    rendered_with_source = yaml.safe_dump_all(documents, sort_keys=False)
    if sorted(observed) != sorted(allowed) or any(
        rendered_with_source.count(value) != 1 for value in allowed
    ):
        raise ValueError("confidential source binding changed during preflight")
    for document in documents:
        environment = document.get("envs")
        if not isinstance(environment, dict):
            continue
        if environment.get("NPA_SRC_S3_URI") in allowed:
            # SkyPilot receives this value only through its existing secret
            # transport.  Never serialize the private source coordinate into
            # the task document that becomes scheduler state.
            environment.pop("NPA_SRC_S3_URI")
    rendered = yaml.safe_dump_all(documents, sort_keys=False)
    if any(private and private in rendered for private in redactions):
        raise ValueError("confidential Kubernetes value reached prepared task YAML")


def _preflight_confidential_robotwin_inner(
    documents: Sequence[dict[str, Any]],
    *,
    authorization: Any,
    environment: Mapping[str, str],
    bound_environment: Mapping[str, str],
    global_config: Mapping[str, Any],
) -> dict[str, str]:
    """Recheck the trusted inner boundary without owner-host NPA state.

    The outer client has already verified project, cluster ownership, exact
    storage access, and the one authorized destination before it creates the
    CPU launcher.  Those host-local identity records are deliberately not
    transported.  The inner bridge therefore rechecks only facts that remain
    live and portable: the exact task/output, the transported credential pair,
    the validated kube context, and schedulability of its sole GPU request.
    """

    from npa.execution_preflight import (
        ExecutionPreflightError,
        skypilot_output_destinations,
    )
    from npa.orchestration.npa_workflow.submit_credentials import (
        STORAGE_ENDPOINT_ENV_NAMES,
    )
    from npa.orchestration.skypilot.k8s_gpu_catalog import (
        discover_kubernetes_gpu_inventory,
        preflight_kubernetes_gpu_gang,
    )
    from npa.orchestration.skypilot.resource_quantities import (
        kubernetes_gpu_quantities,
    )

    if len(documents) != 2 or not isinstance(documents[1], dict):
        raise ExecutionPreflightError(
            "worker_environment", "RoboTwin inner task shape changed"
        )
    task = documents[1]
    resources = task.get("resources")
    task_environment = task.get("envs")
    if not isinstance(resources, dict) or not isinstance(task_environment, dict):
        raise ExecutionPreflightError(
            "worker_environment", "RoboTwin inner task is incomplete"
        )
    expected_context = authorization.kubernetes_context
    allowed_contexts = (global_config.get("kubernetes") or {}).get(
        "allowed_contexts"
    ) or []
    if list(allowed_contexts) != [expected_context]:
        raise ExecutionPreflightError(
            "cluster_owner", "RoboTwin inner Kubernetes context is not singular"
        )
    destinations = skypilot_output_destinations([task])
    if destinations != {authorization.summary_uri: "file"}:
        raise ExecutionPreflightError(
            "storage_target", "RoboTwin inner output binding changed"
        )
    access = str(environment.get("AWS_ACCESS_KEY_ID") or "")
    secret = str(environment.get("AWS_SECRET_ACCESS_KEY") or "")
    session_token = str(environment.get("AWS_SESSION_TOKEN") or "")
    endpoint = str(environment.get("AWS_ENDPOINT_URL") or "")
    if (
        not access
        or not secret
        or session_token != str(bound_environment.get("AWS_SESSION_TOKEN") or "")
        or environment.get("AWS_SECURITY_TOKEN")
        or task_environment.get("AWS_ENDPOINT_URL") != "${AWS_ENDPOINT_URL}"
        or task_environment.get("NEBIUS_S3_ENDPOINT") != "${NEBIUS_S3_ENDPOINT}"
        or any(
            environment.get(name) not in {None, "", endpoint}
            for name in STORAGE_ENDPOINT_ENV_NAMES
        )
    ):
        raise ExecutionPreflightError(
            "credentials", "RoboTwin inner storage principal changed"
        )
    accelerator = str(resources.get("accelerators") or "")
    if accelerator != "RTXPRO-6000-BLACKWELL-SERVER-EDITION:1":
        raise ExecutionPreflightError(
            "gpu", "RoboTwin inner accelerator contract changed"
        )
    cpus, memory = kubernetes_gpu_quantities(resources, accelerator=accelerator)
    global_kubernetes = global_config.get("kubernetes") or {}
    allowed_nodes = global_kubernetes.get("allowed_nodes") or ()
    if not isinstance(allowed_nodes, (tuple, list)):
        raise ExecutionPreflightError(
            "gpu", "RoboTwin allowed-node configuration is invalid"
        )

    def run_kubectl_current_context(
        argv: list[str], **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        # GPU discovery needs only the selected kubeconfig and ordinary process
        # runtime settings.  In particular, never give kubectl workload-output
        # credentials or the confidential source coordinate.
        kwargs["env"] = {
            name: value
            for name, value in environment.items()
            if name
            in {
                "HOME",
                "KUBECONFIG",
                "LANG",
                "LC_ALL",
                "PATH",
                "SSL_CERT_DIR",
                "SSL_CERT_FILE",
                "TMPDIR",
            }
        }
        return subprocess.run(argv, **kwargs)

    preflight_kubernetes_gpu_gang(
        discover_kubernetes_gpu_inventory(
            context="", runner=run_kubectl_current_context
        ),
        accelerator=accelerator,
        node_count=1,
        cpus=cpus,
        memory=memory,
        allowed_nodes=allowed_nodes,
        pod_spec=(
            ((resources.get("kubernetes") or {}).get("pod_config") or {}).get("spec")
            or {}
        ),
    )
    resources["region"] = expected_context
    injected = {
        "AWS_ACCESS_KEY_ID": access,
        "AWS_SECRET_ACCESS_KEY": secret,
        **dict.fromkeys(STORAGE_ENDPOINT_ENV_NAMES, endpoint),
    }
    if session_token:
        injected["AWS_SESSION_TOKEN"] = session_token
    task_environment.update({name: value for name, value in injected.items() if value})
    return {name: value for name, value in injected.items() if value}


class _CurrentKubeconfigApiProbe:
    """Probe readiness through the validated KUBECONFIG current context."""

    def __init__(
        self,
        *,
        env: Mapping[str, str],
        redactions: Sequence[str],
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        clock: Callable[[], float] = time.monotonic,
        kubectl: str | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self.env = dict(env)
        self.redactions = tuple(redactions)
        self.runner = runner
        self.clock = clock
        self.kubectl = kubectl or shutil.which("kubectl") or ""
        self.timeout_seconds = timeout_seconds

    def __call__(self) -> ProbeObservation:
        now = self.clock()
        if not self.kubectl:
            return ProbeObservation(
                EvidenceState.TERMINAL,
                FailureCategory.CONFIG,
                monotonic_at=now,
                message="kubectl is required to verify Kubernetes API stability",
            )
        argv = [self.kubectl, "get", "--raw=/readyz"]
        try:
            result = self.runner(
                argv,
                env=self.env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout_seconds,
                check=False,
            )
        except (KeyboardInterrupt, InterruptedError):
            raise
        except BaseException as exc:
            state, category = classify_failure(phase="readiness", exception=exc)
            return ProbeObservation(
                state,
                category,
                monotonic_at=now,
                message=_redact_private_text(exc, self.redactions),
            )
        stdout = _redact_private_text(result.stdout, self.redactions)
        stderr = _redact_private_text(result.stderr, self.redactions)
        evidence = CommandEvidence(tuple(argv), result.returncode, stdout, stderr)
        if result.returncode == 0 and str(
            result.stdout or ""
        ).strip().lower().startswith("ok"):
            return ProbeObservation(
                EvidenceState.READY,
                FailureCategory.NONE,
                monotonic_at=now,
                message="Kubernetes API /readyz succeeded",
                evidence=evidence,
            )
        state, category = classify_failure(
            phase="readiness", stdout=result.stdout, stderr=result.stderr
        )
        return ProbeObservation(
            state,
            category,
            monotonic_at=now,
            message="Kubernetes API /readyz did not provide ready evidence",
            evidence=evidence,
        )


def _validate_gymnasium_submission_input(yaml_path, config_path, secret_envs):
    """Validate selected configuration/secret names before submission side effects."""
    from npa.execution_preflight import (
        ExecutionPreflightError,
        validate_gymnasium_task_configuration,
    )

    _, documents = _load_yaml_documents(yaml_path)
    try:
        if not validate_gymnasium_task_configuration(
            documents, secret_envs=secret_envs or ()
        ):
            return
        if config_path is not None and not Path(config_path).is_file():
            raise ExecutionPreflightError(
                "gymnasium_credential_isolation",
                "explicit SkyPilot configuration is unavailable",
            )
        validate_gymnasium_task_configuration(
            documents,
            global_config=_load_base_config(config_path),
            secret_envs=secret_envs or (),
        )
    except ExecutionPreflightError as exc:
        raise SkyPilotSubmitError(str(exc), launch_attempted=False) from exc


def submit_workflow(
    yaml_path: Path,
    run_id: str,
    *,
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    controller_backend: ControllerBackend = DEFAULT_CONTROLLER_BACKEND,
    infra: str = "",
    secret_envs: Sequence[str] | None = None,
    require_controller_up: bool = False,
    extra_env: Mapping[str, str] | None = None,
    timeout: int = 1800,
    controller_preflight_timeout: int = 300,
    controller_preflight_interval: float = 15.0,
    stream_output: bool = True,
    echo: Callable[[str], None] | None = None,
    logical_launch_id: str = "",
    transaction_recorder: Callable[[dict[str, Any]], None] | None = None,
    stability_policy: StabilityPolicy = StabilityPolicy(),
    recovery_policy: RecoveryPolicy = RecoveryPolicy(),
    stability_probe: Callable[[], Any] | None = None,
    transaction_clock: Callable[[], float] = time.monotonic,
    transaction_sleeper: Callable[[float], None] = time.sleep,
    transaction_random: Callable[[], float] | None = None,
    launch_lock_root: Path | None = None,
    project: str = "",
    execution_target: Any | None = None,
    execution_preflight_report: Mapping[str, Any] | None = None,
    robotwin_submit_context: Any | None = None,
    on_launch_ready: Callable[[_SubmissionCleanup], None] | None = None,
) -> WorkflowResult:
    """Submit a SkyPilot YAML through NPA's controller convention.

    ``on_launch_ready`` optionally receives an in-memory cleanup handle after
    authorization and immediately before a launch attempt (or verified adoption).
    It must not persist its private environment or grant name-only deletion.
    """

    yaml_path = Path(yaml_path)
    robotwin_authorization = None
    robotwin_documents: list[dict[str, Any]] | None = None
    if robotwin_submit_context is not None:
        from npa.orchestration.npa_workflow.robotwin_preflight import (
            RobotwinSubmitContext,
            validate_confidential_submit_bridge,
        )

        try:
            _, robotwin_documents = _load_yaml_documents(yaml_path)
            robotwin_authorization = validate_confidential_submit_bridge(
                robotwin_submit_context,
                documents=robotwin_documents,
                infra=infra,
                config_path=config_path,
                secret_envs=secret_envs or (),
                extra_env=extra_env or {},
                execution_target=execution_target,
                execution_report=execution_preflight_report,
            )
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            typed_context = (
                robotwin_submit_context
                if isinstance(robotwin_submit_context, RobotwinSubmitContext)
                else None
            )
            authorization = getattr(typed_context, "authorization", None)
            authorization_redactions = getattr(authorization, "redactions", ())
            transport_value = getattr(typed_context, "transport_value", "")
            private_values = getattr(typed_context, "private_values", ())
            if not isinstance(authorization_redactions, (tuple, list)):
                authorization_redactions = ()
            if not isinstance(private_values, (tuple, list)):
                private_values = ()
            redactions = tuple(
                dict.fromkeys(
                    item
                    for item in (
                        *authorization_redactions,
                        transport_value,
                        *private_values,
                    )
                    if isinstance(item, str) and item
                )
            )
            _raise_sanitized_submit_error(_redact_private_text(exc, redactions))
    submission_dir: Path | None = None
    owned_submission_dir: Path | None = None
    prepared_yaml: Path | None = None
    streamer: _LaunchStreamer | None = None
    bound_libero_job_id = ""
    unverified_libero_job_id = ""
    unverified_libero_job_ids: tuple[str, ...] = ()
    libero_binding_error = ""
    libero_launch_succeeded = False
    launch_started_at: float | None = None
    last_transaction_payload: dict[str, Any] = {}
    private_redactions: tuple[str, ...] = ()
    cleanup_state: _SubmissionCleanup | None = None
    if robotwin_authorization is not None:
        private_redactions = tuple(
            dict.fromkeys(
                (
                    *robotwin_authorization.redactions,
                    robotwin_submit_context.transport_value,
                    *robotwin_submit_context.private_values,
                )
            )
        )
    try:
        _validate_gymnasium_submission_input(yaml_path, config_path, secret_envs)
        if robotwin_authorization is None:
            prepared = _prepare_workflow_submission(
                yaml_path,
                run_id,
                isolated_config_dir=isolated_config_dir,
                config_path=config_path,
                sky_bin=sky_bin,
                controller_backend=controller_backend,
                infra=infra,
                extra_env=extra_env,
                project=project,
                execution_target=execution_target,
            )
            runtime_config = prepared.runtime_config
            docs, env = prepared.docs, prepared.env
            submission_dir, prepared_yaml = prepared.submission_dir, prepared.yaml_path
            generated_config_path = prepared.config_path
            sky_executable = prepared.sky_executable
            global_config = prepared.global_config
            control_env = prepared.control_env
            owned_submission_dir = (
                submission_dir if runtime_config.isolated_config_dir is None else None
            )
        else:
            runtime_config = resolve_config(
                sky_bin=sky_bin,
                global_config_path=config_path,
                isolated_config_dir=isolated_config_dir,
            )
            docs = robotwin_documents or _load_yaml_documents(yaml_path)[1]
            if not docs:
                raise ValueError("SkyPilot YAML is empty")
            submission_dir = _submission_dir(run_id, runtime_config.isolated_config_dir)
            if robotwin_authorization is not None:
                submission_dir = Path(
                    tempfile.mkdtemp(prefix="confidential-", dir=submission_dir)
                )
                _chmod_owner_only(submission_dir, is_dir=True)
                owned_submission_dir = submission_dir
            elif runtime_config.isolated_config_dir is None:
                owned_submission_dir = submission_dir
            prepared_yaml = submission_dir / "workflow.yaml"
            if robotwin_authorization is None:
                shutil.copy2(yaml_path, prepared_yaml)
                # The task YAML can carry registry/docker auth + S3 creds; keep it owner-only.
                _chmod_owner_only(prepared_yaml)
            sky_executable = str(ensure_skypilot_version(runtime_config.sky_bin))
            controller_context = _controller_region_from_infra(
                infra, controller_backend
            )
            base_config = (
                _load_validated_robotwin_config(
                    robotwin_authorization.skypilot_config_bytes
                )
                if robotwin_authorization is not None
                else _load_base_config(runtime_config.global_config_path)
            )
            global_config = _controller_config_for_execution(
                base_config,
                controller_backend=controller_backend,
                infra=infra,
            )
            if controller_context:
                # ``--infra k8s/<context>`` is an exact target, not merely a
                # controller placement hint.  A pre-existing SkyPilot config may
                # carry an allowlist from an older cluster; leaving it intact makes
                # ``sky jobs launch`` reject the requested context even when the
                # selected kubeconfig contains it.  Bind the generated, owner-only
                # per-submit config to the same immutable context used by the task
                # and controller.  Preserve all other Kubernetes settings (notably
                # pod_config / registry pull secrets).
                kubernetes = global_config.setdefault("kubernetes", {})
                if not isinstance(kubernetes, dict):
                    raise ValueError(
                        "SkyPilot global config kubernetes section must be a mapping"
                    )
                kubernetes["allowed_contexts"] = [controller_context]
            generated_config_path = submission_dir / "skypilot-config.yaml"
            generated_config_path.write_text(
                yaml.safe_dump(global_config, sort_keys=False), encoding="utf-8"
            )
            _chmod_owner_only(generated_config_path)
            environment = None
            if robotwin_authorization is not None:
                from npa.orchestration.npa_workflow.robotwin_preflight import (
                    CONTEXT_ENV_NAMES,
                )

                kubeconfig_path = submission_dir / "kubeconfig.yaml"
                _write_owner_bytes(
                    kubeconfig_path, robotwin_authorization.kubeconfig_bytes
                )
                environment = {
                    name: value for name, value in (extra_env or {}).items() if value
                }
                if robotwin_submit_context.layer == "inner":
                    # Host process execution settings are not launch secrets or
                    # authorization fields. Restore only this fixed baseline
                    # after the exact value-only submit bridge has validated.
                    environment.update(
                        {
                            name: os.environ[name]
                            for name in ("HOME", "PATH", "LANG", "LC_ALL")
                            if os.environ.get(name)
                        }
                    )
                for name, value in tuple(environment.items()):
                    if any(
                        private and private in value
                        for private in robotwin_authorization.redactions
                    ):
                        environment.pop(name, None)
                for name in CONTEXT_ENV_NAMES:
                    environment.pop(name, None)
                environment["KUBECONFIG"] = str(kubeconfig_path)
            if environment is None:
                env = sky_environment(runtime_config.isolated_config_dir)
            else:
                env = sky_environment(
                    runtime_config.isolated_config_dir, environment=environment
                )
            for key, value in (extra_env or {}).items():
                if value or key in {"NPA_S3_BUCKET", "NPA_S3_PREFIX"}:
                    env[key] = value
            if robotwin_authorization is not None:
                env["KUBECONFIG"] = str(kubeconfig_path)
            env["SKYPILOT_GLOBAL_CONFIG"] = str(generated_config_path)
            if (
                robotwin_submit_context is not None
                and robotwin_submit_context.layer == "outer"
            ):
                env["NPA_SRC_S3_URI"] = dict(
                    robotwin_submit_context.private_environment
                )["NPA_SRC_S3_URI"]
            control_env = env
            if robotwin_authorization is not None:
                from npa.orchestration.npa_workflow.robotwin_preflight import (
                    CONTEXT_ENV_NAMES,
                )

                control_env = dict(env)
                for name in (
                    *CONTEXT_ENV_NAMES,
                    "NPA_BYOF_ROBOTWIN_IMAGE_SCAN_ARCHIVES",
                    "NPA_BYOF_ROBOTWIN_IMAGE_SCAN_SHA256",
                    "NPA_BYOF_ROBOTWIN_RESERVATION_EVIDENCE_SHA256",
                    "NPA_SRC_S3_URI",
                    "NPA_E2E_NPA_SRC_S3_URI",
                ):
                    control_env.pop(name, None)
                control_env["KUBECONFIG"] = env["KUBECONFIG"]

            if (
                robotwin_submit_context is not None
                and robotwin_submit_context.layer == "inner"
            ):
                inner_environment = docs[1].setdefault("envs", {})
                for name in ("AWS_ENDPOINT_URL", "NEBIUS_S3_ENDPOINT"):
                    if inner_environment.get(name) != f"${{{name}}}" or not env.get(
                        name
                    ):
                        raise SkyPilotSubmitError(
                            "RoboTwin confidential storage endpoint is unavailable"
                        )
                inner_environment["NPA_EXECUTION_OUTPUTS"] = json.dumps(
                    [{"uri": robotwin_authorization.summary_uri, "kind": "file"}]
                )

            # Both direct SDK callers and the CLI cross this gate. Resolve the
            # actual rendered task environment before controller/job side effects.
            from npa.execution_preflight import ExecutionPreflightError

            try:
                if (
                    robotwin_submit_context is not None
                    and robotwin_submit_context.layer == "inner"
                ):
                    _target = None
                    _target_report = None
                    injected = _preflight_confidential_robotwin_inner(
                        docs,
                        authorization=robotwin_authorization,
                        environment=control_env,
                        bound_environment=dict(
                            robotwin_submit_context.private_environment
                        ),
                        global_config=global_config,
                    )
                else:
                    _target, _target_report, injected = _execution_preflight(
                        docs,
                        project=project,
                        infra=infra,
                        extra_env=control_env,
                        target=execution_target,
                        global_config=global_config,
                        sky_bin=sky_executable,
                        cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
                    )
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                if robotwin_authorization is not None:
                    _raise_sanitized_submit_error(
                        _redact_private_text(str(exc), private_redactions)
                    )
                if isinstance(exc, (ExecutionPreflightError, ValueError)):
                    raise SkyPilotSubmitError(str(exc)) from exc
                raise
            env.update(injected)
            _remove_inline_storage_credentials(docs)
            if _target is not None:
                env["NPA_SKYPILOT_PROJECT"] = _target.project
            if robotwin_authorization is not None:
                control_env = dict(control_env)
                for name in secret_envs or ():
                    control_env.pop(name, None)
                _strip_confidential_task_context(
                    docs,
                    robotwin_authorization.kubernetes_context,
                    private_redactions,
                    summary_uri=(
                        robotwin_authorization.summary_uri
                        if robotwin_submit_context.layer == "inner"
                        else ""
                    ),
                    secret_placeholders=(
                        {
                            name: f"${{{name}}}"
                            for name in (
                                "AWS_ENDPOINT_URL",
                                "NEBIUS_S3_ENDPOINT",
                                "AWS_SESSION_TOKEN",
                            )
                            if injected.get(name)
                        }
                        if robotwin_submit_context.layer == "inner"
                        else None
                    ),
                    allowed_rendered_values=("${NPA_SRC_S3_URI}",)
                    if robotwin_submit_context.layer == "outer"
                    and any(
                        isinstance(document.get("envs"), dict)
                        and document["envs"].get("NPA_SRC_S3_URI")
                        == "${NPA_SRC_S3_URI}"
                        for document in docs
                    )
                    else (),
                )
                if robotwin_submit_context.layer == "inner":
                    from npa.orchestration.npa_workflow.skypilot_render import (
                        normalize_task_config,
                    )

                    # The exact source profile and GPU preflight use NPA resource
                    # fields; the native SDK accepts pod settings in task config.
                    task = docs[1]
                    task["config"] = normalize_task_config(task["resources"])
                    task["resources"].pop("kubernetes")
            # Native preflight pins the exact project/region in this per-submit
            # configuration; persist the verified version before any controller.
            generated_config_path.write_text(
                yaml.safe_dump(global_config, sort_keys=False), encoding="utf-8"
            )
            _chmod_owner_only(generated_config_path)
            prepared_yaml.write_text(
                yaml.safe_dump_all(docs, sort_keys=False), encoding="utf-8"
            )
            _chmod_owner_only(prepared_yaml)
        from npa.execution_preflight import LIBERO_SKYPILOT_SECRET_ENV_NAMES

        libero_submission = (
            prepared.libero_submission if robotwin_authorization is None else False
        )
        workflow_identity = _private_file_identity(prepared_yaml)
        config_identity = _private_file_identity(generated_config_path)
        cmd = [
            sky_executable,
            "jobs",
            "launch",
            "--name",
            run_id,
            # Wait for the API launch result so failed prechecks surface as
            # errors. --async acknowledges only the request, before a managed
            # job exists; --detach-run still leaves the workload asynchronous.
            "--detach-run",
            "--yes",
            str(prepared_yaml),
        ]
        if infra and robotwin_authorization is None:
            cmd[-1:-1] = ["--infra", infra]
        selected_secret_envs = list(secret_envs or ())
        if robotwin_authorization is None:
            selected_secret_envs.extend(
                name for name in _STORAGE_CREDENTIAL_ENV_NAMES if env.get(name)
            )
        from npa.workflows.byof.libero_customer import (
            selected as customer_selected,
            SECRET_NAMES,
        )

        customer_run = libero_submission and customer_selected(docs)
        if customer_run and any(
            name not in SECRET_NAMES for name in selected_secret_envs
        ):
            raise SkyPilotSubmitError(
                "customer-run profile cannot forward additional secrets",
                launch_attempted=False,
            )
        if libero_submission:
            # This is mandatory even for direct SDK callers.  The preflight has
            # removed these values from prepared YAML, so omitting ``--secret``
            # must never silently launch a credentialless or inline-secret task.
            selected_secret_envs.extend(
                SECRET_NAMES if customer_run else LIBERO_SKYPILOT_SECRET_ENV_NAMES
            )
        for secret_name in dict.fromkeys(selected_secret_envs):
            if env.get(secret_name):
                cmd[-1:-1] = ["--secret", secret_name]
        stable_cwd = _stable_sky_cwd(runtime_config.isolated_config_dir)
        api_daemon_health = _ensure_local_api_daemon_cwd_locked(
            sky_executable,
            env=control_env,
            cwd=stable_cwd,
            runtime_dir=runtime_config.isolated_config_dir or Path(stable_cwd),
        )
        selected_context = (
            ""
            if robotwin_authorization is not None
            else _selected_kube_context(
                infra,
                env=env,
                controller_backend=controller_backend,
            )
        )
        controller_health = _wait_for_healthy_jobs_controller(
            sky_executable,
            env=control_env,
            timeout=controller_preflight_timeout,
            interval=controller_preflight_interval,
            require_existing=require_controller_up,
            cwd=stable_cwd,
            execution_probe=(
                (
                    lambda controller_name: _probe_kubernetes_controller_cwd(
                        controller_name,
                        context=selected_context,
                        env=control_env,
                        use_current_context=robotwin_authorization is not None,
                        redactions=private_redactions,
                    )
                )
                if controller_backend == "kubernetes"
                else None
            ),
            redactions=private_redactions,
        )
        streamer = (
            _LaunchStreamer(
                echo or _default_launch_echo,
                optional_nebius_profile=_nebius_profile_is_optional(
                    docs,
                    controller_backend=controller_backend,
                    infra=infra,
                ),
            )
            if stream_output and robotwin_authorization is None
            else None
        )
        readiness_probe = stability_probe
        if readiness_probe is None and controller_backend == "kubernetes":
            readiness_probe = (
                _CurrentKubeconfigApiProbe(
                    env=control_env,
                    redactions=private_redactions,
                    clock=transaction_clock,
                )
                if robotwin_authorization is not None
                else KubectlApiProbe(
                    env=env,
                    context=selected_context,
                    clock=transaction_clock,
                )
            )

        def _readiness():
            if controller_backend != "kubernetes":
                from npa.orchestration.skypilot.launch_transaction import (
                    StabilityResult,
                )

                return StabilityResult(EvidenceState.READY, FailureCategory.NONE)
            assert readiness_probe is not None
            return wait_for_api_stability(
                readiness_probe,
                policy=stability_policy,
                clock=transaction_clock,
                sleeper=transaction_sleeper,
                progress=echo or _default_launch_echo,
            )

        # A verified absent controller proves that this isolated SkyPilot scope
        # cannot contain a live managed job. Do not issue the initial queue
        # query in that state: SkyPilot can create an empty INIT controller
        # record for that query, then reject the launch that should create its
        # first pod. Later reconciliations still query the exact job name.
        initial_controller_absent = (
            getattr(controller_health, "state", None) is ControllerState.ABSENT
        )
        # Native request/result cleanup is an explicit confidential RoboTwin
        # contract.  A generic caller may still provide the historical callback
        # parameter, but that callback must never select the native bridge.
        if on_launch_ready is not None and robotwin_authorization is not None:
            cleanup_state = _SubmissionCleanup(
                run_id,
                dict(control_env),
                sky_executable,
                stable_cwd,
                float(timeout),
                generated_config_path,
                private_redactions,
            )

        def _enable_cleanup() -> None:
            if cleanup_state is not None and not cleanup_state.active:
                cleanup_state.active = True
                assert on_launch_ready is not None
                on_launch_ready(cleanup_state)

        def _reconcile() -> ReconciliationEvidence:
            nonlocal bound_libero_job_id
            nonlocal unverified_libero_job_id, unverified_libero_job_ids
            nonlocal libero_binding_error
            nonlocal initial_controller_absent
            if robotwin_authorization is not None:
                from npa.orchestration.npa_workflow.robotwin_preflight import (
                    require_customer_authorization_fresh,
                )

                require_customer_authorization_fresh(robotwin_authorization)
            if initial_controller_absent:
                initial_controller_absent = False
                return ReconciliationEvidence(ReconciliationState.ABSENT)
            if cleanup_state is not None and cleanup_state.native_result is not None:
                return cleanup_state._lookup()
            expected_profile_sha256 = ""
            expected_job_id = ""
            binding_error = ""
            owner_ledger_binding = False
            persisted_candidate_binding = False
            if libero_submission:
                from npa.execution_preflight import libero_executable_profile_sha256

                expected_profile_sha256 = libero_executable_profile_sha256(docs)
                if libero_launch_succeeded and not (
                    bound_libero_job_id
                    or unverified_libero_job_id
                    or unverified_libero_job_ids
                ):
                    return ReconciliationEvidence(
                        ReconciliationState.UNAVAILABLE,
                        error=libero_binding_error
                        or (
                            "LIBERO launch succeeded without an exact immutable "
                            "ID/name/profile binding; preserving indeterminate state "
                            "and refusing retry"
                        ),
                    )
                if libero_binding_error and not (
                    bound_libero_job_id or unverified_libero_job_id
                ):
                    return ReconciliationEvidence(
                        ReconciliationState.UNAVAILABLE,
                        error=libero_binding_error,
                    )
                if bound_libero_job_id or unverified_libero_job_id:
                    expected_job_id = bound_libero_job_id or unverified_libero_job_id
                    binding_error = (
                        libero_binding_error if unverified_libero_job_id else ""
                    )
                    # A launch-output candidate is not a durable owner binding.
                    # It must still pass the provider's exact ID/name/profile
                    # observation before reconciliation can adopt it.
                    owner_ledger_binding = False
                else:
                    (
                        expected_job_id,
                        binding_error,
                        owner_ledger_binding,
                        persisted_candidate_binding,
                    ) = _load_libero_owner_binding_details(
                        project=project,
                        run_id=run_id,
                        expected_profile_sha256=expected_profile_sha256,
                    )
                if binding_error and not expected_job_id:
                    return ReconciliationEvidence(
                        ReconciliationState.UNAVAILABLE,
                        error=binding_error,
                    )
            evidence = _reconcile_managed_job_env(
                run_id,
                env=control_env,
                sky_executable=sky_executable,
                cwd=stable_cwd,
                redactions=private_redactions,
                expected_profile_sha256=(
                    expected_profile_sha256 if expected_job_id else ""
                ),
                expected_job_id=expected_job_id,
                require_owner_binding=libero_submission,
                owner_ledger_binding=owner_ledger_binding,
                allow_omitted_profile=(
                    (bool(bound_libero_job_id) or persisted_candidate_binding)
                    and not owner_ledger_binding
                ),
                launch_started_at=(launch_started_at if binding_error else None),
            )
            preserved = _preserve_unverified_libero_candidate(
                evidence,
                expected_job_id=expected_job_id,
                binding_error=binding_error,
                binding_verified=(
                    bool(binding_error)
                    and not owner_ledger_binding
                    and evidence.state is ReconciliationState.FOUND
                ),
            )
            if (
                libero_submission
                and binding_error
                and preserved.state is ReconciliationState.FOUND
                and preserved.job_id
            ):
                # Promotion is one local state transition: only the same exact
                # ID/name/profile observation may clear the candidate/error and
                # become the durable verified owner binding.
                bound_libero_job_id = preserved.job_id
                unverified_libero_job_id = ""
                unverified_libero_job_ids = ()
                libero_binding_error = ""
            return preserved

        def _launch() -> tuple[
            subprocess.CompletedProcess[str], list[SkyPilotDiagnosis]
        ]:
            nonlocal initial_controller_absent
            initial_controller_absent = False
            nonlocal launch_started_at
            if robotwin_authorization is not None:
                from npa.orchestration.npa_workflow.robotwin_preflight import (
                    require_customer_authorization_fresh,
                )

                require_customer_authorization_fresh(robotwin_authorization)
            _enable_cleanup()
            if cleanup_state is not None:
                return _launch_with_native_cleanup(
                    cleanup_state,
                    yaml_path=prepared_yaml,
                    run_id=run_id,
                    isolated_dir=runtime_config.isolated_config_dir,
                    controller=controller_health.name,
                    context=selected_context,
                    sky_executable=sky_executable,
                    secret_envs=secret_envs,
                    environment=env,
                    timeout=timeout,
                    cwd=stable_cwd,
                    log_dir=submission_dir,
                    controller_backend=controller_backend,
                    controller_absent=(
                        controller_health.state is ControllerState.ABSENT
                    ),
                    robotwin_image_sha256=(
                        hashlib.sha256(
                            robotwin_authorization.bootstrap_image.encode()
                        ).hexdigest()
                        if robotwin_submit_context.layer == "inner"
                        else ""
                    ),
                )
            try:
                if (
                    _private_file_identity(prepared_yaml) != workflow_identity
                    or _private_file_identity(generated_config_path) != config_identity
                ):
                    raise _SkyPilotLaunchCommandError(
                        "validated SkyPilot submission artifacts changed before launch"
                    )
                launch_started_at = time.time()
                launch_result, diagnoses = _run_launch(
                    cmd,
                    env=env,
                    cwd=stable_cwd,
                    timeout=timeout,
                    log_dir=submission_dir,
                    streamer=streamer,
                    redactions=private_redactions,
                )
            except subprocess.TimeoutExpired as exc:
                message = f"sky jobs launch timed out after {timeout}s"
                for diagnosis in streamer.diagnoses if streamer is not None else ():
                    message = f"{message}\n{diagnosis.render()}"
                raise _SkyPilotLaunchCommandError(message) from exc
            if launch_result.returncode != 0:
                raise _SkyPilotLaunchCommandError(
                    _format_submit_error(cmd, launch_result, streamed=diagnoses),
                    launch_result,
                )
            if libero_submission:
                nonlocal bound_libero_job_id, libero_launch_succeeded
                nonlocal libero_binding_error, unverified_libero_job_id
                nonlocal unverified_libero_job_ids
                libero_launch_succeeded = True
                parsed_job_id = _parse_job_id(
                    "\n".join(
                        part
                        for part in (launch_result.stdout, launch_result.stderr)
                        if part
                    )
                )
                from npa.execution_preflight import libero_executable_profile_sha256

                binding_deadline = (
                    transaction_clock() + recovery_policy.deadline_seconds
                )
                binding_sequence = 0
                while True:
                    (
                        verified_job_id,
                        plausible_job_ids,
                        launch_binding_error,
                    ) = _libero_launch_binding_candidates(
                        parsed_job_id,
                        run_id,
                        env=env,
                        sky_executable=sky_executable,
                        cwd=stable_cwd,
                        expected_profile_sha256=libero_executable_profile_sha256(docs),
                        launch_started_at=launch_started_at,
                    )
                    if verified_job_id:
                        bound_libero_job_id = verified_job_id
                        unverified_libero_job_id = ""
                        unverified_libero_job_ids = ()
                        libero_binding_error = ""
                    else:
                        unverified_libero_job_ids = plausible_job_ids
                        unverified_libero_job_id = (
                            parsed_job_id if parsed_job_id.isdigit() else ""
                        )
                        libero_binding_error = launch_binding_error
                        if unverified_libero_job_id:
                            # Keep the historical scalar for compatibility while
                            # also retaining every plausible immutable candidate.
                            unverified_libero_job_ids = tuple(
                                dict.fromkeys(
                                    (unverified_libero_job_id, *plausible_job_ids)
                                )
                            )
                    # Journal the actual immutable candidate before waiting. SkyPilot
                    # leaves submitted_at unset while the controller queues this ID.
                    _record_with_controller(last_transaction_payload)
                    if launch_binding_error != LIBERO_PENDING_SUBMISSION_TIME:
                        break
                    remaining = binding_deadline - transaction_clock()
                    if remaining <= 0:
                        break
                    binding_sequence += 1
                    transaction_sleeper(
                        min(
                            remaining,
                            recovery_policy.delay(
                                binding_sequence, random_value=random_source()
                            ),
                        )
                    )
                if not verified_job_id and not libero_binding_error:
                    # Defensive fallback for a malformed resolver result.
                    unverified_libero_job_id = parsed_job_id
                    libero_binding_error = (
                        "LIBERO launch returned success without an exact immutable "
                        "ID/name/profile binding; preserving indeterminate state "
                        "and refusing retry"
                    )
            return launch_result, diagnoses

        def _classify(exc: BaseException) -> tuple[EvidenceState, FailureCategory]:
            command_result = getattr(exc, "result", None)
            return classify_failure(
                phase="launch",
                stdout=str(getattr(command_result, "stdout", "") or ""),
                stderr=str(getattr(command_result, "stderr", "") or ""),
                exception=exc,
            )

        identity = logical_launch_id or logical_launch_identity(
            str(runtime_config.isolated_config_dir or "default"),
            selected_context,
            run_id,
            hashlib.sha256(prepared_yaml.read_bytes()).hexdigest(),
        )
        random_source = transaction_random
        if random_source is None:
            import random as _random

            random_source = _random.random

        def _record_with_controller(payload: dict[str, Any]) -> None:
            nonlocal last_transaction_payload
            last_transaction_payload = dict(payload)
            if transaction_recorder is None:
                return
            enriched = dict(payload)
            if libero_submission:
                from npa.execution_preflight import libero_executable_profile_sha256

                enriched["libero_profile_sha256"] = libero_executable_profile_sha256(
                    docs
                )
                if bound_libero_job_id:
                    enriched["libero_candidate_job_id"] = bound_libero_job_id
                if libero_launch_succeeded:
                    enriched["libero_launch_succeeded"] = True
                if unverified_libero_job_ids:
                    enriched["libero_unverified_candidate_job_ids"] = list(
                        unverified_libero_job_ids
                    )
                if unverified_libero_job_id:
                    enriched["libero_unverified_candidate_job_id"] = (
                        unverified_libero_job_id
                    )
                    enriched["libero_binding_error"] = libero_binding_error
                candidate_job_id = bound_libero_job_id or unverified_libero_job_id
                if candidate_job_id:
                    enriched["libero_owner_binding"] = _libero_owner_binding_payload(
                        run_id=run_id,
                        job_id=candidate_job_id,
                        profile_sha256=enriched["libero_profile_sha256"],
                        state=("candidate" if unverified_libero_job_id else "verified"),
                    )
                if libero_binding_error:
                    enriched["libero_binding_error"] = libero_binding_error
            enriched["controller"] = {
                **controller_health.to_dict(),
                "selected_context": selected_context,
                "local_api_daemon": api_daemon_health.to_dict(),
            }
            transaction_recorder(enriched)

        try:
            transaction = run_launch_transaction(
                logical_id=identity,
                readiness=_readiness,
                launch=_launch,
                reconcile=_reconcile,
                classify_launch_error=_classify,
                require_native_result=cleanup_state is not None,
                recovery_policy=recovery_policy,
                lock_root=launch_lock_root,
                clock=transaction_clock,
                sleeper=transaction_sleeper,
                random_source=random_source,
                record=_record_with_controller,
                progress=(
                    (
                        lambda line: (echo or _default_launch_echo)(
                            _redact_private_text(line, private_redactions)
                        )
                    )
                    if robotwin_authorization is not None
                    else echo or _default_launch_echo
                ),
            )
        except LaunchTransactionError as exc:
            if cleanup_state is not None:
                cleanup_state.job_id = ""
                cleanup_state.native_result = None
            exc.result.controller = {
                **controller_health.to_dict(),
                "selected_context": selected_context,
                "local_api_daemon": api_daemon_health.to_dict(),
            }
            if exc.result.state in {
                LaunchState.INDETERMINATE,
                LaunchState.TRANSIENT_API_FAILURE,
                LaunchState.INTERRUPTED,
            }:
                exc.result.operator_remedy = (
                    "Preserve the original private context; do not resubmit or adopt by name."
                    if cleanup_state is not None
                    else f"Re-run the identical submit arguments with `--resume-run {run_id}` "
                    "for this exact logical launch; do not choose a new run ID or cancel "
                    "by name."
                )
            message = str(exc)
            if exc.result.operator_remedy and exc.result.operator_remedy not in message:
                message = f"{message}\n{exc.result.operator_remedy}"
            raise SkyPilotSubmitError(message, transaction=exc.result) from exc
        transaction.controller = {
            **controller_health.to_dict(),
            "selected_context": selected_context,
            "local_api_daemon": api_daemon_health.to_dict(),
        }
        launch_pair = transaction.launch_result
        result = launch_pair[0] if isinstance(launch_pair, tuple) else None
        job_id = transaction.job_id
        if cleanup_state is not None:
            if robotwin_authorization is not None:
                from npa.orchestration.npa_workflow.robotwin_preflight import (
                    require_customer_authorization_fresh,
                )

                require_customer_authorization_fresh(robotwin_authorization)
            _enable_cleanup()
            if cleanup_state.job_id and cleanup_state.job_id != job_id:
                raise SkyPilotSubmitError(
                    "launch receipt and transaction identity differ"
                )
            if cleanup_state.native_result is not None:
                if (
                    cleanup_state.requested
                    or transaction.identity_source != "native_request_result"
                ):
                    raise SkyPilotSubmitError(
                        "native transaction interrupted or unverified; context retained"
                    )
                cleanup_state.native_verified = True
            cleanup_state.finish_submit(failed=False)
            if cleanup_state.requested:
                raise SkyPilotSubmitError(
                    "submission interrupted; exact-job cleanup requested",
                    transaction=transaction,
                )
        result_log_paths = {
            "submission_dir": str(submission_dir),
            "config": str(generated_config_path),
        }
        result_yaml_path = str(prepared_yaml)
        if (
            robotwin_submit_context is not None
            and robotwin_submit_context.layer == "outer"
        ):
            _cleanup_owned_submission_dir(owned_submission_dir)
            owned_submission_dir = None
            result_log_paths = {}
            result_yaml_path = ""
        launch_transaction = transaction.to_dict()
        if libero_submission:
            from npa.execution_preflight import libero_executable_profile_sha256

            launch_transaction["libero_profile_sha256"] = (
                libero_executable_profile_sha256(docs)
            )
            if bound_libero_job_id:
                # Keep the returned transaction self-validating on exact-run
                # resume: verified owner bindings must carry the same exact
                # queue candidate ID that the loader checks.
                launch_transaction["libero_candidate_job_id"] = bound_libero_job_id
            candidate_job_id = bound_libero_job_id or unverified_libero_job_id
            if libero_launch_succeeded:
                launch_transaction["libero_launch_succeeded"] = True
            if unverified_libero_job_ids:
                launch_transaction["libero_unverified_candidate_job_ids"] = list(
                    unverified_libero_job_ids
                )
            if candidate_job_id:
                launch_transaction["libero_owner_binding"] = (
                    _libero_owner_binding_payload(
                        run_id=run_id,
                        job_id=candidate_job_id,
                        profile_sha256=launch_transaction["libero_profile_sha256"],
                        state=("candidate" if unverified_libero_job_id else "verified"),
                    )
                )
            if unverified_libero_job_id:
                launch_transaction["libero_unverified_candidate_job_id"] = (
                    unverified_libero_job_id
                )
            if libero_binding_error:
                launch_transaction["libero_binding_error"] = libero_binding_error
        return WorkflowResult(
            # Preserve the public result contract; adoption is exposed through
            # launch_transaction.state and the human reconciliation message.
            status="SUBMITTED",
            job_id=job_id,
            log_paths=result_log_paths,
            returncode=result.returncode if result is not None else 0,
            stdout=result.stdout if result is not None else "",
            stderr=result.stderr if result is not None else "",
            submitted_yaml_path=result_yaml_path,
            launch_transaction=launch_transaction,
        )
    except SkyPilotSubmitError as exc:
        _finish_failed_submission(owned_submission_dir, cleanup_state)
        if robotwin_authorization is not None:
            _raise_sanitized_submit_error(
                _redact_private_text(str(exc), private_redactions),
                transaction=exc.transaction,
            )
        raise
    except (
        OSError,
        ValueError,
        yaml.YAMLError,
        SkyPilotConfigError,
        SkyPilotNotInstalledError,
        SkyPilotVersionError,
    ) as exc:
        _finish_failed_submission(owned_submission_dir, cleanup_state)
        message = f"SkyPilot workflow submission failed: {exc}"
        if robotwin_authorization is not None:
            message = _redact_private_text(message, private_redactions)
            _raise_sanitized_submit_error(message)
        raise SkyPilotSubmitError(
            message,
            launch_attempted=False if prepared_yaml is None else None,
        ) from exc
    except Exception as exc:
        _finish_failed_submission(owned_submission_dir, cleanup_state)
        if robotwin_authorization is not None:
            _raise_sanitized_submit_error(
                _redact_private_text(str(exc), private_redactions)
            )
        raise
    except BaseException:
        _finish_failed_submission(owned_submission_dir, cleanup_state)
        raise


def _run_killable_status_query(
    command: Sequence[str],
    *,
    environment: Mapping[str, str],
    cwd: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    """Run one queue query without allowing a forked child to strand a runtime.

    ``subprocess.run(..., timeout=...)`` kills only the direct ``sky`` process.
    Some provider/client failures leave a descendant holding the captured output
    pipe, which makes ``communicate`` wait forever after that kill.  The runtime
    must be able to record the failed observation and recover its exact managed
    job, so isolate this one status query in its own process group and terminate
    the entire group on its deadline.
    """

    process = subprocess.Popen(
        command,
        env=environment,
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            # The direct process is already gone; do not let an uncooperative
            # descendant hold the controller process forever.
            stdout = exc.output or ""
            stderr = exc.stderr or ""
        raise subprocess.TimeoutExpired(
            command,
            timeout,
            output=stdout,
            stderr=stderr,
        ) from exc
    return subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def workflow_status(
    job_id: str,
    *,
    expected_job_name: str = "",
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    controller_backend: ControllerBackend = DEFAULT_CONTROLLER_BACKEND,
    timeout: int = 300,
    environment: Mapping[str, str] | None = None,
    kill_process_group_on_timeout: bool = False,
) -> WorkflowResult:
    """Query a SkyPilot managed job status via `sky jobs queue`.

    Runtime callers opt into process-group cleanup because a controller must not
    remain blocked indefinitely if a provider CLI child keeps its output pipe
    open after its parent is killed.  The default preserves the lightweight
    direct-query contract used by existing callers.
    """

    del controller_backend
    runtime_config = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    cmd = [
        str(ensure_skypilot_version(runtime_config.sky_bin)),
        "jobs",
        "queue",
        "--all",
        "--output",
        "json",
    ]
    if runtime_config.global_config_path is not None:
        cmd[3:3] = ["--config", str(runtime_config.global_config_path)]
    status_environment = (
        sky_environment(runtime_config.isolated_config_dir)
        if environment is None
        else sky_environment(
            runtime_config.isolated_config_dir, environment=environment
        )
    )
    try:
        if kill_process_group_on_timeout:
            result = _run_killable_status_query(
                cmd,
                environment=status_environment,
                cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
                timeout=timeout,
            )
        else:
            result = subprocess.run(
                cmd,
                env=status_environment,
                cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=False,
            )
    except subprocess.TimeoutExpired:
        return WorkflowResult(
            status="UNKNOWN",
            job_id=job_id,
            returncode=124,
            error=f"managed-job status query exceeded {timeout}s",
        )
    if is_verified_empty_queue_result(result):
        return WorkflowResult(
            status="ABSENT",
            job_id=job_id,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    if result.returncode != 0:
        return WorkflowResult(
            status="UNKNOWN",
            job_id=job_id,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            error=result.stderr.strip() or result.stdout.strip(),
        )

    rows = verified_structured_queue_rows(result)
    if rows is None or any(not _queue_row_job_id(row) for row in rows):
        return WorkflowResult(
            status="UNKNOWN",
            job_id=job_id,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            error=_queue_verification_error(
                result, "malformed rows or conflicting diagnostics"
            ),
        )
    status = _status_from_queue_rows(rows, job_id, expected_job_name=expected_job_name)
    if not status:
        if expected_job_name:
            # Managed-job IDs restart when a task-local controller is rebuilt.
            # A matching numeric ID for a different name is not evidence about
            # this recorded wave.  Keep it distinguishable from a controller
            # failure so the caller can retain an already-terminal durable wave.
            return WorkflowResult(
                status="ABSENT",
                job_id=job_id,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        # A verified queue response is authoritative: if the recorded id is
        # absent, the managed-jobs controller has lost (or garbage-collected) its
        # execution record.  Treating this as UNKNOWN makes an unbounded runtime
        # poll forever and prevents the durable NPA ledger from resubmitting the
        # incomplete wave after a controller restart.
        return WorkflowResult(
            status="FAILED_CONTROLLER",
            job_id=job_id,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
            error=f"managed job {job_id} is absent from the successful queue response",
        )
    return WorkflowResult(
        status=status,
        job_id=job_id,
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
        error=(
            _queue_verification_error(
                result, "a matching task has a missing or unrecognized status"
            )
            if status == "UNKNOWN"
            else ""
        ),
    )


def _verify_task_queue_result(result: subprocess.CompletedProcess[str]) -> None:
    from npa.verification import sanitize_reason

    if is_verified_empty_queue_result(result):
        return
    detail = sanitize_reason(redact_text(_command_detail(result)))
    if result.returncode != 0:
        raise RuntimeError(f"SkyPilot task queue query failed: {detail}")
    rows = verified_structured_queue_rows(result)
    if rows is None:
        raise RuntimeError(
            "SkyPilot task queue response is malformed or has conflicting diagnostics: "
            + detail
        )
    if any(not _queue_row_job_id(row) for row in rows):
        raise RuntimeError(
            "SkyPilot task queue contains malformed managed-job identities: " + detail
        )


def workflow_task_statuses(
    job_id: str,
    *,
    expected_job_name: str = "",
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    timeout: int = 300,
    raise_on_error: bool = False,
) -> list[dict[str, Any]]:
    """Return per-task rows for a managed job (pipeline tasks or JobGroup members).

    Each row carries the timing fields SkyPilot records per task
    (``submitted_at`` / ``start_at`` / ``end_at``), which is how a JobGroup can be
    shown to have run its members *concurrently* and how a barrier state can be
    shown to have started only after its predecessors finished.

    Args:
        job_id: Exact managed-job identity to select from the queue.
        isolated_config_dir: Optional isolated SkyPilot configuration directory.
        config_path: Optional global SkyPilot configuration path.
        sky_bin: Optional SkyPilot executable override.
        timeout: Queue subprocess timeout in seconds.
        raise_on_error: Require a verified queue response for authoritative status.
            The default preserves empty results for optional diagnostics callers.

    Returns:
        Task rows sorted by task ID, including an empty list for verified empties.

    Raises:
        RuntimeError: Strict observation encountered a failed or malformed query.
        subprocess.SubprocessError: The queue subprocess could not complete.
        OSError: The queue executable could not be started.
    """

    runtime_config = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    cmd = [
        str(ensure_skypilot_version(runtime_config.sky_bin)),
        "jobs",
        "queue",
        "--all",
        "--output",
        "json",
    ]
    if runtime_config.global_config_path is not None:
        cmd[3:3] = ["--config", str(runtime_config.global_config_path)]
    result = subprocess.run(
        cmd,
        env=sky_environment(runtime_config.isolated_config_dir),
        cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if raise_on_error:
        _verify_task_queue_result(result)
    if result.returncode != 0:
        return []
    return parse_task_statuses(
        result.stdout, job_id, expected_job_name=expected_job_name
    )


def workflow_controller_logs(
    job_id: str,
    *,
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[str]:
    """Fetch bounded managed-jobs controller evidence without following logs."""

    runtime_config = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    cmd = [
        str(ensure_skypilot_version(runtime_config.sky_bin)),
        "jobs",
        "logs",
        "--controller",
        str(job_id),
        "--no-follow",
    ]
    if runtime_config.global_config_path is not None:
        # A numeric managed-job ID is meaningful only in the task's recorded
        # SkyPilot controller namespace.  Keep controller-log observation on
        # the same pinned config route as status and exact-job lookup.
        cmd[3:3] = ["--config", str(runtime_config.global_config_path)]
    return subprocess.run(
        cmd,
        env=sky_environment(runtime_config.isolated_config_dir),
        cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def find_job_ids_by_name(
    job_name: str,
    *,
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    timeout: int = 300,
) -> list[str]:
    """Return the managed-job ids whose ``job_name`` matches, newest first.

    Used to verify (or recover) the job id parsed from ``sky jobs launch`` output.
    Trusting the parsed number alone is unsafe: a flaky API server can leave stale
    text in the stream, and polling the wrong id makes the driver abandon a job that
    is still running — observed live, with four GPUs left burning.
    """

    runtime_config = resolve_config(
        sky_bin=sky_bin,
        global_config_path=config_path,
        isolated_config_dir=isolated_config_dir,
    )
    cmd = [
        str(ensure_skypilot_version(runtime_config.sky_bin)),
        "jobs",
        "queue",
        "--all",
        "--output",
        "json",
    ]
    if runtime_config.global_config_path is not None:
        cmd[3:3] = ["--config", str(runtime_config.global_config_path)]
    result = subprocess.run(
        cmd,
        env=sky_environment(runtime_config.isolated_config_dir),
        cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )
    if result.returncode != 0:
        return []
    if verified_structured_queue_rows(result) is None:
        return []
    return parse_job_ids_by_name(result.stdout, job_name)


def lookup_managed_job(
    job_name: str,
    *,
    job_id: str = "",
    isolated_config_dir: Path | None = None,
    config_path: Path | None = None,
    sky_bin: SkyBin = None,
    timeout: int = 300,
) -> ManagedJobEvidence:
    """Authoritatively find one exact job name/id without fuzzy matching.

    A failed provider/auth/CLI request is ``unavailable``. A queue request that
    specifically reports an unreachable controller may instead use the retained
    task-local Kubernetes binding to prove that one exact controller and worker
    are both absent. All other queue failures remain unavailable.
    """

    try:
        runtime_config = resolve_config(
            sky_bin=sky_bin,
            global_config_path=config_path,
            isolated_config_dir=isolated_config_dir,
        )
        cmd = [
            str(ensure_skypilot_version(runtime_config.sky_bin)),
            "jobs",
            "queue",
            "--all",
            "--output",
            "json",
        ]
        if runtime_config.global_config_path is not None:
            cmd[3:3] = ["--config", str(runtime_config.global_config_path)]
        result = subprocess.run(
            cmd,
            env=sky_environment(runtime_config.isolated_config_dir),
            cwd=_stable_sky_cwd(runtime_config.isolated_config_dir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001 - callers must distinguish unavailability
        return ManagedJobEvidence("unavailable", error=redact_text(str(exc)))
    if is_verified_empty_queue_result(result):
        jobs: list[dict[str, Any]] = []
    elif result.returncode != 0:
        detail = (
            result.stderr.strip()
            or result.stdout.strip()
            or f"exit {result.returncode}"
        )
        if _controller_unreachable_queue_error(detail):
            absence = _exact_kubernetes_job_absence(
                runtime_config,
                job_name=job_name,
                job_id=job_id,
            )
            if absence is not None:
                return absence
        return ManagedJobEvidence("unavailable", error=redact_text(detail))
    else:
        parsed_jobs = verified_structured_queue_rows(result)
        if parsed_jobs is None or any(
            not _queue_row_job_id(row) for row in parsed_jobs
        ):
            return ManagedJobEvidence(
                "unavailable",
                error=_queue_verification_error(
                    result, "malformed rows or conflicting diagnostics"
                ),
            )
        jobs = parsed_jobs

    wanted_id = str(job_id or "").strip()
    matching_ids: set[int] = set()
    declared_job_names: set[str] = set()
    for row in jobs:
        if not isinstance(row, dict):
            continue
        raw_id = str(row.get("job_id") or row.get("id") or "")
        row_name = str(row.get("job_name") or row.get("name") or "")
        if wanted_id:
            if raw_id != wanted_id:
                continue
            declared_name = str(row.get("job_name") or "")
            if declared_name:
                declared_job_names.add(declared_name)
        elif row_name != job_name:
            continue
        if raw_id.isdigit():
            matching_ids.add(int(raw_id))
    if wanted_id and declared_job_names and job_name not in declared_job_names:
        names = ", ".join(sorted(declared_job_names))
        return ManagedJobEvidence(
            "unavailable",
            error=(
                f"recorded SkyPilot job {wanted_id} belongs to {names!r}, "
                f"not exact run {job_name!r}"
            ),
        )
    if not matching_ids:
        return ManagedJobEvidence("absent")
    if not wanted_id and len(matching_ids) > 1:
        rendered = ", ".join(str(value) for value in sorted(matching_ids))
        return ManagedJobEvidence(
            "unavailable",
            error=(
                f"exact managed-job name {job_name!r} is ambiguous; matching IDs: "
                f"{rendered}. Supply durable run state with an immutable job ID."
            ),
        )
    selected = str(max(matching_ids))
    rows = tuple(parse_task_statuses(result.stdout, selected))
    markers = sorted(
        {
            marker
            for row in jobs
            if str(row.get("job_id") or row.get("id") or "") == selected
            for marker in _managed_job_workload_markers(row)
        }
    )
    return ManagedJobEvidence(
        "found",
        job_id=selected,
        status=_status_from_queue_payload(result.stdout, selected) or "UNKNOWN",
        task_rows=rows,
        workload_observable=bool(markers),
        workload_evidence=",".join(markers),
        job_name=_exact_queue_job_name(jobs, selected),
    )


def _controller_unreachable_queue_error(detail: str) -> bool:
    """Return whether SkyPilot reports only an unreachable jobs controller."""

    normalized = str(detail or "").lower()
    return (
        "clusternotuperror" in normalized
        and "failed to connect to jobs controller" in normalized
    )


def _exact_kubernetes_job_absence(
    runtime_config: Any,
    *,
    job_name: str,
    job_id: str,
) -> ManagedJobEvidence | None:
    """Return absence only when the retained task controller and worker are absent."""

    if not _exact_managed_job_identity(job_name, job_id):
        return None
    binding = _task_local_kubernetes_binding(runtime_config)
    if binding is None:
        return None
    context, kubeconfig, user_id = binding
    environment = sky_environment(runtime_config.isolated_config_dir)
    environment["KUBECONFIG"] = str(kubeconfig)
    pods = _kubernetes_pod_inventory(context, kubeconfig, environment)
    if pods is None or _matching_controller_or_worker(
        pods, user_id=user_id, job_name=job_name, job_id=job_id
    ):
        return None
    return ManagedJobEvidence(
        "absent",
        workload_observable=False,
        workload_evidence="kubernetes_exact_controller_and_worker_absence",
    )


def _task_local_kubernetes_binding(
    runtime_config: Any,
) -> tuple[str, Path, str] | None:
    """Load one validated cached context and its isolated controller identity."""

    isolated_dir = runtime_config.isolated_config_dir
    context = _single_kubernetes_context(
        _task_local_controller_config_path(runtime_config)
    )
    user_id = _isolated_controller_user(isolated_dir)
    if isolated_dir is None or not context or not user_id:
        return None
    try:
        from npa.cluster.state import existing_kubeconfig
        from npa.orchestration.skypilot.cluster_validation import (
            resolve_validation_target,
        )

        cached = existing_kubeconfig(context)
        if cached is None:
            return None
        kubeconfig, selected_context = resolve_validation_target(cached, context)
    except (OSError, ValueError):
        return None
    return selected_context, kubeconfig, user_id


def _task_local_controller_config_path(runtime_config: Any) -> Path | None:
    """Return the verified local API config when no client config was recorded.

    Fresh-shell workflow status resolves the persistent local API endpoint from
    the run receipt.  That endpoint owns a content-bound ``server-config.yaml``
    even when the client did not pass ``--config``.  The Kubernetes absence
    fallback must use that same configuration to recover the sole allowed
    context; otherwise an unreachable controller is needlessly reported as
    unknown forever.  Never infer a context from an unbound local file.
    """

    configured = getattr(runtime_config, "global_config_path", None)
    if configured is not None:
        return Path(configured)
    isolated_dir = getattr(runtime_config, "isolated_config_dir", None)
    if isolated_dir is None:
        return None
    root = Path(isolated_dir) / "local-api"
    record_path = root / "daemon.json"
    config_path = root / "server-config.yaml"
    try:
        if (
            record_path.is_symlink()
            or config_path.is_symlink()
            or not record_path.is_file()
            or not config_path.is_file()
        ):
            return None
        record = json.loads(record_path.read_text(encoding="utf-8"))
        expected_digest = str(record.get("config_sha256") or "")
        if not re.fullmatch(r"[a-f0-9]{64}", expected_digest):
            return None
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != expected_digest:
            return None
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    return config_path


def _single_kubernetes_context(config_path: Path | None) -> str:
    """Return the sole configured Kubernetes context, otherwise an empty value."""

    try:
        kubernetes = _load_base_config(config_path).get("kubernetes") or {}
        contexts = kubernetes.get("allowed_contexts")
    except (OSError, ValueError, AttributeError):
        return ""
    if not isinstance(contexts, list) or len(contexts) != 1:
        return ""
    context = contexts[0]
    return context.strip() if isinstance(context, str) else ""


def _isolated_controller_user(isolated_dir: Path | None) -> str:
    """Read the stable isolated user only from its private SkyPilot state file."""

    if isolated_dir is None:
        return ""
    path = Path(isolated_dir) / "home" / ".sky" / "user_hash"
    try:
        if path.is_symlink() or not path.is_file():
            return ""
        user_id = path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return user_id if re.fullmatch(r"npa-[a-f0-9]{12}", user_id) else ""


def _exact_managed_job_identity(job_name: str, job_id: str) -> bool:
    """Require a durable numeric job ID before a Kubernetes absence fallback."""

    return bool(job_name) and bool(re.fullmatch(r"[1-9][0-9]*", str(job_id or "")))


def _kubernetes_pod_inventory(
    context: str,
    kubeconfig: Path,
    environment: Mapping[str, str],
) -> list[Mapping[str, Any]] | None:
    """Read the exact cached context's pod inventory without a scheduler mutation."""

    kubectl = shutil.which("kubectl")
    if kubectl is None:
        return None
    command = [
        kubectl,
        "--kubeconfig",
        str(kubeconfig),
        "--context",
        context,
        "get",
        "pods",
        "--all-namespaces",
        "--output",
        "json",
    ]
    try:
        result = subprocess.run(
            command,
            env=_controller_probe_environment(environment),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        payload = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    items = payload.get("items") if isinstance(payload, dict) else None
    return items if isinstance(items, list) else None


def _matching_controller_or_worker(
    pods: Sequence[Mapping[str, Any]],
    *,
    user_id: str,
    job_name: str,
    job_id: str,
) -> bool:
    """Reject absence when any exact or malformed controller/worker match exists."""

    controller = f"{JOBS_CONTROLLER_PREFIX}{user_id}"
    head = f"{controller}-head"
    for pod in pods:
        metadata = pod.get("metadata") if isinstance(pod, Mapping) else None
        if not isinstance(metadata, Mapping):
            return True
        labels = metadata.get("labels") or {}
        annotations = metadata.get("annotations") or {}
        if not isinstance(labels, Mapping) or not isinstance(annotations, Mapping):
            return True
        if (
            metadata.get("name") == head
            or labels.get("skypilot-cluster-name") == controller
            # Kubernetes shortens the pod/label name, but SkyPilot preserves the
            # unshortened controller identity in this annotation.
            or annotations.get("skypilot-cluster-name") == controller
        ):
            return True
        observed_name = str(annotations.get("skypilot-managed-job-name") or "")
        observed_id = str(annotations.get("skypilot-managed-job-id") or "")
        if observed_name == job_name or observed_id == job_id:
            return True
    return False


def _exact_queue_job_name(rows: Sequence[Mapping[str, Any]], job_id: str) -> str:
    """Keep native name evidence only when every exact job row agrees."""
    selected = [row for row in rows if _queue_row_job_id(row) == job_id]
    names = [row.get("job_name") for row in selected]
    if not names or any(not isinstance(name, str) or not name for name in names):
        return ""
    return names[0] if len(set(names)) == 1 else ""


def _libero_owner_binding_payload(
    *,
    run_id: str,
    job_id: str,
    profile_sha256: str,
    state: str,
) -> dict[str, str]:
    """Build the immutable local owner-ledger binding for one LIBERO attempt."""

    if state not in {"candidate", "verified"}:
        raise ValueError(f"unsupported LIBERO owner-binding state: {state!r}")

    return {
        "schema": LIBERO_OWNER_BINDING_SCHEMA,
        "run_id": str(run_id),
        "job_name": str(run_id),
        "job_id": str(job_id),
        "profile_sha256": str(profile_sha256),
        "state": str(state),
        "evidence": (
            "queue_exact_id_name_profile"
            if state == "verified"
            else "launch_output_unverified"
        ),
    }


def _group_libero_managed_job_rows(
    rows: Sequence[Mapping[str, Any]], job_name: str
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """Group same-name queue task rows by their immutable managed-job ID."""

    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("job_name") or row.get("name") or "") != job_name:
            continue
        job_id = str(row.get("job_id") or row.get("id") or "")
        if job_id.isdigit():
            grouped.setdefault(job_id, []).append(row)
    return {job_id: tuple(group) for job_id, group in grouped.items()}


def _libero_managed_job_group_is_viable(
    rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Keep active mixed-status jobs eligible for reconciliation, not replacement."""

    statuses = {str(row.get("status") or "UNKNOWN").upper() for row in rows}
    if statuses & {"RUNNING", "RECOVERING", "STARTING", "PENDING", "CANCELLING"}:
        return True

    return not any(
        is_terminal_failure_job_status(str(row.get("status") or "UNKNOWN").upper())
        for row in rows
    )


def _libero_managed_job_group_status(
    rows: Sequence[Mapping[str, Any]],
) -> str:
    """Select a deterministic status without hiding active mixed-status work."""

    statuses = [str(row.get("status") or "UNKNOWN").upper() for row in rows]
    for status in ("RUNNING", "RECOVERING", "STARTING", "PENDING", "CANCELLING"):
        if status in statuses:
            return status
    for status in statuses:
        if is_terminal_failure_job_status(status):
            return status
    for status in statuses:
        if status not in {"SUCCEEDED", "SUCCESS", "COMPLETED", "DONE"}:
            return status
    return statuses[-1] if statuses else "UNKNOWN"


def _managed_job_submission_time(row: Mapping[str, Any]) -> float | None:
    """Return a numeric provider submission time when the queue exposes one."""

    for key in ("submitted_at", "created_at", "launch_started_at"):
        value = row.get(key)
        if isinstance(value, bool):
            continue
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            continue
        if parsed >= 0:
            return parsed
    return None


def _reconcile_managed_job_env(
    job_name: str,
    *,
    env: Mapping[str, str],
    sky_executable: str,
    cwd: str | None,
    expected_profile_sha256: str = "",
    expected_job_id: str = "",
    require_owner_binding: bool = False,
    owner_ledger_binding: bool = False,
    allow_omitted_profile: bool = False,
    launch_started_at: float | None = None,
    timeout: int = 60,
    redactions: Sequence[str] = (),
    require_all_terminal: bool = False,
    expected_task_ids: Sequence[int] = (),
) -> ReconciliationEvidence:
    """Reconcile one exact name through the same SkyPilot runtime as launch."""

    try:
        result = subprocess.run(
            [sky_executable, "jobs", "queue", "--all", "--output", "json"],
            env=dict(env),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (KeyboardInterrupt, InterruptedError):
        raise
    except BaseException as exc:
        return ReconciliationEvidence(
            ReconciliationState.UNAVAILABLE,
            error=_redact_private_text(exc, redactions),
        )
    if is_verified_empty_queue_result(result):
        rows: list[dict[str, Any]] = []
    elif result.returncode != 0:
        detail = _command_detail(result)
        state, _category = classify_failure(
            phase="reconciliation", stdout=result.stdout, stderr=result.stderr
        )
        return ReconciliationEvidence(
            ReconciliationState.UNAVAILABLE
            if state is not EvidenceState.AMBIGUOUS
            else ReconciliationState.AMBIGUOUS,
            error=_redact_private_text(detail, redactions),
        )
    else:
        parsed_rows = verified_structured_queue_rows(result)
        if parsed_rows is None:
            return ReconciliationEvidence(
                ReconciliationState.AMBIGUOUS,
                error="SkyPilot queue returned malformed, ambiguous, or schema-invalid JSON",
            )
        rows = parsed_rows
    if expected_task_ids:
        return _reconcile_native_tasks(
            rows, job_name, expected_job_id, expected_task_ids
        )
    matching: set[str] = set()
    statuses: dict[str, str] = {}
    task_statuses: dict[str, set[str]] = {}
    workload_markers: dict[str, set[str]] = {}
    expected_profile_sha256 = str(expected_profile_sha256 or "").strip()
    expected_job_id = str(expected_job_id or "").strip()
    grouped_rows = _group_libero_managed_job_rows(rows, job_name)
    all_matching_rows = [row for group in grouped_rows.values() for row in group]
    matching_rows = all_matching_rows
    if expected_job_id:
        matching_rows = list(grouped_rows.get(expected_job_id, ()))
        viable_other_ids = [
            job_id
            for job_id, group in grouped_rows.items()
            if job_id != expected_job_id and _libero_managed_job_group_is_viable(group)
        ]
        if viable_other_ids and matching_rows:
            return ReconciliationEvidence(
                ReconciliationState.AMBIGUOUS,
                error=(
                    f"exact managed-job name {job_name!r} has another viable "
                    "immutable ID beside its owner-bound job"
                ),
            )
        if viable_other_ids and not matching_rows:
            return ReconciliationEvidence(
                ReconciliationState.UNAVAILABLE,
                error=(
                    "owner-bound LIBERO job is absent but another viable same-name "
                    "managed job exists; refusing duplicate launch"
                ),
            )
    elif require_owner_binding:
        if any(
            _libero_managed_job_group_is_viable(group)
            for group in grouped_rows.values()
        ):
            return ReconciliationEvidence(
                ReconciliationState.UNAVAILABLE,
                error=(
                    "existing LIBERO managed job has no owner-controlled immutable "
                    "job binding; refusing adoption"
                ),
            )
        matching_rows = []
    matching_ids = set(grouped_rows) if not expected_job_id else {expected_job_id}
    for job_id in matching_ids:
        group = grouped_rows.get(job_id, ())
        if not group:
            continue
        for row in group:
            if not isinstance(row, Mapping):
                continue
            if row not in matching_rows:
                continue
            if expected_profile_sha256:
                if owner_ledger_binding or allow_omitted_profile:
                    # The profile digest was atomically persisted with the immutable
                    # candidate ID before reconciliation.  SkyPilot's queue schema
                    # does not promise a custom digest field, so exact ID + name
                    # binding is the durable provider-independent observation.
                    if not expected_job_id:
                        return ReconciliationEvidence(
                            ReconciliationState.UNAVAILABLE,
                            error=(
                                "LIBERO owner-ledger binding has no immutable job ID; "
                                "refusing adoption"
                            ),
                        )
                    observed_profile_values = _managed_job_profile_values(row)
                    if any(
                        value != expected_profile_sha256
                        for value in observed_profile_values
                    ):
                        return ReconciliationEvidence(
                            ReconciliationState.UNAVAILABLE,
                            error=(
                                "existing LIBERO managed job exposes a conflicting "
                                "executable profile digest; refusing adoption"
                            ),
                        )
                else:
                    observed_profile_sha256 = _managed_job_profile_digest(row)
                    if observed_profile_sha256 != expected_profile_sha256:
                        return ReconciliationEvidence(
                            ReconciliationState.UNAVAILABLE,
                            error=(
                                "existing LIBERO managed job lacks the exact executable "
                                "profile digest; refusing adoption"
                            ),
                        )
                if not expected_job_id or not expected_profile_sha256:
                    return ReconciliationEvidence(
                        ReconciliationState.UNAVAILABLE,
                        error=(
                            "existing LIBERO managed job lacks the exact owner-controlled "
                            "profile binding; refusing adoption"
                        ),
                    )
        if job_id.isdigit():
            matching.add(job_id)
            statuses[job_id] = _libero_managed_job_group_status(group)
            task_statuses[job_id] = {
                str(row.get("status") or "UNKNOWN").upper() for row in group
            }
            workload_markers.setdefault(job_id, set()).update(
                marker for row in group for marker in _managed_job_workload_markers(row)
            )
    if not matching:
        if require_owner_binding and expected_job_id:
            return ReconciliationEvidence(
                ReconciliationState.UNAVAILABLE,
                error=(
                    "owner-bound LIBERO job is absent without authoritative terminal "
                    "evidence; refusing duplicate launch"
                ),
            )
        return ReconciliationEvidence(ReconciliationState.ABSENT)
    if require_all_terminal:
        for job_id, observed in task_statuses.items():
            active = observed - {s for s in observed if _cleanup_job_terminal(s)}
            if active:
                # One unfinished/unknown task keeps the complete job nonterminal.
                known = {"PENDING", "STARTING", "RUNNING", "RECOVERING", "CANCELLING"}
                statuses[job_id] = "RUNNING" if active <= known else "UNKNOWN"
    if launch_started_at is not None and not any(
        _managed_job_submission_time(row) is not None
        and _managed_job_submission_time(row) >= launch_started_at
        for row in matching_rows
    ):
        return ReconciliationEvidence(
            ReconciliationState.UNAVAILABLE,
            error=(
                "unverified LIBERO candidate lacks current-attempt queue "
                "correlation during reconciliation; refusing adoption"
            ),
        )
    # Historical cancelled/failed attempts retain the same deterministic name
    # in SkyPilot's all-jobs queue.  Once a viable replacement exists, those
    # terminal rows must not make exact-name reconciliation ambiguous.
    viable = {
        job_id
        for job_id in matching
        if not is_terminal_failure_job_status(statuses.get(job_id, "UNKNOWN"))
    }
    if len(viable) > 1:
        return ReconciliationEvidence(
            ReconciliationState.AMBIGUOUS,
            error=(
                f"exact managed-job name {job_name!r} maps to multiple immutable IDs: "
                + ", ".join(sorted(viable, key=int))
            ),
        )
    # Multiple historical failures are all inert. Select their latest immutable
    # ID so the launch transaction can record what it superseded and retry.
    selected = next(iter(viable)) if viable else max(matching, key=int)
    markers = sorted(workload_markers.get(selected) or ())
    return ReconciliationEvidence(
        ReconciliationState.FOUND,
        job_id=selected,
        status=statuses.get(selected, "UNKNOWN"),
        workload_observable=bool(markers),
        workload_evidence=",".join(markers),
    )


def _reconcile_native_tasks(rows, job_name, job_id, task_ids):
    selected = [
        row for row in rows if str(row.get("job_id", row.get("id", ""))) == job_id
    ]
    expected = list(task_ids)
    observed = [row.get("task_id") for row in selected]
    if (
        not expected
        or any(type(value) is not int for value in observed)
        or sorted(observed) != sorted(expected)
        or any(row.get("job_name", row.get("name")) != job_name for row in selected)
    ):
        return ReconciliationEvidence(
            ReconciliationState.AMBIGUOUS,
            error="native job task coverage is incomplete or conflicting",
        )
    statuses = {
        normalize_native_job_status(str(row.get("status", "UNKNOWN")))
        for row in selected
    }
    if None in statuses:
        return ReconciliationEvidence(
            ReconciliationState.AMBIGUOUS,
            status="UNKNOWN",
            error="native job task status is empty or unrecognized",
        )
    statuses = {status for status in statuses if status is not None}
    active_statuses = {"PENDING", "STARTING", "RUNNING", "RECOVERING", "CANCELLING"}
    known_terminal = {
        status
        for status in statuses
        if status == "SUCCEEDED" or is_terminal_failure_job_status(status)
    }
    if statuses - active_statuses - known_terminal:
        status = "UNKNOWN"
    elif statuses & active_statuses:
        # A complete snapshot can contain an already-failed task while another
        # task is still active.  Keep the launch-owned job in normal polling
        # until every expected task reaches a terminal state.
        status = "RUNNING"
    elif all(
        status == "SUCCEEDED" or is_terminal_failure_job_status(status)
        for status in statuses
    ):
        status = "SUCCEEDED" if statuses == {"SUCCEEDED"} else "CANCELLED"
    else:
        status = "UNKNOWN"
    return ReconciliationEvidence(
        ReconciliationState.FOUND,
        job_id=job_id,
        status=status,
        workload_observable=True,
        workload_evidence="controller_task_ids:"
        + ",".join(str(value) for value in expected),
        observed_task_ids=tuple(expected),
    )


def _libero_launch_binding_candidates(
    parsed: str,
    job_name: str,
    *,
    env: Mapping[str, str],
    sky_executable: str,
    cwd: str | None,
    expected_profile_sha256: str,
    launch_started_at: float | None = None,
) -> tuple[str, tuple[str, ...], str]:
    """Resolve launch output only when one viable row is attributable to it.

    SkyPilot's all-jobs queue retains historical rows under a deterministic
    name.  A numeric launch result is therefore only authoritative when the
    queue has exactly one viable same-name immutable ID, every row for that ID
    is consistent, and its ID is the returned ID.  Viability is decided for the
    whole managed job: any failed/cancelled task makes that ID historical.
    The provider submission timestamp must prove that the queue row belongs to
    this launch attempt. Any optional provider profile field must agree with the
    locally preflighted digest when present; an omitted field is accepted only
    with that current-attempt proof.
    All other plausible IDs are retained as indeterminate evidence rather than
    silently adopting one.
    """

    parsed_id = str(parsed or "").strip()
    if not parsed_id.isdigit():
        parsed_id = ""
    try:
        result = subprocess.run(
            [sky_executable, "jobs", "queue", "--all", "--output", "json"],
            env=dict(env),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            return (
                "",
                (parsed_id,) if parsed_id else (),
                "LIBERO launch returned success but exact queue/name/profile "
                "binding could not be read; preserving indeterminate state and "
                "refusing retry",
            )
        rows = verified_structured_queue_rows(result)
    except Exception:  # noqa: BLE001 - missing confirmation must fail closed
        return (
            "",
            (parsed_id,) if parsed_id else (),
            "LIBERO launch returned success but exact queue/name/profile binding "
            "could not be read; preserving indeterminate state and refusing retry",
        )
    if rows is None:
        return (
            "",
            (parsed_id,) if parsed_id else (),
            "LIBERO launch returned success but the queue binding was malformed; "
            "preserving indeterminate state and refusing retry",
        )

    grouped_rows = _group_libero_managed_job_rows(rows, job_name)
    all_candidate_ids = tuple(sorted(grouped_rows, key=int))
    viable_groups = {
        job_id: group
        for job_id, group in grouped_rows.items()
        if _libero_managed_job_group_is_viable(group)
    }
    candidate_ids = tuple(sorted(viable_groups, key=int))
    profile_conflicts = tuple(
        row
        for row in viable_groups.get(parsed_id, ())
        if any(
            value != expected_profile_sha256
            for value in _managed_job_profile_values(row)
        )
    )
    candidate_rows = viable_groups.get(parsed_id, ())
    terminal_success = candidate_rows and all(
        str(row.get("status") or "UNKNOWN").upper()
        in {"SUCCEEDED", "SUCCESS", "COMPLETED", "DONE"}
        for row in candidate_rows
    )
    current_attempt = launch_started_at is not None and any(
        _managed_job_submission_time(row) is not None
        and _managed_job_submission_time(row) >= launch_started_at
        for row in candidate_rows
    )
    if (
        parsed_id
        and candidate_ids == (parsed_id,)
        and candidate_rows
        and re.fullmatch(r"[0-9a-f]{64}", expected_profile_sha256)
        and not profile_conflicts
        and current_attempt
    ):
        return parsed_id, (), ""

    plausible_ids = tuple(
        sorted(
            set(all_candidate_ids).union({parsed_id} if parsed_id else set()),
            key=int,
        )
    )
    if not parsed_id:
        error = (
            "LIBERO launch returned success without a parseable job ID; preserving "
            "indeterminate state and refusing retry until exact ID/name/profile "
            "binding is verified or the operator resolves it"
        )
    elif len(candidate_ids) != 1 or candidate_ids != (parsed_id,):
        error = (
            "LIBERO launch returned success with multiple or missing viable "
            "same-name queue IDs; preserving plausible candidates as indeterminate "
            "and refusing retry"
        )
    elif not re.fullmatch(r"[0-9a-f]{64}", expected_profile_sha256):
        error = (
            "LIBERO launch lacks the locally preflighted executable profile digest; "
            "preserving indeterminate state and refusing retry"
        )
    elif terminal_success and not current_attempt:
        error = (
            "LIBERO launch returned a pre-existing terminal job ID without "
            "authoritative current-attempt correlation; preserving indeterminate "
            "state and refusing adoption"
        )
    elif profile_conflicts:
        error = (
            "LIBERO launch returned success without an exact queue/name/profile "
            "binding; preserving indeterminate state and refusing retry"
        )
    elif (
        launch_started_at is not None
        and candidate_rows
        and all(
            str(row.get("status") or "").upper() == "PENDING" for row in candidate_rows
        )
        and all(row.get("submitted_at") is None for row in candidate_rows)
        and all(_managed_job_submission_time(row) is None for row in candidate_rows)
    ):
        error = LIBERO_PENDING_SUBMISSION_TIME
    else:
        error = (
            "LIBERO launch ID was not uniquely attributable to the exact queue "
            "name/profile row; preserving indeterminate state and refusing retry"
        )
    return "", plausible_ids, error


def _verified_libero_job_id(
    parsed: str,
    job_name: str,
    *,
    env: Mapping[str, str],
    sky_executable: str,
    cwd: str | None,
    expected_profile_sha256: str,
    launch_started_at: float | None = None,
) -> str:
    """Return a launch ID only after unique exact queue/name/profile proof."""

    verified, _plausible, _error = _libero_launch_binding_candidates(
        parsed,
        job_name,
        env=env,
        sky_executable=sky_executable,
        cwd=cwd,
        expected_profile_sha256=expected_profile_sha256,
        launch_started_at=launch_started_at,
    )
    return verified


def _preserve_unverified_libero_candidate(
    evidence: ReconciliationEvidence,
    *,
    expected_job_id: str,
    binding_error: str,
    binding_verified: bool = False,
) -> ReconciliationEvidence:
    """Keep an unverified launch indeterminate until exact binding is observed."""

    if not binding_error:
        return evidence
    job_id = str(expected_job_id or evidence.job_id or "").strip()
    if not job_id:
        return ReconciliationEvidence(
            ReconciliationState.UNAVAILABLE,
            error=binding_error,
        )
    if binding_verified and evidence.state is ReconciliationState.FOUND:
        return ReconciliationEvidence(
            evidence.state,
            job_id=evidence.job_id or job_id,
            status=evidence.status,
            workload_observable=evidence.workload_observable,
            workload_evidence=evidence.workload_evidence,
            error=evidence.error,
        )
    state = (
        ReconciliationState.AMBIGUOUS
        if evidence.state is ReconciliationState.AMBIGUOUS
        else ReconciliationState.UNAVAILABLE
    )
    combined_error = "; ".join(
        value for value in (binding_error, evidence.error) if value
    )
    return ReconciliationEvidence(
        state,
        job_id=job_id,
        status=evidence.status,
        workload_observable=evidence.workload_observable,
        workload_evidence=evidence.workload_evidence,
        error=combined_error,
    )


def _load_libero_owner_binding_details(
    *, project: str, run_id: str, expected_profile_sha256: str
) -> tuple[str, str, bool, bool]:
    """Read the atomic owner binding, without trusting undocumented queue fields."""

    try:
        from npa.orchestration.npa_workflow.submission_state import (
            inspect_submission_state,
        )

        receipt = inspect_submission_state(project or "default", run_id)
        payload = receipt.payload if receipt.outcome == "found" else {}
        launch = payload.get("launch")
        if not isinstance(launch, Mapping):
            return "", "", False, False
        binding = launch.get("libero_owner_binding")
        if isinstance(binding, Mapping):
            job_id = str(binding.get("job_id") or "").strip()
            binding_run_id = str(binding.get("run_id") or "").strip()
            binding_job_name = str(binding.get("job_name") or "").strip()
            digest = str(binding.get("profile_sha256") or "").strip()
            if (
                binding.get("schema") != LIBERO_OWNER_BINDING_SCHEMA
                or binding_run_id != run_id
                or binding_job_name != run_id
                or not job_id.isdigit()
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
                return (
                    "",
                    "existing LIBERO launch ledger has an invalid immutable owner binding",
                    False,
                    False,
                )
            state = str(binding.get("state") or "").strip()
            if state not in {"candidate", "verified"}:
                return (
                    "",
                    "existing LIBERO launch ledger has an unsupported owner-binding state",
                    False,
                    False,
                )
            if digest != expected_profile_sha256:
                return (
                    "",
                    "existing LIBERO launch ledger profile digest conflicts with the prepared profile",
                    False,
                    False,
                )
            binding_error = str(launch.get("libero_binding_error") or "").strip()
            if state == "candidate":
                if binding_error:
                    return job_id, binding_error, False, True
                binding_error = (
                    "existing LIBERO launch ledger contains an unverified candidate "
                    f"job {job_id}; exact name/profile binding remains unverified "
                    "and must not be treated as absence"
                )
                return job_id, binding_error, False, True
            if (
                binding.get("evidence") != "queue_exact_id_name_profile"
                or binding_error
                or str(launch.get("libero_candidate_job_id") or "").strip() != job_id
                or str(launch.get("libero_profile_sha256") or "").strip() != digest
            ):
                return (
                    "",
                    "existing LIBERO verified owner binding lacks exact queue evidence",
                    False,
                    False,
                )
            return job_id, "", True, False

        # Preserve compatibility with the pre-binding ledger while keeping its
        # conservative queue-digest requirement. New launches always write the
        # explicit immutable binding above.
        launch_succeeded = launch.get("libero_launch_succeeded") is True
        job_id = str(
            launch.get("job_id") or launch.get("libero_candidate_job_id") or ""
        ).strip()
        unverified_candidate = str(
            launch.get("libero_unverified_candidate_job_id") or ""
        ).strip()
        raw_candidates = launch.get("libero_unverified_candidate_job_ids")
        if isinstance(raw_candidates, (list, tuple)):
            candidate_ids = tuple(
                sorted(
                    {
                        str(value).strip()
                        for value in raw_candidates
                        if str(value).strip().isdigit()
                    },
                    key=int,
                )
            )
        else:
            candidate_ids = ()
        if not job_id and unverified_candidate.isdigit():
            return (
                unverified_candidate,
                "existing LIBERO launch ledger contains an unverified candidate "
                f"job {unverified_candidate}; exact name/profile binding remains "
                "unverified and must not be treated as absence",
                False,
                False,
            )
        if not job_id and candidate_ids:
            return (
                "",
                "existing LIBERO launch ledger preserves plausible candidate IDs "
                + ", ".join(candidate_ids)
                + "; exact ID/name/profile binding remains unverified and must "
                "not be treated as absence",
                False,
                False,
            )
        digest = str(launch.get("libero_profile_sha256") or "").strip()
        if not job_id.isdigit() or not re.fullmatch(r"[0-9a-f]{64}", digest):
            if launch_succeeded:
                return (
                    "",
                    "existing LIBERO launch ledger records successful submission "
                    "without an exact immutable ID/name/profile binding; refusing "
                    "retry until the operator resolves it",
                    False,
                    False,
                )
            return (
                "",
                "existing LIBERO launch ledger has no valid profile binding",
                False,
                False,
            )
        if digest != expected_profile_sha256:
            return (
                "",
                "existing LIBERO launch ledger profile digest conflicts with the prepared profile",
                False,
                False,
            )
        return job_id, "", False, False
    except Exception:  # noqa: BLE001 - unavailable owner state must fail closed
        return "", "existing LIBERO launch ledger is unavailable", False, False


def _load_libero_owner_binding(
    *, project: str, run_id: str, expected_profile_sha256: str
) -> tuple[str, str, bool]:
    """Read the owner binding while preserving the legacy three-value contract."""

    job_id, error, owner_binding, _persisted_candidate = (
        _load_libero_owner_binding_details(
            project=project,
            run_id=run_id,
            expected_profile_sha256=expected_profile_sha256,
        )
    )
    return job_id, error, owner_binding


def _load_libero_bound_job_id(
    *, project: str, run_id: str, expected_profile_sha256: str
) -> tuple[str, str]:
    """Read and validate the exact owner-ledger job/profile binding."""

    job_id, error, _owner_binding = _load_libero_owner_binding(
        project=project,
        run_id=run_id,
        expected_profile_sha256=expected_profile_sha256,
    )
    return job_id, error


def _managed_job_profile_digest(row: Mapping[str, Any]) -> str:
    """Extract the provider's durable profile binding for LIBERO adoption."""

    for candidate in _managed_job_profile_values(row):
        if re.fullmatch(r"[0-9a-f]{64}", candidate):
            return candidate
    return ""


def _managed_job_profile_values(row: Mapping[str, Any]) -> tuple[str, ...]:
    """Return provider profile fields, preserving malformed values for refusal."""

    candidates: list[Any] = [
        row.get("executable_profile_sha256"),
        row.get("workflow_profile_sha256"),
    ]
    for container_name in ("metadata", "labels", "envs", "task_metadata"):
        container = row.get(container_name)
        if isinstance(container, Mapping):
            candidates.extend(
                container[key]
                for key in (
                    "NPA_LIBERO_EXPECTED_EXECUTABLE_PROFILE_SHA256",
                    "executable_profile_sha256",
                    "workflow_profile_sha256",
                )
                if key in container
            )
    return tuple(
        str(candidate or "").strip()
        for candidate in candidates
        if candidate is not None
    )


def parse_job_ids_by_name(output: str, job_name: str) -> list[str]:
    """Extract managed-job ids for ``job_name`` from queue JSON, newest first."""

    jobs = queue_rows_from_output(output)
    if jobs is None:
        return []
    ids: list[int] = []
    for job in jobs or []:
        if not isinstance(job, dict):
            continue
        if str(job.get("job_name") or "") != job_name:
            continue
        raw = str(job.get("job_id") or job.get("id") or "")
        if raw.isdigit() and int(raw) not in ids:
            ids.append(int(raw))
    return [str(value) for value in sorted(ids, reverse=True)]


def parse_task_statuses(
    output: str, job_id: str, *, expected_job_name: str = ""
) -> list[dict[str, Any]]:
    """Extract per-task rows for ``job_id`` from ``sky jobs queue --output json``."""

    jobs = queue_rows_from_output(output)
    if jobs is None:
        return []
    rows: list[dict[str, Any]] = []
    for job in jobs or []:
        if not isinstance(job, dict):
            continue
        current_id = str(job.get("job_id") or job.get("id") or "")
        if current_id != str(job_id) or (
            expected_job_name and str(job.get("job_name") or "") != expected_job_name
        ):
            continue
        row = {
            "job_id": current_id,
            "job_name": str(job.get("job_name") or ""),
            "task_id": job.get("task_id"),
            "task_name": job.get("task_name") or job.get("job_name") or "",
            "status": str(job.get("status") or "").upper(),
            "submitted_at": job.get("submitted_at"),
            "start_at": job.get("start_at"),
            "end_at": job.get("end_at"),
            "is_job_group": job.get("is_job_group"),
            "execution": job.get("execution"),
            "cluster_name": job.get("cluster_name_on_cloud")
            or job.get("current_cluster_name")
            or "",
        }
        # Preserve scheduler/recovery evidence without binding to one SkyPilot
        # release's field spelling.  The actionable status projector consumes
        # these normalized names and keeps the raw status separately.
        for target, aliases in {
            "retry_count": ("retry_count", "recovery_count", "num_restarts", "attempt"),
            "last_progress_at": ("last_progress_at", "last_transition_at"),
            "last_updated_at": ("last_updated_at", "updated_at"),
            "failure_reason": ("failure_reason", "failure_message", "error"),
        }.items():
            for alias in aliases:
                if job.get(alias) not in (None, ""):
                    row[target] = job[alias]
                    break
        rows.append(row)
    rows.sort(key=lambda row: (row.get("task_id") is None, row.get("task_id") or 0))
    return rows


class _LaunchStreamer:
    """Tee ``sky jobs launch`` output to the operator while it is still running.

    SkyPilot buffers nothing useful into its exit status: a controller stuck in a
    retry loop simply never returns. Capturing stdout/stderr to a pipe therefore
    leaves the operator staring at a blank terminal for the full submit timeout.
    Writing to files and tailing them keeps ``subprocess.run`` (so callers and
    tests that stub it are unaffected) while still showing progress live.
    """

    _POLL_SECONDS = 0.25

    def __init__(
        self,
        echo: Callable[[str], None],
        *,
        optional_nebius_profile: bool = False,
    ) -> None:
        self._echo = echo
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._paths: list[Path] = []
        self._offsets: dict[Path, int] = {}
        self._pending: dict[Path, str] = {}
        self.diagnoses: list[SkyPilotDiagnosis] = []
        self._optional_nebius_profile = optional_nebius_profile
        self._profile_notice_emitted = False

    def watch(self, paths: Sequence[Path]) -> None:
        self._paths = list(paths)
        self._offsets = {path: 0 for path in self._paths}
        self._pending = {path: "" for path in self._paths}
        self._thread = threading.Thread(
            target=self._run, name="sky-launch-stream", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._drain()
        for path, pending in self._pending.items():
            if pending.strip():
                self._emit(pending)
            self._pending[path] = ""

    def _run(self) -> None:
        while not self._stop.is_set():
            self._drain()
            self._stop.wait(self._POLL_SECONDS)

    def _drain(self) -> None:
        for path in self._paths:
            try:
                with path.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(self._offsets[path])
                    chunk = handle.read()
                    self._offsets[path] = handle.tell()
            except OSError:
                continue
            if not chunk:
                continue
            buffered = self._pending[path] + chunk
            *lines, self._pending[path] = buffered.split("\n")
            for line in lines:
                self._emit(line)

    def _emit(self, line: str) -> None:
        text = line.rstrip()
        if self._optional_nebius_profile and "Unable to create Nebius profile" in text:
            if not self._profile_notice_emitted:
                self._echo(
                    "npa: optional SkyPilot Nebius provider-profile creation was skipped; "
                    "the active Kubernetes-controller/context execution path remains selected."
                )
                self._profile_notice_emitted = True
            return
        if text:
            self._echo(text)
        diagnosis = diagnose_skypilot_output(text)
        if diagnosis is not None and all(
            existing.code != diagnosis.code for existing in self.diagnoses
        ):
            self.diagnoses.append(diagnosis)
            self._echo(f"npa: detected {diagnosis.code}. {diagnosis.render()}")


def _nebius_profile_is_optional(
    documents: Sequence[Mapping[str, Any]],
    *,
    controller_backend: ControllerBackend,
    infra: str,
) -> bool:
    """Whether a Nebius provider profile is outside the selected execution path.

    A Kubernetes jobs controller alone is not proof: it can orchestrate tasks on
    the Nebius VM provider.  The profile is optional only when ``--infra`` pins a
    Kubernetes context, or every explicit task cloud is Kubernetes.  Missing or
    mixed cloud declarations fail closed so a real provider-auth failure remains
    visible and fatal.
    """

    if controller_backend != "kubernetes":
        return False
    selected = str(infra or "").strip().lower()
    if selected.startswith(("k8s/", "kubernetes/")):
        return True
    clouds: list[str] = []

    def collect(value: object) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key).lower() == "cloud" and isinstance(item, str):
                    clouds.append(item.strip().lower())
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    for document in documents:
        collect(document.get("resources"))
    return bool(clouds) and all(cloud in {"kubernetes", "k8s"} for cloud in clouds)


def _default_launch_echo(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _run_launch(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: str | None,
    timeout: int,
    log_dir: Path,
    streamer: _LaunchStreamer | None,
    redactions: Sequence[str] = (),
) -> tuple[subprocess.CompletedProcess[str], list[SkyPilotDiagnosis]]:
    """Run ``sky jobs launch``, streaming output when a streamer is supplied."""

    if streamer is None:
        result = subprocess.run(
            list(cmd),
            env=dict(env),
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        if not redactions:
            return result, []
        return (
            subprocess.CompletedProcess(
                list(cmd),
                result.returncode,
                _redact_private_text(result.stdout, redactions),
                _redact_private_text(result.stderr, redactions),
            ),
            [],
        )

    out_path = log_dir / "sky-launch.stdout.log"
    err_path = log_dir / "sky-launch.stderr.log"
    with (
        out_path.open("w", encoding="utf-8") as out_handle,
        err_path.open("w", encoding="utf-8") as err_handle,
    ):
        streamer.watch([out_path, err_path])
        try:
            result = subprocess.run(
                list(cmd),
                env=dict(env),
                cwd=cwd,
                text=True,
                stdout=out_handle,
                stderr=err_handle,
                timeout=timeout,
                check=False,
            )
        finally:
            streamer.stop()
    # A stubbed subprocess.run returns captured text directly and never touches
    # the files; prefer whichever side is actually populated.
    stdout = result.stdout or _read_text(out_path)
    stderr = result.stderr or _read_text(err_path)
    return (
        subprocess.CompletedProcess(list(cmd), result.returncode, stdout, stderr),
        list(streamer.diagnoses),
    )


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _native_launch_payload(
    *,
    yaml_path,
    run_id,
    isolated_dir,
    controller,
    context,
    sky_executable,
    secret_envs,
    environment,
    controller_cloud_name="",
):
    from npa.orchestration.skypilot._managed_job_api import NativeResultUnavailable

    if isolated_dir is None or not controller:
        raise NativeResultUnavailable(
            "native launch needs an existing verified owned controller"
        )
    _, documents = _load_yaml_documents(yaml_path)
    header = bool(documents and set(documents[0]) <= {"name", "execution"})
    task_count = len(documents) - int(header)
    if task_count < 1:
        raise NativeResultUnavailable("complete rendered DAG is unavailable")
    for document in documents[int(header) :]:
        _require_native_kubernetes_resources(document.get("resources"), context)
    return {
        "attempt": uuid.uuid4().hex,
        "name": run_id,
        "yaml": Path(yaml_path).read_text(encoding="utf-8"),
        "task_count": task_count,
        "isolated_dir": str(Path(isolated_dir).absolute()),
        "controller": controller,
        "controller_cloud_name": controller_cloud_name,
        "kube_context": context,
        "sky_executable": sky_executable,
        "secrets": [name for name in secret_envs or () if environment.get(name)],
    }


def _require_native_kubernetes_resources(resources, context):
    from npa.orchestration.skypilot._managed_job_api import NativeResultUnavailable

    if not isinstance(resources, dict):
        raise NativeResultUnavailable(
            "native launch requires explicitly rendered Kubernetes resources"
        )
    if resources.get("cloud") not in {"kubernetes", "k8s"}:
        raise NativeResultUnavailable("native launch cannot infer an infra override")
    if context and resources.get("region") not in {None, context}:
        raise NativeResultUnavailable(
            "native launch target differs from the verified context"
        )
    if "any_of" in resources or "ordered" in resources:
        raise NativeResultUnavailable(
            "native resource alternatives need explicit compatibility proof"
        )


def _launch_with_native_cleanup(cleanup, *, controller_backend, **kwargs):
    from npa.orchestration.skypilot._managed_job_api import NativeResultUnavailable

    if controller_backend != "kubernetes":
        raise NativeResultUnavailable(
            "native cleanup has no verified non-Kubernetes context"
        )
    if kwargs.get("controller_absent"):
        kwargs["controller"], kwargs["controller_cloud_name"] = (
            _ensure_native_controller(
                yaml_path=kwargs["yaml_path"],
                isolated_dir=kwargs["isolated_dir"],
                controller=kwargs["controller"],
                context=kwargs["context"],
                sky_executable=kwargs["sky_executable"],
                environment=cleanup.environment,
                log_dir=kwargs["log_dir"],
                timeout=kwargs["timeout"],
                cwd=kwargs["cwd"],
            )
        )
        if cleanup.requested:
            raise NativeResultUnavailable(
                "interrupted controller ensure; recovery context retained"
            )
    payload_keys = (
        "yaml_path",
        "run_id",
        "isolated_dir",
        "controller",
        "context",
        "sky_executable",
        "secret_envs",
        "environment",
    )
    payload = _native_launch_payload(
        **{key: kwargs[key] for key in payload_keys},
        controller_cloud_name=kwargs.get("controller_cloud_name", ""),
    )
    if kwargs.get("robotwin_image_sha256"):
        payload["robotwin_image_sha256"] = kwargs["robotwin_image_sha256"]
    result, context_check = _run_native_launch(
        payload,
        environment=kwargs["environment"],
        control_environment=cleanup.environment,
        log_dir=kwargs["log_dir"],
        timeout=kwargs["timeout"],
        cwd=kwargs["cwd"],
    )
    if cleanup.requested:
        raise NativeResultUnavailable(
            "interrupted native launch; recovery context retained"
        )
    cleanup.native_result = result
    cleanup.context_check = context_check
    cleanup.job_id = result.job_id
    return result


def _ensure_native_controller(
    *,
    yaml_path,
    isolated_dir,
    controller,
    context,
    sky_executable,
    environment,
    log_dir,
    timeout,
    cwd,
):
    """Provision a controller through the owned API before binding its incarnation."""
    from npa.orchestration.skypilot import _managed_job_api as native

    binding = _native_api_context_digest(
        isolated_dir=isolated_dir,
        sky_executable=sky_executable,
        environment=environment,
    )
    payload = {
        "mode": "ensure_controller",
        "attempt": uuid.uuid4().hex,
        "context": binding,
        "yaml": Path(yaml_path).read_text(),
        "isolated_dir": str(isolated_dir),
        "controller": controller,
        "kube_context": context,
        "sky_executable": sky_executable,
        "secrets": [],
    }
    path = log_dir / f"controller-ensure-{payload['attempt']}.jsonl"
    descriptor = os.open(
        path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        _invoke_native_bridge(
            {**payload, "descriptor": descriptor}, environment, cwd, timeout
        )
        if (
            _native_api_context_digest(
                isolated_dir=isolated_dir,
                sky_executable=sky_executable,
                environment=environment,
            )
            != binding
        ):
            raise native.NativeResultUnavailable("controller ensure API changed")
        os.lseek(descriptor, 0, os.SEEK_SET)
        data = os.read(descriptor, native.MAX_OBSERVATION_BYTES + 1)
        name, cloud_name, incarnation = native.decode_controller_observation(
            data, attempt=payload["attempt"], context=binding
        )
        actual = _native_context_digest(
            isolated_dir=isolated_dir,
            controller=name,
            controller_cloud_name=cloud_name,
            context=context,
            sky_executable=sky_executable,
            environment=environment,
        )
        if actual != incarnation or (controller and name != controller):
            raise native.NativeResultUnavailable(
                "controller ensure incarnation changed"
            )
        return name, cloud_name
    finally:
        os.close(descriptor)


def _run_native_launch(
    payload, *, environment, control_environment, log_dir, timeout, cwd
):
    from npa.orchestration.skypilot import _managed_job_api as native

    def context_check():
        return _native_context_digest(
            isolated_dir=Path(payload["isolated_dir"]),
            controller=payload["controller"],
            controller_cloud_name=payload.get("controller_cloud_name", ""),
            context=payload["kube_context"],
            sky_executable=payload["sky_executable"],
            environment=control_environment,
        )

    context = context_check()
    payload = {**payload, "context": context}
    path = log_dir / f"native-{payload['attempt']}.jsonl"
    descriptor = os.open(
        path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        _invoke_native_bridge(
            {**payload, "descriptor": descriptor}, environment, cwd, timeout
        )
        if context_check() != context:
            raise native.NativeResultUnavailable(
                "native API/controller context changed"
            )
        os.lseek(descriptor, 0, os.SEEK_SET)
        data = os.read(descriptor, native.MAX_OBSERVATION_BYTES + 1)
        observed = native.decode_observation(
            data,
            attempt=payload["attempt"],
            context=context,
            task_count=payload["task_count"],
        )
        return observed, context_check
    finally:
        os.close(descriptor)


def _invoke_native_bridge(payload, environment, cwd, timeout):
    from npa.orchestration.skypilot import _managed_job_api as native

    interpreter = Path(payload["sky_executable"]).absolute().parent / "python"
    command = [str(interpreter), str(Path(native.__file__).resolve())]
    completed = subprocess.run(
        command,
        input=json.dumps(payload),
        text=True,
        env=dict(environment),
        cwd=cwd,
        pass_fds=(payload["descriptor"],),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise native.NativeResultUnavailable(
            "native request did not yield a complete successful result"
        )


def _probe_kubernetes_controller_cwd(
    controller_name: str,
    *,
    context: str,
    env: Mapping[str, str],
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    kubectl: str | None = None,
    timeout: int = 30,
    use_current_context: bool = False,
    redactions: Sequence[str] = (),
) -> ControllerExecutionProbe:
    """Prove the live Kubernetes controller head can resolve its cwd.

    SkyPilot records a managed-job row before it syncs the submitted YAML. A
    controller pod whose working directory was deleted can therefore remain
    cached as ``UP`` while every sync fails and leaves a permanent PENDING row.
    The pod readiness bit cannot detect that process-level filesystem failure,
    so execute a read-only cwd probe in the exact head pod before launch.
    """

    exact_context = str(context or "").strip()
    executable = kubectl or shutil.which("kubectl") or ""
    if not exact_context and not use_current_context:
        return ControllerExecutionProbe(
            False, "context_missing", error="controller cwd probe has no exact context"
        )
    if not executable:
        return ControllerExecutionProbe(
            False,
            "kubectl_missing",
            error="kubectl is required for controller cwd health",
        )
    selector = f"skypilot-cluster-name={controller_name}"
    context_args = [] if use_current_context else ["--context", exact_context]
    try:
        listed = runner(
            [
                executable,
                *context_args,
                "get",
                "pods",
                "--selector",
                selector,
                "--output",
                "json",
            ],
            env=dict(env),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (KeyboardInterrupt, InterruptedError):
        raise
    except BaseException as exc:
        return ControllerExecutionProbe(
            False,
            "pod_query_failed",
            error=_redact_private_text(exc, redactions),
        )
    if listed.returncode != 0:
        return ControllerExecutionProbe(
            False,
            "pod_query_failed",
            error=_redact_private_text(_command_detail(listed), redactions),
        )
    try:
        payload = json.loads(listed.stdout or "{}")
    except (TypeError, json.JSONDecodeError) as exc:
        return ControllerExecutionProbe(
            False,
            "pod_query_malformed",
            error=_redact_private_text(exc, redactions),
        )
    items = payload.get("items") if isinstance(payload, dict) else None
    pods = items if isinstance(items, list) else []
    heads = []
    for pod in pods:
        if not isinstance(pod, dict):
            continue
        metadata = pod.get("metadata") if isinstance(pod.get("metadata"), dict) else {}
        labels = (
            metadata.get("labels") if isinstance(metadata.get("labels"), dict) else {}
        )
        if (
            labels.get("ray-node-type") == "head"
            or labels.get("skypilot-head-node") == "1"
        ):
            heads.append(pod)
    if len(heads) != 1:
        return ControllerExecutionProbe(
            False,
            "head_pod_ambiguous",
            pod_count=len(heads),
            error=f"expected one controller head pod, found {len(heads)}",
        )
    head = heads[0]
    metadata = head.get("metadata") if isinstance(head.get("metadata"), dict) else {}
    status = head.get("status") if isinstance(head.get("status"), dict) else {}
    conditions = (
        status.get("conditions") if isinstance(status.get("conditions"), list) else []
    )
    ready = any(
        isinstance(condition, dict)
        and condition.get("type") == "Ready"
        and str(condition.get("status") or "").lower() == "true"
        for condition in conditions
    )
    if status.get("phase") != "Running" or not ready:
        return ControllerExecutionProbe(
            False,
            "head_pod_not_ready",
            pod_count=1,
            error="controller head pod is not Running and Ready",
        )
    pod_name = str(metadata.get("name") or "")
    namespace = str(metadata.get("namespace") or "default")
    if not pod_name:
        return ControllerExecutionProbe(
            False, "head_pod_malformed", pod_count=1, error="head pod has no name"
        )
    try:
        cwd = runner(
            [
                executable,
                *context_args,
                "exec",
                "--namespace",
                namespace,
                pod_name,
                "--",
                "/bin/sh",
                "-c",
                "pwd -P >/dev/null && test -d /proc/1/cwd",
            ],
            env=dict(env),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (KeyboardInterrupt, InterruptedError):
        raise
    except BaseException as exc:
        return ControllerExecutionProbe(
            False,
            "cwd_probe_failed",
            pod_count=1,
            error=_redact_private_text(exc, redactions),
        )
    if cwd.returncode != 0:
        return ControllerExecutionProbe(
            False,
            "cwd_unusable",
            pod_count=1,
            error=_redact_private_text(_command_detail(cwd), redactions),
        )
    return ControllerExecutionProbe(
        True, "cwd_live", pod_count=1, identity=_controller_incarnation(head)
    )


def _controller_incarnation(pod: Mapping[str, Any]) -> str:
    from npa.orchestration.skypilot._managed_job_api import observation_digest

    metadata = pod.get("metadata", {})
    statuses = pod.get("status", {}).get("containerStatuses", [])
    if not metadata.get("uid") or not metadata.get("namespace") or not statuses:
        return ""
    containers = []
    for item in statuses:
        if not all(item.get(key) for key in ("name", "containerID", "imageID")):
            return ""
        if not item.get("state", {}).get("running", {}).get("startedAt"):
            return ""
        containers.append(
            {key: item[key] for key in ("name", "containerID", "imageID")}
        )
    return observation_digest(
        {
            "uid": metadata["uid"],
            "namespace": metadata["namespace"],
            "containers": sorted(containers, key=lambda row: row["name"]),
        }
    )


_CONTROLLER_PROBE_ENV_KEYS = (
    "KUBECONFIG",
    "HOME",
    "PATH",
    "LANG",
    "LC_ALL",
    "SSL_CERT_DIR",
    "SSL_CERT_FILE",
    "TMPDIR",
)


def _controller_probe_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """Keep controller probes independent of the confidential launch environment."""

    return {
        name: str(environment[name])
        for name in _CONTROLLER_PROBE_ENV_KEYS
        if environment.get(name)
    }


def _native_api_context_digest(*, isolated_dir, sky_executable, environment):
    from npa.orchestration.skypilot import local_api
    from npa.orchestration.skypilot._managed_job_api import (
        NativeResultUnavailable,
        observation_digest,
    )

    root = Path(isolated_dir).absolute() / "local-api"
    with local_api._locked(root):
        record = local_api._read(root)
        if not record or record.get("state") != "ready":
            raise NativeResultUnavailable("owned API is not verified ready")
        process = local_api._process(record)
        if not process or not local_api._listener_owned(record, process):
            raise NativeResultUnavailable("owned API identity is unavailable")
        _check_native_environment(record, environment, sky_executable)
        # Pinned SkyPilot requests._init_db_within_lock expands the constant
        # ~/.sky/api_server/requests.db against HOME, not SKY_RUNTIME_DIR.
        home = Path(str(environment.get("HOME") or ""))
        if not home.is_absolute() or home.resolve() != home:
            raise NativeResultUnavailable(
                "native request store home is not owner-bound"
            )
        store = home / ".sky" / "api_server" / "requests.db"
        metadata = store.lstat()
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise NativeResultUnavailable("native request store is not owner-bound")
        api = {
            "marker": record["marker"],
            "process": process,
            "store": [metadata.st_dev, metadata.st_ino],
            "config": record["config_sha256"],
            "files": record.get("identity_files"),
            "endpoint": local_api._endpoint(record),
        }
    return observation_digest(api)


def _native_controller_namespace_empty(*, context, environment, runner=subprocess.run):
    """Require authoritative absence in the selected namespace, without guessing names."""
    command = [shutil.which("kubectl") or "kubectl"]
    if context:
        command += ["--context", context]
    command += [
        "get",
        "pods",
        "--selector",
        "skypilot-cluster-name",
        "--output",
        "json",
    ]
    try:
        result = runner(
            command,
            env=_controller_probe_environment(environment),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
        )
        payload = json.loads(result.stdout)
        return (
            result.returncode == 0
            and isinstance(payload, dict)
            and payload.get("items") == []
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


def _native_context_digest(
    *,
    isolated_dir,
    controller,
    context,
    sky_executable,
    environment,
    controller_cloud_name="",
):
    from npa.orchestration.skypilot._managed_job_api import (
        NativeResultUnavailable,
        observation_digest,
    )

    api = _native_api_context_digest(
        isolated_dir=isolated_dir,
        sky_executable=sky_executable,
        environment=environment,
    )
    probe = _probe_kubernetes_controller_cwd(
        controller_cloud_name or controller,
        context=context,
        env=_controller_probe_environment(environment),
        use_current_context=not context,
    )
    if not probe.healthy or not probe.identity:
        raise NativeResultUnavailable(
            "controller incarnation is unverified; context retained"
        )
    return observation_digest({"api": api, "controller": probe.identity})


def _check_native_environment(record, environment, sky_executable):
    from npa.orchestration.skypilot._managed_job_api import NativeResultUnavailable

    interpreter = str(Path(sky_executable).absolute().parent / "python")
    endpoint = f"http://127.0.0.1:{record['port']}"
    if (
        record.get("interpreter") != interpreter
        or environment.get("SKYPILOT_API_SERVER_ENDPOINT") != endpoint
    ):
        raise NativeResultUnavailable("native API selection changed")
    if environment.get("SKYPILOT_DB_CONNECTION_URI"):
        raise NativeResultUnavailable("native API cannot use a different request store")
    config = Path(environment.get("SKYPILOT_GLOBAL_CONFIG", ""))
    if hashlib.sha256(config.read_bytes()).hexdigest() != record.get("config_sha256"):
        raise NativeResultUnavailable("native API configuration changed")
    for key in ("HOME", "SKYPILOT_USER_ID", "KUBECONFIG"):
        if hashlib.sha256(environment.get(key, "").encode()).hexdigest() != record[
            "environment_binding"
        ].get(key):
            raise NativeResultUnavailable("native API executing context changed")


def _wait_for_healthy_jobs_controller(
    sky_executable: str,
    *,
    env: dict[str, str],
    timeout: int,
    interval: float,
    require_existing: bool = False,
    cwd: str | None = None,
    execution_probe: Callable[[str], ControllerExecutionProbe] | None = None,
    redactions: Sequence[str] = (),
) -> ControllerHealthResult:
    """Block launch while an existing managed-jobs controller is not ready."""

    def checked_execution_probe(
        state: ControllerState, name: str
    ) -> ControllerExecutionProbe | None:
        if execution_probe is None or not name:
            return None
        probe = execution_probe(name)
        if probe.healthy:
            return probe
        # Kubernetes may remove the controller pod after a managed workload is
        # cleaned up while SkyPilot's cache still says UP (or STOPPED).  The
        # ensuing SkyPilot ensure path recreates an absent pod. Any pod that does
        # exist must pass the readiness/cwd probe before it may be reused.
        if (
            state in {ControllerState.UP, ControllerState.STOPPED}
            and probe.outcome == "head_pod_ambiguous"
            and probe.pod_count == 0
        ):
            return ControllerExecutionProbe(True, "controller_absent", pod_count=0)
        if state is ControllerState.UP and probe.outcome == "head_pod_not_ready":
            # SkyPilot may replace the controller pod immediately after a
            # managed workload is cleaned up while its cached state still says
            # UP. Let the normal preflight deadline bound that lifecycle race;
            # an existing pod must become ready before reuse.
            return probe
        raise SkyPilotSubmitError(
            "SkyPilot jobs controller execution health check failed: "
            f"{probe.outcome}: {probe.error or 'cwd unavailable'}. "
            f"A cached {state.value.upper()} status is not sufficient when an existing "
            "controller pod cannot resolve its working directory. Inspect/cancel "
            "the exact workflow with `npa workbench workflow status|cancel`, then "
            "repair the shared controller with `npa skypilot cleanup-controller` "
            "and resume the same run ID."
        )

    deadline = time.monotonic() + max(timeout, 0)
    last_summary = "no jobs-controller found" if require_existing else ""
    unhealthy: list[tuple[str, str]] = []
    # An exact zero-pod result is stronger than SkyPilot's cached status. In a
    # new isolated scope it avoids materializing the no-pod INIT record whose
    # existence prevents the first managed launch from creating a controller.
    if execution_probe is not None and not require_existing:
        user_id = str(env.get("SKYPILOT_USER_ID") or "").strip()
        expected_name = (
            f"{JOBS_CONTROLLER_PREFIX}{user_id}"
            if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", user_id)
            else ""
        )
        if expected_name:
            initial_probe = execution_probe(expected_name)
            if (
                not initial_probe.healthy
                and initial_probe.outcome == "head_pod_ambiguous"
                and initial_probe.pod_count == 0
            ):
                return ControllerHealthResult(
                    ControllerState.ABSENT,
                    expected_name,
                    ControllerExecutionProbe(True, "controller_absent", pod_count=0),
                )
    while True:
        # Kubernetes has a stronger source of truth below: the exact controller
        # pod is selected and its readiness/cwd are probed directly.  Avoid a
        # global SkyPilot refresh in that case because it also refreshes every
        # cached workload cluster and can block controller preflight for minutes
        # after a completed job has already been cleaned up.
        status_args = [sky_executable, "status"]
        if execution_probe is None:
            status_args.append("--refresh")
        status_args.extend(["--output", "json"])
        result = subprocess.run(
            status_args,
            env=env,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=min(max(timeout, 1), 300),
            check=False,
        )
        if (
            "--refresh" in status_args
            and result.returncode != 0
            and _can_ignore_foreign_controller_refresh(result, env)
        ):
            # A Kubernetes cloud can expose a controller from another namespace
            # while this process has an explicit, distinct SkyPilot user ID.  A
            # global refresh then fails on the foreign controller before the
            # caller can launch its own isolated controller.  Consult only this
            # user's cached state; the subsequent jobs launch still reconciles
            # the explicitly named controller through SkyPilot itself.
            result = subprocess.run(
                [sky_executable, "status", "--output", "json"],
                env=env,
                cwd=cwd,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=min(max(timeout, 1), 300),
                check=False,
            )
        if result.returncode != 0:
            detail = _redact_private_text(_command_detail(result), redactions)
            raise SkyPilotSubmitError(
                f"SkyPilot controller health check failed: {detail}"
                + _controller_health_remedy(detail)
            )
        controllers = _jobs_controller_statuses(result.stdout)
        # A prior queue read can create exactly one INIT row before a controller
        # pod exists. Treat that exact isolated row as absent so its first
        # launch can create the pod; all other INIT rows remain unhealthy.
        if execution_probe is not None and len(controllers) == 1:
            init_name, init_status = controllers[0]
            user_id = str(env.get("SKYPILOT_USER_ID") or "").strip()
            expected_init_name = (
                f"{JOBS_CONTROLLER_PREFIX}{user_id}"
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", user_id)
                else ""
            )
            if (
                init_status.upper() == "INIT"
                and expected_init_name
                and init_name == expected_init_name
            ):
                init_probe = execution_probe(init_name)
                if (
                    not init_probe.healthy
                    and init_probe.outcome == "head_pod_ambiguous"
                    and init_probe.pod_count == 0
                ):
                    return ControllerHealthResult(
                        ControllerState.ABSENT,
                        init_name,
                        ControllerExecutionProbe(
                            True, "controller_absent", pod_count=0
                        ),
                    )
        if require_existing and not controllers:
            last_summary = "no jobs-controller found"
            unhealthy = []
        else:
            unhealthy = [
                (name, status)
                for name, status in controllers
                if status.upper() not in READY_CONTROLLER_STATUSES
            ]
            if not unhealthy:
                if not controllers:
                    return ControllerHealthResult(ControllerState.ABSENT)
                statuses = {status.upper() for _name, status in controllers}
                state = (
                    ControllerState.UP
                    if HEALTHY_CONTROLLER_STATUS in statuses
                    else ControllerState.STOPPED
                )
                expected_name = ""
                user_id = str(env.get("SKYPILOT_USER_ID") or "").strip()
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", user_id):
                    candidate = f"{JOBS_CONTROLLER_PREFIX}{user_id}"
                    if any(name == candidate for name, _status in controllers):
                        expected_name = candidate
                if not expected_name:
                    candidates = [
                        name
                        for name, status in controllers
                        if state is ControllerState.STOPPED
                        or status.upper() == HEALTHY_CONTROLLER_STATUS
                    ]
                    if len(candidates) == 1:
                        expected_name = candidates[0]
                    elif execution_probe is not None:
                        raise SkyPilotSubmitError(
                            "SkyPilot controller execution health is ambiguous: "
                            "multiple ready jobs controllers are cached and no exact "
                            "SKYPILOT_USER_ID selects one. Refusing to probe or launch."
                        )
                probe_result = checked_execution_probe(state, expected_name)
                if (
                    state in {ControllerState.UP, ControllerState.STOPPED}
                    and probe_result is not None
                    and probe_result.outcome == "controller_absent"
                ):
                    # A cached UP/STOPPED row with no execution pod is absent
                    # for the first launch. Returning its cached state would
                    # issue the queue query that causes the INIT deadlock.
                    return ControllerHealthResult(
                        ControllerState.ABSENT, expected_name, probe_result
                    )
                if probe_result is None or probe_result.healthy:
                    return ControllerHealthResult(state, expected_name, probe_result)
                last_summary = (
                    f"{expected_name}=UP but {probe_result.outcome}: "
                    f"{probe_result.error or 'controller head pod unavailable'}"
                )
                unhealthy = [(expected_name, "UP_NO_READY_HEAD_POD")]
            last_summary = ", ".join(
                f"{name}={status or 'UNKNOWN'}" for name, status in unhealthy
            )
        if time.monotonic() >= deadline:
            # Name the controller that is actually unhealthy: pointing `sky down`
            # at the first of several cached controllers (or at a placeholder when
            # none exists) tears down the wrong thing.
            stuck = [name for name, _status in unhealthy]
            remedy = (
                f" If it is stuck/stale, tear it down with `sky down {stuck[0]}` "
                "(it is recreated on the next launch)."
                if stuck
                else " A launch creates one, so retry the submit; if it keeps failing, "
                "check `sky check` and your kube context."
            )
            raise SkyPilotSubmitError(
                "SkyPilot jobs controller not healthy before launch: "
                f"{_redact_private_text(last_summary, redactions)}.{remedy}"
            )
        time.sleep(max(interval, 0.1))


_CONTROLLER_NAME_RE = re.compile(r"\bsky-jobs-controller-[A-Za-z0-9][A-Za-z0-9-]*\b")


def _can_ignore_foreign_controller_refresh(
    result: subprocess.CompletedProcess[str], env: Mapping[str, str]
) -> bool:
    """Whether a failed refresh names only another explicit user's controller."""

    user_id = str(env.get("SKYPILOT_USER_ID", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", user_id):
        return False
    detail = f"{result.stdout or ''}\n{result.stderr or ''}"
    if "ClusterOwnerIdentityMismatchError" not in detail:
        return False
    referenced = set(_CONTROLLER_NAME_RE.findall(detail))
    expected = f"{JOBS_CONTROLLER_PREFIX}{user_id}"
    return bool(referenced) and expected not in referenced


# Signals that `sky status` failed because a *cached* controller still points at
# infrastructure that is gone (a kubeconfig from another setup, a deleted
# cluster, a renamed context) rather than because of a transient error.
_STALE_CONTROLLER_SIGNALS = (
    "kubeconfig",
    "kube-config",
    "not found in kubeconfig",
    "invalid kube-context",
    "kubernetes context",
    "credentials not found",
    "cachedclusterunavailable",
    "clusterstatusfetchingerror",
)
# Transport/filesystem errors that also describe unrelated failures — an API
# server that is not running, a missing ~/.sky config. They only point at a stale
# controller when the same message also names a controller or a kube context;
# alone they would send the operator to `sky down` for something else entirely.
_AMBIGUOUS_STALE_SIGNALS = (
    "no such file or directory",
    "unable to connect",
    "connection refused",
)
_CONTROLLER_CONTEXT_SIGNALS = (
    "kubeconfig",
    "kube-config",
    "kube-context",
    "kubernetes",
    "sky-jobs-controller",
)
_KUBECONFIG_PATH_RE = re.compile(r"[\w./~-]*kubeconfig[\w./-]*")


def _referenced_kubeconfig_path(detail: str) -> str:
    """Return the kubeconfig *path* named in *detail*, or "".

    SkyPilot's message mentions the bare word "kubeconfig" several times before
    the actual file, so pick the longest match that looks like a path.
    """
    candidates = [
        match
        for match in _KUBECONFIG_PATH_RE.findall(str(detail or ""))
        if "/" in match
    ]
    return max(candidates, key=len) if candidates else ""


def _looks_like_stale_controller(lowered: str) -> bool:
    if any(signal in lowered for signal in _STALE_CONTROLLER_SIGNALS):
        return True
    return any(signal in lowered for signal in _AMBIGUOUS_STALE_SIGNALS) and any(
        signal in lowered for signal in _CONTROLLER_CONTEXT_SIGNALS
    )


def _controller_health_remedy(detail: str) -> str:
    """Return actionable remediation text for a failed controller health check.

    A stale managed-jobs controller cached from an unrelated NPA setup (pointing
    at a kubeconfig that no longer exists) surfaced only as a raw `sky status`
    stack trace, with nothing telling the operator that the fix is to purge the
    controller or repoint KUBECONFIG.
    """

    lowered = str(detail or "").lower()
    if not _looks_like_stale_controller(lowered):
        return ""
    lines = [
        "",
        "",
        "This usually means a cached SkyPilot managed-jobs controller "
        "(sky-jobs-controller-*) still points at infrastructure from another "
        "setup. To recover:",
    ]
    referenced = _referenced_kubeconfig_path(detail)
    if referenced:
        lines.append(
            f"  - the referenced kubeconfig is {referenced}; provision or "
            "restore that cluster (`npa cluster up` / `npa provision-if-absent "
            "--project <alias>`), or point KUBECONFIG at the cluster you want."
        )
    else:
        lines.append(
            "  - point KUBECONFIG at the cluster you want, or provision one "
            "with `npa cluster up` / `npa provision-if-absent --project <alias>`."
        )
    lines.extend(
        [
            "  - list what SkyPilot has cached: `sky status -r` (refresh) or "
            "`sky status` (SkyPilot 0.12 has no `--all` for `sky status`).",
            "  - purge the stale controller: `sky down sky-jobs-controller-<id>` "
            "(it is recreated on the next launch).",
            "  - if `sky status -r` still reports nothing useful, the API server is "
            "holding the stale state: `sky api stop && sky api start`, then retry.",
            "  - target a specific context explicitly with "
            "`npa workbench workflow submit ... --infra k8s/<context>`.",
        ]
    )
    return "\n".join(lines)


def _jobs_controller_statuses(output: str) -> list[tuple[str, str]]:
    payload = _json_payload_from_output(output)
    if payload is None:
        raise SkyPilotSubmitError(
            "SkyPilot controller health check returned non-json output"
        )
    raw_clusters: Any
    if isinstance(payload, list):
        raw_clusters = payload
    elif isinstance(payload, dict):
        raw_clusters = payload.get("clusters", payload.get("jobs", []))
    else:
        raw_clusters = []
    clusters = raw_clusters if isinstance(raw_clusters, list) else []
    controllers = []
    for cluster in clusters or []:
        if not isinstance(cluster, dict):
            continue
        name = str(cluster.get("name") or cluster.get("cluster") or "")
        if not name.startswith(JOBS_CONTROLLER_PREFIX):
            continue
        status = str(cluster.get("status") or cluster.get("cluster_status") or "")
        controllers.append((name, status.upper()))
    return controllers


def _json_payload_from_output(output: str) -> Any | None:
    return parse_single_json_document(output)


def _load_yaml_documents(path: Path) -> tuple[bytes, list[dict[str, Any]]]:
    profile_bytes = path.read_bytes()
    docs = [
        doc
        for doc in yaml.safe_load_all(profile_bytes.decode("utf-8"))
        if doc is not None
    ]
    if not all(isinstance(doc, dict) for doc in docs):
        raise ValueError("SkyPilot YAML documents must be mappings")
    return profile_bytes, docs


def _execution_preflight(*args, **kwargs):
    """Provider boundary kept explicit for command-shape unit fixtures."""
    from npa.execution_preflight import preflight_skypilot_submission

    return preflight_skypilot_submission(*args, **kwargs)


def _controller_config_for_execution(base_config, *, controller_backend, infra):
    from npa.orchestration.skypilot.pod_runtime import with_kubernetes_runtime_pins

    configured = ((base_config.get("jobs") or {}).get("controller") or {}).get(
        "resources"
    ) or {}
    config = apply_controller_override(
        base_config,
        controller_backend=controller_backend,
        controller_region=_controller_region_from_infra(infra, controller_backend),
    )
    if controller_backend == "nebius" and not configured.get("region"):
        # apply_controller_override's legacy default region is not an explicit
        # operator target. The native preflight pins the selected NPA project
        # region; an explicitly configured different region remains an error.
        config["jobs"]["controller"]["resources"].pop("region", None)
    if controller_backend == "kubernetes" or infra.startswith(("k8s/", "kubernetes/")):
        config = with_kubernetes_runtime_pins(config)
    return config


def _load_base_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        return {}
    if not config_path.exists():
        raise SkyPilotConfigError(
            f"SkyPilot global config does not exist: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"SkyPilot global config must be a mapping: {config_path}")
    data.pop("name", None)
    return data


def _chmod_owner_only(path: Path, *, is_dir: bool = False) -> None:
    """Best-effort ``chmod`` to owner-only (0700 dir / 0600 file).

    The submission dir holds the rendered task YAML and generated SkyPilot config,
    which can carry registry/docker auth and S3 creds. ``write_text`` /
    ``mkdir`` honor the umask (commonly world-readable), so tighten explicitly.
    """
    try:
        path.chmod(0o700 if is_dir else 0o600)
    except OSError:  # pragma: no cover - unusual filesystems (e.g. mounted FAT)
        pass


def _private_file_identity(path: Path) -> tuple[int, int, int, int, str]:
    """Read one no-follow regular file and bind its identity plus bytes."""

    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        before = os.fstat(descriptor)
        payload = b""
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            payload += chunk
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) & 0o077
        or before.st_size != len(payload)
        or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
    ):
        raise SkyPilotSubmitError(
            "SkyPilot submission artifact is not stable and owner-private"
        )
    return (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
        hashlib.sha256(payload).hexdigest(),
    )


def _submission_dir(run_id: str, isolated_config_dir: Path | None) -> Path:
    if isolated_config_dir is None:
        # Successful submissions return this path for debugging; exception paths
        # remove it via _cleanup_owned_submission_dir.
        root = Path(tempfile.mkdtemp(prefix=f"npa-skypilot-{run_id}-"))
    else:
        # Keep each attempt immutable.  LIBERO submissions are tightened to
        # mode 0400 after preparation, so reusing ``submissions/<run_id>``
        # would make an exact-run resume fail while overwriting its evidence.
        attempts_root = Path(isolated_config_dir) / "submissions"
        attempts_root.mkdir(parents=True, exist_ok=True)
        first_attempt = attempts_root / run_id
        try:
            first_attempt.mkdir(mode=0o700)
            root = first_attempt
        except FileExistsError:
            root = Path(tempfile.mkdtemp(prefix=f"{run_id}-retry-", dir=attempts_root))
    root.mkdir(parents=True, exist_ok=True)
    _chmod_owner_only(root, is_dir=True)
    return root


def _verified_job_id(
    parsed: str,
    job_name: str,
    *,
    env: dict[str, str],
    sky_executable: str,
    cwd: str | None,
) -> str:
    """Cross-check the scraped job id against the job NAME we just launched.

    Costs one extra `sky jobs queue` call per submit. That is deliberate — polling the
    wrong job is how a running GPU job gets abandoned — but it is bounded (short
    timeout) and can be disabled with ``NPA_SKYPILOT_VERIFY_JOB_ID=0`` for callers that
    submit in a tight loop and accept the risk.

    ``sky jobs launch`` streams from the API server, and a flaky/restarting server can
    leave a previous request's ``Job submitted, ID: N`` in the output. Callers then poll
    somebody else's job: observed live twice — a runtime wave declared CANCELLED while
    its real job kept four GPUs busy, and a live e2e case reported FAILED by reading the
    *previous* spec's job. The name is authoritative; the parsed id is only trusted when
    the queue agrees.
    """

    import os as _os

    if str(_os.environ.get("NPA_SKYPILOT_VERIFY_JOB_ID", "1")).strip().lower() in {
        "0",
        "false",
        "no",
    }:
        return parsed
    try:
        result = subprocess.run(
            [sky_executable, "jobs", "queue", "--all", "--output", "json"],
            env=env,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=60,
            check=False,
        )
        if result.returncode != 0:
            return parsed
        if verified_structured_queue_rows(result) is None:
            return parsed
        ids = parse_job_ids_by_name(result.stdout, job_name)
    except Exception:  # noqa: BLE001 - never fail a successful submit over a lookup
        return parsed
    if not ids:
        return parsed
    # ``parse_job_ids_by_name`` returns newest first. A repeated workflow wave
    # legitimately reuses its deterministic name, so an older cancelled id can
    # still be present in ``ids`` and in stale launch output. Only trust the
    # parsed id when it names the newest match.
    if parsed == ids[0]:
        return parsed
    return ids[0]


def _parse_job_id(output: str) -> str:
    for pattern in (r"Job submitted,\s*ID:\s*([0-9]+)", r"Managed Job ID:\s*([0-9]+)"):
        match = re.search(pattern, output)
        if match:
            return match.group(1)
    return ""


def _cleanup_owned_submission_dir(path: Path | None) -> None:
    if path is not None:
        shutil.rmtree(path, ignore_errors=True)


def _submit_failure_prefix(
    result: subprocess.CompletedProcess[str], detail: str
) -> str:
    state, _category = classify_failure(
        phase="launch", stdout=result.stdout or "", stderr=result.stderr or ""
    )
    if state is EvidenceState.TRANSIENT_UNAVAILABLE:
        return "SkyPilot transport failure during jobs launch"
    if _looks_like_auth_error(detail):
        return "SkyPilot auth failure during jobs launch"
    return "sky jobs launch failed"


def _format_submit_error(
    cmd: Sequence[str],
    result: subprocess.CompletedProcess[str],
    *,
    streamed: Sequence[SkyPilotDiagnosis] = (),
) -> str:
    detail = _command_detail(result)
    prefix = _submit_failure_prefix(result, detail)
    # `sky status --refresh` exits 0 while merely *warning* about clusters it
    # cannot refresh, so a controller cached against a dead kubeconfig gets past
    # the health check and fails here instead (CachedClusterUnavailable). Attach
    # the same NPA-level recovery steps.
    pod_config_remedy = _pod_config_error_remedy(detail)
    message = (
        f"{prefix}: {' '.join(cmd)}: {detail}"
        + pod_config_remedy
        + _controller_health_remedy(detail)
    )
    diagnoses = list(streamed)
    diagnosis = diagnose_skypilot_output(
        f"{result.stdout or ''}\n{result.stderr or ''}"
    )
    if diagnosis is not None and all(item.code != diagnosis.code for item in diagnoses):
        diagnoses.append(diagnosis)
    for item in diagnoses:
        # The pod_config case already has a dedicated remedy above; do not say it twice.
        if item.code == "kubernetes_client_pod_config" and pod_config_remedy:
            continue
        message = f"{message}\n{item.render()}"
    return message


def _looks_like_pod_config_error(detail: str) -> bool:
    """Detect the SkyPilot/kubernetes-client pod_config type-resolution failure.

    A too-new ``kubernetes`` client makes SkyPilot 0.12.x fail to render the jobs
    controller pod with ``Invalid pod_config … No module named
    'kubernetes.client.models.dict[str, str]'``. The controller retries this
    *forever* (it is neither a quota nor a capacity problem), so a submit hangs
    with almost no feedback.
    """
    normalized = detail.lower()
    if "invalid pod_config" in normalized:
        return True
    if "kubernetes.client.models" in normalized:
        return True
    return "no module named" in normalized and "kubernetes" in normalized


def _pod_config_error_remedy(detail: str) -> str:
    if not _looks_like_pod_config_error(detail):
        return ""
    return (
        "\n\nThis is a SkyPilot/kubernetes-client incompatibility (the pod_config "
        "type resolver fails with 'No module named kubernetes.client.models…'), not "
        "a cluster/quota problem — the jobs controller retries it indefinitely, so a "
        "submit appears to hang. Rebuild the isolated SkyPilot runtime so its "
        "kubernetes client matches SkyPilot: `npa skypilot uninstall && npa skypilot "
        "bootstrap` (or `pip install 'kubernetes<31'` into ~/.npa/skypilot-venv), then "
        "re-submit."
    )


def _command_detail(result: subprocess.CompletedProcess[str]) -> str:
    return result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"


def _looks_like_auth_error(detail: str) -> bool:
    normalized = detail.lower()
    return any(
        token in normalized
        for token in (
            "auth",
            "credential",
            "unauthorized",
            "forbidden",
            "permission denied",
            "401",
            "403",
        )
    )


def _queue_row_job_id(row: Mapping[str, Any]) -> str:
    """Read a positive managed-job identifier without coercing malformed values."""

    value = row.get("job_id", row.get("id"))
    if type(value) is int and value > 0:
        return str(value)
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        return value
    return ""


def _queue_verification_error(
    result: subprocess.CompletedProcess[str], reason: str
) -> str:
    """Expose bounded, redacted diagnostics without treating them as job evidence."""

    from npa.verification import sanitize_reason

    diagnostics = []
    for stream, output in (("stdout", result.stdout), ("stderr", result.stderr)):
        if output.strip():
            diagnostics.append(f"{stream}: {sanitize_reason(output, limit=300)}")
    detail = "; ".join(diagnostics) or "no queue output"
    return (
        f"SkyPilot queue response does not verify managed-job state ({reason}). "
        "Check SkyPilot client/controller configuration and restore queue access "
        f"before resuming. {detail}"
    )


def _status_from_queue_payload(
    output: str, job_id: str, *, expected_job_name: str = ""
) -> str:
    jobs = queue_rows_from_output(output)
    if jobs is None:
        return ""
    return _status_from_queue_rows(jobs, job_id, expected_job_name=expected_job_name)


def _status_from_queue_rows(
    jobs: list[dict[str, Any]], job_id: str, *, expected_job_name: str = ""
) -> str:
    """Return the aggregate state for one job in verified SkyPilot queue rows."""

    statuses = []
    for job in jobs:
        current_id = _queue_row_job_id(job)
        if current_id == str(job_id) and (
            not expected_job_name or str(job.get("job_name") or "") == expected_job_name
        ):
            statuses.append(str(job.get("status") or "").upper())
    if not statuses:
        return ""
    active_statuses = ("RUNNING", "RECOVERING", "STARTING", "PENDING", "CANCELLING")
    if any(
        status != "SUCCEEDED"
        and status not in active_statuses
        and not is_terminal_failure_job_status(status)
        for status in statuses
    ):
        return "UNKNOWN"
    for status in active_statuses:
        if status in statuses:
            return status
    if all(status == "SUCCEEDED" for status in statuses):
        return "SUCCEEDED"
    if all(
        status == "SUCCEEDED" or is_terminal_failure_job_status(status)
        for status in statuses
    ):
        return next(
            status for status in statuses if is_terminal_failure_job_status(status)
        )
    return "UNKNOWN"
