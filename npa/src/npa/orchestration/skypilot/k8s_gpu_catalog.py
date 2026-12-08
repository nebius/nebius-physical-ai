"""Managed-Kubernetes GPU catalog discovery for SkyPilot-backed submits.

Kubernetes clusters do not advertise the short marketing GPU names that workflow
specs are written against. SkyPilot derives its accelerator name from the node's
GPU labels, so the same physical card can surface as ``RTX6000`` (Nebius label),
``RTXPRO-6000-BLACKWELL-SERVER-EDITION`` (NVIDIA GPU-feature-discovery label), or
nothing at all while the GPU operator is still labelling nodes. A spec pinned to
``RTXPRO6000`` then fails prechecks with no hint about the name to use instead.

This module reads what the cluster actually advertises (``sky show-gpus``) and
maps a requested accelerator onto it, including the per-node quantity limit that
makes ``NAME:2`` unschedulable on a fleet of single-GPU nodes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import uuid

from npa.literal_values import require_boolean
from npa.orchestration.skypilot._bin import SkyBin, resolve_sky_bin
from npa.orchestration.skypilot.gpu_catalog import (
    AcceleratorRequest,
    parse_accelerator_request,
)

DEFAULT_DISCOVERY_TIMEOUT_SECONDS = 180
DEFAULT_READINESS_TIMEOUT_SECONDS = 600
DEFAULT_READINESS_POLL_SECONDS = 10.0


class KubernetesGpuCatalogError(RuntimeError):
    """Raised when the live Kubernetes GPU catalog cannot be discovered."""


class PendingGpuPlacementError(KubernetesGpuCatalogError):
    """Active unbound GPU demand makes shared placement indeterminate."""


class SkyPilotGpuLabelError(KubernetesGpuCatalogError):
    """Signal that native capacity fits but reviewed SkyPilot labels do not.

    Args:
        *args: Error context retained in the exception's diagnostic text.
    Returns:
        None.
    Raises:
        None.
    """


class UnsatisfiableAcceleratorError(ValueError):
    """Raised when a requested accelerator cannot be scheduled on the cluster."""


class PermanentlyUnsatisfiableAcceleratorError(UnsatisfiableAcceleratorError):
    """Raised when more discovery time cannot make the request schedulable."""


class TemporarilyUnavailableAcceleratorError(UnsatisfiableAcceleratorError):
    """A supported shape must wait for existing cluster capacity.

    Args:
        None. Inherits the exception message constructor.
    Returns:
        None.
    Raises:
        None.
    """


Kubeconfig = str | os.PathLike[str] | None


def exact_kubernetes_context_config(context: str) -> str:
    """Return SkyPilot's exact single-context configuration override."""

    exact_context = str(context or "").strip()
    if not exact_context:
        return ""
    allowed_contexts = json.dumps([exact_context], separators=(",", ":"))
    return f"kubernetes.allowed_contexts={allowed_contexts}"


def _kubeconfig_env(kubeconfig: Kubeconfig) -> dict[str, str] | None:
    if kubeconfig is None or not os.fspath(kubeconfig).strip():
        return None
    env = os.environ.copy()
    env["KUBECONFIG"] = str(Path(kubeconfig).expanduser())
    return env


@contextmanager
def _validation_scope_recovery_lock(scope: Path):
    """Serialize a narrow stale-validation-state recovery for one scope."""

    lock_path = scope / ".validation-recovery.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def _recover_idle_validation_scope(
    scope: Path,
    *,
    context: str,
    kubeconfig_path: Path,
    user_id: str,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    stop_api: Callable[[Path], None] | None = None,
) -> bool:
    """Archive stale validation runtime only after exact controller absence.

    GPU catalog discovery owns a separate SkyPilot API scope.  That API has no
    workload authority except its deterministic jobs-controller pod, so an
    identity-bound stopped receipt may be retired only when the exact controller
    pod selector proves empty.  Query failure and any live pod fail closed.
    """

    expected_user_id = str(user_id or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", expected_user_id):
        return False
    if scope.is_symlink() or not scope.is_dir():
        return False
    command = [
        "kubectl",
        "--kubeconfig",
        str(kubeconfig_path),
        "--context",
        str(context),
        "get",
        "pods",
        "--all-namespaces",
        "--selector",
        f"skypilot-cluster-name=sky-jobs-controller-{expected_user_id}",
        "--output",
        "json",
    ]
    try:
        result = runner(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30,
            check=False,
            env=_kubeconfig_env(kubeconfig_path),
        )
        payload = json.loads(result.stdout or "{}") if result.returncode == 0 else {}
        pods = payload.get("items") if isinstance(payload, dict) else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    if not isinstance(pods, list) or pods:
        return False

    from npa.orchestration.skypilot import local_api

    stop = stop_api or local_api.stop_isolated_api
    try:
        with _validation_scope_recovery_lock(scope):
            # Recheck while holding the lock: a recovery is only safe for an
            # exact empty selector, never because a prior read happened to be
            # empty.
            result = runner(
                command,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
                check=False,
                env=_kubeconfig_env(kubeconfig_path),
            )
            payload = (
                json.loads(result.stdout or "{}") if result.returncode == 0 else {}
            )
            pods = payload.get("items") if isinstance(payload, dict) else None
            if not isinstance(pods, list) or pods:
                return False
            stop(scope)
            archive = scope / f"retired-{uuid.uuid4().hex}"
            archive.mkdir(mode=0o700)
            for name in ("home", "sky-runtime", "local-api", "client-config.yaml"):
                source = scope / name
                if source.exists() or source.is_symlink():
                    os.replace(source, archive / name)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return True


def _is_stale_validation_api_error(error: Exception) -> bool:
    """Return whether an idle validation API receipt may be safely retired."""

    detail = str(error).lower()
    markers = (
        "recovery requires the original executing identity and credential configuration",
        "recovery requires the original selected npa configuration",
        "running isolated skypilot api has a different executing identity",
        "running isolated skypilot api has a different verified configuration",
        "credential configuration changed after verification",
        "verified configuration changed on disk",
        "process environment disagrees with its ownership record",
    )
    return any(marker in detail for marker in markers)


def kubernetes_sky_environment(
    *,
    context: str,
    kubeconfig: Kubeconfig,
    sky_executable: str,
) -> dict[str, str]:
    """Bind cluster checks and discovery to one exact owned API session."""
    env = _kubeconfig_env(kubeconfig) or os.environ.copy()
    from npa.orchestration.skypilot._bin import resolve_isolated_config_dir
    from npa.orchestration.skypilot.cluster_validation import current_validation_session

    session = current_validation_session()
    isolated_root = resolve_isolated_config_dir()
    if session is None and isolated_root is None:
        return env
    selected = str(kubeconfig or env.get("KUBECONFIG") or "").strip()
    if not selected or not str(context).strip():
        raise KubernetesGpuCatalogError(
            "Isolated SkyPilot discovery requires an exact kubeconfig and context"
        )
    kubeconfig_path = Path(selected).expanduser().resolve(strict=True)
    env["KUBECONFIG"] = str(kubeconfig_path)
    if session is not None:
        session.require_target(kubeconfig_path, context)
        env["SKYPILOT_USER_ID"] = (
            "npa-"
            + hashlib.sha256(str(session.scope.resolve()).encode()).hexdigest()[:12]
        )
        if session.record.get("project_alias"):
            env["NPA_SKYPILOT_PROJECT"] = session.record["project_alias"]

    identity = hashlib.sha256(
        f"{kubeconfig_path.resolve()}\0{context}".encode()
    ).hexdigest()[:24]
    scope = (
        session.scope
        if session is not None
        else isolated_root / "cluster-validation" / identity
    )
    scope.mkdir(mode=0o700, parents=True, exist_ok=True)
    if scope.is_symlink():
        raise RuntimeError("Cluster validation state must not be a symlink")
    from npa.orchestration.skypilot.cleanup import sky_environment
    from npa.orchestration.skypilot import local_api
    from npa.orchestration.skypilot.local_api import ensure_isolated_api
    import yaml

    # Authenticate an inherited durable-workflow endpoint against its parent
    # state before removing that process-scoped identity from the nested
    # validation environment. The validation scope then creates its own API.
    verified_parent_endpoint = ""
    if session is not None and env.get("SKYPILOT_API_SERVER_ENDPOINT"):
        parent = session.scope.parents[2].resolve()
        local_api.isolated_api_environment(parent, env, recover=False)
        verified_parent_endpoint = str(env["SKYPILOT_API_SERVER_ENDPOINT"])
        for name in (
            "SKYPILOT_API_SERVER_ENDPOINT",
            "NPA_OWNED_SKYPILOT_API_ID",
            "NPA_SKYPILOT_ISOLATED_API_DIR",
            "SKYPILOT_SERVER_PLUGINS_CONFIG",
        ):
            env.pop(name, None)

    validation_user_id = str(env.get("SKYPILOT_USER_ID") or "").strip()
    if not validation_user_id:
        validation_user_id = (
            "npa-" + hashlib.sha256(str(scope.resolve()).encode()).hexdigest()[:12]
        )
    config: dict = {}
    inherited = str(env.get("SKYPILOT_GLOBAL_CONFIG") or "")
    if inherited:
        config = yaml.safe_load(Path(inherited).read_text(encoding="utf-8")) or {}
        if not isinstance(config, dict):
            raise RuntimeError("SkyPilot configuration must be a mapping")
    api_server = config.get("api_server")
    if isinstance(api_server, dict) and verified_parent_endpoint:
        inherited_endpoint = str(api_server.get("endpoint") or "")
        if inherited_endpoint.rstrip("/") == verified_parent_endpoint.rstrip("/"):
            api_server.pop("endpoint", None)
    elif api_server is not None:
        config.pop("api_server", None)
    kubernetes = config.setdefault("kubernetes", {})
    if not isinstance(kubernetes, dict):
        raise RuntimeError("SkyPilot Kubernetes configuration must be a mapping")
    kubernetes["allowed_contexts"] = [context]
    config["allowed_clouds"] = ["kubernetes"]
    from npa.orchestration.skypilot.pod_runtime import with_kubernetes_runtime_pins

    config = with_kubernetes_runtime_pins(config)
    config_bytes = yaml.safe_dump(config, sort_keys=True).encode()
    config_path = scope / "client-config.yaml"
    write_config = False
    try:
        fd = os.open(config_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        write_config = True
    except FileExistsError:
        if config_path.is_symlink() or config_path.read_bytes() != config_bytes:
            if config_path.is_symlink() or not _recover_idle_validation_scope(
                scope,
                context=context,
                kubeconfig_path=kubeconfig_path,
                user_id=validation_user_id,
            ):
                raise RuntimeError(
                    "Cluster validation configuration changed; reconcile its owned API first"
                ) from None
            fd = os.open(config_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            write_config = True
    if write_config:
        with os.fdopen(fd, "wb") as handle:
            handle.write(config_bytes)
            handle.flush()
            os.fsync(handle.fileno())
    env["SKYPILOT_GLOBAL_CONFIG"] = str(config_path)
    base_environment = dict(env)
    # The run controller can legitimately be selected in the parent process,
    # but this read-only validation scope owns a separate local API.  Do not
    # hand a *verified parent* endpoint or server-only binding to
    # ``sky_environment``: ``isolated_api_environment`` correctly rejects an
    # endpoint or plugin file belonging to another scope before it can create
    # this scope's receipt. An unverified explicit binding must remain intact
    # so the normal fail-closed ownership check rejects it rather than hiding
    # it.
    parent_api_root = (
        local_api._isolated_api_root(isolated_root) if isolated_root else None
    )
    parent_record = local_api._read(parent_api_root) if parent_api_root else None
    parent_endpoint = str(base_environment.get("SKYPILOT_API_SERVER_ENDPOINT") or "")
    parent_marker = str(base_environment.get("NPA_SKYPILOT_ISOLATED_API_DIR") or "")
    parent_plugins = str(base_environment.get("SKYPILOT_SERVER_PLUGINS_CONFIG") or "")
    parent_api_id = str(base_environment.get("NPA_OWNED_SKYPILOT_API_ID") or "")
    parent_is_server = str(base_environment.get("IS_SKYPILOT_SERVER") or "")
    if (
        parent_record is not None
        and parent_endpoint == local_api._endpoint(parent_record)
        and parent_marker == str(isolated_root.resolve())
        and parent_plugins == str(parent_api_root / "server-plugins.yaml")
        and parent_api_id == str(parent_record["marker"])
        and parent_is_server == "true"
    ):
        for key in (
            "SKYPILOT_API_SERVER_ENDPOINT",
            "SKYPILOT_SERVER_PLUGINS_CONFIG",
            "NPA_OWNED_SKYPILOT_API_ID",
            "IS_SKYPILOT_SERVER",
            "NPA_SKYPILOT_ISOLATED_API_DIR",
        ):
            base_environment.pop(key, None)

    def start_validation_api() -> dict[str, str]:
        validation_env = sky_environment(scope, environment=base_environment)
        ensure_isolated_api(
            isolated_dir=scope,
            sky_executable=sky_executable,
            environment=local_api.owned_api_health_environment(scope, validation_env),
            cwd=str(scope),
        )
        return validation_env

    try:
        return start_validation_api()
    except local_api.IsolatedApiError as exc:
        if not _is_stale_validation_api_error(
            exc
        ) or not _recover_idle_validation_scope(
            scope,
            context=context,
            kubeconfig_path=kubeconfig_path,
            user_id=validation_user_id,
        ):
            raise
        # Recovery archives the client configuration along with the stale API.
        # Recreate the same verified bytes before starting its replacement.
        with open(
            config_path, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
        ) as handle:
            handle.write(config_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        return start_validation_api()


def _kubectl_failure(*, action: str, returncode: int, output: str) -> str:
    """Classify kubectl failures without echoing raw private resource details."""

    lowered = str(output or "").casefold()
    if "forbidden" in lowered or "cannot list resource" in lowered:
        return (
            f"Kubernetes RBAC denied {action} in the exact context; grant the "
            "operator get/list access to nodes and patch/update access when label "
            "repair is requested"
        )
    if "unauthorized" in lowered or "authentication" in lowered:
        return (
            f"Kubernetes authentication failed while {action} in the exact context; "
            "refresh the selected kubeconfig credentials"
        )
    return (
        f"kubectl failed while {action} in the exact context (exit {returncode}); "
        "verify the selected kubeconfig, context, API reachability, and node RBAC"
    )


@dataclass(frozen=True)
class KubernetesGpuCatalog:
    """Accelerators a Kubernetes cluster advertises, with per-node quantities."""

    quantities_by_accelerator: dict[str, frozenset[int]]
    context: str = ""
    raw_output: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.quantities_by_accelerator

    def format_available(self) -> str:
        entries = []
        for name in sorted(self.quantities_by_accelerator, key=str.casefold):
            quantities = ", ".join(
                str(quantity)
                for quantity in sorted(self.quantities_by_accelerator[name])
            )
            entries.append(f"{name}:{{{quantities}}}")
        return "; ".join(entries) if entries else "none"

    def max_per_node(self, name: str) -> int:
        quantities = self.quantities_by_accelerator.get(name) or frozenset()
        return max(quantities) if quantities else 0


@dataclass(frozen=True)
class KubernetesGpuNode:
    """Per-node schedulable/free GPU evidence used by gang preflight."""

    name: str
    ready: bool
    schedulable: bool
    products: tuple[str, ...]
    capacity: int
    allocatable: int
    committed: int
    free: int
    exclusion: str = ""
    allocatable_cpu_millis: int = 0
    committed_cpu_millis: int = 0
    free_cpu_millis: int = 0
    allocatable_memory_bytes: int = 0
    committed_memory_bytes: int = 0
    free_memory_bytes: int = 0
    allocatable_pods: int = 0
    committed_pods: int = 0
    free_pod_slots: int = 0
    labels: tuple[tuple[str, str], ...] = ()
    allocatable_ephemeral_storage_bytes: int = 0
    committed_ephemeral_storage_bytes: int = 0
    free_ephemeral_storage_bytes: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "ready": self.ready,
            "schedulable": self.schedulable,
            "products": list(self.products),
            "capacity": self.capacity,
            "allocatable": self.allocatable,
            "committed": self.committed,
            "free": self.free,
            "exclusion": self.exclusion,
            "allocatable_cpu_millis": self.allocatable_cpu_millis,
            "committed_cpu_millis": self.committed_cpu_millis,
            "free_cpu_millis": self.free_cpu_millis,
            "allocatable_memory_bytes": self.allocatable_memory_bytes,
            "committed_memory_bytes": self.committed_memory_bytes,
            "free_memory_bytes": self.free_memory_bytes,
            "allocatable_pods": self.allocatable_pods,
            "committed_pods": self.committed_pods,
            "free_pod_slots": self.free_pod_slots,
            "labels": dict(self.labels),
            "allocatable_ephemeral_storage_bytes": self.allocatable_ephemeral_storage_bytes,
            "committed_ephemeral_storage_bytes": self.committed_ephemeral_storage_bytes,
            "free_ephemeral_storage_bytes": self.free_ephemeral_storage_bytes,
        }


@dataclass(frozen=True)
class KubernetesGpuInventory:
    """Provider-independent Kubernetes GPU readiness evidence."""

    context: str
    ready_nodes: int
    eligible_gpu_nodes: int
    capacity: int
    allocatable: int
    products: tuple[str, ...]
    node_labels: dict[str, dict[str, str]]
    error: str = ""
    nodes: tuple[KubernetesGpuNode, ...] = ()
    unbound_pending_gpu_pods: int = 0
    unbound_pending_gpu_requests: int = 0
    # Keep Kubernetes label keys: marketing-name aliases do not establish
    # whether a pending pod can bind a particular candidate node.
    unbound_pending_gpu_selectors: tuple[tuple[dict[str, str], int], ...] = ()
    diagnostics: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        product = (
            self.products[0]
            if len(self.products) == 1
            else "multiple"
            if self.products
            else "unknown/unlabeled"
        )
        return {
            "context": self.context,
            "ready_nodes": self.ready_nodes,
            "eligible_gpu_nodes": self.eligible_gpu_nodes,
            "capacity": self.capacity,
            "allocatable": self.allocatable,
            "allocatable_gpus": self.allocatable,
            "products": list(self.products),
            "accelerator_product": product,
            "label_readiness": "ready"
            if self.products or self.allocatable == 0
            else "blocked_missing_product_label",
            "node_labels": self.node_labels,
            "error": self.error,
            "diagnostics": list(self.diagnostics),
            "nodes": [node.to_dict() for node in self.nodes],
            "unbound_pending_gpu_pods": self.unbound_pending_gpu_pods,
            "unbound_pending_gpu_requests": self.unbound_pending_gpu_requests,
            "unbound_pending_gpu_selectors": [
                list(entry) for entry in self.unbound_pending_gpu_selectors
            ],
        }


def _gpu_quantity(container: object) -> int:
    if not isinstance(container, dict):
        return 0
    resources = container.get("resources") or {}
    if not isinstance(resources, dict):
        return 0
    requests = resources.get("requests") or {}
    limits = resources.get("limits") or {}
    raw = (
        requests.get("nvidia.com/gpu", limits.get("nvidia.com/gpu", 0))
        if isinstance(requests, dict) and isinstance(limits, dict)
        else 0
    )
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        raise KubernetesGpuCatalogError(f"invalid pod nvidia.com/gpu request {raw!r}")


def _cpu_millis(raw: object) -> int:
    value = str(raw or "0").strip()
    try:
        if value.endswith("m"):
            return max(0, int(Decimal(value[:-1])))
        if value.endswith("u"):
            return max(0, int(Decimal(value[:-1]) / 1000))
        if value.endswith("n"):
            return max(0, int(Decimal(value[:-1]) / 1_000_000))
        return max(0, int(Decimal(value) * 1000))
    except (InvalidOperation, ValueError) as exc:
        raise KubernetesGpuCatalogError(
            f"invalid Kubernetes CPU quantity {raw!r}"
        ) from exc


_MEMORY_FACTORS = {
    "Ki": 1024,
    "Mi": 1024**2,
    "Gi": 1024**3,
    "Ti": 1024**4,
    "Pi": 1024**5,
    "Ei": 1024**6,
    "k": 1000,
    "M": 1000**2,
    "G": 1000**3,
    "T": 1000**4,
    "P": 1000**5,
    "E": 1000**6,
    "K": 1000,
    "m": Decimal("0.001"),
}


def _memory_bytes(raw: object) -> int:
    value = str(raw or "0").strip()
    suffix = next((item for item in _MEMORY_FACTORS if value.endswith(item)), "")
    number = value[: -len(suffix)] if suffix else value
    try:
        return max(0, int(Decimal(number) * _MEMORY_FACTORS.get(suffix, 1)))
    except (InvalidOperation, ValueError) as exc:
        raise KubernetesGpuCatalogError(
            f"invalid Kubernetes memory quantity {raw!r}"
        ) from exc


def _container_request(container: object, resource: str) -> int:
    if not isinstance(container, dict):
        return 0
    resources = container.get("resources") or {}
    if not isinstance(resources, dict):
        return 0
    requests = resources.get("requests") or {}
    if not isinstance(requests, dict):
        return 0
    raw = requests.get(resource, 0)
    return _cpu_millis(raw) if resource == "cpu" else _memory_bytes(raw)


def _pod_commitment(pod: object) -> tuple[str, int, int, int, int, int]:
    if not isinstance(pod, dict):
        return "", 0, 0, 0, 0, 0
    spec = pod.get("spec") or {}
    status = pod.get("status") or {}
    if not isinstance(spec, dict) or not isinstance(status, dict):
        return "", 0, 0, 0, 0, 0
    if str(status.get("phase") or "") in {"Succeeded", "Failed"}:
        return "", 0, 0, 0, 0, 0
    node_name = str(spec.get("nodeName") or "").strip()
    containers = spec.get("containers") or []
    init_containers = spec.get("initContainers") or []
    regular_gpu = sum(_gpu_quantity(item) for item in containers)
    init_gpu = max(
        (_gpu_quantity(item) for item in spec.get("initContainers") or []),
        default=0,
    )
    overhead = spec.get("overhead") or {}
    return (
        node_name,
        max(regular_gpu, init_gpu),
        _pod_resource_commitment(containers, init_containers, overhead, "cpu"),
        _pod_resource_commitment(containers, init_containers, overhead, "memory"),
        1,
        _pod_resource_commitment(
            containers, init_containers, overhead, "ephemeral-storage"
        ),
    )


def _pod_resource_commitment(containers, init_containers, overhead, resource):
    regular = sum(_container_request(item, resource) for item in containers)
    initial = max(
        (_container_request(item, resource) for item in init_containers), default=0
    )
    raw_overhead = overhead.get(resource, 0) if isinstance(overhead, dict) else 0
    extra = (
        _cpu_millis(raw_overhead) if resource == "cpu" else _memory_bytes(raw_overhead)
    )
    return max(regular, initial) + extra


def _node_is_unschedulable(spec: Mapping[str, object], *, node_name: str) -> bool:
    if "unschedulable" not in spec:
        return False
    value = spec["unschedulable"]
    try:
        return require_boolean(value, field="spec.unschedulable")
    except ValueError as exc:
        raise KubernetesGpuCatalogError(
            f"Kubernetes node {node_name!r} has malformed spec.unschedulable: "
            f"expected an exact boolean when present, got {type(value).__name__}; "
            "refusing to infer node schedulability"
        ) from exc


def discover_kubernetes_gpu_inventory(
    *,
    context: str = "",
    kubeconfig: Kubeconfig = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> KubernetesGpuInventory:
    """Read Ready/schedulable nodes, GPU quantities, and raw product labels.

    Malformed cordon evidence quarantines its node with a diagnostic while
    preserving healthy capacity. If no verified eligible capacity remains,
    report an inventory error rather than claiming a verified zero-GPU pool.
    """

    cmd = ["kubectl"]
    if kubeconfig is not None and os.fspath(kubeconfig).strip():
        cmd.extend(["--kubeconfig", str(Path(kubeconfig).expanduser())])
    if context:
        cmd.extend(["--context", context])
    cmd.extend(["get", "nodes", "-o", "json"])
    execute = runner or subprocess.run
    try:
        result = execute(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
            env=_kubeconfig_env(kubeconfig),
        )
        if result.returncode != 0:
            return KubernetesGpuInventory(
                context,
                0,
                0,
                0,
                0,
                (),
                {},
                _kubectl_failure(
                    action="reading GPU node inventory",
                    returncode=result.returncode,
                    output=result.stderr or result.stdout,
                ),
            )
        payload = json.loads(result.stdout or "{}")
    except (OSError, ValueError, subprocess.SubprocessError):
        return KubernetesGpuInventory(
            context, 0, 0, 0, 0, (), {}, "kubectl node inventory unavailable"
        )
    pod_cmd = ["kubectl"]
    if kubeconfig is not None and os.fspath(kubeconfig).strip():
        pod_cmd.extend(["--kubeconfig", str(Path(kubeconfig).expanduser())])
    if context:
        pod_cmd.extend(["--context", context])
    pod_cmd.extend(["get", "pods", "--all-namespaces", "-o", "json"])
    try:
        pod_result = execute(
            pod_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
            env=_kubeconfig_env(kubeconfig),
        )
        if pod_result.returncode != 0:
            return KubernetesGpuInventory(
                context,
                0,
                0,
                0,
                0,
                (),
                {},
                "kubectl pod inventory failed; free shared GPU capacity is unknown",
            )
        pod_payload = json.loads(pod_result.stdout or "{}")
        committed_by_node: dict[str, tuple[int, int, int, int, int]] = {}
        unbound_pending_gpu_pods = 0
        unbound_pending_gpu_requests = 0
        unbound_pending_gpu_selectors: list[tuple[dict[str, str], int]] = []
        for pod in pod_payload.get("items", []):
            node_name, gpu, cpu, memory, pod_slots, storage = _pod_commitment(pod)
            if node_name:
                prior = committed_by_node.get(node_name, (0, 0, 0, 0, 0))
                committed_by_node[node_name] = (
                    prior[0] + gpu,
                    prior[1] + cpu,
                    prior[2] + memory,
                    prior[3] + pod_slots,
                    prior[4] + storage,
                )
            elif gpu > 0:
                # An unbound active GPU pod has already made a claim on shared
                # capacity, but Kubernetes has not authoritatively chosen which
                # compatible node will satisfy it. Do not pretend every node is
                # still free for a new gang.
                unbound_pending_gpu_pods += 1
                unbound_pending_gpu_requests += gpu
                selector = (pod.get("spec") or {}).get("nodeSelector") or {}
                if not isinstance(selector, dict) or not all(
                    isinstance(key, str) and isinstance(value, str)
                    for key, value in selector.items()
                ):
                    selector = {}
                unbound_pending_gpu_selectors.append((dict(selector), gpu))
    except (OSError, ValueError, subprocess.SubprocessError, KubernetesGpuCatalogError):
        return KubernetesGpuInventory(
            context,
            0,
            0,
            0,
            0,
            (),
            {},
            "kubectl pod inventory unavailable; free shared GPU capacity is unknown",
        )

    ready_nodes = 0
    eligible_nodes = 0
    capacity = 0
    allocatable = 0
    products: set[str] = set()
    labels_by_node: dict[str, dict[str, str]] = {}
    node_records: list[KubernetesGpuNode] = []
    diagnostics: list[str] = []
    for item in payload.get("items", []):
        metadata = item.get("metadata") or {}
        name = str(metadata.get("name") or "")
        spec = item.get("spec", {})
        cordon_error = ""
        if not isinstance(spec, dict):
            cordon_error = (
                f"Kubernetes node {name or '<unnamed>'!r} has malformed spec: "
                "expected an object; refusing to infer node schedulability"
            )
            spec = {}
        else:
            try:
                blocked = _node_is_unschedulable(spec, node_name=name or "<unnamed>")
            except KubernetesGpuCatalogError as exc:
                cordon_error = str(exc)
        if cordon_error:
            diagnostics.append(cordon_error)
            blocked = True
        status = item.get("status") or {}
        ready = any(
            condition.get("type") == "Ready" and condition.get("status") == "True"
            for condition in status.get("conditions") or []
            if isinstance(condition, dict)
        )
        if ready:
            ready_nodes += 1
        disallowed_taint = any(
            str(taint.get("effect") or "") == "NoExecute"
            or (
                str(taint.get("effect") or "") == "NoSchedule"
                and str(taint.get("key") or "") != "nvidia.com/gpu"
            )
            for taint in spec.get("taints") or []
            if isinstance(taint, dict)
        )
        node_allocatable = int(
            (status.get("allocatable") or {}).get("nvidia.com/gpu", 0)
        )
        node_capacity = int((status.get("capacity") or {}).get("nvidia.com/gpu", 0))
        node_cpu = _cpu_millis((status.get("allocatable") or {}).get("cpu", 0))
        node_memory = _memory_bytes((status.get("allocatable") or {}).get("memory", 0))
        node_storage = _memory_bytes(
            (status.get("allocatable") or {}).get("ephemeral-storage", 0)
        )
        try:
            node_pods = max(0, int((status.get("allocatable") or {}).get("pods", 0)))
        except (TypeError, ValueError):
            node_pods = 0
        all_labels = {
            str(key): str(value)
            for key, value in (metadata.get("labels") or {}).items()
        }
        raw_labels = {
            str(key): str(value)
            for key, value in all_labels.items()
            if "gpu" in str(key).casefold() or "accelerator" in str(key).casefold()
        }
        if name:
            labels_by_node[name] = raw_labels
        blocked = blocked or disallowed_taint
        node_products: set[str] = set()
        for key, value in raw_labels.items():
            if (
                key
                in {
                    "nvidia.com/gpu.product",
                    "nebius.com/gpu",
                    "nebius.com/gpu-name",
                    "node.kubernetes.io/instance-type",
                    "skypilot.co/accelerator",
                }
                or "product" in key.casefold()
            ):
                if value:
                    node_products.add(value)
        (
            committed,
            committed_cpu,
            committed_memory,
            committed_pods,
            committed_storage,
        ) = committed_by_node.get(name, (0, 0, 0, 0, 0))
        free = max(0, node_allocatable - committed)
        free_cpu = max(0, node_cpu - committed_cpu)
        free_memory = max(0, node_memory - committed_memory)
        free_pods = max(0, node_pods - committed_pods)
        exclusion = (
            cordon_error
            if cordon_error
            else "not-ready"
            if not ready
            else "cordoned-or-unsupported-taint"
            if blocked
            else "no-allocatable-gpu"
            if node_allocatable <= 0
            else ""
        )
        if name:
            node_records.append(
                KubernetesGpuNode(
                    name=name,
                    ready=ready,
                    schedulable=not blocked,
                    products=tuple(sorted(node_products)),
                    capacity=node_capacity,
                    allocatable=node_allocatable,
                    committed=committed,
                    free=free,
                    exclusion=exclusion,
                    allocatable_cpu_millis=node_cpu,
                    committed_cpu_millis=committed_cpu,
                    free_cpu_millis=free_cpu,
                    allocatable_memory_bytes=node_memory,
                    committed_memory_bytes=committed_memory,
                    free_memory_bytes=free_memory,
                    allocatable_pods=node_pods,
                    committed_pods=committed_pods,
                    free_pod_slots=free_pods,
                    labels=tuple(sorted(all_labels.items())),
                    allocatable_ephemeral_storage_bytes=node_storage,
                    committed_ephemeral_storage_bytes=committed_storage,
                    free_ephemeral_storage_bytes=max(
                        0, node_storage - committed_storage
                    ),
                )
            )
        if ready and not blocked and node_allocatable > 0:
            eligible_nodes += 1
            allocatable += node_allocatable
            capacity += node_capacity
            # Report one canonical product per node. Nebius and GPU Feature
            # Discovery can advertise two aliases for the same physical card;
            # treating both as separate products makes a homogeneous pool look
            # heterogeneous in CLI readiness output.
            product = next(
                (
                    raw_labels.get(key, "")
                    for key in ("nvidia.com/gpu.product", "nebius.com/gpu-name")
                    if raw_labels.get(key)
                ),
                "",
            )
            if not product:
                product = next(
                    (
                        value
                        for key, value in sorted(raw_labels.items())
                        if "product" in key.casefold() and value
                    ),
                    "",
                )
            if product:
                products.add(product)
    return KubernetesGpuInventory(
        context=context,
        ready_nodes=ready_nodes,
        eligible_gpu_nodes=eligible_nodes,
        capacity=capacity,
        allocatable=allocatable,
        products=tuple(sorted(products)),
        node_labels=labels_by_node,
        nodes=tuple(sorted(node_records, key=lambda item: item.name)),
        diagnostics=tuple(diagnostics),
        error=(
            "No verified eligible GPU capacity; " + "; ".join(diagnostics)
            if diagnostics and eligible_nodes == 0
            else ""
        ),
        unbound_pending_gpu_pods=unbound_pending_gpu_pods,
        unbound_pending_gpu_requests=unbound_pending_gpu_requests,
        unbound_pending_gpu_selectors=tuple(unbound_pending_gpu_selectors),
    )


def _matches_node_selector_requirement(
    *, name: str, labels: Mapping[str, str], requirement: Mapping[str, object]
) -> bool:
    key = str(requirement.get("key") or "").strip()
    operator = str(requirement.get("operator") or "").strip()
    raw_values = requirement.get("values") or []
    values = [str(item) for item in raw_values] if isinstance(raw_values, list) else []
    if not key or operator not in {"In", "NotIn", "Exists", "DoesNotExist", "Gt", "Lt"}:
        raise KubernetesGpuCatalogError(
            "resource-profile required nodeAffinity has an unsupported selector"
        )
    actual = name if key == "metadata.name" else labels.get(key)
    if operator == "In":
        return actual is not None and actual in values
    if operator == "NotIn":
        return actual is not None and actual not in values
    if operator == "Exists":
        return actual is not None
    if operator == "DoesNotExist":
        return actual is None
    if len(values) != 1 or actual is None:
        raise KubernetesGpuCatalogError(
            "resource-profile Gt/Lt nodeAffinity requires one numeric value"
        )
    try:
        left, right = int(actual), int(values[0])
    except ValueError as exc:
        raise KubernetesGpuCatalogError(
            "resource-profile Gt/Lt nodeAffinity values must be integers"
        ) from exc
    return left > right if operator == "Gt" else left < right


def _node_matches_pod_spec(
    node: KubernetesGpuNode, pod_spec: Mapping[str, object]
) -> bool:
    labels = dict(node.labels)
    node_name = str(pod_spec.get("nodeName") or "").strip()
    if node_name and node.name != node_name:
        return False
    selector = pod_spec.get("nodeSelector") or {}
    if not isinstance(selector, Mapping):
        raise KubernetesGpuCatalogError(
            "resource-profile kubernetes.pod_config.spec.nodeSelector must be a mapping"
        )
    if any(labels.get(str(key)) != str(value) for key, value in selector.items()):
        return False
    affinity = pod_spec.get("affinity") or {}
    if not isinstance(affinity, Mapping):
        raise KubernetesGpuCatalogError(
            "resource-profile kubernetes pod affinity must be a mapping"
        )
    if affinity.get("podAffinity") or affinity.get("podAntiAffinity"):
        raise KubernetesGpuCatalogError(
            "existing-capacity preflight cannot authoritatively evaluate required "
            "pod affinity/anti-affinity; remove it or preflight with provider evidence"
        )
    node_affinity = affinity.get("nodeAffinity") or {}
    if not isinstance(node_affinity, Mapping):
        raise KubernetesGpuCatalogError(
            "resource-profile nodeAffinity must be a mapping"
        )
    required = node_affinity.get("requiredDuringSchedulingIgnoredDuringExecution") or {}
    if not required:
        return True
    if not isinstance(required, Mapping):
        raise KubernetesGpuCatalogError(
            "resource-profile required nodeAffinity must be a mapping"
        )
    raw_terms = required.get("nodeSelectorTerms")
    if not isinstance(raw_terms, list) or not raw_terms:
        raise KubernetesGpuCatalogError(
            "resource-profile required nodeAffinity must contain nodeSelectorTerms"
        )
    for term in raw_terms:
        if not isinstance(term, Mapping):
            raise KubernetesGpuCatalogError(
                "resource-profile nodeSelectorTerm must be a mapping"
            )
        expressions = term.get("matchExpressions") or []
        fields = term.get("matchFields") or []
        if not isinstance(expressions, list) or not isinstance(fields, list):
            raise KubernetesGpuCatalogError(
                "resource-profile node affinity requirements must be lists"
            )
        requirements = [*expressions, *fields]
        if all(
            isinstance(item, Mapping)
            and _matches_node_selector_requirement(
                name=node.name, labels=labels, requirement=item
            )
            for item in requirements
        ):
            return True
    return False


@dataclass(frozen=True)
class _GangRequirements:
    accelerator: AcceleratorRequest
    nodes: int
    cpu: int
    memory: int
    storage: int
    allowed: frozenset[str]
    pod_spec: Mapping[str, object]


def _gang_requirements(
    accelerator, node_count, cpus, memory, ephemeral_storage, allowed_nodes, pod_spec
):
    expected = int(node_count)
    if expected < 1:
        raise ValueError("node_count must be positive")
    selected = pod_spec or {}
    if not isinstance(selected, Mapping):
        raise KubernetesGpuCatalogError("resource-profile pod spec must be a mapping")
    if selected.get("topologySpreadConstraints"):
        raise KubernetesGpuCatalogError(
            "existing-capacity preflight cannot authoritatively evaluate topology "
            "spread constraints"
        )
    allowed = frozenset(
        str(name).strip() for name in (allowed_nodes or ()) if str(name).strip()
    )
    return _GangRequirements(
        parse_accelerator_request(accelerator),
        expected,
        _cpu_millis(cpus),
        _memory_bytes(memory),
        _memory_bytes(ephemeral_storage),
        allowed,
        selected,
    )


def _node_matches_accelerator_aliases(
    node: KubernetesGpuNode,
    aliases: frozenset[str],
    *,
    explicit_alias: bool,
) -> bool:
    authoritative = dict(node.labels).get("nvidia.com/gpu.product", "")
    if explicit_alias and authoritative:
        return _normalize(authoritative) in aliases
    return any(_normalize(product) in aliases for product in node.products)


def _compatible_gang_nodes(inventory: KubernetesGpuInventory, shape: _GangRequirements):
    wanted = _normalize(shape.accelerator.name)
    alias_group = next(
        (group for group in _EXPLICIT_ACCELERATOR_ALIASES if wanted in group), None
    )
    aliases = alias_group or frozenset({wanted})
    return [
        node
        for node in inventory.nodes
        if (not shape.allowed or node.name in shape.allowed)
        and _node_matches_pod_spec(node, shape.pod_spec)
        and _node_matches_accelerator_aliases(
            node, aliases, explicit_alias=alias_group is not None
        )
        and node.allocatable >= shape.accelerator.quantity
        and node.allocatable_cpu_millis >= shape.cpu
        and node.allocatable_memory_bytes >= shape.memory
        and node.allocatable_ephemeral_storage_bytes >= shape.storage
        and node.allocatable_pods >= 1
    ]


def _pending_gpu_contention(inventory, candidates) -> tuple[int, int]:
    """Exclude demand only when exact node selectors prove non-contention."""
    selectors = inventory.unbound_pending_gpu_selectors
    if (
        len(selectors) != inventory.unbound_pending_gpu_pods
        or sum(count for _, count in selectors)
        != inventory.unbound_pending_gpu_requests
    ):
        return (
            inventory.unbound_pending_gpu_pods,
            inventory.unbound_pending_gpu_requests,
        )
    contending = [
        count
        for selector, count in selectors
        if not selector
        or not isinstance(selector, Mapping)
        or any(
            not node.labels
            or all(
                dict(node.labels).get(key) == value for key, value in selector.items()
            )
            for node in candidates
        )
    ]
    return len(contending), sum(contending)


def _require_free_gang(inventory, shape, compatible_nodes, candidates):
    if len(candidates) < shape.nodes:
        error = (
            TemporarilyUnavailableAcceleratorError
            if len(compatible_nodes) >= shape.nodes
            else PermanentlyUnsatisfiableAcceleratorError
        )
        raise error(
            f"Kubernetes context {inventory.context or '<current>'} has "
            f"{len(candidates)} distinct compatible schedulable node(s) with at "
            f"least {shape.accelerator.quantity} free {shape.accelerator.name} GPU(s), "
            f"but the gang requires {shape.nodes}. Active pod GPU commitments are subtracted; "
            f"each rank also requires {shape.cpu / 1000:g} CPU and "
            f"{shape.memory} memory bytes and {shape.storage} ephemeral-storage bytes. "
            "Active pod GPU/CPU/memory/ephemeral-storage requests "
            "and allocatable pod slots are checked. SkyPilot allowed_nodes affinity "
            f"is applied ({sorted(shape.allowed) if shape.allowed else 'unrestricted'}); "
            "aggregate capacity on one node cannot satisfy multiple gang ranks. "
            + (
                _accelerator_product_diagnostic(inventory, shape)
                if not compatible_nodes
                else ""
            )
        )
    if inventory.unbound_pending_gpu_pods:
        pending_pods, pending_requests = _pending_gpu_contention(inventory, candidates)
        if pending_pods:
            raise PendingGpuPlacementError(
                "free shared GPU capacity is indeterminate: Kubernetes has "
                f"{pending_pods} active unbound GPU pod(s) requesting "
                f"{pending_requests} GPU(s); available placement evidence cannot "
                f"rule out contention for {shape.accelerator.name}; wait "
                "for authoritative placement or remove only the owned pending workload"
            )


def _accelerator_product_diagnostic(inventory, shape) -> str:
    wanted = _normalize(shape.accelerator.name)
    aliases = next(
        (group for group in _EXPLICIT_ACCELERATOR_ALIASES if wanted in group), None
    )
    nodes = [
        node
        for node in inventory.nodes
        if not shape.allowed or node.name in shape.allowed
    ]
    if aliases is None or any(
        _node_matches_accelerator_aliases(node, aliases, explicit_alias=True)
        for node in nodes
    ):
        return ""
    products = sorted(
        {
            dict(node.labels)["nvidia.com/gpu.product"]
            for node in nodes
            if dict(node.labels).get("nvidia.com/gpu.product")
        }
    )
    return (
        f"Observed authoritative GPU product labels: {products or 'unavailable'}. "
        "Explicit aliases require an exact supported product match, even when "
        "a provider label is less specific. An unsupported product needs a "
        "qualified alias under the workload hardware contract; a generic "
        "operator override does not qualify the hardware."
    )


def preflight_kubernetes_gpu_gang(
    inventory: KubernetesGpuInventory,
    *,
    accelerator: str,
    node_count: int,
    cpus: object = 0,
    memory: object = 0,
    ephemeral_storage: object = 0,
    allowed_nodes: tuple[str, ...] | list[str] | None = None,
    pod_spec: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Require distinct compatible nodes with enough currently free resources.

    Args:
        inventory: Live node and pod commitments in the selected context.
        accelerator: GPU product and quantity required on each node.
        node_count: Number of distinct nodes required.
        cpus: CPU request per node.
        memory: Memory request per node.
        ephemeral_storage: Ephemeral storage request per node, in Kubernetes units.
        allowed_nodes: Optional SkyPilot node allowlist.
        pod_spec: Optional Kubernetes placement constraints.
    Returns:
        Fit evidence; it does not reserve capacity.
    Raises:
        KubernetesGpuCatalogError: Inventory or constraints cannot be verified.
        PendingGpuPlacementError: Active GPU pods still await authoritative placement.
        TemporarilyUnavailableAcceleratorError: A supported shape is occupied or unavailable.
        PermanentlyUnsatisfiableAcceleratorError: No existing nodes can fit the shape.
        ValueError: The requested shape is invalid.
    """
    if inventory.error:
        raise KubernetesGpuCatalogError(inventory.error)
    shape = _gang_requirements(
        accelerator,
        node_count,
        cpus,
        memory,
        ephemeral_storage,
        allowed_nodes,
        pod_spec,
    )
    compatible = _compatible_gang_nodes(inventory, shape)
    candidates = [
        node
        for node in compatible
        if node.ready
        and node.schedulable
        and node.free >= shape.accelerator.quantity
        and node.free_cpu_millis >= shape.cpu
        and node.free_memory_bytes >= shape.memory
        and node.free_ephemeral_storage_bytes >= shape.storage
        and node.free_pod_slots >= 1
    ]
    _require_free_gang(inventory, shape, compatible, candidates)
    return {
        "context": inventory.context,
        "accelerator": shape.accelerator.spec,
        "node_count": shape.nodes,
        "compatible_free_nodes": len(candidates),
        "selected_nodes": [node.name for node in candidates[: shape.nodes]],
        "cpus_per_node": shape.cpu / 1000,
        "memory_bytes_per_node": shape.memory,
        "ephemeral_storage_bytes_per_node": shape.storage,
        "allowed_nodes": sorted(shape.allowed),
    }


@dataclass(frozen=True)
class AcceleratorResolution:
    """The accelerator spec to submit with, and why it differs from the request."""

    requested: str
    resolved: str
    remapped: bool
    catalog: KubernetesGpuCatalog

    def describe(self) -> str:
        if not self.remapped:
            return f"accelerator {self.resolved} matches this cluster"
        return (
            f"accelerator {self.requested} is not advertised by this cluster; "
            f"using {self.resolved} instead"
        )


def _normalize(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", str(name or "").casefold())


_EXPLICIT_ACCELERATOR_ALIASES = (
    frozenset({"b200", "nvidiab200", "nvidiab200180gb"}),
    frozenset({"b300", "nvidiab300"}),
    frozenset({"h100", "h10080gb", "nvidiah10080gbhbm3"}),
    frozenset(
        {
            "rtx6000",
            "rtxpro6000",
            "rtxpro6000blackwellserveredition",
            "nvidiartxpro6000blackwellserveredition",
        }
    ),
)


def parse_kubernetes_gpu_catalog(
    output: str, *, context: str = ""
) -> KubernetesGpuCatalog:
    """Parse ``sky show-gpus --infra k8s`` output into per-node quantities.

    Only the per-context tables are read: they are the ones that carry
    ``REQUESTABLE_QTY_PER_NODE``, which is what decides whether ``NAME:2`` can
    ever be scheduled. The leading cluster-wide summary table and the trailing
    per-node availability table are skipped.
    """

    wanted = str(context or "").strip()
    quantities_by_accelerator: dict[str, frozenset[int]] = {}
    current_context = ""
    in_table = False
    for raw_line in str(output or "").splitlines():
        line = raw_line.strip()
        if not line:
            in_table = False
            continue
        if line.lower().startswith("context:"):
            current_context = line.split(":", 1)[1].strip()
            in_table = False
            continue
        if line.lower().startswith("kubernetes per-node gpu availability"):
            break
        if "REQUESTABLE_QTY_PER_NODE" in line:
            in_table = True
            continue
        if line.startswith("GPU") or line.startswith(("WARNING:", "Hint:", "The --")):
            in_table = False
            continue
        if not in_table:
            continue
        if wanted and current_context != wanted:
            continue
        columns = re.split(r"\s{2,}", line)
        if len(columns) < 2:
            continue
        name = columns[0].strip()
        quantities = frozenset(int(value) for value in re.findall(r"\d+", columns[1]))
        if not name or not quantities:
            continue
        merged = quantities_by_accelerator.get(name, frozenset()) | quantities
        quantities_by_accelerator[name] = merged
    return KubernetesGpuCatalog(
        quantities_by_accelerator=quantities_by_accelerator,
        context=wanted or current_context,
        raw_output=output,
    )


def discover_kubernetes_gpu_catalog(
    *,
    context: str = "",
    kubeconfig: Kubeconfig = None,
    sky_bin: SkyBin = None,
    timeout: int = DEFAULT_DISCOVERY_TIMEOUT_SECONDS,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> KubernetesGpuCatalog:
    """Ask SkyPilot which accelerators the target Kubernetes cluster advertises."""

    sky_executable = str(resolve_sky_bin(sky_bin))
    infra = f"k8s/{context}" if context else "k8s"
    cmd = [sky_executable, "show-gpus", "--infra", infra]
    config_override = exact_kubernetes_context_config(context)
    if config_override:
        cmd[2:2] = ["--config", config_override]
    execute = runner or subprocess.run
    environment = kubernetes_sky_environment(
        context=context, kubeconfig=kubeconfig, sky_executable=sky_executable
    )
    run_options: dict[str, object] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "timeout": timeout,
        "check": False,
        "env": environment,
    }
    session_dir = environment.get("NPA_SKYPILOT_ISOLATED_API_DIR")
    if session_dir:
        run_options["cwd"] = Path(session_dir)
    try:
        result = execute(cmd, **run_options)
    except (OSError, subprocess.SubprocessError) as exc:
        raise KubernetesGpuCatalogError(
            f"Unable to run `{' '.join(cmd)}`: {exc}"
        ) from exc
    output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    if result.returncode == 0 and "kubernetes is not enabled" in output.casefold():
        check_cmd = [sky_executable, "check"]
        if config_override:
            check_cmd.extend(["--config", config_override])
        check_cmd.append("kubernetes")
        checked = execute(check_cmd, **run_options)
        checked_output = "\n".join(
            part for part in (checked.stdout, checked.stderr) if part
        )
        if (
            checked.returncode != 0
            or "kubernetes: disabled" in checked_output.casefold()
        ):
            detail = (
                checked.stderr or checked.stdout or f"exit {checked.returncode}"
            ).strip()
            raise KubernetesGpuCatalogError(
                "SkyPilot Kubernetes discovery was disabled after API-server "
                f"restart and `sky check kubernetes` failed: {detail}"
            )
        result = execute(cmd, **run_options)
        output = "\n".join(part for part in (result.stdout, result.stderr) if part)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or f"exit {result.returncode}").strip()
        raise KubernetesGpuCatalogError(f"`{' '.join(cmd)}` failed: {detail}")
    return parse_kubernetes_gpu_catalog(output, context=context)


# Values are the SkyPilot ``skypilot.co/accelerator`` label value, which
# SkyPilot's ``SkyPilotLabelFormatter`` derives as ``accelerator.lower()`` and
# rejects unless it is all lowercase (``validate_label_value``). An uppercase
# value such as "B200" is written to the node but never matches SkyPilot's
# optimizer and fails ``FAILED_PRECHECKS``, so every value here must be
# lowercase.
_KNOWN_SKYPILOT_LABELS = {
    "b200": "b200",
    "nvidiab200": "b200",
    "rtx6000": "rtxpro6000",
    "rtxpro6000": "rtxpro6000",
    "rtxpro6000blackwellserveredition": "rtxpro6000",
    "nvidiartxpro6000blackwellserveredition": "rtxpro6000",
}


def _known_skypilot_label(labels: dict[str, str]) -> str:
    for key in ("nvidia.com/gpu.product", "nebius.com/gpu-name"):
        normalized = _normalize(labels.get(key, ""))
        if normalized in _KNOWN_SKYPILOT_LABELS:
            # Guard the SkyPilot lowercase invariant even if a future mapping
            # entry is added in mixed case.
            return _KNOWN_SKYPILOT_LABELS[normalized].lower()
    return ""


_SKYPILOT_0122_CANONICAL_GPU_NAMES = (
    "GB300",
    "GB200",
    "B300",
    "B200",
    "B100",
    "GH200",
    "H200",
    "H100-80GB",
    "H100-MEGA",
    "H100",
    "A100-80GB",
    "A100",
    "A10G",
    "A10",
    "A16",
    "A30",
    "A40",
    "RTX6000-Ada",
    "L40S",
    "L40",
    "L4",
    "A6000",
    "A5000",
    "A4000",
    "V100-32GB",
    "V100",
    "P100",
    "P40",
    "P4000",
    "P4",
    "T4g",
    "T4",
    "K80",
    "M60",
)

# This order and the validation/matching below mirror the pinned SkyPilot
# 0.12.2 existing-node ``LABEL_FORMATTER_REGISTRY`` and
# ``get_accelerator_label_key_values`` path.  Keep this local mirror strict:
# the preflight must model the selector that SkyPilot will render, not choose a
# convenient label per node.
_SKYPILOT_0122_FORMATTER_KEYS = (
    ("sky", ("skypilot.co/accelerator",)),
    (
        "gke",
        (
            "cloud.google.com/gke-accelerator",
            "cloud.google.com/gke-tpu-accelerator",
        ),
    ),
    ("karpenter", ("karpenter.k8s.aws/instance-gpu-name",)),
    ("gfd", ("nvidia.com/gpu.product",)),
    ("coreweave", ("gpu.nvidia.com/class",)),
    ("nebius", ("nebius.com/gpu-name",)),
)


def _gke_label_accelerator(value: str) -> str:
    if value.startswith("nvidia-tesla-"):
        return value.replace("nvidia-tesla-", "").upper()
    if value.startswith("nvidia-"):
        accelerator = value.replace("nvidia-", "").upper()
        if accelerator == "H100-80GB":
            return "H100"
        if accelerator == "H200-141GB":
            return "H200"
        return accelerator
    normalized_tpu = value
    for pattern, replacement in (
        (r"^tpu-v6e-\d+$", "tpu-v6e-slice"),
        (r"^tpu-v5p-\d+$", "tpu-v5p-slice"),
        (r"^tpu-v5litepod-\d+$", "tpu-v5-lite-podslice"),
        (r"^tpu-v5lite-\d+$", "tpu-v5-lite-device"),
        (r"^tpu-v4-\d+$", "tpu-v4-podslice"),
    ):
        if re.match(pattern, value):
            normalized_tpu = replacement
            break
    if normalized_tpu in {
        "tpu-v4-podslice",
        "tpu-v5-lite-device",
        "tpu-v5-lite-podslice",
        "tpu-v5p-slice",
        "tpu-v6e-slice",
    }:
        return value
    if value == "":
        return ""
    raise ValueError(f"invalid GKE accelerator label {value!r}")


def _gfd_label_accelerator(value: str) -> str:
    for canonical_name in _SKYPILOT_0122_CANONICAL_GPU_NAMES:
        if canonical_name == "A100-80GB" and re.search(r"A100.*-80GB", value):
            return canonical_name
        if canonical_name == "H100-80GB" and re.search(r"H100.*-80GB", value):
            return canonical_name
        if re.search(rf"\b{re.escape(canonical_name)}\b", value):
            return canonical_name
    return (
        value.upper()
        .replace("NVIDIA-", "")
        .replace("GEFORCE-", "")
        .replace("RTX-", "RTX")
    )


def _formatter_label_valid(formatter: str, value: str) -> bool:
    if formatter in {"sky", "karpenter"}:
        return value == value.lower()
    if formatter == "nebius":
        return value == value.upper()
    if formatter == "gke":
        try:
            _gke_label_accelerator(value)
        except ValueError:
            return False
    return True


def _formatter_inventory_labels(
    inventory: KubernetesGpuInventory,
) -> tuple[dict[str, str], ...]:
    """Return one ordered observed-label map per node for formatter mirroring."""

    if inventory.node_labels:
        return tuple(inventory.node_labels.values())
    # Production discovery records ``node_labels`` for every named node. The
    # fallback keeps direct SDK callers and hermetic inventories truthful when
    # their sole observed label source is the immutable node record.
    return tuple(dict(node.labels) for node in inventory.nodes)


def _select_skypilot_formatter(
    inventory: KubernetesGpuInventory,
) -> tuple[str, tuple[str, ...]] | None:
    """Mirror pinned SkyPilot's ordered context formatter discovery."""

    node_labels = _formatter_inventory_labels(inventory)
    for formatter, keys in _SKYPILOT_0122_FORMATTER_KEYS:
        invalid = False
        for labels in node_labels:
            for key, value in labels.items():
                if key not in keys:
                    continue
                if not value.strip():
                    continue
                if _formatter_label_valid(formatter, value):
                    return formatter, keys
                invalid = True
                break
            if invalid:
                break
    return None


def _formatter_accelerator(formatter: str, value: str) -> str:
    if formatter == "gfd":
        return _gfd_label_accelerator(value)
    if formatter == "gke":
        return _gke_label_accelerator(value)
    if formatter == "coreweave":
        return {"H100_NVLINK_80GB": "H100"}.get(value, value)
    # SkyPilot, Karpenter and Nebius each use their raw label uppercased.  In
    # particular, Nebius never substitutes a local RTX alias here.
    return value.upper()


def _skypilot_accelerator_matches(requested: str, viable_names: list[str]) -> bool:
    requested_lower = requested.lower()
    for viable in viable_names:
        viable_lower = viable.lower()
        if requested_lower == viable_lower:
            return True
        shorter, longer = (
            (requested_lower, viable_lower)
            if len(requested_lower) <= len(viable_lower)
            else (viable_lower, requested_lower)
        )
        if len(longer) > len(shorter) and longer.startswith(shorter):
            if longer[len(shorter)] == "-":
                return True
    return False


def skypilot_label_ready_nodes(
    inventory: KubernetesGpuInventory, accelerator: str
) -> tuple[KubernetesGpuNode, ...]:
    """Select nodes accepted by SkyPilot's effective context label formatter.

    Args:
        inventory: Node labels observed in one Kubernetes context.
        accelerator: The requested SkyPilot accelerator specification.
    Returns:
        Nodes whose reviewed labels are compatible with the selected formatter.
    Raises:
        None.
    """
    selected = _select_skypilot_formatter(inventory)
    if selected is None:
        return ()
    formatter, keys = selected
    node_labels = _formatter_inventory_labels(inventory)
    for labels in node_labels:
        for key, value in labels.items():
            if key in keys and not _formatter_label_valid(formatter, value):
                return ()
    requested = parse_accelerator_request(accelerator).name
    target: tuple[str, str] | None = None
    for labels in node_labels:
        for key, value in labels.items():
            if key not in keys:
                continue
            resolved = _formatter_accelerator(formatter, value)
            if _skypilot_accelerator_matches(requested, [value, resolved]):
                target = key, value
                break
        if target is not None:
            break
    if target is None:
        return ()
    label_key, label_value = target
    return tuple(
        node
        for node in inventory.nodes
        if dict(node.labels).get(label_key) == label_value
    )


def preflight_skypilot_gpu_gang(
    inventory: KubernetesGpuInventory, **requirements: object
) -> dict[str, object]:
    """Require native free capacity and effective SkyPilot bridge labels.

    Args:
        inventory: Actual node labels and free resources in the selected context.
        requirements: Arguments accepted by ``preflight_kubernetes_gpu_gang``.
    Returns:
        Existing-capacity evidence restricted to SkyPilot-compatible nodes.
    Raises:
        SkyPilotGpuLabelError: Reviewed bridge labels cannot place this task.
        KubernetesGpuCatalogError: The native inventory is unverifiable.
        UnsatisfiableAcceleratorError: The native resource requirements do not fit.
    """
    native_fit = preflight_kubernetes_gpu_gang(inventory, **requirements)
    accelerator = str(requirements["accelerator"])
    eligible = skypilot_label_ready_nodes(inventory, accelerator)
    if eligible == inventory.nodes:
        return native_fit
    try:
        return preflight_kubernetes_gpu_gang(
            replace(inventory, nodes=eligible), **requirements
        )
    except UnsatisfiableAcceleratorError as exc:
        raise SkyPilotGpuLabelError(
            "Native GPU capacity fits, but reviewed GPU nodes cannot satisfy "
            "SkyPilot's effective accelerator selector for this task. Re-run "
            "the supported GPU setup for the exact context with "
            "label_known_gpus=True; submission preflight does not modify node labels."
        ) from exc


def label_known_kubernetes_gpus_for_skypilot(
    *,
    context: str,
    kubeconfig: Kubeconfig = None,
    inventory: KubernetesGpuInventory | None = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> int:
    """Add SkyPilot labels only for exact, reviewed GFD product aliases.

    SkyPilot 0.12.2 treats any GFD label as "already labelled", but its GPU name
    catalog does not yet recognize the B200 or RTX PRO 6000 Blackwell product
    strings exposed by managed Kubernetes.
    Its own ``sky gpus label`` therefore performs no mutation while
    ``sky gpus list`` remains empty.  NPA bridges only explicit equivalences;
    unknown or adjacent products remain untouched and fail closed.
    """

    exact_context = str(context or "").strip()
    if not exact_context:
        raise KubernetesGpuCatalogError(
            "Refusing to label GPUs without an exact Kubernetes context"
        )
    observed = inventory or discover_kubernetes_gpu_inventory(
        context=exact_context, kubeconfig=kubeconfig
    )
    if observed.error or observed.diagnostics:
        raise KubernetesGpuCatalogError(
            "Cannot label GPUs because Kubernetes inventory failed: "
            + (observed.error or "; ".join(observed.diagnostics))
        )
    execute = runner or subprocess.run
    labelled = 0
    for node, labels in observed.node_labels.items():
        if labels.get("skypilot.co/accelerator"):
            continue
        accelerator = _known_skypilot_label(labels)
        if not accelerator:
            continue
        cmd = [
            "kubectl",
        ]
        if kubeconfig is not None and os.fspath(kubeconfig).strip():
            cmd.extend(["--kubeconfig", str(Path(kubeconfig).expanduser())])
        cmd.extend(
            [
                "--context",
                exact_context,
                "label",
                "node",
                node,
                f"skypilot.co/accelerator={accelerator}",
            ]
        )
        try:
            result = execute(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                check=False,
                env=_kubeconfig_env(kubeconfig),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise KubernetesGpuCatalogError(
                "Could not run kubectl for the explicitly requested GPU label repair; "
                "verify kubectl installation and the exact kubeconfig/context"
            ) from exc
        if result.returncode != 0:
            raise KubernetesGpuCatalogError(
                _kubectl_failure(
                    action="repairing the reviewed SkyPilot GPU node label",
                    returncode=result.returncode,
                    output=result.stderr or result.stdout,
                )
                + "; existing node labels were preserved"
            )
        labelled += 1
    return labelled


def kubernetes_allocatable_gpu_count(
    *,
    context: str = "",
    kubeconfig: Kubeconfig = None,
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> int | None:
    """Return Kubernetes' allocatable GPU total, or ``None`` when unavailable."""

    inventory = discover_kubernetes_gpu_inventory(
        context=context, kubeconfig=kubeconfig, runner=runner
    )
    return None if inventory.error else inventory.allocatable


def wait_for_kubernetes_accelerators(
    accelerators: list[str],
    *,
    context: str = "",
    kubeconfig: Kubeconfig = None,
    sky_bin: SkyBin = None,
    label_known_gpus: bool = False,
    timeout: float = DEFAULT_READINESS_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_READINESS_POLL_SECONDS,
    discover: Callable[[], KubernetesGpuCatalog] | None = None,
    allocatable: Callable[[], int | None] | None = None,
    on_status: Callable[[str], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, AcceleratorResolution]:
    """Wait until both Kubernetes and SkyPilot see every requested accelerator.

    Kubernetes allocatable capacity is reported independently because it can be
    healthy minutes before SkyPilot's catalog has consumed the node labels.
    Discovery is read-only by default. Setup callers may explicitly opt into the
    narrow, idempotent known-product label repair with ``label_known_gpus=True``;
    a timeout never deletes or scales the cluster.
    """

    if timeout <= 0 or poll_interval <= 0:
        raise ValueError("GPU readiness timeout and poll interval must be positive")
    requested = [str(item).strip() for item in accelerators if str(item).strip()]
    initial_inventory: KubernetesGpuInventory | None = None
    if label_known_gpus:
        if not str(context or "").strip():
            raise KubernetesGpuCatalogError(
                "Refusing explicit GPU label repair without an exact Kubernetes context"
            )
        initial_inventory = discover_kubernetes_gpu_inventory(
            context=context, kubeconfig=kubeconfig
        )
        if on_status:
            on_status(
                "GPU label mutation requested: exact-context known-product repair "
                "is enabled"
            )
        labelled = label_known_kubernetes_gpus_for_skypilot(
            context=context,
            kubeconfig=kubeconfig,
            inventory=initial_inventory,
        )
        if on_status:
            on_status(
                f"GPU label mutation: added {labelled} reviewed "
                "skypilot.co/accelerator label(s)"
                if labelled
                else "GPU label mutation: no label changes were required"
            )
        if not requested:
            known = sorted(
                {
                    labels.get("skypilot.co/accelerator")
                    or _known_skypilot_label(labels)
                    for labels in initial_inventory.node_labels.values()
                }
                - {""}
            )
            if not known:
                raise KubernetesGpuCatalogError(
                    "SkyPilot smoke auto-detection found no reviewed GPU product "
                    "mapping in the exact Kubernetes context; pass an explicit "
                    "accelerator after confirming the node product"
                )
            requested = [f"{known[0]}:1"]
    if not requested:
        return {}
    get_catalog = discover or (
        lambda: discover_kubernetes_gpu_catalog(
            context=context,
            kubeconfig=kubeconfig,
            sky_bin=sky_bin,
            timeout=max(1, min(int(timeout), DEFAULT_DISCOVERY_TIMEOUT_SECONDS)),
        )
    )
    get_allocatable = allocatable or (
        lambda: kubernetes_allocatable_gpu_count(context=context, kubeconfig=kubeconfig)
    )
    deadline = monotonic() + timeout
    last_failure = "SkyPilot accelerator catalog has not been queried"
    attempt = 0
    while True:
        attempt += 1
        inventory = initial_inventory
        initial_inventory = None
        if inventory is None and allocatable is None:
            inventory = discover_kubernetes_gpu_inventory(
                context=context, kubeconfig=kubeconfig
            )
        count = (
            inventory.allocatable
            if inventory is not None and not inventory.error
            else None
            if inventory is not None
            else get_allocatable()
        )
        if on_status:
            shown = "unknown" if count is None else str(count)
            on_status(
                f"GPU readiness attempt {attempt}: Kubernetes allocatable={shown}; "
                "SkyPilot discovery=pending"
            )
        try:
            if inventory is not None and inventory.error:
                raise KubernetesGpuCatalogError(inventory.error)
            required = max(
                parse_accelerator_request(accelerator).quantity
                for accelerator in requested
            )
            if count is not None and count < required:
                raise UnsatisfiableAcceleratorError(
                    f"Kubernetes has {count} eligible allocatable GPU(s), but the "
                    f"request needs at least {required}."
                )
            if (
                inventory is not None
                and inventory.allocatable > 0
                and not inventory.products
            ):
                raise UnsatisfiableAcceleratorError(
                    "Kubernetes GPU capacity is Ready and allocatable, but accelerator product "
                    "labels are missing; wait for GPU Feature Discovery/NFD before SkyPilot use."
                )
            catalog = get_catalog()
            resolved = {
                accelerator: resolve_kubernetes_accelerator(
                    accelerator, catalog=catalog
                )
                for accelerator in requested
            }
        except PermanentlyUnsatisfiableAcceleratorError:
            # The catalog is already populated and proves that one node can
            # never satisfy the quantity (or that the name is ambiguous).
            # Waiting for the same discovery result only burns the readiness
            # timeout and hides the actionable error.
            raise
        except (KubernetesGpuCatalogError, UnsatisfiableAcceleratorError) as exc:
            last_failure = str(exc)
        else:
            if on_status:
                on_status(
                    "GPU readiness: Kubernetes allocatable="
                    + ("unknown" if count is None else str(count))
                    + "; SkyPilot discovery=ready ("
                    + ", ".join(item.resolved for item in resolved.values())
                    + ")"
                )
            return resolved
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise KubernetesGpuCatalogError(
                "Timed out after "
                f"{timeout:g}s waiting for SkyPilot to discover a compatible GPU in "
                f"context {context or '<current>'}. Kubernetes allocatable="
                f"{'unknown' if count is None else count}; last SkyPilot result: "
                f"{last_failure}. Capacity was left running; retry the same submit or run "
                "`npa provision-if-absent --gpu-readiness-timeout <seconds>`."
            )
        sleeper(min(poll_interval, remaining))


def accelerator_spec(value: object) -> str:
    """Return one concrete accelerator request for Kubernetes preflight.

    Args:
        value: A string request or a resolved single-entry accelerator mapping.

    Returns:
        A concrete accelerator request, or an empty string when absent.

    Raises:
        ValueError: The mapping contains alternatives rather than one request.
    """

    if not isinstance(value, Mapping):
        return str(value or "").strip()
    if not value:
        return ""
    if len(value) != 1:
        raise ValueError(
            "Kubernetes submit requires one concrete accelerator; multi-key "
            "accelerator mappings are SkyPilot alternatives and cannot be "
            "preflighted before SkyPilot selects one"
        )
    name, count = next(iter(value.items()))
    return f"{str(name).strip()}:{count}"


def spec_accelerators(resources: object) -> list[str]:
    """Return the distinct Kubernetes accelerator specs declared by a spec's profiles.

    Only ``cloud: kubernetes`` profiles are considered; Nebius VM profiles are
    validated against the VM catalog instead.

    Args:
        resources: Workflow resource profiles, after resolving configuration.

    Returns:
        Distinct requests with each declared accelerator quantity preserved.

    Raises:
        ValueError: A Kubernetes profile declares unselected alternatives.
    """

    found: list[str] = []
    if not isinstance(resources, dict):
        return found
    for profile in resources.values():
        if not isinstance(profile, dict):
            continue
        cloud = str(profile.get("cloud") or "").strip().casefold()
        if cloud not in {"kubernetes", "k8s"}:
            continue
        accelerator = accelerator_spec(profile.get("accelerators"))
        if accelerator and accelerator not in found:
            found.append(accelerator)
    return found


def context_from_infra(infra: str) -> str:
    """Extract the Kubernetes context from a SkyPilot ``--infra`` value."""

    value = str(infra or "").strip()
    for prefix in ("k8s/", "kubernetes/"):
        if value.startswith(prefix):
            return value[len(prefix) :].strip()
    return ""


def _candidate_names(
    request: AcceleratorRequest, catalog: KubernetesGpuCatalog
) -> list[str]:
    """Return exact-normalized or explicitly registered catalog aliases."""

    names = list(catalog.quantities_by_accelerator)
    wanted = _normalize(request.name)
    if not wanted:
        return []
    exact = [name for name in names if _normalize(name) == wanted]
    if exact:
        return exact
    alias_group = next(
        (group for group in _EXPLICIT_ACCELERATOR_ALIASES if wanted in group), None
    )
    if alias_group is None:
        return []
    return [name for name in names if _normalize(name) in alias_group]


def resolve_kubernetes_accelerator(
    accelerator: str,
    *,
    catalog: KubernetesGpuCatalog,
) -> AcceleratorResolution:
    """Map a requested accelerator spec onto what the cluster advertises.

    Raises ``UnsatisfiableAcceleratorError`` when the name cannot be matched, is
    ambiguous, or the requested per-task quantity exceeds what a single node can
    provide (SkyPilot places all GPUs of one task on one node).
    """

    request = parse_accelerator_request(accelerator)
    if catalog.is_empty:
        raise UnsatisfiableAcceleratorError(
            "This cluster advertises no GPUs to SkyPilot. "
            "Suggested action: wait for the NVIDIA GPU operator to finish labelling "
            "nodes, then rerun; `kubectl get nodes -L nvidia.com/gpu.product` shows progress."
        )
    matches = _candidate_names(request, catalog)
    if not matches:
        raise UnsatisfiableAcceleratorError(
            f"Accelerator {request.name!r} is not advertised by this cluster. "
            f"Available: {catalog.format_available()}. "
            "NPA does not auto-select prefix or fuzzy candidates because a nearby "
            "product can have materially different capacity and cost. "
            f"Suggested action: export NPA_WORKFLOW_GPU_ACCELERATOR=<name>:<qty> "
            "using one of the names above."
        )
    if len(matches) > 1:
        options = ", ".join(sorted(matches))
        raise PermanentlyUnsatisfiableAcceleratorError(
            f"Accelerator {request.name!r} matches more than one advertised accelerator "
            f"({options}). Suggested action: export NPA_WORKFLOW_GPU_ACCELERATOR=<name>:<qty> "
            "with the exact name you want."
        )
    resolved_name = matches[0]
    # SkyPilot summarizes Kubernetes offerings as powers of two. Those are
    # catalog display sizes, not a restriction on integer GPU pod requests.
    # Exact free GPU/CPU/memory/affinity fit is checked by gang preflight.
    max_per_node = catalog.max_per_node(resolved_name)
    if request.quantity > max_per_node:
        raise PermanentlyUnsatisfiableAcceleratorError(
            f"{resolved_name}:{request.quantity} cannot be scheduled: this cluster's "
            f"nodes offer at most {max_per_node} of that GPU each, and SkyPilot places "
            "all GPUs of one task on a single node. Adding nodes does not help. "
            f"Suggested action: export NPA_WORKFLOW_GPU_ACCELERATOR={resolved_name}:{max_per_node} "
            "and let the workflow fan out across steps instead of across GPUs."
        )
    resolved = f"{resolved_name}:{request.quantity}"
    return AcceleratorResolution(
        requested=request.spec,
        resolved=resolved,
        remapped=resolved != request.spec,
        catalog=catalog,
    )
