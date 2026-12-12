"""Constrain Kubernetes bootstrap packages before SkyPilot uploads its wheel."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from npa.orchestration.skypilot._bin import (
    REQUIRED_SKYPILOT_FASTAPI_VERSION,
    REQUIRED_SKYPILOT_VERSION,
)

_ANNOTATION = "npa.nebius.com/sky-runtime-constraints"
_PROFILE_ANNOTATION = "npa.nebius.com/sky-runtime-profile"
_PROFILE = "/etc/profile.d/zz-npa-sky-runtime-pins.sh"
_VOLUME = "npa-sky-runtime-pins"
_DIRECTORY = "/etc/npa-sky-runtime-pins"
_CONSTRAINT = f"{_DIRECTORY}/constraints.txt"
_DEPENDENCIES = (
    Path(__file__).parents[2] / "cli" / "skypilot" / "skypilot-constraints.txt"
).read_text(encoding="utf-8")
_PINS = (
    f"skypilot=={REQUIRED_SKYPILOT_VERSION}\nray==2.9.3\n"
    f"fastapi=={REQUIRED_SKYPILOT_FASTAPI_VERSION}\n{_DEPENDENCIES}"
)

# SkyPilot starts bootstrap in a non-login shell, then replays the container's
# environment in login shells through container_env_var.sh. Release only our
# constraint after that replay so application environments can install NPA.
_RELEASE_PINS = f'''# Sourced after SkyPilot's container_env_var.sh by login shells.
npa_sky_user_constraints="$(
    set -f
    for npa_sky_constraint in ${{UV_CONSTRAINT-}}; do
        if [ "$npa_sky_constraint" != "{_CONSTRAINT}" ]; then
            printf '%s\n' "$npa_sky_constraint"
        fi
    done
)"
if [ -n "$npa_sky_user_constraints" ]; then
    export UV_CONSTRAINT="$npa_sky_user_constraints"
else
    unset UV_CONSTRAINT
fi
unset npa_sky_user_constraints
'''
_FILES = {
    "constraints.txt": (_ANNOTATION, _PINS),
    "release.sh": (_PROFILE_ANNOTATION, _RELEASE_PINS),
}


def with_kubernetes_runtime_pins(config: dict[str, Any]) -> dict[str, Any]:
    """Return a SkyPilot config with pod-local bootstrap constraints.

    Args:
        config: Global SkyPilot configuration, including context overrides.

    Returns:
        A copy that preserves existing pod settings and constraint paths.

    Raises:
        ValueError: Reserved pod settings conflict or constraints use valueFrom.
    """
    updated = deepcopy(config)
    kubernetes = updated.setdefault("kubernetes", {})
    _validate_custom_metadata(kubernetes)
    _pin_pod(kubernetes.setdefault("pod_config", {}))
    for settings in kubernetes.get("context_configs", {}).values():
        _validate_custom_metadata(settings)
        # Inherit global pins unless this context already replaces the env.
        # Injecting a new env here would discard a global user constraint.
        _pin_task_pod(settings.get("pod_config") or {})
    return updated


def pin_task_runtime_constraints(documents: list[dict[str, Any]]) -> None:
    """Preserve task constraints without overriding the global runtime pins.

    Args:
        documents: Loaded SkyPilot documents to validate and update in place.

    Returns:
        None.

    Raises:
        ValueError: A task overrides reserved pins or uses dynamic constraints.
    """
    for document in documents:
        config = document.get("config") or {}
        kubernetes = config.get("kubernetes") or {}
        settings = [kubernetes, *kubernetes.get("context_configs", {}).values()]
        for context in settings:
            _validate_custom_metadata(context)
            _pin_task_pod(context.get("pod_config") or {})


def isolate_task_runtime_dependencies(documents: list[dict[str, Any]]) -> None:
    """Release bootstrap constraints at each user command boundary.

    Args:
        documents: Validated task documents to update before submission.
            Signed LIBERO profiles retain their original executable bytes.

    Returns:
        None.

    Raises:
        None.
    """
    from npa.execution_preflight import LIBERO_PROFILE_NAME

    if any(
        document.get("name") == LIBERO_PROFILE_NAME
        or (document.get("envs") or {}).get("NPA_LIBERO_RUNTIME_DELIVERY")
        == "customer-run-v1"
        for document in documents
    ):
        # These fixed runtimes install through pip and bind the complete task
        # digest to customer authorization; never add unsigned command bytes.
        return
    # Ray's user-command shell is interactive but not a login shell. It needs
    # the same release as SSH setup and nested login shells; validate signed
    # inputs before adding this generated command prefix.
    prefix = f"if [ -r {_PROFILE} ]; then . {_PROFILE}; fi\n"
    for document in documents:
        for phase in ("setup", "run"):
            command = document.get(phase)
            if isinstance(command, str) and not command.startswith(prefix):
                document[phase] = prefix + command


def _validate_custom_metadata(config):
    annotations = (config.get("custom_metadata") or {}).get("annotations") or {}
    for annotation, contents in _FILES.values():
        if annotation in annotations and annotations[annotation] != contents:
            raise ValueError("SkyPilot custom metadata conflicts with NPA runtime pins")


def _pin_task_pod(pod):
    # Validate reserved annotations/mounts without changing signed profiles.
    _pin_pod(deepcopy(pod))
    for container in (pod.get("spec") or {}).get("containers", []):
        if container.get("name") not in (None, "ray-node"):
            continue
        for entry in container.get("env", []):
            if entry.get("name") == "UV_CONSTRAINT":
                _pin_constraint_entry(entry)


def _require_reserved(mapping, key, value):
    if key in mapping and mapping[key] != value:
        raise ValueError("SkyPilot pod config conflicts with NPA runtime pins")
    mapping[key] = value


def _merge_named(items, value, key="name"):
    matches = [item for item in items if item.get(key) == value[key]]
    if not matches:
        items.append(value)
        return
    if len(matches) != 1 or matches[0] != value:
        raise ValueError("SkyPilot pod config conflicts with NPA runtime pins")


def _pin_pod(pod):
    annotations = pod.setdefault("metadata", {}).setdefault("annotations", {})
    for annotation, contents in _FILES.values():
        _require_reserved(annotations, annotation, contents)
    spec = pod.setdefault("spec", {})
    _merge_named(spec.setdefault("volumes", []), _runtime_volume())
    containers = spec.setdefault("containers", [])
    # SkyPilot also accepts nameless first-container overrides; pin each block
    # that can merge onto its main container, independent of list ordering.
    main = [item for item in containers if item.get("name") in (None, "ray-node")]
    if not main:
        main = [{"name": "ray-node"}]
        containers.extend(main)
    # Named and legacy blocks can both merge onto the main container. An
    # empty later block must not replace an earlier operator constraint.
    explicit_constraints = any(
        entry.get("name") == "UV_CONSTRAINT"
        for container in main
        for entry in container.get("env", [])
    )
    for index, container in enumerate(main):
        _pin_container(
            container, default_constraint=not explicit_constraints and index == 0
        )


def _runtime_volume():
    return {
        "name": _VOLUME,
        "downwardAPI": {
            "items": [
                {
                    "path": path,
                    "fieldRef": {"fieldPath": f"metadata.annotations['{annotation}']"},
                }
                for path, (annotation, _) in _FILES.items()
            ]
        },
    }


def _pin_mounts(container):
    mounts = container.setdefault("volumeMounts", [])
    for path, filename in ((_DIRECTORY, None), (_PROFILE, "release.sh")):
        mount = {"name": _VOLUME, "mountPath": path, "readOnly": True}
        if filename:
            mount["subPath"] = filename
        if any(
            (item.get("mountPath") == path and item != mount)
            or str(item.get("mountPath") or "").startswith(path + "/")
            for item in mounts
        ):
            raise ValueError("SkyPilot pod config conflicts with NPA runtime pins")
        _merge_named(mounts, mount, key="mountPath")


def _pin_container(container, *, default_constraint):
    _pin_mounts(container)
    env = container.setdefault("env", [])
    constraints = [item for item in env if item.get("name") == "UV_CONSTRAINT"]
    if len(constraints) > 1 or any("valueFrom" in item for item in constraints):
        raise ValueError("SkyPilot UV_CONSTRAINT must use one literal value")
    if not constraints:
        if default_constraint:
            env.append({"name": "UV_CONSTRAINT", "value": _CONSTRAINT})
        return
    entry = constraints[0]
    _pin_constraint_entry(entry)


def _pin_constraint_entry(entry):
    paths = str(entry.get("value") or "").split()
    if _CONSTRAINT not in paths:
        entry["value"] = " ".join([*paths, _CONSTRAINT])
