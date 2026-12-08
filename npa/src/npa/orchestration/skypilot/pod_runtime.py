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
    for settings in [kubernetes, *kubernetes.get("context_configs", {}).values()]:
        _validate_custom_metadata(settings)
        _pin_pod(settings.setdefault("pod_config", {}))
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


def _validate_custom_metadata(config):
    annotations = (config.get("custom_metadata") or {}).get("annotations") or {}
    if _ANNOTATION in annotations and annotations[_ANNOTATION] != _PINS:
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
    _require_reserved(annotations, _ANNOTATION, _PINS)
    spec = pod.setdefault("spec", {})
    _merge_named(
        spec.setdefault("volumes", []),
        {
            "name": _VOLUME,
            "downwardAPI": {
                "items": [
                    {
                        "path": "constraints.txt",
                        "fieldRef": {
                            "fieldPath": f"metadata.annotations['{_ANNOTATION}']"
                        },
                    }
                ]
            },
        },
    )
    containers = spec.setdefault("containers", [])
    # SkyPilot also accepts nameless first-container overrides; pin each block
    # that can merge onto its main container, independent of list ordering.
    main = [item for item in containers if item.get("name") in (None, "ray-node")]
    if not main:
        main = [{"name": "ray-node"}]
        containers.extend(main)
    for container in main:
        _pin_container(container)


def _pin_container(container):
    mounts = container.setdefault("volumeMounts", [])
    mount = {"name": _VOLUME, "mountPath": _DIRECTORY, "readOnly": True}
    if any(
        (item.get("mountPath") == _DIRECTORY and item != mount)
        or str(item.get("mountPath") or "").startswith(_DIRECTORY + "/")
        for item in mounts
    ):
        raise ValueError("SkyPilot pod config conflicts with NPA runtime pins")
    _merge_named(mounts, mount)
    env = container.setdefault("env", [])
    constraints = [item for item in env if item.get("name") == "UV_CONSTRAINT"]
    if len(constraints) > 1 or any("valueFrom" in item for item in constraints):
        raise ValueError("SkyPilot UV_CONSTRAINT must use one literal value")
    if not constraints:
        env.append({"name": "UV_CONSTRAINT", "value": _CONSTRAINT})
        return
    entry = constraints[0]
    _pin_constraint_entry(entry)


def _pin_constraint_entry(entry):
    paths = str(entry.get("value") or "").split()
    if _CONSTRAINT not in paths:
        entry["value"] = " ".join([*paths, _CONSTRAINT])
