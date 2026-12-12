"""Exercise bootstrap constraints across worker and controller configuration."""

from copy import deepcopy

import pytest

from npa.orchestration.skypilot.pod_runtime import (
    isolate_task_runtime_dependencies,
    pin_task_runtime_constraints,
    with_kubernetes_runtime_pins,
)
from npa.orchestration.skypilot.workflow import _controller_config_for_execution


def _main(pod):
    return pod["spec"]["containers"][0]


def _constraints(pod):
    return next(
        item["value"] for item in _main(pod)["env"] if item["name"] == "UV_CONSTRAINT"
    )


def test_constraints_file_is_available_before_bootstrap_without_external_resources():
    config = with_kubernetes_runtime_pins({})
    pod = config["kubernetes"]["pod_config"]
    volume = pod["spec"]["volumes"][0]
    mount = _main(pod)["volumeMounts"][0]
    item = volume["downwardAPI"]["items"][0]
    annotation = item["fieldRef"]["fieldPath"].split("'")[1]

    pins = pod["metadata"]["annotations"][annotation]
    assert "skypilot==0.12.2\nray==2.9.3\n" in pins
    assert "fastapi==0.141.1\n" in pins
    assert "kubernetes>=20.0.0,!=32.0.0,<36\n" in pins
    assert _constraints(pod) == mount["mountPath"] + "/" + item["path"]
    assert mount["readOnly"] is True
    assert mount["name"] == volume["name"]
    assert set(volume) == {"name", "downwardAPI"}
    assert "initContainers" not in pod["spec"]


def test_existing_pod_settings_sidecars_and_input_survive():
    pod = {
        "spec": {
            "serviceAccountName": "workload",
            "imagePullSecrets": [{"name": "registry"}],
            "containers": [
                {"name": "ray-node", "env": [{"name": "CUSTOM", "value": "keep"}]},
                {"name": "sidecar", "image": "sidecar"},
            ],
            "volumes": [{"name": "data", "emptyDir": {}}],
        }
    }
    config = {
        "kubernetes": {"pod_config": pod},
        "jobs": {"controller": {"resources": {"cpus": 8}}},
    }
    original = deepcopy(config)

    updated = with_kubernetes_runtime_pins(config)
    result = updated["kubernetes"]["pod_config"]["spec"]

    assert config == original
    assert result["serviceAccountName"] == "workload"
    assert result["imagePullSecrets"] == [{"name": "registry"}]
    assert result["containers"][1] == pod["spec"]["containers"][1]
    assert result["containers"][0]["env"][0] == {"name": "CUSTOM", "value": "keep"}
    assert result["volumes"][0] == {"name": "data", "emptyDir": {}}
    assert updated["jobs"] == config["jobs"]
    assert with_kubernetes_runtime_pins(updated) == updated


def test_context_override_and_existing_constraint_files_are_pinned():
    pod = {
        "spec": {
            "containers": [
                {"env": [{"name": "UV_CONSTRAINT", "value": "/etc/user.txt"}]}
            ]
        }
    }
    config = {"kubernetes": {"context_configs": {"selected": {"pod_config": pod}}}}

    updated = with_kubernetes_runtime_pins(config)
    selected = updated["kubernetes"]["context_configs"]["selected"]["pod_config"]

    assert _constraints(selected).startswith("/etc/user.txt ")
    assert _constraints(selected).endswith("/constraints.txt")
    assert len(selected["spec"]["containers"]) == 1
    assert with_kubernetes_runtime_pins(updated) == updated


@pytest.mark.parametrize(
    "change", ["annotation", "volume", "mount", "valueFrom", "duplicate_env"]
)
def test_conflicting_reserved_settings_fail_before_launch(change):
    config = with_kubernetes_runtime_pins({})
    pod = config["kubernetes"]["pod_config"]
    if change == "annotation":
        pod["metadata"]["annotations"]["npa.nebius.com/sky-runtime-constraints"] = (
            "skypilot==0.14.3"
        )
    elif change == "volume":
        pod["spec"]["volumes"][0] = {"name": "npa-sky-runtime-pins", "emptyDir": {}}
    elif change == "mount":
        _main(pod)["volumeMounts"][0]["readOnly"] = False
    elif change == "valueFrom":
        _main(pod)["env"] = [
            {
                "name": "UV_CONSTRAINT",
                "valueFrom": {"secretKeyRef": {"name": "constraints", "key": "path"}},
            }
        ]
    else:
        _main(pod)["env"] *= 2

    with pytest.raises(ValueError):
        with_kubernetes_runtime_pins(config)


def test_task_constraints_keep_pins_after_overriding_global_env():
    documents = [
        {
            "config": {
                "kubernetes": {
                    "pod_config": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "ray-node",
                                    "env": [
                                        {
                                            "name": "UV_CONSTRAINT",
                                            "value": "/task/pins.txt",
                                        }
                                    ],
                                }
                            ],
                        }
                    }
                }
            }
        }
    ]

    pin_task_runtime_constraints(documents)
    pod = documents[0]["config"]["kubernetes"]["pod_config"]

    assert _constraints(pod).startswith("/task/pins.txt ")
    assert _constraints(pod).endswith("/constraints.txt")
    assert "volumes" not in pod["spec"]  # Inherited from the global config.
    original = deepcopy(documents)
    pin_task_runtime_constraints(documents)
    assert documents == original


def test_task_without_constraint_override_is_not_rewritten():
    documents = [
        {
            "config": {
                "kubernetes": {
                    "pod_config": {
                        "spec": {
                            "containers": [
                                {
                                    "name": "ray-node",
                                    "env": [{"name": "CUSTOM", "value": "keep"}],
                                }
                            ]
                        }
                    }
                }
            }
        }
    ]
    original = deepcopy(documents)
    pin_task_runtime_constraints(documents)
    assert documents == original


@pytest.mark.parametrize("named_first", [False, True])
def test_named_and_legacy_main_container_blocks_preserve_existing_constraints(
    named_first,
):
    containers = [{}, {"name": "ray-node"}]
    if named_first:
        containers.reverse()
    containers[0]["env"] = [{"name": "UV_CONSTRAINT", "value": "/legacy.txt"}]
    pod = {"spec": {"containers": containers}}
    result = with_kubernetes_runtime_pins({"kubernetes": {"pod_config": pod}})
    updated = result["kubernetes"]["pod_config"]
    assert _constraints(updated).split() == [
        "/legacy.txt",
        "/etc/npa-sky-runtime-pins/constraints.txt",
    ]
    assert not any(
        entry["name"] == "UV_CONSTRAINT"
        for entry in updated["spec"]["containers"][1]["env"]
    )


def test_task_context_override_preserves_its_constraint_file():
    pod = {
        "spec": {
            "containers": [
                {"env": [{"name": "UV_CONSTRAINT", "value": "/context.txt"}]}
            ]
        }
    }
    documents = [
        {
            "config": {
                "kubernetes": {"context_configs": {"selected": {"pod_config": pod}}}
            }
        }
    ]
    pin_task_runtime_constraints(documents)
    assert _constraints(pod).startswith("/context.txt ")
    assert _constraints(pod).endswith("/constraints.txt")


def test_custom_metadata_cannot_override_the_projected_constraints():
    config = {
        "kubernetes": {
            "custom_metadata": {
                "annotations": {"npa.nebius.com/sky-runtime-constraints": "ray==2.56.1"}
            }
        }
    }
    with pytest.raises(ValueError, match="custom metadata"):
        with_kubernetes_runtime_pins(config)
    with pytest.raises(ValueError, match="custom metadata"):
        pin_task_runtime_constraints([{"config": config}])


def test_file_mount_cannot_shadow_the_projected_constraints():
    pod = {
        "spec": {
            "containers": [
                {
                    "volumeMounts": [
                        {
                            "name": "other",
                            "mountPath": "/etc/npa-sky-runtime-pins/constraints.txt",
                        }
                    ]
                }
            ]
        }
    }
    with pytest.raises(ValueError, match="runtime pins"):
        with_kubernetes_runtime_pins({"kubernetes": {"pod_config": pod}})


def test_native_controller_does_not_receive_kubernetes_pins():
    config = _controller_config_for_execution(
        {}, controller_backend="nebius", infra="nebius"
    )
    assert "kubernetes" not in config


def test_kubernetes_controller_receives_the_same_pins_as_workers():
    config = _controller_config_for_execution(
        {}, controller_backend="kubernetes", infra="k8s/selected"
    )
    assert config["jobs"]["controller"]["resources"]["region"] == "selected"
    assert "skypilot==0.12.2" in str(config["kubernetes"]["pod_config"])


@pytest.mark.parametrize("container_name", [None, "ray-node"])
@pytest.mark.parametrize(
    "context",
    [
        {"remote_identity": "NO_UPLOAD"},
        {"pod_config": {"spec": {"imagePullSecrets": [{"name": "registry"}]}}},
    ],
)
def test_context_without_constraint_override_inherits_the_global_env(
    container_name, context
):
    container = {"env": [{"name": "UV_CONSTRAINT", "value": "/user.txt"}]}
    if container_name:
        container["name"] = container_name
    config = {
        "kubernetes": {
            "pod_config": {"spec": {"containers": [container]}},
            "context_configs": {"selected": context},
        }
    }
    result = with_kubernetes_runtime_pins(config)
    assert result["kubernetes"]["context_configs"]["selected"] == context
    assert _constraints(result["kubernetes"]["pod_config"]).startswith("/user.txt ")


@pytest.mark.parametrize(
    "user_constraints", ["", "/user.txt", "/first.txt /second.txt", "/literal-*.txt"]
)
def test_login_profile_releases_only_bootstrap_constraints(tmp_path, user_constraints):
    import os
    import shlex
    import subprocess

    pod = with_kubernetes_runtime_pins({})["kubernetes"]["pod_config"]
    bootstrap_value = " ".join(filter(None, [user_constraints, _constraints(pod)]))
    profiles = tmp_path / "profile.d"
    profiles.mkdir()
    (profiles / "container_env_var.sh").write_text(
        "export UV_CONSTRAINT=" + shlex.quote(bootstrap_value) + "\n"
    )
    annotations = pod["metadata"]["annotations"]
    release = annotations["npa.nebius.com/sky-runtime-profile"]
    mount = next(item for item in _main(pod)["volumeMounts"] if "subPath" in item)
    (profiles / mount["mountPath"].split("/")[-1]).write_text(release)
    # Replay SkyPilot's exported pod env, then the generated login profile.
    result = subprocess.run(
        [
            "/bin/sh",
            "-c",
            'for profile in "$1"/*.sh; do . "$profile"; done; printf "%s" "${UV_CONSTRAINT-}"',
            "profile-test",
            str(profiles),
        ],
        env={**os.environ, "UV_CONSTRAINT": bootstrap_value},
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.split() == user_constraints.split()
    assert mount["subPath"] == "release.sh"
    assert mount["readOnly"] is True


def test_ray_and_setup_commands_release_pins_after_input_validation():
    documents = [{"setup": "echo setup", "run": "echo run"}, {"run": None}]
    isolate_task_runtime_dependencies(documents)
    for phase in ("setup", "run"):
        assert documents[0][phase].startswith(
            "if [ -r /etc/profile.d/zz-npa-sky-runtime-pins.sh ];"
        )
        assert documents[0][phase].endswith("echo " + phase)
    assert documents[1] == {"run": None}
    original = deepcopy(documents)
    isolate_task_runtime_dependencies(documents)
    assert documents == original


@pytest.mark.parametrize("phase", ["setup", "run"])
def test_non_login_ray_shell_releases_bootstrap_pins(tmp_path, monkeypatch, phase):
    import os
    import subprocess

    from npa.orchestration.skypilot import pod_runtime

    pod = with_kubernetes_runtime_pins({})["kubernetes"]["pod_config"]
    profile = tmp_path / "release.sh"
    profile.write_text(
        pod["metadata"]["annotations"]["npa.nebius.com/sky-runtime-profile"]
    )
    monkeypatch.setattr(pod_runtime, "_PROFILE", str(profile))
    documents = [{phase: 'printf "%s" "${UV_CONSTRAINT-}"'}]
    isolate_task_runtime_dependencies(documents)
    script = tmp_path / "ray-task.sh"
    script.write_text(documents[0][phase])
    result = subprocess.run(
        ["/bin/bash", "--noprofile", "--norc", "-i", str(script)],
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "UV_CONSTRAINT": "/user.txt " + _constraints(pod),
        },
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout == "/user.txt"


@pytest.mark.parametrize(
    "profile",
    [
        "byof-solution-smoke-libero-b200-gpu.yaml",
        "byof-solution-smoke-libero-customer-b200-gpu.yaml",
    ],
)
def test_signed_libero_commands_and_profile_digests_are_preserved(profile):
    from pathlib import Path

    import yaml

    from npa.execution_preflight import libero_executable_profile_sha256
    from npa.workflows.byof import libero_customer

    path = Path(libero_customer.__file__).parent / "profiles" / profile
    documents = list(yaml.safe_load_all(path.read_text()))
    original = deepcopy(documents)
    digest = libero_executable_profile_sha256(documents)
    isolate_task_runtime_dependencies(documents)
    assert documents == original
    assert libero_executable_profile_sha256(documents) == digest
