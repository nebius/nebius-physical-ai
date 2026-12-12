"""Opt-in local validation using the pinned SkyPilot config merger, without cloud access."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from npa.orchestration.skypilot.pod_runtime import with_kubernetes_runtime_pins

pytestmark = pytest.mark.e2e_skypilot

_MERGE = """
import json, sys
import sky
from sky.utils import config_utils
assert sky.__version__ == '0.12.2'
config = json.load(sys.stdin)
pod = config_utils.get_cloud_config_value_from_dict(
    config, 'kubernetes', ('pod_config',), region='selected', default_value={})
base = {'spec': {'containers': [{'name': 'ray-node'}]}}
config_utils.merge_k8s_configs(base, pod)
print(json.dumps(base))
"""


@pytest.mark.parametrize(
    "container_names", [(None,), ("ray-node",), (None, "ray-node"), ("ray-node", None)]
)
@pytest.mark.parametrize(
    "context",
    [
        {"remote_identity": "NO_UPLOAD"},
        {"pod_config": {"spec": {"imagePullSecrets": [{"name": "registry"}]}}},
    ],
)
def test_native_context_merge_preserves_global_user_constraints(
    tmp_path, container_names, context
):
    """Exercise both upstream merge passes, including legacy unnamed containers."""
    if os.environ.get("NPA_E2E_SKYPILOT_POD_RUNTIME") != "1":
        pytest.skip(
            "Set NPA_E2E_SKYPILOT_POD_RUNTIME=1 for local native merge validation"
        )
    sky_bin = os.environ.get("NPA_SKYPILOT_BIN")
    assert sky_bin, "Set NPA_SKYPILOT_BIN to the pinned isolated runtime"
    containers = [{"name": name} if name else {} for name in container_names]
    containers[0]["env"] = [{"name": "UV_CONSTRAINT", "value": "/user.txt"}]
    config = with_kubernetes_runtime_pins(
        {
            "kubernetes": {
                "pod_config": {"spec": {"containers": containers}},
                "context_configs": {"selected": context},
            }
        }
    )
    result = subprocess.run(
        [str(Path(sky_bin).parent / "python"), "-c", _MERGE],
        input=json.dumps(config),
        capture_output=True,
        text=True,
        check=False,
        env={"HOME": str(tmp_path), "PATH": os.defpath},
    )
    assert result.returncode == 0, result.stderr
    pod = json.loads(result.stdout)
    env = pod["spec"]["containers"][0]["env"]
    value = next(item["value"] for item in env if item["name"] == "UV_CONSTRAINT")
    assert value.split() == ["/user.txt", "/etc/npa-sky-runtime-pins/constraints.txt"]
    volume = next(
        item
        for item in pod["spec"]["volumes"]
        if item["name"] == "npa-sky-runtime-pins"
    )
    paths = [item["path"] for item in volume["downwardAPI"]["items"]]
    assert paths == ["constraints.txt", "release.sh"]
