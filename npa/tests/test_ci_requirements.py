"""Check reproducible CI dependency pins and their refresh contract."""

from pathlib import Path
import shutil
import sys

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ci_requirements  # noqa: E402


def _copy_inputs(root: Path) -> None:
    for name in ("pyproject.toml", "ci/constraints.in", "ci/requirements.txt"):
        target = root / "npa" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ci_requirements._ROOT / "npa" / name, target)


def test_committed_ci_pins_match_dependency_inputs() -> None:
    """Require contributors to refresh pins after CI dependency changes.

    Args:
        None.
    Returns:
        None.
    Raises:
        ValueError: The dependency fingerprint is stale.
    """
    ci_requirements._check(ci_requirements._ROOT)


def test_oauthlib_security_floor_is_locked() -> None:
    """Keep the CI environment above the OAuthLib security fixes."""

    constraints = [
        Requirement(line)
        for line in (ci_requirements._ROOT / "npa/ci/constraints.in")
        .read_text()
        .splitlines()
        if line and not line.startswith("#")
    ]
    oauthlib_constraint = next(item for item in constraints if item.name == "oauthlib")
    assert Version("3.3.1") not in oauthlib_constraint.specifier
    assert Version("4.0.0") not in oauthlib_constraint.specifier
    assert Version("4.0.1") in oauthlib_constraint.specifier

    pins = [
        Requirement(line)
        for line in (ci_requirements._ROOT / "npa/ci/requirements.txt")
        .read_text()
        .splitlines()
        if line and not line.startswith("#")
    ]
    oauthlib_pin = next(item for item in pins if item.name == "oauthlib")
    assert str(oauthlib_pin.specifier).startswith("==")
    assert Version(str(oauthlib_pin.specifier).removeprefix("==")) >= Version("4.0.1")


@pytest.mark.parametrize(
    "name,vulnerable,patched",
    [
        ("certifi", "2026.7.22", "2026.10.19"),
        ("filelock", "4.2.4", "4.3.0"),
        ("gitpython", "3.2.0", "3.2.1"),
        ("opentelemetry-api", "1.45.1", "1.45.2"),
        ("pyasn1", "0.6.4", "0.6.5"),
        ("setuptools", "84.0.0", "84.1.0"),
    ],
)
def test_ci_rejects_known_vulnerable_dependency_versions(
    name: str, vulnerable: str, patched: str
) -> None:
    """Keep repaired dependency versions required during future lock refreshes.

    Args:
        name: Dependency requiring a security floor.
        vulnerable: Previously vulnerable release.
        patched: First repaired release.
    Returns:
        None.
    Raises:
        AssertionError: The constraint permits a vulnerable release.
    """
    lines = (ci_requirements._ROOT / "npa/ci/constraints.in").read_text().splitlines()
    requirements = [
        Requirement(line) for line in lines if line and not line.startswith("#")
    ]
    floor = next(item for item in requirements if canonicalize_name(item.name) == name)
    assert Version(vulnerable) not in floor.specifier
    assert Version(patched) in floor.specifier


def test_pillow_security_floor_and_client_python_requirement_agree() -> None:
    """Reject vulnerable Pillow without advertising an incompatible interpreter.

    Args:
        None.
    Returns:
        None.
    Raises:
        AssertionError: Pillow or the client interpreter floor regresses.
    """
    project = ci_requirements.tomllib.loads(
        (ci_requirements._ROOT / "npa/pyproject.toml").read_text()
    )["project"]
    pillow = next(
        Requirement(line)
        for line in project["dependencies"]
        if canonicalize_name(Requirement(line).name) == "pillow"
    )
    assert Version("12.3.0") not in pillow.specifier
    assert Version("13.0.0") not in pillow.specifier
    assert Version("13.1.0") in pillow.specifier
    supported = SpecifierSet(project["requires-python"])
    assert Version("3.10") not in supported
    assert Version("3.11") in supported


def test_sqlite_checkpoint_security_fix_covers_agent_and_dev_installs() -> None:
    """Keep every public installation path above the checkpoint CVE fix."""

    manifest = ci_requirements.tomllib.loads(
        (ci_requirements._ROOT / "npa/pyproject.toml").read_text()
    )
    project = manifest["project"]
    sources = (
        project["optional-dependencies"]["agent-specialists"],
        project["optional-dependencies"]["dev"],
        manifest["dependency-groups"]["dev"],
    )
    for requirements in sources:
        checkpoint = next(
            Requirement(item)
            for item in requirements
            if canonicalize_name(Requirement(item).name)
            == "langgraph-checkpoint-sqlite"
        )
        assert Version("3.1.1") not in checkpoint.specifier
        assert Version("3.1.2") in checkpoint.specifier


@pytest.mark.parametrize("name", ["pyproject.toml", "ci/constraints.in"])
def test_dependency_changes_require_refresh(tmp_path: Path, name: str) -> None:
    """Reject stale pins when core requirements or the CPU constraint change.

    Args:
        tmp_path: Isolated input repository.
        name: Dependency source to change.
    Returns:
        None.
    Raises:
        AssertionError: An outdated lock passes validation.
    """
    _copy_inputs(tmp_path)
    path = tmp_path / "npa" / name
    source = path.read_text()
    path.write_text(
        source.replace("typer>=0.24", "typer>=0.25")
        if name == "pyproject.toml"
        else source + "onnx==1.22.0\n"
    )
    with pytest.raises(ValueError, match="CI dependencies changed"):
        ci_requirements._check(tmp_path)


def test_non_dependency_changes_do_not_require_refresh(tmp_path: Path) -> None:
    """Allow unrelated package metadata and image configuration edits.

    Args:
        tmp_path: Isolated input repository.
    Returns:
        None.
    Raises:
        ValueError: Unrelated metadata unexpectedly invalidates the pins.
    """
    _copy_inputs(tmp_path)
    path = tmp_path / "npa/pyproject.toml"
    path.write_text(path.read_text().replace('version = "0.1.0"', 'version = "0.1.1"'))
    ci_requirements._check(tmp_path)


def test_direct_generated_pin_changes_require_refresh(tmp_path: Path) -> None:
    """Reject Dependabot-style edits to the generated constraints body.

    Args:
        tmp_path: Isolated input repository.
    Returns:
        None.
    Raises:
        AssertionError: Edited pins retain a valid generated-content seal.
    """
    _copy_inputs(tmp_path)
    path = tmp_path / "npa/ci/requirements.txt"
    updated = path.read_text().replace("websockets==16.1.1", "websockets==17.1")
    path.write_text(updated)
    with pytest.raises(ValueError, match="CI generated pins changed"):
        ci_requirements._check(tmp_path)


def test_websockets_transport_pins_match_project_dependency() -> None:
    """Keep standalone transport environments aligned with the core pin.

    Raises:
        AssertionError: A desktop or Antioch transport drifts from the project.
    """
    project = ci_requirements.tomllib.loads(
        (ci_requirements._ROOT / "npa/pyproject.toml").read_text()
    )["project"]
    requirement = next(
        Requirement(item)
        for item in project["dependencies"]
        if Requirement(item).name == "websockets"
    )
    pinned = f"websockets{requirement.specifier}"
    assert str(requirement.specifier).startswith("==")
    for relative in (
        "npa/docker/workbench/antioch/requirements.txt",
        "npa/examples/antioch-openpi-live/Dockerfile",
        "npa/src/npa/tools/desktop/chat_setup.py",
    ):
        assert pinned in (ci_requirements._ROOT / relative).read_text(), relative


def test_application_lock_matches_shared_ci_pins() -> None:
    """Keep application dependency pairs consistent with the resolved CI closure.

    Args:
        None.
    Returns:
        None.
    Raises:
        AssertionError: A shared package has different application and CI pins.
    """
    environment = {
        "python_version": "3.12",
        "python_full_version": "3.12.0",
        "sys_platform": "linux",
    }
    locks = []
    for relative in ("requirements-lock.txt", "ci/requirements.txt"):
        pins = {}
        for line in (ci_requirements._ROOT / "npa" / relative).read_text().splitlines():
            if not line or line.startswith(("#", "-")):
                continue
            requirement = Requirement(line)
            if not requirement.marker or requirement.marker.evaluate(environment):
                pins[canonicalize_name(requirement.name)] = str(requirement.specifier)
        locks.append(pins)
    application, ci = locks
    mismatches = {
        name: (pin, ci[name])
        for name, pin in application.items()
        if name in ci and pin != ci[name]
    }
    assert not mismatches, f"Application pins differ from the CI closure: {mismatches}"


def test_rerun_decoding_extra_is_dev_only_and_mirrored() -> None:
    """Require the real RRD reader runtime without expanding production extras.

    Args:
        None.
    Returns:
        None.
    Raises:
        AssertionError: Either development entry point loses decoded RRD coverage.
    """
    manifest = ci_requirements.tomllib.loads(
        (ci_requirements._ROOT / "npa/pyproject.toml").read_text()
    )
    project = manifest["project"]
    core = next(
        Requirement(item)
        for item in project["dependencies"]
        if Requirement(item).name == "rerun-sdk"
    )
    assert not core.extras
    reader = f"rerun-sdk[catalog]{core.specifier}"
    assert reader in project["optional-dependencies"]["dev"]
    assert reader in manifest["dependency-groups"]["dev"]
    assert "datafusion" not in {
        Requirement(item).name for item in project["dependencies"]
    }


@pytest.mark.parametrize("version", ["3.11", "3.12", "3.14"])
def test_ci_pins_select_one_cpu_runtime_per_interpreter(version: str) -> None:
    """Resolve marker-qualified pins without admitting a CUDA dependency.

    Args:
        version: Supported CI interpreter.
    Returns:
        None.
    Raises:
        AssertionError: Pins overlap or select a different checkpoint runtime.
    """
    lines = (ci_requirements._ROOT / "npa/ci/requirements.txt").read_text().splitlines()
    requirements = [
        Requirement(line) for line in lines if line and not line.startswith("#")
    ]
    environment = {
        "python_version": version,
        "python_full_version": version + ".0",
        "sys_platform": "linux",
        "platform_python_implementation": "CPython",
        "implementation_name": "cpython",
    }
    active = [
        item
        for item in requirements
        if not item.marker or item.marker.evaluate(environment)
    ]
    names = [item.name for item in active]
    assert len(names) == len(set(names))
    assert all(
        item.url is None and str(item.specifier).startswith("==") for item in active
    )
    assert not any(name.startswith(("nvidia-", "triton")) for name in names)
    assert (
        str(next(item for item in active if item.name == "torch").specifier)
        == "==2.14.0+cpu"
    )


def test_refresh_preserves_pins_unless_upgrade_requested(
    tmp_path: Path, monkeypatch
) -> None:
    """Keep routine dependency refreshes separate from bulk version upgrades.

    Args:
        tmp_path: Isolated input repository.
        monkeypatch: Replaces the external compiler.
    Returns:
        None.
    Raises:
        AssertionError: A normal refresh upgrades every dependency or omits CPU routing.
    """
    _copy_inputs(tmp_path)
    commands = []
    monkeypatch.setattr(
        ci_requirements.subprocess, "check_output", lambda *a, **k: "uv 0.13.4"
    )
    monkeypatch.setattr(
        ci_requirements.subprocess, "run", lambda args, **kwargs: commands.append(args)
    )
    monkeypatch.setattr(ci_requirements, "_validate_linux_wheels", lambda root: None)
    ci_requirements._update(tmp_path, upgrade=False)
    ci_requirements._update(tmp_path, upgrade=True)
    assert "--upgrade" not in commands[0]
    assert commands[1][-1] == "--upgrade"
    assert "--torch-backend" in commands[0] and "cpu" in commands[0]
    assert "--universal" in commands[0]
    ci_requirements._check(tmp_path)
