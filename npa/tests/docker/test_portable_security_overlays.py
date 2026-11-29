"""Protect portable fixes without changing the pinned model dependency graph."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2] / "docker" / "workbench"
HARDENED_NLTK_VERSION = "3.10.3.post1+npa.cbc98458"


@pytest.mark.parametrize(
    "image", ["openpi", "alpamayo2-super", "cosmos3", "cosmos3-ray-serve"]
)
def test_portable_overlay_hashes_and_application_order(image: str) -> None:
    directory = ROOT / image
    lock = (directory / "security-upgrades-requirements.txt").read_text()
    entries = re.findall(
        r"^([\w.-]+(?:\[[^]]+\])?==[^\n]+)(.*?)(?=^[\w.-]+==|\Z)", lock, re.M | re.S
    )
    assert entries
    for requirement, hashes in entries:
        assert re.search(r"--hash=sha256:[0-9a-f]{64}", requirement + hashes)
    docker = (directory / "Dockerfile").read_text()
    sync = docker.index("uv sync")
    if image == "cosmos3-ray-serve":
        resolver = "uv pip install --python .venv/bin/python --require-hashes"
        assert "--find-links /tmp/gradio-derivative" in docker
    else:
        resolver = "--no-deps --require-hashes"
    overlay = docker.index(resolver, sync)
    check = docker.index('"pip","check"' if image == "openpi" else "pip check", overlay)
    assert sync < overlay < check
    if image == "cosmos3-ray-serve":
        assert "--no-deps" not in docker[overlay:check]
        for requirement in (
            "aiohttp==3.14.4",
            "audioop-lts==0.2.2",
            "certifi==2026.10.19",
            "opentelemetry-api==1.45.2",
        ):
            assert requirement in lock
    assert "pillow==13.0.0" in lock
    if image in {"openpi", "cosmos3", "cosmos3-ray-serve"}:
        assert "msgpack==1.2.3" in lock
    if image == "openpi":
        assert "yarl==1.25.1" in lock
        assert "certifi==2026.10.19" in lock
    assert "setuptools==84.2.1" in lock
    if image == "cosmos3":
        assert "certifi==2026.10.23" in lock
        assert "uv==0.13.4" in lock


def test_pyasn1_security_floor_covers_all_affected_runtime_closures() -> None:
    """Keep schemaless ASN.1 decoder runtime closures above the CPU-exhaustion fix."""

    manifests = (
        ROOT / "common" / "sim2real-control-requirements.txt",
        ROOT / "cosmos3-ray-serve" / "security-upgrades-requirements.in",
        ROOT / "cosmos3-ray-serve" / "security-upgrades-requirements.txt",
        ROOT / "openpi" / "gcs-requirements.txt",
        ROOT / "openpi" / "security-upgrades-requirements.in",
        ROOT / "openpi" / "security-upgrades-requirements.txt",
    )
    expected_hashes = {
        "4017b0fce125096b8573b39c989fdb1a4b19cf761e683398184550fea0e66587",
        "6b11616a6bcf3a40e635f082bb232fa57b5e0dd7f517bd7ddd69ec3794508a47",
    }
    for manifest in manifests:
        content = manifest.read_text(encoding="utf-8")
        assert "pyasn1==0.6.5" in content
        assert "pyasn1==0.6.4" not in content
        if manifest.suffix == ".txt" and "requirements" in manifest.name:
            if "sim2real-control" not in manifest.name:
                entry = re.search(
                    r"^pyasn1==0.6.5(?P<hashes>.*?)(?=^[\w.-]+==|\Z)",
                    content,
                    re.M | re.S,
                )
                assert entry
                hashes = set(re.findall(r"sha256:([0-9a-f]{64})", entry.group()))
                assert expected_hashes <= hashes


def test_hardened_nltk_source_install_contract() -> None:
    installer = (ROOT / "common" / "install_hardened_nltk.sh").read_text()
    verifier = (ROOT / "common" / "verify_hardened_nltk.py").read_text()
    commit = "cbc98458b43de5f792f0382583c16df39e5c5117"
    archive_sha = "3c4a9e92b53e34074ae5b7bbf21109868b5ef620b40c68b8542a2db37f7d9d0c"

    assert f'NLTK_SOURCE_COMMIT="{commit}"' in installer
    assert f'NLTK_SOURCE_SHA256="{archive_sha}"' in installer
    assert f'NLTK_HARDENED_VERSION="{HARDENED_NLTK_VERSION}"' in installer
    assert "codeload.github.com/nltk/nltk/tar.gz/${NLTK_SOURCE_COMMIT}" in installer
    assert "sha256sum --check --strict" in installer
    assert "--no-deps --no-build-isolation" in installer
    assert f'HARDENED_VERSION = "{HARDENED_NLTK_VERSION}"' in verifier

    affected = {
        "cosmos3": ROOT / "cosmos3" / "security-upgrades-requirements.in",
        "cosmos3-nano-video": ROOT / "cosmos3-nano-video" / "requirements.txt",
        "cosmos3-ray-serve": (
            ROOT / "cosmos3-ray-serve" / "security-upgrades-requirements.in"
        ),
        "cosmos2-transfer": ROOT / "cosmos2-transfer" / "security-overrides.txt",
    }
    for image, manifest in affected.items():
        requirements = manifest.read_text()
        docker = (ROOT / image / "Dockerfile").read_text()
        assert not re.search(r"^nltk(?:\[[^]]+\])?\s*[=<>~!]", requirements, re.M)
        assert "docker/workbench/common/install_hardened_nltk.sh" in docker
        assert "docker/workbench/common/verify_hardened_nltk.py" in docker
        assert "/opt/npa/install_hardened_nltk.sh" in docker
        assert "/opt/npa/verify_hardened_nltk.py" in docker

    nano_requirements = affected["cosmos3-nano-video"].read_text()
    assert re.search(r"^aiohttp==3\.14\.4$", nano_requirements, re.M)
    for dependency in ("click", "defusedxml", "joblib", "regex", "tqdm"):
        assert re.search(rf"^{dependency}==", nano_requirements, re.M)


def test_transfer_overlay_retains_exact_verified_wheel_urls() -> None:
    text = (ROOT / "cosmos2-transfer" / "security-overrides.txt").read_text()
    requirements = [
        line for line in text.splitlines() if line and not line.startswith("#")
    ]
    assert len(requirements) == len(set(requirements))
    assert all(
        re.fullmatch(
            r"https://files\.pythonhosted\.org/[^\s]+\.whl#sha256=[0-9a-f]{64}", line
        )
        for line in requirements
    )
    assert "pillow-12.3.0" in text
    assert "gitpython-3.2.1" in text
    assert "hydra_core-1.3.8" in text
    assert "urllib3-2.8.0" in text
    assert "msal-1.38.0" in text
    assert "protobuf-6.33.5" in text


@pytest.mark.parametrize(
    "wrong", [None, "torch", "torchvision", "torchcodec", "natten", "flash-attn"]
)
def test_cosmos3_accelerator_group_rejects_mixed_abis(
    monkeypatch: pytest.MonkeyPatch, wrong: str | None
) -> None:
    spec = importlib.util.spec_from_file_location(
        "cosmos3_verify_security", ROOT / "cosmos3" / "verify_env.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    versions = {
        "torch": "2.13.0+cu130",
        "torchvision": "0.28.0+cu130",
        "torchcodec": "0.14.0+cu130",
        "natten": "0.21.6+cu130.torch213",
    }
    if wrong:
        versions[wrong] = "0.0.0"

    def version(name: str) -> str:
        if name not in versions:
            raise module.metadata.PackageNotFoundError(name)
        return versions[name]

    monkeypatch.setattr(module.metadata, "version", version)
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="2.13.0+cu130", version=SimpleNamespace(cuda="13.0")
        ),
    )
    monkeypatch.setitem(sys.modules, "natten", SimpleNamespace(__version__="0.21.6"))
    monkeypatch.setitem(
        sys.modules, "natten.functional", SimpleNamespace(attention=lambda: None)
    )
    if wrong:
        with pytest.raises(RuntimeError):
            module.check_torch_stack()
    else:
        assert "natten=" in module.check_torch_stack()


def test_python_ray_runtime_excludes_unused_java_worker_bundle() -> None:
    docker = (ROOT / "cosmos3-ray-serve" / "Dockerfile").read_text()
    verifier = (ROOT / "cosmos3-ray-serve" / "verify_env.py").read_text()
    assert '"jars" / "ray_dist.jar"' in docker
    assert "p.unlink(missing_ok=True)" in docker
    assert '"jars" / "ray_dist.jar"' in verifier
    assert "unused Java worker bundle remains" in verifier


@pytest.mark.parametrize("image", ["cosmos3", "cosmos3-ray-serve"])
def test_cosmos_images_patch_every_bootstrap_interpreter(image: str) -> None:
    docker = (ROOT / image / "Dockerfile").read_text()
    # This lock is applied to every uv-managed interpreter that survives into
    # these images. Keep its pip vendor closure above the certifi advisory fix.
    shared_lock = (ROOT / "sonic" / "packaging-requirements.txt").read_text()
    assert "pip==26.2.2" in shared_lock
    assert "pip==26.2.1" not in shared_lock
    assert "setuptools==84.2.1" in shared_lock
    assert "docker/workbench/sonic/packaging-requirements.txt" in docker
    assert 'Path("/opt/uv/python").glob("*/bin/python3")' in docker
    assert '"--no-deps","--require-hashes"' in docker
    assert "flash-attn flash-attn-3-nv" in docker


def test_soupsieve_security_floor_and_hashes_cover_openpi_overlay() -> None:
    for suffix in ("in", "txt"):
        content = (
            ROOT / "openpi" / f"security-upgrades-requirements.{suffix}"
        ).read_text()
        assert re.search(r"^soupsieve==4\.0\.0(?:\s|$)", content, re.M)
        if suffix == "txt":
            entry = re.search(
                r"^soupsieve==4\.0\.0.*?(?=^[\w.-]+==|\Z)", content, re.M | re.S
            )
            assert entry
            assert {
                "5e7494bfce90e06676cfb4c5c2cf22243e98e5cf24646bb1ecdda46d318550a0",
                "ccd6470b256394ac44b08b86fd94b30a17d335a5335c8a3d15565f7b03d3c8cf",
            } <= set(re.findall(r"sha256:([0-9a-f]{64})", entry.group()))


def test_traceparent_parser_security_floor_covers_runtime_manifests() -> None:
    from packaging.version import Version

    checked = []
    for manifest in ROOT.rglob("*requirements*"):
        if not manifest.is_file() or manifest.suffix not in {".in", ".txt", ".lock"}:
            continue
        for version in re.findall(
            r"^opentelemetry-api==([^\s\\;]+)", manifest.read_text(), re.M
        ):
            assert Version(version) >= Version("1.45.2"), str(manifest)
            checked.append(manifest)
    assert ROOT / "openpi" / "gcs-requirements.txt" in checked
    assert ROOT / "common" / "sim2real-envgen-requirements.txt" in checked
    assert ROOT / "cosmos3-ray-serve" / "security-upgrades-requirements.txt" in checked
