"""Verify pinned N1.5 checkpoint staging never leaks tokens or private names."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from npa.workbench.groot.model_source import (
    MODEL_ALLOW_PATTERNS,
    ModelAccessError,
    download_checkpoint,
    model_identity_sha256,
    take_hf_token,
)

TOKEN = "sentinel-not-a-real-token-value"
REPOSITORY = "example-org/synthetic-private-n15"
REVISION = "0123456789abcdef0123456789abcdef01234567"


class HfHubHTTPError(Exception):
    def __init__(self, message, response=None):
        super().__init__(message)
        self.response = response


class RepositoryNotFoundError(HfHubHTTPError):
    pass


class GatedRepoError(RepositoryNotFoundError):
    pass


class RevisionNotFoundError(HfHubHTTPError):
    pass


@pytest.fixture
def fake_hub(monkeypatch):
    """Install a hermetic stand-in for huggingface_hub and record calls."""

    calls = []
    hub = ModuleType("huggingface_hub")
    errors = ModuleType("huggingface_hub.errors")
    for kind in (
        HfHubHTTPError,
        RepositoryNotFoundError,
        GatedRepoError,
        RevisionNotFoundError,
    ):
        setattr(errors, kind.__name__, kind)
    hub.errors = errors
    hub.snapshot_download = _writer(calls)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return calls


def _writer(calls, model_type="gr00t_n1_5"):
    def snapshot_download(repository, **kwargs):
        calls.append((repository, kwargs))
        local = kwargs["local_dir"]
        from pathlib import Path

        root = Path(local)
        (root / "experiment_cfg").mkdir(parents=True)
        (root / ".cache/huggingface").mkdir(parents=True)
        (root / ".cache/huggingface/download.lock").write_text("")
        (root / "config.json").write_text(json.dumps({"model_type": model_type}))
        (root / "model-00001-of-00001.safetensors").write_bytes(b"synthetic")
        (root / "experiment_cfg/metadata.json").write_text("{}")
        return local

    return snapshot_download


def _assert_private(*texts):
    for text in texts:
        assert TOKEN not in text
        assert REPOSITORY not in text
        assert "synthetic-private-n15" not in text


def test_downloader_receives_pinned_revision_token_and_allow_patterns(
    tmp_path, fake_hub
):
    calls = []
    evidence = download_checkpoint(
        REPOSITORY, REVISION, tmp_path / "base", token=TOKEN, downloader=_writer(calls)
    )
    ((repository, kwargs),) = calls
    assert repository == REPOSITORY
    assert kwargs == {
        "revision": REVISION,
        "local_dir": str(tmp_path / "base"),
        "allow_patterns": list(MODEL_ALLOW_PATTERNS),
        "token": TOKEN,
    }
    assert evidence == {
        "model_identity_sha256": model_identity_sha256(REPOSITORY, REVISION),
        "revision": REVISION,
        "token_supplied": True,
        "allow_patterns": list(MODEL_ALLOW_PATTERNS),
        "files": 3,
    }
    _assert_private(json.dumps(evidence), repr(evidence))


def test_default_downloader_is_snapshot_download_with_token_false(tmp_path, fake_hub):
    evidence = download_checkpoint(REPOSITORY, REVISION, tmp_path / "m", token=None)
    assert fake_hub[0][1]["token"] is False
    assert evidence["token_supplied"] is False
    download_checkpoint(REPOSITORY, REVISION, tmp_path / "n", token="")
    assert fake_hub[1][1]["token"] is False


@pytest.mark.parametrize(
    "revision", ["main", "v1.5", REVISION.upper(), REVISION[:-1], REVISION + "0", 7]
)
def test_unpinned_revision_is_rejected_before_any_download(tmp_path, revision):
    def downloader(*_args, **_kwargs):
        pytest.fail("download must not start")

    with pytest.raises(ValueError, match="40-character"):
        download_checkpoint(
            REPOSITORY, revision, tmp_path / "m", token=TOKEN, downloader=downloader
        )


def test_existing_destination_is_rejected(tmp_path):
    with pytest.raises(FileExistsError):
        download_checkpoint(
            REPOSITORY,
            REVISION,
            tmp_path,
            token=None,
            downloader=lambda *a, **k: pytest.fail("download must not start"),
        )


@pytest.mark.parametrize(
    "error",
    [
        GatedRepoError(f"gated {REPOSITORY} with {TOKEN}"),
        RepositoryNotFoundError(f"missing https://hf.co/{REPOSITORY}"),
        RevisionNotFoundError(f"no revision in {REPOSITORY}"),
        HfHubHTTPError(f"denied {REPOSITORY}", SimpleNamespace(status_code=403)),
        HfHubHTTPError(f"unauthorized {TOKEN}", SimpleNamespace(status_code=401)),
    ],
)
def test_hub_access_errors_become_generic_model_access_errors(
    tmp_path, fake_hub, error
):
    def downloader(*_args, **_kwargs):
        raise error

    with pytest.raises(ModelAccessError) as raised:
        download_checkpoint(
            REPOSITORY, REVISION, tmp_path / "m", token=TOKEN, downloader=downloader
        )
    identity = model_identity_sha256(REPOSITORY, REVISION)[:12]
    message = str(raised.value)
    assert f"model identity {identity}: {type(error).__name__}" in message
    assert "HF_TOKEN via the workflow secret" in message
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    _assert_private(message, repr(raised.value))


def test_other_hub_http_errors_are_generic_download_failures(tmp_path, fake_hub):
    def downloader(*_args, **_kwargs):
        raise HfHubHTTPError(f"server {REPOSITORY}", SimpleNamespace(status_code=500))

    with pytest.raises(ModelAccessError, match="download failed") as raised:
        download_checkpoint(
            REPOSITORY, REVISION, tmp_path / "m", token=TOKEN, downloader=downloader
        )
    _assert_private(str(raised.value), repr(raised.value))


@pytest.mark.parametrize(
    "error",
    [
        OSError(f"connection reset while fetching /{REPOSITORY}/resolve/{REVISION}"),
        RuntimeError(f"unexpected failure for {REPOSITORY} with {TOKEN}"),
    ],
)
def test_transport_errors_never_expose_repository_or_token(tmp_path, fake_hub, error):
    def downloader(*_args, **_kwargs):
        raise error

    with pytest.raises(ModelAccessError, match="download failed") as raised:
        download_checkpoint(
            REPOSITORY, REVISION, tmp_path / "m", token=TOKEN, downloader=downloader
        )
    assert type(error).__name__ in str(raised.value)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    _assert_private(str(raised.value), repr(raised.value))


def test_non_n15_checkpoint_is_rejected(tmp_path, fake_hub):
    with pytest.raises(ValueError, match="not GR00T N1.5"):
        download_checkpoint(
            REPOSITORY,
            REVISION,
            tmp_path / "m",
            token=None,
            downloader=_writer([], model_type="gr00t_n1"),
        )


def test_checkpoint_without_weights_is_rejected(tmp_path):
    def downloader(_repository, *, local_dir, **_kwargs):
        from pathlib import Path

        Path(local_dir).mkdir()
        (Path(local_dir) / "config.json").write_text('{"model_type": "gr00t_n1_5"}')

    with pytest.raises(ValueError, match="safetensors"):
        download_checkpoint(
            REPOSITORY, REVISION, tmp_path / "m", token=None, downloader=downloader
        )


def test_take_hf_token_pops_both_variables_and_prefers_hf_token():
    environ = {"HF_TOKEN": TOKEN, "HUGGING_FACE_HUB_TOKEN": "legacy", "OTHER": "kept"}
    assert take_hf_token(environ) == TOKEN
    assert environ == {"OTHER": "kept"}
    environ = {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": "legacy"}
    assert take_hf_token(environ) == "legacy" and environ == {}
    assert take_hf_token({"HF_TOKEN": ""}) is None
    assert take_hf_token({}) is None


def test_take_hf_token_defaults_to_process_environment(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", TOKEN)
    import os

    assert take_hf_token() == TOKEN
    assert "HF_TOKEN" not in os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in os.environ
