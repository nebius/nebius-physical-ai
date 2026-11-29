"""Stage a pinned GR00T N1.5 checkpoint from Hugging Face without leaking identity.

The checkpoint may be the public N1.5 base or a private task-finetuned N1.5
checkpoint. Errors and evidence identify the model only by a SHA-256 of its
repository and revision, so private repository names and tokens never reach
logs, receipts, or exception text.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, MutableMapping

MODEL_ALLOW_PATTERNS = (
    "config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "experiment_cfg/*",
)
_REVISION = re.compile(r"[0-9a-f]{40}")
_ACCESS_STATUS_CODES = {401, 403}


class ModelAccessError(RuntimeError):
    """Model checkpoint access failed; the message never names the repository.

    Args:
        message: Generic, identity-hashed failure description.
    Returns:
        None.
    Raises:
        None.
    """


def take_hf_token(environ: MutableMapping[str, str] = os.environ) -> str | None:
    """Remove Hugging Face tokens from the environment and return one.

    Removing both variables keeps later subprocesses, such as the native
    trainer, from inheriting the credential.

    Args:
        environ: Environment mapping to consume; defaults to the process environment.
    Returns:
        ``HF_TOKEN`` when set and nonempty, otherwise ``HUGGING_FACE_HUB_TOKEN``,
        otherwise ``None``.
    Raises:
        None.
    """
    preferred = environ.pop("HF_TOKEN", None)
    legacy = environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    return preferred or legacy or None


def model_identity_sha256(repository: str, revision: str) -> str:
    """Hash a model repository and revision into a non-identifying identity.

    Args:
        repository: Hugging Face model repository.
        revision: Commit revision.
    Returns:
        SHA-256 hex digest of ``repository@revision``.
    Raises:
        None.
    """
    return hashlib.sha256(f"{repository}@{revision}".encode()).hexdigest()


def download_checkpoint(
    repository: str,
    revision: str,
    destination: Path,
    *,
    token: str | None,
    downloader: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download only N1.5 config, weights, and experiment metadata at a pinned commit.

    Args:
        repository: Hugging Face model repository; never echoed in output.
        revision: 40-character lowercase commit SHA.
        destination: New local directory for the checkpoint.
        token: Hugging Face token, or ``None`` for anonymous access.
        downloader: ``snapshot_download``-compatible callable; defaults to
            ``huggingface_hub.snapshot_download``.
    Returns:
        Evidence with the model identity hash, revision, whether a token was
        supplied, the allow patterns, and the downloaded file count.
    Raises:
        ValueError: The revision is not pinned or the checkpoint is not N1.5.
        FileExistsError: Destination already exists.
        ModelAccessError: The hub denied access or the download failed.
    """
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ValueError("revision must be a 40-character lowercase commit SHA")
    if token is not None and not isinstance(token, str):
        raise ValueError("token must be a string or None")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("checkpoint destination must be a new directory")
    identity = model_identity_sha256(repository, revision)
    if downloader is None:
        from huggingface_hub import snapshot_download as downloader
    _fetch(downloader, repository, revision, destination, token, identity)
    return {
        "model_identity_sha256": identity,
        "revision": revision,
        "token_supplied": bool(token),
        "allow_patterns": list(MODEL_ALLOW_PATTERNS),
        "files": _verify_n15_checkpoint(destination),
    }


def _fetch(downloader, repository, revision, destination, token, identity):
    try:
        downloader(
            repository,
            revision=revision,
            local_dir=str(destination),
            allow_patterns=list(MODEL_ALLOW_PATTERNS),
            token=token if token else False,
        )
    except Exception as error:
        kind = _hub_error_kind(error)
        if kind is None:
            # Transport and filesystem errors can also embed the repository URL
            # or path; report only the error class and the identity digest.
            raise ModelAccessError(
                f"model checkpoint download failed for model identity "
                f"{identity[:12]}: {type(error).__name__}"
            ) from None
        # Hub exceptions embed the repository URL, so the cause is not chained.
        raise ModelAccessError(_access_message(kind, error, identity)) from None


def _access_message(kind, error, identity):
    short_identity = identity[:12]
    if kind == "HfHubHTTPError" and not _is_access_status(error):
        return f"model checkpoint download failed for model identity {short_identity}: {kind}"
    return (
        f"model checkpoint access failed for model identity {short_identity}: {kind}; "
        "supply HF_TOKEN via the workflow secret when the checkpoint is private"
    )


def _hub_error_kind(error):
    try:
        from huggingface_hub import errors
    except ImportError:
        return None
    for name in (
        "GatedRepoError",
        "RepositoryNotFoundError",
        "RevisionNotFoundError",
        "HfHubHTTPError",
    ):
        kind = getattr(errors, name, None)
        if kind is not None and isinstance(error, kind):
            return name
    return None


def _is_access_status(error):
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None) in _ACCESS_STATUS_CODES


def _verify_n15_checkpoint(destination):
    config_path = destination / "config.json"
    if not config_path.is_file():
        raise ValueError("downloaded checkpoint has no config.json")
    config = json.loads(config_path.read_text())
    if not isinstance(config, dict) or config.get("model_type") != "gr00t_n1_5":
        raise ValueError("downloaded checkpoint is not GR00T N1.5")
    if not any(destination.glob("*.safetensors")):
        raise ValueError("downloaded checkpoint has no safetensors weights")
    files = [
        path
        for path in destination.rglob("*")
        if path.is_file() and ".cache" not in path.relative_to(destination).parts
    ]
    return len(files)
