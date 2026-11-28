"""Bind RECAP inference settings to the checkpoint's original training receipt."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from npa.workbench.groot.offline_feedback import file_digest
from npa.workbench.groot.recap_conditioning import sidecar_sha256

INFERENCE_CONTRACT_NAME = "inference-contract.json"


class InferenceContract(BaseModel):
    """The checkpoint and native input interpretation used during training.

    Args:
        schema_version: Contract format identity.
        data_config: Exact native data configuration selector used in training.
        embodiment_tag: Exact native embodiment tag used in training.
        groot_revision: Training's pinned native source revision.
        candidate_checkpoint_sha256: Digest of weights, config and metadata.
        training_receipt_sha256: Digest of the original training receipt.
    Returns:
        None.
    Raises:
        ValueError: A field is missing, malformed or unknown.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal["npa.groot.recap.inference/v1"] = (
        "npa.groot.recap.inference/v1"
    )
    data_config: str = Field(min_length=1)
    embodiment_tag: str = Field(min_length=1)
    groot_revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    candidate_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def load_inference_contract(
    checkpoint: Path,
    *,
    checkpoint_sha256: str,
    groot_revision: str,
    training_receipt: Path | None = None,
) -> InferenceContract:
    """Read a compact contract or derive it from an original training receipt.

    Args:
        checkpoint: Native trained checkpoint or exported bundle directory.
        checkpoint_sha256: Independently computed checkpoint digest.
        groot_revision: Revision required by the conditioning sidecar.
        training_receipt: Original receipt for re-exporting a legacy bundle.
    Returns:
        Settings bound to the supplied checkpoint and native revision.
    Raises:
        ValueError: Evidence is absent, invalid or names a different checkpoint.
    """
    path = checkpoint / INFERENCE_CONTRACT_NAME
    if path.is_file():
        contract = InferenceContract.model_validate(_read_document(path))
        if training_receipt is not None:
            derived = _contract_from_receipt(training_receipt, checkpoint)
            if derived != contract:
                raise ValueError("receipt differs from the recorded inference contract")
    else:
        receipt = training_receipt or checkpoint / "offline-training.json"
        contract = _contract_from_receipt(receipt, checkpoint)
    if contract.candidate_checkpoint_sha256 != checkpoint_sha256:
        raise ValueError("inference contract checkpoint mismatch")
    if contract.groot_revision != groot_revision:
        raise ValueError("inference contract GR00T revision mismatch")
    return contract


def _read_document(path):
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        raise ValueError(
            "checkpoint lacks a readable inference contract; re-export with the "
            "original offline-training.json receipt"
        ) from None
    if not isinstance(payload, dict):
        raise ValueError("inference evidence must be a JSON object")
    return payload


def _contract_from_receipt(path, checkpoint):
    receipt = _read_document(path)
    if (
        receipt.get("schema_version") != "npa.groot-offline-training/v1"
        or receipt.get("objective") != "recap-advantage-conditioned-flow-matching"
        or not isinstance(receipt.get("training_config"), dict)
    ):
        raise ValueError("inference requires an original RECAP training receipt")
    if "conditioning" in receipt:
        conditioning = receipt["conditioning"]
        if not isinstance(conditioning, dict) or conditioning.get(
            "sidecar_sha256"
        ) != sidecar_sha256(checkpoint):
            raise ValueError("training receipt conditioning sidecar mismatch")
    config = receipt["training_config"]
    return InferenceContract.model_validate(
        {
            "data_config": config.get("data_config"),
            "embodiment_tag": config.get("embodiment_tag"),
            "groot_revision": receipt.get("upstream_ref"),
            "candidate_checkpoint_sha256": receipt.get("candidate_checkpoint_sha256"),
            "training_receipt_sha256": file_digest(path),
        }
    )
