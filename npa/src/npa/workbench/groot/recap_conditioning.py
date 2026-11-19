"""Define the RECAP advantage-indicator text contract for native GR00T N1.5 prompts.

RECAP-style advantage conditioning appends a binary indicator such as
``"Advantage: positive"`` to the task instruction that the native N1.5
``GR00TTransform`` turns into the Eagle chat prompt. Training sees both
indicators according to per-frame labels; inference always supplies the
positive indicator. A checkpoint trained this way records its contract in a
sidecar so that inference cannot silently drop or alter the marker.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

CONDITIONING_SCHEMA = "npa.groot.recap.conditioning/v1"
SIDECAR_RELATIVE_PATH = "experiment_cfg/recap_conditioning.json"
POSITIVE = "positive"
NEGATIVE = "negative"
INDICATORS = (POSITIVE, NEGATIVE)
SIDECAR_BINDING_KEYS = (
    "labels_sha256",
    "value_model_sha256",
    "reward_config_sha256",
    "groot_revision",
    "base_checkpoint_sha256",
    "candidate_checkpoint_sha256",
)
OUT_OF_DISTRIBUTION_NOTE = (
    "This checkpoint was trained with an advantage indicator appended to every "
    "task instruction. Inference without the marker is out of distribution; "
    "supply the positive indicator through apply_indicator."
)
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_REVISION = re.compile(r"[0-9a-f]{40}")


class ConditioningContract(BaseModel):
    """The exact text appended to native N1.5 language for each indicator.

    Args:
        schema_version: Contract format identity.
        language_key: Native raw-sample key holding the task description list.
        separator: Text placed between the task description and the marker.
        positive_text: Marker for frames labelled as advantageous.
        negative_text: Marker for frames labelled as not advantageous.
        default_indicator: Indicator used at inference; always positive.
        language_dropout_prob: Native dropout must stay disabled so the marker
            is never replaced by the default instruction.
    Returns:
        None.
    Raises:
        ValueError: Marker texts are empty, equal, nested, or contain the separator.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal["npa.groot.recap.conditioning/v1"] = CONDITIONING_SCHEMA
    language_key: str = Field(
        default="annotation.human.task_description", pattern=r"^annotation\.\S+$"
    )
    separator: str = Field(default="\n", min_length=1)
    positive_text: str = "Advantage: positive"
    negative_text: str = "Advantage: negative"
    default_indicator: Literal["positive"] = POSITIVE
    language_dropout_prob: Literal[0.0] = 0.0

    @model_validator(mode="after")
    def _check_markers(self) -> "ConditioningContract":
        positive, negative = self.positive_text, self.negative_text
        if not positive.strip() or not negative.strip():
            raise ValueError("indicator marker texts must be nonempty")
        if positive in negative or negative in positive:
            raise ValueError("indicator marker texts must be distinct and not nested")
        if self.separator in positive or self.separator in negative:
            raise ValueError("indicator marker texts must not contain the separator")
        return self


def marker_text(contract: ConditioningContract, indicator: str) -> str:
    """Return the marker text for one indicator.

    Args:
        contract: Conditioning contract.
        indicator: ``"positive"`` or ``"negative"``.
    Returns:
        The contract's marker text for that indicator.
    Raises:
        ValueError: The indicator is unknown.
    """
    if indicator == POSITIVE:
        return contract.positive_text
    if indicator == NEGATIVE:
        return contract.negative_text
    raise ValueError("indicator must be 'positive' or 'negative'")


def validate_task_texts(texts: Sequence[str], contract: ConditioningContract) -> None:
    """Reject task descriptions that are not strings or already carry a marker.

    Args:
        texts: Raw task descriptions.
        contract: Conditioning contract whose markers must be absent.
    Returns:
        None.
    Raises:
        ValueError: A description is not a string or already contains a marker.
    """
    for text in texts:
        if not isinstance(text, str):
            raise ValueError("task descriptions must be strings")
        if contract.positive_text in text or contract.negative_text in text:
            raise ValueError("task description already contains an indicator marker")


def conditioned_text(
    task_text: str, contract: ConditioningContract, indicator: str
) -> str:
    """Append exactly one indicator marker to an unmarked task description.

    Args:
        task_text: Raw task description.
        contract: Conditioning contract.
        indicator: ``"positive"`` or ``"negative"``.
    Returns:
        ``task_text + separator + marker``.
    Raises:
        ValueError: The indicator is unknown or the text is invalid or already marked.
    """
    marker = marker_text(contract, indicator)
    validate_task_texts([task_text], contract)
    return f"{task_text}{contract.separator}{marker}"


def apply_indicator(
    raw: Mapping[str, Any], contract: ConditioningContract, indicator: str
) -> dict[str, Any]:
    """Return a shallow copy of a native raw sample with conditioned language.

    Args:
        raw: Native ``get_step_data`` output or policy observation.
        contract: Conditioning contract naming the language key.
        indicator: ``"positive"`` or ``"negative"``.
    Returns:
        A new mapping whose language entries all carry the marker; other values
        are shared with ``raw``, which is never mutated.
    Raises:
        ValueError: Language is missing, empty, not strings, already marked, or
            the indicator is unknown.
    """
    marker_text(contract, indicator)
    if contract.language_key not in raw:
        raise ValueError("raw sample has no conditioning language key")
    language = raw[contract.language_key]
    conditioned = dict(raw)
    conditioned[contract.language_key] = _condition_language(
        language, contract, indicator
    )
    return conditioned


def _condition_language(language, contract, indicator):
    if isinstance(language, np.ndarray):
        if language.size == 0:
            raise ValueError("conditioning language must be nonempty")
        texts = language.reshape(-1).tolist()
        marked = [conditioned_text(text, contract, indicator) for text in texts]
        return np.asarray(marked).reshape(language.shape)
    if isinstance(language, (list, tuple)):
        if not language:
            raise ValueError("conditioning language must be nonempty")
        marked = [conditioned_text(text, contract, indicator) for text in language]
        return type(language)(marked)
    raise ValueError("conditioning language must be a list, tuple, or array of str")


def contract_sha256(contract: ConditioningContract) -> str:
    """Hash the canonical JSON form of a contract.

    Args:
        contract: Conditioning contract.
    Returns:
        SHA-256 hex digest of sorted, compact JSON.
    Raises:
        None.
    """
    canonical = json.dumps(
        contract.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def write_sidecar(
    checkpoint_dir: Path,
    contract: ConditioningContract,
    bindings: Mapping[str, str],
) -> str:
    """Write the immutable conditioning sidecar into a trained checkpoint.

    Args:
        checkpoint_dir: Native checkpoint directory.
        contract: Contract used for training.
        bindings: Exactly the ``SIDECAR_BINDING_KEYS`` identities.
    Returns:
        SHA-256 of the written sidecar file.
    Raises:
        ValueError: Bindings are missing, extra, or malformed.
        FileExistsError: A sidecar already exists.
    """
    checked = _check_bindings(bindings)
    payload = {
        "schema": CONDITIONING_SCHEMA,
        "contract": contract.model_dump(mode="json"),
        "contract_sha256": contract_sha256(contract),
        "bindings": checked,
        "default_indicator": POSITIVE,
        "note": OUT_OF_DISTRIBUTION_NOTE,
    }
    path = Path(checkpoint_dir) / SIDECAR_RELATIVE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return sidecar_sha256(checkpoint_dir)


def _check_bindings(bindings):
    if set(bindings) != set(SIDECAR_BINDING_KEYS):
        raise ValueError(
            "sidecar bindings must be exactly: " + ", ".join(SIDECAR_BINDING_KEYS)
        )
    for key, value in bindings.items():
        pattern = _GIT_REVISION if key == "groot_revision" else _SHA256
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise ValueError(f"sidecar binding {key} is not a lowercase hex digest")
    return {key: bindings[key] for key in SIDECAR_BINDING_KEYS}


def sidecar_sha256(checkpoint_dir: Path) -> str:
    """Hash a checkpoint's conditioning sidecar file.

    Args:
        checkpoint_dir: Native checkpoint directory.
    Returns:
        SHA-256 hex digest of the sidecar bytes.
    Raises:
        ValueError: The sidecar is missing.
    """
    path = Path(checkpoint_dir) / SIDECAR_RELATIVE_PATH
    if not path.is_file() or path.is_symlink():
        raise ValueError("checkpoint has no RECAP conditioning sidecar")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sidecar(
    checkpoint_dir: Path,
    *,
    expected_groot_revision: str | None = None,
    expected_candidate_checkpoint_sha256: str | None = None,
) -> tuple[ConditioningContract, dict[str, Any]]:
    """Load and verify a checkpoint's conditioning sidecar, failing closed.

    Args:
        checkpoint_dir: Native checkpoint directory.
        expected_groot_revision: Required upstream revision, when known.
        expected_candidate_checkpoint_sha256: Required checkpoint digest, when known.
    Returns:
        The validated contract and the full sidecar payload.
    Raises:
        ValueError: The sidecar is missing, malformed, tampered, or bound to a
            different revision or checkpoint.
    """
    sidecar_sha256(checkpoint_dir)
    path = Path(checkpoint_dir) / SIDECAR_RELATIVE_PATH
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError("RECAP conditioning sidecar is not valid JSON") from error
    if not isinstance(payload, dict) or payload.get("schema") != CONDITIONING_SCHEMA:
        raise ValueError("RECAP conditioning sidecar schema mismatch")
    contract = ConditioningContract.model_validate(payload.get("contract"))
    if payload.get("contract_sha256") != contract_sha256(contract):
        raise ValueError("RECAP conditioning sidecar contract hash mismatch")
    if payload.get("default_indicator") != POSITIVE:
        raise ValueError(
            "RECAP conditioning sidecar default indicator must be positive"
        )
    bindings = _check_bindings(payload.get("bindings") or {})
    if expected_groot_revision is not None and (
        bindings["groot_revision"] != expected_groot_revision
    ):
        raise ValueError("RECAP conditioning sidecar GR00T revision mismatch")
    if expected_candidate_checkpoint_sha256 is not None and (
        bindings["candidate_checkpoint_sha256"] != expected_candidate_checkpoint_sha256
    ):
        raise ValueError("RECAP conditioning sidecar candidate checkpoint mismatch")
    return contract, payload


def transform_in_training_mode(transform: Any) -> bool:
    """Return whether any leaf of a native transform is in training mode.

    The pinned upstream ``ComposedModalityTransform.eval()`` switches only its
    child transforms; the composed object's own ``training`` field stays
    ``True``.  Leaves therefore decide the effective mode.

    Args:
        transform: Native modality transform, possibly composed.
    Returns:
        True when any leaf transform would apply training-mode behaviour.
    Raises:
        None.
    """
    children = getattr(transform, "transforms", None)
    if isinstance(children, (list, tuple)) and children:
        return any(transform_in_training_mode(child) for child in children)
    return bool(getattr(transform, "training", False))


def native_prompt_parity(
    transform: Any, raw: Mapping[str, Any], contract: ConditioningContract
) -> dict[str, Any]:
    """Prove the native eval-mode transform carries each marker into the prompt.

    Args:
        transform: Native N1.5 composed transform already in eval mode.
        raw: One unmarked native raw sample.
        contract: Conditioning contract.
    Returns:
        Marker counts, text_list digests, and booleans; never raw task text.
    Raises:
        ValueError: The transform is in training mode, emits no text_list, or
            the prompts do not carry exactly the expected marker.
    """
    if transform_in_training_mode(transform):
        raise ValueError("native prompt parity requires an eval-mode transform")
    validate_task_texts(_language_texts(raw, contract), contract)
    samples = {
        POSITIVE: apply_indicator(raw, contract, POSITIVE),
        NEGATIVE: apply_indicator(raw, contract, NEGATIVE),
        "unconditioned": dict(raw),
    }
    text_lists = {
        name: _text_list(transform(copy.deepcopy(sample)))
        for name, sample in samples.items()
    }
    expected = {
        POSITIVE: (1, 0),
        NEGATIVE: (0, 1),
        "unconditioned": (0, 0),
    }
    evidence = {"contract_sha256": contract_sha256(contract)}
    for name, text_list in text_lists.items():
        counts = _marker_counts(text_list, contract)
        if counts != expected[name]:
            raise ValueError(f"native {name} prompt does not carry the expected marker")
        evidence[name] = {
            "positive_marker_count": counts[0],
            "negative_marker_count": counts[1],
            "text_list_sha256": _text_list_sha256(text_list),
        }
    if text_lists[POSITIVE] == text_lists[NEGATIVE]:
        raise ValueError("native positive and negative prompts are identical")
    evidence["positive_differs_from_negative"] = True
    return evidence


def _language_texts(raw, contract):
    if contract.language_key not in raw:
        raise ValueError("raw sample has no conditioning language key")
    language = raw[contract.language_key]
    if isinstance(language, np.ndarray):
        return language.reshape(-1).tolist()
    if isinstance(language, (list, tuple)):
        return list(language)
    raise ValueError("conditioning language must be a list, tuple, or array of str")


def _text_list(transformed):
    content = (
        transformed.get("eagle_content") if isinstance(transformed, Mapping) else None
    )
    text_list = content.get("text_list") if isinstance(content, Mapping) else None
    if not isinstance(text_list, list) or not all(
        isinstance(text, str) for text in text_list
    ):
        raise ValueError("native transform did not emit eagle_content text_list")
    return text_list


def text_list_marker_counts(
    transformed: Mapping[str, Any], contract: ConditioningContract
) -> tuple[int, int]:
    """Count positive and negative markers in a transformed sample's prompt.

    Args:
        transformed: Native transform output containing ``eagle_content``.
        contract: Conditioning contract.
    Returns:
        ``(positive_count, negative_count)`` across ``text_list``.
    Raises:
        ValueError: The output has no ``eagle_content.text_list``.
    """
    return _marker_counts(_text_list(transformed), contract)


def _marker_counts(text_list, contract):
    positive = sum(text.count(contract.positive_text) for text in text_list)
    negative = sum(text.count(contract.negative_text) for text in text_list)
    return positive, negative


def _text_list_sha256(text_list):
    return hashlib.sha256(json.dumps(text_list).encode()).hexdigest()
