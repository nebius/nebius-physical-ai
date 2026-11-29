"""Verify the RECAP advantage-marker contract, sidecar binding, and prompt parity."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from npa.workbench.groot.recap_conditioning import (
    SIDECAR_RELATIVE_PATH,
    ConditioningContract,
    apply_indicator,
    conditioned_text,
    contract_sha256,
    load_sidecar,
    native_prompt_parity,
    validate_task_texts,
    write_sidecar,
)

KEY = "annotation.human.task_description"
REVISION = "4af2b622892f7dcb5aae5a3fb70bcb02dc217b96"


def _bindings(**overrides):
    bindings = {
        "labels_sha256": "1" * 64,
        "value_model_sha256": "2" * 64,
        "reward_config_sha256": "3" * 64,
        "groot_revision": REVISION,
        "base_checkpoint_sha256": "4" * 64,
        "candidate_checkpoint_sha256": "5" * 64,
    }
    bindings.update(overrides)
    return bindings


def test_default_contract_uses_paper_markers_and_positive_inference():
    contract = ConditioningContract()
    assert contract.positive_text == "Advantage: positive"
    assert contract.negative_text == "Advantage: negative"
    assert contract.default_indicator == "positive"
    assert contract.language_dropout_prob == 0.0
    assert conditioned_text("pick the cube", contract, "positive") == (
        "pick the cube\nAdvantage: positive"
    )
    assert conditioned_text("pick the cube", contract, "negative") == (
        "pick the cube\nAdvantage: negative"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"positive_text": ""},
        {"negative_text": "   "},
        {"negative_text": "Advantage: positive"},
        {"positive_text": "good", "negative_text": "not good"},
        {"positive_text": "Advantage:\npositive"},
        {"default_indicator": "negative"},
        {"language_dropout_prob": 0.1},
        {"unexpected": True},
        {"language_key": "video.wrist"},
    ],
)
def test_invalid_contracts_are_rejected(overrides):
    with pytest.raises(ValidationError):
        ConditioningContract(**overrides)


def test_contract_is_frozen_and_hash_is_stable():
    contract = ConditioningContract()
    with pytest.raises(ValidationError):
        contract.positive_text = "changed"
    roundtrip = ConditioningContract.model_validate_json(contract.model_dump_json())
    assert contract_sha256(roundtrip) == contract_sha256(contract)
    assert contract_sha256(ConditioningContract(separator=" | ")) != contract_sha256(
        contract
    )


def test_apply_indicator_on_list_is_pure():
    contract = ConditioningContract()
    language = ["stack the blocks", "stack the blocks"]
    video = np.zeros((1, 2, 2, 3))
    raw = {KEY: language, "video.wrist": video}
    positive = apply_indicator(raw, contract, "positive")
    negative = apply_indicator(raw, contract, "negative")
    assert raw[KEY] is language and language == ["stack the blocks"] * 2
    assert positive[KEY] == ["stack the blocks\nAdvantage: positive"] * 2
    assert negative[KEY] == ["stack the blocks\nAdvantage: negative"] * 2
    assert positive["video.wrist"] is video
    assert positive is not raw


def test_apply_indicator_on_ndarray_preserves_shape_and_input():
    contract = ConditioningContract()
    language = np.array([["open drawer"], ["close drawer"]])
    raw = {KEY: language}
    result = apply_indicator(raw, contract, "positive")
    assert result[KEY].shape == (2, 1)
    assert result[KEY].tolist() == [
        ["open drawer\nAdvantage: positive"],
        ["close drawer\nAdvantage: positive"],
    ]
    assert language.tolist() == [["open drawer"], ["close drawer"]]


def test_tuple_language_stays_a_tuple():
    result = apply_indicator({KEY: ("wipe",)}, ConditioningContract(), "negative")
    assert result[KEY] == ("wipe\nAdvantage: negative",)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({}, "no conditioning language key"),
        ({KEY: []}, "nonempty"),
        ({KEY: np.array([], dtype=str)}, "nonempty"),
        ({KEY: "a bare string"}, "list, tuple, or array"),
        ({KEY: [3]}, "must be strings"),
        ({KEY: ["done\nAdvantage: positive"]}, "already contains"),
        ({KEY: ["Advantage: negative first"]}, "already contains"),
    ],
)
def test_apply_indicator_rejects_invalid_language(raw, message):
    with pytest.raises(ValueError, match=message):
        apply_indicator(raw, ConditioningContract(), "positive")


def test_double_marking_and_unknown_indicator_are_rejected():
    contract = ConditioningContract()
    once = apply_indicator({KEY: ["sort"]}, contract, "positive")
    with pytest.raises(ValueError, match="already contains"):
        apply_indicator(once, contract, "positive")
    with pytest.raises(ValueError, match="indicator"):
        apply_indicator({KEY: ["sort"]}, contract, "neutral")
    with pytest.raises(ValueError, match="indicator"):
        conditioned_text("sort", contract, "Advantage: positive")


def test_validate_task_texts_accepts_unmarked_text():
    validate_task_texts(["a", "b"], ConditioningContract())
    with pytest.raises(ValueError, match="already contains"):
        validate_task_texts(["a", "Advantage: negative"], ConditioningContract())


def test_sidecar_round_trip_binds_contract_and_identities(tmp_path):
    contract = ConditioningContract()
    digest = write_sidecar(tmp_path, contract, _bindings())
    loaded, payload = load_sidecar(
        tmp_path,
        expected_groot_revision=REVISION,
        expected_candidate_checkpoint_sha256="5" * 64,
    )
    assert loaded == contract
    assert payload["contract_sha256"] == contract_sha256(contract)
    assert payload["default_indicator"] == "positive"
    assert "out of distribution" in payload["note"]
    assert payload["bindings"] == _bindings()
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        write_sidecar(tmp_path, contract, _bindings())


@pytest.mark.parametrize(
    "bindings",
    [
        {key: value for key, value in _bindings().items() if key != "labels_sha256"},
        _bindings(extra="6" * 64),
        _bindings(groot_revision="5" * 64),
        _bindings(labels_sha256="Z" * 64),
    ],
)
def test_sidecar_rejects_incomplete_or_malformed_bindings(tmp_path, bindings):
    with pytest.raises(ValueError, match="binding"):
        write_sidecar(tmp_path, ConditioningContract(), bindings)
    assert not (tmp_path / SIDECAR_RELATIVE_PATH).exists()


def _tamper(path, mutate):
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda p: p.update(schema="other/v1"), "schema mismatch"),
        (lambda p: p["contract"].update(positive_text="Advantage: good"), "hash"),
        (lambda p: p.update(default_indicator="negative"), "default indicator"),
        (lambda p: p["bindings"].pop("value_model_sha256"), "bindings"),
    ],
)
def test_sidecar_tamper_fails_closed(tmp_path, mutate, message):
    write_sidecar(tmp_path, ConditioningContract(), _bindings())
    _tamper(tmp_path / SIDECAR_RELATIVE_PATH, mutate)
    with pytest.raises(ValueError, match=message):
        load_sidecar(tmp_path)


def test_sidecar_identity_mismatch_and_absence_fail_closed(tmp_path):
    with pytest.raises(ValueError, match="no RECAP conditioning sidecar"):
        load_sidecar(tmp_path)
    write_sidecar(tmp_path, ConditioningContract(), _bindings())
    with pytest.raises(ValueError, match="revision mismatch"):
        load_sidecar(tmp_path, expected_groot_revision="0" * 40)
    with pytest.raises(ValueError, match="candidate checkpoint mismatch"):
        load_sidecar(tmp_path, expected_candidate_checkpoint_sha256="0" * 64)


class ChatTemplateTransform:
    """Mimic GR00TTransform: first language element into a chat-templated prompt."""

    training = False

    def __call__(self, data):
        language = data[KEY][0]
        data.pop(KEY)
        prompt = (
            f"<|im_start|>user\n<image>{language}<|im_end|>\n<|im_start|>assistant\n"
        )
        return {"eagle_content": {"text_list": [prompt]}}


def test_native_prompt_parity_reports_counts_and_hashes_without_text():
    task = "synthetic-secret-task-text"
    raw = {KEY: [task], "video.wrist": np.zeros((1, 2, 2, 3))}
    evidence = native_prompt_parity(
        ChatTemplateTransform(), raw, ConditioningContract()
    )
    assert evidence["positive"]["positive_marker_count"] == 1
    assert evidence["positive"]["negative_marker_count"] == 0
    assert evidence["negative"]["negative_marker_count"] == 1
    assert evidence["negative"]["positive_marker_count"] == 0
    assert evidence["unconditioned"]["positive_marker_count"] == 0
    assert evidence["positive_differs_from_negative"] is True
    assert task not in json.dumps(evidence)
    assert raw[KEY] == [task]


def test_native_prompt_parity_rejects_marker_dropping_transform():
    class DropsLanguage(ChatTemplateTransform):
        def __call__(self, data):
            return {"eagle_content": {"text_list": ["default instruction"]}}

    with pytest.raises(ValueError, match="positive prompt"):
        native_prompt_parity(DropsLanguage(), {KEY: ["t"]}, ConditioningContract())


def test_native_prompt_parity_requires_eval_mode_and_text_list():
    class Training(ChatTemplateTransform):
        training = True

    with pytest.raises(ValueError, match="eval-mode"):
        native_prompt_parity(Training(), {KEY: ["t"]}, ConditioningContract())
    with pytest.raises(ValueError, match="text_list"):
        native_prompt_parity(lambda data: {}, {KEY: ["t"]}, ConditioningContract())
