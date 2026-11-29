"""Frozen N1.5 value-feature extraction, pooling, persistence, and identity."""

from __future__ import annotations


import numpy as np
import pytest

from npa.workbench.groot import recap_embeddings
from npa.workbench.groot.recap_conditioning import transform_in_training_mode

BINDINGS = {
    "dataset_sha256": "a" * 64,
    "base_checkpoint_sha256": "b" * 64,
    "groot_revision": "c" * 40,
    "data_config": "module:Config",
    "embodiment_tag": "new_embodiment",
    "video_backend": "decord",
    "embedding_batch_size": "16",
}


class Leaf:
    def __init__(self) -> None:
        self.training = True

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False


class UpstreamComposed:
    """Mirror the pinned upstream: ``eval()`` flips only child transforms."""

    def __init__(self, leaves: list[Leaf]) -> None:
        self.transforms = leaves
        self.training = True

    def eval(self) -> None:
        for leaf in self.transforms:
            leaf.eval()

    def __call__(self, raw):
        return {"eagle_content": {"text_list": [raw["prompt"]]}, "frame": raw["frame"]}


class FakeNative:
    def __init__(self, transforms) -> None:
        self.transforms = transforms

    def get_step_data(self, episode, frame):
        return {"prompt": "task", "frame": (episode, frame)}


class FakeModel:
    def prepare_input(self, batch):
        return batch, None

    def backbone(self, batch):
        import torch

        rows = len(batch["frames"])
        features = torch.stack(
            [torch.full((3, 4), float(e * 10 + f)) for e, f in batch["frames"]]
        )
        features[:, 2, :] = 1000.0  # padded token, must be masked out
        mask = torch.tensor([[1, 1, 0]] * rows)
        return {"backbone_features": features, "backbone_attention_mask": mask}


def _collate(samples):
    import torch

    rows = len(samples)
    state = torch.zeros((rows, 1, 6))
    state[:, 0, :2] = torch.tensor([[s["frame"][1], 1.0] for s in samples])
    state_mask = torch.zeros((rows, 1, 6), dtype=torch.bool)
    state_mask[:, 0, :2] = True
    return {
        "frames": [s["frame"] for s in samples],
        "state": state,
        "state_mask": state_mask,
    }


def test_upstream_composed_eval_is_recognized_and_training_leaf_is_rejected():
    pytest.importorskip("torch")
    composed = UpstreamComposed([Leaf(), Leaf()])
    assert transform_in_training_mode(composed)
    composed.eval()
    # The composed object's own flag stays True, exactly as upstream.
    assert composed.training is True
    assert not transform_in_training_mode(composed)
    steps = [(0, 0), (0, 1), (2, 3)]
    arrays = recap_embeddings.extract_value_features(
        native=FakeNative(composed),
        model=FakeModel(),
        collator=_collate,
        steps=steps,
        batch_size=2,
    )
    assert arrays["features"].shape == (3, 4)
    assert arrays["features"][:, 0].tolist() == [0.0, 1.0, 23.0]
    assert arrays["states"].tolist() == [[0.0, 1.0], [1.0, 1.0], [3.0, 1.0]]
    assert arrays["episode_index"].tolist() == [0, 0, 2]
    composed.transforms[1].train()
    with pytest.raises(ValueError, match="eval mode"):
        recap_embeddings.extract_value_features(
            native=FakeNative(composed),
            model=FakeModel(),
            collator=_collate,
            steps=steps,
            batch_size=2,
        )


def test_pooling_and_state_selection_fail_closed():
    features = np.ones((2, 3, 4))
    with pytest.raises(ValueError, match="no valid tokens"):
        recap_embeddings.pool_backbone_features(
            features, np.array([[1, 1, 0], [0, 0, 0]])
        )
    with pytest.raises(ValueError, match="shapes disagree"):
        recap_embeddings.pool_backbone_features(features, np.ones((2, 4)))
    state = np.zeros((2, 1, 4))
    mask = np.zeros((2, 1, 4), dtype=bool)
    mask[0, 0, :2] = True
    mask[1, 0, :3] = True
    with pytest.raises(ValueError, match="differs across samples"):
        recap_embeddings.select_state(state, mask)


def test_features_round_trip_alignment_and_validation(tmp_path):
    arrays = {
        "episode_index": np.array([1, 0, 0], dtype=np.int64),
        "frame_index": np.array([0, 1, 0], dtype=np.int64),
        "features": np.arange(6, dtype=np.float32).reshape(3, 2),
        "states": np.ones((3, 1), dtype=np.float32),
    }
    path = tmp_path / "features.npz"
    recap_embeddings.write_features(path, arrays)
    with pytest.raises(FileExistsError):
        recap_embeddings.write_features(path, arrays)
    loaded = recap_embeddings.read_features(path)
    features, _states = recap_embeddings.align_features(
        loaded, np.array([0, 0, 1]), np.array([0, 1, 0])
    )
    assert features.tolist() == [[4.0, 5.0], [2.0, 3.0], [0.0, 1.0]]
    with pytest.raises(ValueError, match="cover the labelled frames"):
        recap_embeddings.align_features(loaded, np.array([0, 0]), np.array([0, 1]))
    duplicate = dict(arrays, frame_index=np.array([0, 0, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="duplicate"):
        recap_embeddings.write_features(tmp_path / "dup.npz", duplicate)
    non_finite = dict(arrays, features=np.full((3, 2), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        recap_embeddings.write_features(tmp_path / "nan.npz", non_finite)


def test_feature_identity_binds_every_input_including_batch_size():
    baseline = recap_embeddings.features_identity(BINDINGS)
    for key in BINDINGS:
        changed = dict(BINDINGS, **{key: BINDINGS[key] + "x"})
        assert recap_embeddings.features_identity(changed) != baseline
    with pytest.raises(ValueError, match="lacks bindings"):
        recap_embeddings.features_identity({**BINDINGS, "dataset_sha256": ""})


class NoVlmComposed(UpstreamComposed):
    def __call__(self, raw):
        return {"frame": raw["frame"]}


def test_extraction_rejects_missing_vlm_content_bad_batch_and_no_steps():
    pytest.importorskip("torch")
    composed = NoVlmComposed([Leaf()])
    composed.eval()
    arguments = dict(native=FakeNative(composed), model=FakeModel(), collator=_collate)
    with pytest.raises(ValueError, match="VLM inputs"):
        recap_embeddings.extract_value_features(
            **arguments, steps=[(0, 0)], batch_size=1
        )
    with pytest.raises(ValueError, match="batch_size"):
        recap_embeddings.extract_value_features(
            **arguments, steps=[(0, 0)], batch_size=0
        )
    with pytest.raises(ValueError, match="no recorded steps"):
        recap_embeddings.extract_value_features(**arguments, steps=[], batch_size=1)
