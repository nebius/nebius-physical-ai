"""Repeat complete action windows from reviewed LIBERO-10 training phases."""

import hashlib
import json
from bisect import bisect_right
from pathlib import Path

_TARGET_TASKS = (3, 6)


def _repeat_range(labels, episode, task, length, weight):
    if task not in _TARGET_TASKS:
        return 0, 0
    label = labels.pop(episode, None)
    if label is None or label["task"] != task or label["n"] != length + 16:
        raise ValueError(f"missing or mismatched train episode {episode}")
    start, stop = label["start"], label["stop"]
    if not (
        type(start) is int and type(stop) is int and 0 <= start < stop <= label["n"]
    ):
        raise ValueError(f"invalid phase interval for episode {episode}")
    # All 16 actions must lie inside [start, stop). The native dataset
    # also reserves the observation after the final action.
    end = min(length, stop - 16 + 1)
    if end <= start:
        raise ValueError(f"phase has no complete action window: {episode}")
    return start, (weight - 1) * (end - start)


class PhaseWindows:
    """Map virtual training indices to native windows, preserving episode shuffle blocks.

    Args:
        sft: Pinned native LIBERO supervised training dataset.
        manifest: Reviewed phase annotations for the training split.
        weight: One for control, two for an extra pass over eligible windows.
    Raises:
        ValueError: The annotations, split, action horizon or weight disagree.
    """

    def __init__(self, sft, manifest, weight):
        if type(weight) is not int or weight not in (1, 2):
            raise ValueError("phase weight must be 1 or 2")
        self.sft = sft
        raw = sft._dataset
        if raw._chunk_length != 16 or manifest["chunk_length"] != 16:
            raise ValueError("expected 16-action windows")
        labels = {row["episode"]: row for row in manifest["episodes"]}
        if len(labels) != len(manifest["episodes"]):
            raise ValueError("duplicate phase episode")
        self.blocks = []
        self.ends = []
        self.mapping = []
        total = source = 0
        for episode, row_start, cumulative in zip(
            raw._ep_vals, raw._ep_starts, raw._valid_cum, strict=True
        ):
            length = int(cumulative) - source
            start, repeats = _repeat_range(
                labels, int(episode), int(raw._row_task[row_start]), length, weight
            )
            if length:
                size = length + repeats
                self.blocks.append((total, size))
                self.mapping.append((source, length, start))
                total += size
                self.ends.append(total)
            source = int(cumulative)
        if labels:
            raise ValueError(
                f"labels outside the target training split: {sorted(labels)}"
            )

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def get_shuffle_blocks(self):
        """Return (start, count) blocks used by the native episode shuffle."""
        return self.blocks

    def source_index(self, index):
        """Return the native window index, or raise IndexError outside this epoch."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        block = bisect_right(self.ends, index)
        offset = index - self.blocks[block][0]
        source, length, phase = self.mapping[block]
        if offset >= length:
            return source + phase + offset - length
        return source + offset

    def __getitem__(self, index):
        # Surface decoding errors so a native random fallback cannot substitute
        # a different training window in either arm.
        sample = self.sft._dataset._build_item(self.source_index(index))
        return self.sft._transform(sample, self.sft._resolution)


def _verify_source(root, expected):
    files = {"meta/info.json", "meta/tasks.parquet", "meta/stats.json"}
    for pattern in (
        "data/chunk-*/file-*.parquet",
        "meta/episodes/chunk-*/file-*.parquet",
        "videos/*/chunk-*/file-*.mp4",
    ):
        files.update(str(path.relative_to(root)) for path in root.glob(pattern))
    if files != set(expected):
        raise ValueError("incomplete or mismatched training corpus manifest")
    for name, digest in expected.items():
        with (root / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"training source mismatch: {name}")


def get_phase_dataset(*, phase_manifest, phase_weight, **kwargs):
    """Build the native episode-shuffled loader for the paired continuation.

    Args:
        phase_manifest: Path to the bundled reviewed training labels and source hashes.
        phase_weight: One or two visits to each eligible window per logical epoch.
        **kwargs: Arguments for the pinned Cosmos LIBERO dataset factory.
    Returns:
        The native iterable over episode-local weighted windows.
    Raises:
        ValueError: The split, shuffle mode, annotations or training files disagree.
    """
    from cosmos_framework.data.generator.action.datasets.action_sft_dataset import (
        ActionIterableShuffleDataset,
        get_action_libero_sft_dataset,
    )

    if kwargs.get("split", "train") != "train" or not kwargs.get("iterable_shuffle"):
        raise ValueError("phase sampling requires the training episode-shuffled loader")
    manifest = json.loads(Path(phase_manifest).read_text())
    if manifest["schema"] != "libero-phase-v1":
        raise ValueError("unrecognized phase manifest")
    _verify_source(Path(kwargs["root"]), manifest["source_sha256"])
    stream = get_action_libero_sft_dataset(**kwargs)
    windows = PhaseWindows(stream._dataset, manifest, phase_weight)
    return ActionIterableShuffleDataset(windows, seed=stream._seed)
