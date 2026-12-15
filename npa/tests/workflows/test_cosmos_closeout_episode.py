import importlib.util
from pathlib import Path

import pytest

RECIPE = Path(__file__).resolve().parents[2] / "workflows/workbench/cosmos3-wam-slurm"
spec = importlib.util.spec_from_file_location(
    "inspect_episode", RECIPE / "inspect_episode.py"
)
inspector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspector)


def test_nonzero_window_and_timestamp_shift():
    rows = [
        {
            "frame_index": i,
            "timestamp": i / 20,
            "action": [0.0] * 7,
            "observation.state": [0.0] * 8,
        }
        for i in range(22)
    ]
    times, states, actions = inspector.action_window(rows[::-1], 4)
    assert (times[0], len(states), len(actions)) == (0.2, 17, 16)
    rows[10]["timestamp"] += 0.025
    with pytest.raises(ValueError, match="20 Hz frame grid"):
        inspector.action_window(rows, 4)


def test_missing_state_frame():
    with pytest.raises(ValueError, match="17 consecutive"):
        inspector.action_window([], 0)


def test_metadata_symlink_outside_dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "meta").mkdir(parents=True)
    outside = tmp_path / "other.json"
    outside.write_text("{}")
    (root / "meta/info.json").symlink_to(outside)
    with pytest.raises(ValueError, match="outside the dataset"):
        inspector.inspect(root, 0, 0, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.mark.parametrize(
    "start,end,valid",
    [
        (3.0, 3.85, True),
        (3.0, 3.8, False),
        (3.0, 3.8 + inspector.TOLERANCE / 2, True),
        (3.0, 3.8 - inspector.TOLERANCE / 2, False),
        (3.0, float("nan"), False),
        (float("nan"), 3.85, False),
        (3.0, float("inf"), False),
        (3.0, 2.0, False),
        (3.0, 3.0, False),
    ],
)
def test_shared_camera_episode_interval(tmp_path, monkeypatch, start, end, valid):
    key = inspector.CAMERAS[0]
    episode = {
        f"videos/{key}/from_timestamp": start,
        f"videos/{key}/to_timestamp": end,
        f"videos/{key}/chunk_index": 0,
        f"videos/{key}/file_index": 0,
    }
    times = [frame / 20 for frame in range(17)]
    # The last camera PTS is 3.8 s even when that frame belongs to the next episode.
    pts = [3.0 + t for t in times]
    monkeypatch.setattr(inspector, "decode_frames", lambda *_: (object(), pts))
    args = (tmp_path, "shared.mp4", episode, key, times)
    if valid:
        _, report = inspector.inspect_camera(*args)
        assert report["matched_frames"] == 17
    else:
        with pytest.raises(ValueError, match="episode"):
            inspector.inspect_camera(*args)


def test_camera_matching_tolerance_respects_decoded_episode_end(tmp_path):
    import av
    import numpy as np

    path = tmp_path / "shared.mp4"
    with av.open(str(path), "w") as video:
        stream = video.add_stream("mpeg4", rate=20)
        stream.width = stream.height = 256
        stream.pix_fmt = "yuv420p"
        for index in range(18):
            color = 0 if index < 16 else 255
            image = np.full((256, 256, 3), color, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)

    key = inspector.CAMERAS[0]
    prefix = f"videos/{key}/"
    episode = {
        prefix + "from_timestamp": 0.0,
        prefix + "to_timestamp": 0.8,
        prefix + "chunk_index": 0,
        prefix + "file_index": 0,
    }
    times = [i / 20 for i in range(17)]
    times[-1] -= inspector.TOLERANCE / 2
    # The state timestamp is inside the interval. Its only matching PTS is at the end.
    with pytest.raises(ValueError, match="do not align"):
        inspector.inspect_camera(tmp_path, path.name, episode, key, times)
    episode[prefix + "to_timestamp"] = 0.8 + inspector.TOLERANCE / 2
    _, report = inspector.inspect_camera(tmp_path, path.name, episode, key, times)
    assert report["matched_frames"] == 17
