"""Use moving illustrated dots as visible targets. No real footage is needed."""

import json
import subprocess

import numpy as np
import pytest


@pytest.fixture
def clip(tmp_path):
    def create(width, height):
        video = tmp_path / "animation.mp4"
        times = [i / 20 for i in range(16)]
        positions = []
        y, x = np.indices((height, width))
        frames = np.zeros((len(times), height, width, 3), dtype=np.uint8) + 40
        for i, frame in enumerate(frames):
            if i in (5, 6):
                positions.append([])
                continue
            px = round(width * (0.2 + 0.035 * i))
            py = round(height * (0.44 + 0.1 * np.sin(i / 3)))
            frame[(x - px) ** 2 + (y - py) ** 2 < 7**2] = [244, 171, 95]
            positions.append([[px / width, py / height]])
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "20",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                video,
            ],
            input=frames.tobytes(),
            check=True,
        )
        return video, times, positions

    return create


@pytest.mark.parametrize("width,height", [(160, 104), (104, 160)])
def test_heatmap_tracks_unlabelled_motion_in_video_pixels(
    tmp_path, clip, width, height
):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from analysis.tips import train_tips

    video, times, points = clip(width, height)
    labels = tmp_path / "labels.json"
    rows = [{"t": times[i], "points": points[i]} for i in (0, 3, 5, 7, 11, 15)]
    labels.write_text(json.dumps({"frames": rows}))
    tracks = train_tips(video, times, labels, steps=100, device="cpu")
    assert len(tracks) == len(times)
    assert json.loads(json.dumps(tracks, allow_nan=False)) == tracks
    for i in (0, 3, 7, 11, 15):
        np.testing.assert_allclose(
            tracks[i], np.array(points[i]) * [width, height], atol=0.01
        )
    assert not tracks[5] and not tracks[6]
    for i in (2, 4, 8, 10, 14):
        assert len(tracks[i]) == 1
        np.testing.assert_allclose(
            tracks[i], np.array(points[i]) * [width, height], atol=5
        )


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [None],
        [{"t": 0, "points": []}],
        [{"points": [[0.5, 0.5]]}],
        [{"t": -1, "points": [[0, 0]]}],
        [{"t": 999, "points": [[0, 0]]}],
        [{"t": 0, "points": [[1.1, 0]]}],
        [{"t": 0, "points": [[0.2]]}],
        [{"t": 0, "points": [[10**400, 0]]}],
        [{"t": 0, "points": [[True, 0]]}],
        [{"t": 0, "points": [[0.2, np.nan]]}],
        [{"t": 0, "points": [[0, 0]]}, {"t": 0.001, "points": [[0, 0]]}],
    ],
)
def test_invalid_labels_explain_the_problem(tmp_path, rows):
    from analysis.tips import train_tips

    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"frames": rows}))
    with pytest.raises(ValueError, match=r"(?i)frame|point|fingertip|time"):
        train_tips(tmp_path / "practice.mp4", [0.0, 0.1], labels)


def test_invalid_json(tmp_path):
    from analysis.tips import train_tips

    labels = tmp_path / "invalid.json"
    labels.write_text("invalid")
    with pytest.raises(ValueError, match="JSON"):
        train_tips(tmp_path / "practice.mp4", [0.0, 0.1], labels)


def test_rejects_output_from_untrained_network(tmp_path):
    from analysis.tips import train_tips

    with pytest.raises(ValueError, match="steps"):
        train_tips(tmp_path / "practice.mp4", [0.0], tmp_path / "labels.json", steps=0)
