"""Exercise the local clip adapter on generated footage without recording anyone."""

import json
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest


def run(*args):
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", *args], stderr=subprocess.PIPE
    )


def probe(path):
    return json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-of",
                "json",
                "-show_format",
                "-show_streams",
                path,
            ]
        )
    )


def make_clip(folder, *, sound=False, variable=False):
    args = ["-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=1"]
    if sound:
        audio = folder / "audio.wav"
        data = np.zeros(48000, dtype="<i2")
        rng = np.random.default_rng(1)
        for t in (0.2, 0.5, 0.8):
            i = round(t * 48000)
            data[i : i + 192] = rng.integers(-9000, 9000, size=192)
        with wave.open(str(audio), "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
            f.writeframes(data.tobytes())
        args.extend(["-i", audio, "-c:a", "pcm_s16le"])
    if variable:
        args.extend(["-vf", "select='not(eq(n,3)+eq(n,4))'", "-fps_mode", "vfr"])
    source = folder / "clip with spaces.mov"
    run(*args, "-metadata", "title=Discard me", "-c:v", "libx264", source)
    return source


def test_variable_frame_timing_and_audio(tmp_path):
    from analysis.source import prepare

    source = make_clip(tmp_path, sound=True, variable=True)
    dest = tmp_path / "replay"
    data = prepare(source, dest)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    output = probe(dest / "keyboard.mp4")
    assert [s["codec_name"] for s in output["streams"]] == ["h264", "aac"]
    assert "title" not in output["format"]["tags"]
    assert (data["width"], data["height"]) == (320, 180)
    assert data["duration"] == pytest.approx(1, abs=0.025)
    assert data["times"] == pytest.approx(
        [i / 25 for i in range(25) if i not in (3, 4)]
    )
    assert data["tips"] == [[] for _ in data["times"]]
    assert data["taps"] == pytest.approx([0.2, 0.5, 0.8], abs=0.008)


def test_silent_portrait_uses_upright_pixels(tmp_path):
    from analysis.source import prepare

    portrait = tmp_path / "portrait.mov"
    run(
        "-display_rotation:v:0", "90", "-i", make_clip(tmp_path), "-c", "copy", portrait
    )
    data = prepare(portrait, tmp_path)
    output = probe(tmp_path / "keyboard.mp4")
    assert len(output["streams"]) == 1
    video = output["streams"][0]
    assert data["width"] == video["width"] == 180
    assert data["height"] == video["height"] == 320
    assert not any(d.get("rotation") for d in video.get("side_data_list", []))
    assert data["taps"] == []
    assert len(data["tips"]) == len(data["times"]) == 25


def test_bad_inputs_leave_existing_files_intact(tmp_path):
    from analysis.source import prepare

    path = tmp_path / "keyboard.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        prepare(path, tmp_path)
    other = tmp_path / "bad.mov"
    other.write_bytes(b"")
    with pytest.raises(ValueError):
        prepare(other, tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare(tmp_path / "missing.mp4", tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare(make_clip(tmp_path), tmp_path, tmp_path / "missing.task")
    assert path.read_bytes() == b"not a video"


@pytest.fixture
def model():
    file = os.environ.get("HAND_LANDMARKER_MODEL")
    if not file:
        pytest.skip("Set HAND_LANDMARKER_MODEL to run the optional local model")
    return Path(file)


def test_detector_preserves_frames_without_hands(tmp_path, model):
    from analysis.source import prepare

    data = prepare(make_clip(tmp_path), tmp_path, model)
    assert data["tips"] == [[] for _ in range(25)]


def test_tap_time_includes_the_audio_stream_delay(tmp_path):
    from analysis.source import prepare

    source = tmp_path / "delayed.mov"
    run(
        "-i",
        make_clip(tmp_path),
        "-itsoffset",
        "0.22",
        "-f",
        "lavfi",
        "-i",
        "aevalsrc='if(between(t,0.02,0.024),0.8*sin(2*PI*4000*t),0)':s=48000:d=0.68",
        "-c:v",
        "copy",
        "-c:a",
        "pcm_s16le",
        source,
    )
    assert prepare(source, tmp_path)["taps"] == pytest.approx([0.24], abs=0.008)


def test_local_model_finds_a_drawn_hand_in_output_coordinates(tmp_path, model):
    import cv2

    from analysis.source import prepare

    # Use an illustration instead of a photograph or a human subject.
    mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.rectangle(mask, (190, 225), (350, 340), 255, -1)
    cv2.ellipse(mask, (270, 320), (80, 106), 0, 0, 360, 255, -1)
    cv2.rectangle(mask, (215, 370), (326, 511), 255, -1)
    ends = [(99, 216), (195, 90), (246, 48), (299, 68), (349, 128)]
    roots = [(223, 348), (207, 240), (250, 240), (295, 240), (336, 245)]
    for start, end, width in zip(roots, ends, [58, 39, 40, 40, 32], strict=True):
        cv2.line(mask, start, end, 255, width)
    shade = np.minimum(1, cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 20)
    hand = np.array([123, 169, 220]) * (0.7 + 0.3 * shade[:, :, None])
    pixels = np.where(mask[:, :, None], hand, 35).astype(np.uint8)
    image = tmp_path / "illustration.png"
    assert cv2.imwrite(str(image), pixels)
    source = tmp_path / "drawing.mov"
    run(
        "-loop",
        "1",
        "-i",
        image,
        "-vf",
        "scale=320:320",
        "-t",
        "0.25",
        "-r",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        source,
    )
    data = prepare(source, tmp_path, model)
    assert len(data["tips"]) == 3
    np.testing.assert_allclose(data["tips"][0], np.asarray(ends) * 320 / 512, atol=15)


def test_square_pixels_preserve_anamorphic_shape_and_height(tmp_path):
    from analysis.source import prepare

    source = tmp_path / "rectangular-pixels.mp4"
    run(
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=320x200:duration=0.2",
        "-vf",
        "setsar=5/4",
        source,
    )
    data = prepare(source, tmp_path)
    assert (data["width"], data["height"]) == (400, 200)
    stream = probe(tmp_path / "keyboard.mp4")["streams"][0]
    assert stream["sample_aspect_ratio"] == "1:1"
