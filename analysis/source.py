"""Prepare a user-selected practice clip for offline replay. No capture or downloads."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage, signal


def _run(tool, *args):
    try:
        return subprocess.check_output(
            [tool, "-v", "error", *args], stderr=subprocess.PIPE
        )
    except subprocess.CalledProcessError as exc:
        details = exc.stderr.decode(errors="replace").strip()
        raise ValueError(f"{tool} could not process the recording. {details}") from exc


def _transcode(source, output):
    # FFmpeg applies the display rotation before scaling to square, even pixels.
    # Keep the source frame spacing, including variable-rate phone recordings.
    scale = "min(1,2160/max(iw*sar,ih))"
    width = f"max(2,2*round(iw*sar*{scale}/2))"
    height = f"max(2,2*round(ih*{scale}/2))"
    _run(
        "ffmpeg",
        "-nostdin",
        "-protocol_whitelist",
        "file",
        "-i",
        source,
        "-map",
        "0:V:0",
        "-map",
        "0:a:0?",
        "-map_metadata",
        "-1",
        "-map_metadata:s",
        "-1",
        "-map_chapters",
        "-1",
        "-vf",
        f"scale='{width}':'{height}',setsar=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-preset",
        "fast",
        "-fps_mode",
        "passthrough",
        "-enc_time_base:v",
        "1:90000",
        "-af",
        "aresample=48000:first_pts=0",
        "-c:a",
        "aac",
        "-ac",
        "2",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        output,
    )


def _timing(video):
    # Inspect the file that the browser actually plays to avoid drift on seeks.
    info = json.loads(
        _run(
            "ffprobe",
            "-of",
            "json",
            "-show_entries",
            "stream=width,height,codec_type:format=duration:frame=best_effort_timestamp_time,media_type",
            video,
        )
    )
    frames = [
        float(row["best_effort_timestamp_time"])
        for row in info.get("frames", [])
        if row["media_type"] == "video"
    ]
    if not frames or np.any(np.diff(frames) <= 0):
        raise ValueError("Expected video frames with increasing timestamps.")
    picture = info["streams"][0]
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    return (
        picture["width"],
        picture["height"],
        float(info["format"]["duration"]),
        frames,
        has_audio,
    )


def _tap_times(video, duration):
    """Suggest times of short sounds. Releases and other noises can also qualify."""
    rate = 24000
    raw = _run(
        "ffmpeg",
        "-nostdin",
        "-i",
        video,
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-f",
        "f32le",
        "-",
    )
    audio = np.frombuffer(raw, dtype="<f4")
    ms = rate // 1000
    if len(audio) < ms * 3:
        return []
    high = signal.sosfilt(
        signal.butter(2, 950, fs=rate, btype="highpass", output="sos"), audio
    )
    # Find sharp attacks above the surrounding room noise in 1 ms blocks.
    blocks = high[: len(high) // ms * ms].reshape(-1, ms)
    energy = np.sqrt(np.mean(blocks**2, axis=1))
    noise = ndimage.median_filter(energy, size=81, mode="nearest")
    peaks, _ = signal.find_peaks(
        energy, height=np.maximum(0.0006, 3.5 * noise), distance=55, prominence=0.0004
    )
    return [int(i) / 1000 for i in peaks if i < duration * 1000]


def _landmarks(video, model, times, width, height):
    """Return visible hand model estimates in upright replay pixel coordinates."""
    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError("Install mediapipe to use the optional hand model.") from exc

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    scale = min(1.0, 1280 / max(width, height))
    points = []
    with vision.HandLandmarker.create_from_options(options) as detector:
        capture = cv2.VideoCapture(str(video))
        try:
            stamp = -1
            for time in times:
                ok, image = capture.read()
                if not ok:
                    raise ValueError(
                        "The hand detector could not decode a replay frame."
                    )
                if scale < 1:
                    image = cv2.resize(
                        image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                    )
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                stamp = max(stamp + 1, round(1000 * time))
                hands = detector.detect_for_video(frame, stamp).hand_landmarks
                tips = [hand[i] for hand in hands for i in (4, 8, 12, 16, 20)]
                points.append(
                    [
                        [round(p.x * width, 2), round(p.y * height, 2)]
                        for p in tips
                        if 0 <= p.x < 1 and 0 <= p.y < 1
                    ]
                )
        finally:
            capture.release()
    return points


def prepare(source: Path, destination: Path, model: Path | None = None) -> dict:
    """Build destination/keyboard.mp4 and return seconds and per-frame fingertip pixels."""
    source = Path(source).resolve()
    destination = Path(destination)
    if not source.is_file():
        raise FileNotFoundError(source)
    if model is not None:
        model = Path(model).resolve()
        if not model.is_file():
            raise FileNotFoundError(model)
    target = destination / "keyboard.mp4"
    if target.resolve() in (source, model):
        raise ValueError("Choose an output folder separate from the input file.")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as work:
        video = Path(work) / target.name
        _transcode(source, video)
        width, height, duration, times, has_audio = _timing(video)
        tips = (
            _landmarks(video, model, times, width, height)
            if model is not None
            else [[] for _ in times]
        )
        taps = _tap_times(video, duration) if has_audio else []
        video.replace(target)
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "times": times,
        "tips": tips,
        "taps": taps,
    }
