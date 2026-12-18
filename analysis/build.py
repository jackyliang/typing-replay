"""Turn one short practice video into an offline editor with an exportable replay."""

import argparse
import base64
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .source import prepare

ROOT = Path(__file__).resolve().parents[1]


def visible_changes(video, clip):
    """Measure where the picture changes during each sound, without reading letters."""
    if not clip["taps"]:
        return []
    scale = 192 / max(clip["width"], clip["height"])
    w, h = (max(1, round(n * scale)) for n in (clip["width"], clip["height"]))
    times = np.asarray(clip["times"])
    samples = []
    for t in clip["taps"]:
        before, now = (
            np.abs(times - (t - 0.075)).argmin(),
            np.abs(times - (t + 0.015)).argmin(),
        )
        samples.append((int(before), int(now)))
    needed = {i for pair in samples for i in pair}
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        f"scale={w}:{h}:flags=area,format=gray",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-",
    ]
    frames = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            for i in range(len(times)):
                block = proc.stdout.read(w * h)
                if len(block) != w * h:
                    raise ValueError("Could not read the whole clip.")
                if i in needed:
                    frames[i] = np.frombuffer(block, np.uint8).astype(np.int16)
            proc.stdout.close()
            if proc.wait() != 0:
                raise ValueError("Could not compare the video frames.")
        finally:
            if proc.poll() is None:
                proc.kill()
    maps = []
    for a, b in samples:
        delta = np.abs(frames[b] - frames[a]).astype(np.uint8)
        maps.append(base64.b64encode(delta.tobytes()).decode("ascii"))
    return {"width": w, "height": h, "samples": maps}


def inline_json(value):
    """Do not let text inside an embedded JSON payload close the script element."""
    return json.dumps(
        value, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")


def player_template():
    html = (ROOT / "player.html").read_text()
    for css in ("assets/layout.css", "replay.css"):
        html = html.replace(
            f'<link rel="stylesheet" href="{css}">',
            "<style>" + (ROOT / css).read_text() + "</style>",
        )
    html = html.replace('<script defer src="assets/replay.js"></script>', "").replace(
        '<script defer src="replay.js"></script>', ""
    )
    html = html.replace('<a href="setup.html">Adjust</a>', "")
    html = html.replace(
        "Choose Adjust to mark key presses or add your own text.",
        "No characters were marked.",
    )
    js = (
        (ROOT / "replay.js")
        .read_text()
        .replace(
            "Keep keyboard.mp4 in the assets folder next to this page, then reopen the page.",
            "The embedded video could not be played. Try a browser that supports this video format.",
        )
    )
    return html.replace(
        "</body>",
        "<script>window.TYPING_REPLAY=__REPLAY_DATA__;</script>\n<script>"
        + js
        + "</script>\n</body>",
    )


def editor(clip=None, media=None):
    template = (ROOT / "setup.html").read_text()
    template = template.replace("/* STYLE */", (ROOT / "setup.css").read_text())
    scripts = []
    if clip is None:
        scripts.extend((ROOT / name).read_text() for name in ["media.js", "hands.js"])
    scripts.append((ROOT / "setup.js").read_text())
    template = template.replace("/* SETUP */", "\n".join(scripts))
    template = template.replace("__PLAYER__", inline_json(player_template()))
    template = template.replace("__CLIP__", inline_json(clip))
    return template.replace(
        'data-source="__VIDEO__"',
        'src="data:video/mp4;base64,' + media + '"' if media else "",
        1,
    )


def build(source, output, model=None, text=None, labels=None):
    if model is not None and labels is not None:
        raise ValueError("Choose either a hand model or labelled frames.")
    source = Path(source).resolve()
    output = Path(output).resolve()
    if output.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Choose an .html output file.")
    if output.exists():
        raise FileExistsError("That file exists. Choose a new output name with -o.")
    reference = (
        Path(text).read_text(encoding="utf-8-sig").rstrip("\r\n") if text else ""
    )
    with TemporaryDirectory() as tmp:
        clip = prepare(source, Path(tmp), model)
        video = Path(tmp) / "keyboard.mp4"
        if labels is not None:
            from .tips import train_tips

            clip["tips"] = train_tips(video, clip["times"], labels)
        clip["activity"] = visible_changes(video, clip)
        clip["reference"] = reference
        media = base64.b64encode(video.read_bytes()).decode("ascii")
    template = editor(clip, media)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(template)
    return len(clip["taps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "video", type=Path, help="Local video of your own practice typing"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("session.html"),
        help="New editor file (default session.html)",
    )
    detector = parser.add_mutually_exclusive_group()
    detector.add_argument(
        "--model", type=Path, help="Optional local Hand Landmarker .task file"
    )
    detector.add_argument(
        "--labels",
        type=Path,
        help="Train the local fingertip detector on marks from label.html",
    )
    parser.add_argument(
        "--text",
        type=Path,
        help="Optional UTF-8 practice passage, shown as provided text",
    )
    args = parser.parse_args()
    try:
        count = build(args.video, args.output, args.model, args.text, args.labels)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Could not build replay. {error}\n")
    print(f"Found {count} possible taps. Open {args.output.resolve()} in your browser.")


if __name__ == "__main__":
    main()
