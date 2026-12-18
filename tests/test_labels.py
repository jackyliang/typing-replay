"""Mark a neutral practice frame and verify the exported normalized coordinates."""

import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def test_marking_a_frame_does_not_export_the_video_or_filename(tmp_path):
    file = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=640x320:d=2:r=20",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            file,
        ],
        check=True,
    )
    with sync_playwright() as pl:
        b = pl.chromium.launch(channel="chrome", headless=True)
        p = b.new_page()
        p.set_default_timeout(3500)
        p.goto((ROOT / "label.html").as_uri())
        p.locator('input[type="file"]').set_input_files(file)
        p.wait_for_function("document.querySelector('video').readyState>=2")
        canvas = p.locator("svg")
        box = canvas.bounding_box()
        canvas.click(position={"x": box["width"] * 0.5, "y": box["height"] * 0.5})
        canvas.click(position={"x": box["width"] * 0.4, "y": box["height"] * 0.4})
        p.get_by_role("button", name="Undo").click()
        p.get_by_role("button", name="Keep frame").click()
        with p.expect_download() as info:
            p.get_by_role("button", name="Save labels").click()
        dest = tmp_path / "points.json"
        info.value.save_as(dest)
        labels = json.loads(dest.read_text())
        assert list(labels) == ["frames"]
        assert len(labels["frames"]) == 1
        first = labels["frames"][0]
        assert set(first) == {"t", "points"}
        assert len(first["points"]) == 1
        assert max(abs(n - 0.5) for n in first["points"][0]) < 0.003
        assert file.name not in dest.read_text()
        b.close()
