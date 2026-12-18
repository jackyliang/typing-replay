"""Real browser tests. Downloading the optional detector is opt-in."""

import os
import subprocess
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
live = pytest.mark.skipif(
    os.getenv("TEST_HAND_DOWNLOAD") != "1",
    reason="Set TEST_HAND_DOWNLOAD=1 to download and run the pinned hand model.",
)


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as runtime:
        engine = runtime.chromium.launch(channel="chrome", headless=True)
        yield engine
        engine.close()


@pytest.fixture
def tracker(tmp_path, browser):
    path = tmp_path / "test.html"
    script = ROOT / "hands.js"
    assert script.is_file(), "The optional tracker script is missing."
    path.write_text("<input type=file><script>" + script.read_text() + "</script>")
    page = browser.new_page()
    requests, errors = [], []
    page.on(
        "request",
        lambda req: requests.append(req) if req.url.startswith("http") else None,
    )
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(path.as_uri())
    assert page.evaluate("typeof window.trackPracticeHands") == "function"
    assert not requests
    yield page, requests
    page.close()
    assert not errors


def test_cancelled_before_start_does_not_download(tracker):
    page, requests = tracker
    name = page.evaluate("""async () => {
      const stop = new AbortController();
      stop.abort();
      try {
        await window.trackPracticeHands(new File([], 'empty.mp4'), {}, {signal: stop.signal});
      } catch (error) { return error.name; }
    }""")
    assert name == "AbortError"
    assert not requests


def test_rejects_unreadable_file_without_downloading(tracker):
    page, requests = tracker
    assert page.evaluate("""async () => {
      const file = new File(['unreadable'], 'sample.mp4', {type: 'video/mp4'});
      try { await window.trackPracticeHands(file, {width: 200, height: 100, duration: 1, times: [0]}); }
      catch (error) { return true; }
      return false;
    }""")
    assert not requests


@pytest.fixture
def drawing(tmp_path):
    import cv2
    import numpy as np

    # A synthetic open hand. No personal footage is used in these tests.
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
    image = tmp_path / "drawing.png"
    assert cv2.imwrite(
        str(image), np.where(mask[:, :, None], hand, 35).astype(np.uint8)
    )
    clip = tmp_path / "sample.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-loop",
            "1",
            "-i",
            image,
            "-vf",
            "scale=320:320",
            "-t",
            "1",
            "-r",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            clip,
        ],
        check=True,
    )
    return clip, np.asarray(ends) * 320 / 512


@live
def test_download_and_detect_local_drawing(tracker, drawing):
    import numpy as np

    page, requests = tracker
    clip, ends = drawing
    page.locator("input").set_input_files(clip)
    result = page.evaluate("""async () => {
      const progress = [];
      const file = document.querySelector('input').files[0];
      const data = {width: 320, height: 320, duration: 1,
                    times: [0, 0, ...Array.from({length: 12}, (_, i) => (i + 1) / 12)]};
      const tracks = await trackPracticeHands(file, data, {onProgress: n => progress.push(n)});
      return {...tracks, progress};
    }""")
    assert len(result["tips"]) == len(result["times"]) == 12
    assert all(0 <= t < 1 for t in result["times"])
    assert min(np.diff(result["times"])) > 0
    first = next(row for row in result["tips"] if row)
    np.testing.assert_allclose(first, ends, atol=20)
    assert result["progress"] == sorted(result["progress"])
    assert result["progress"][0] == 0 and result["progress"][-1] == 1
    assert requests
    for request in requests:
        assert request.method == "GET" and not request.post_data
        assert request.url.startswith(
            (
                "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@",
                "https://storage.googleapis.com/mediapipe-models/hand_landmarker/",
            )
        )
        assert not request.headers.get("referer")


@live
def test_abort_during_tracking(tracker, drawing):
    page, _ = tracker
    page.locator("input").set_input_files(drawing[0])
    name = page.evaluate("""async () => {
      const stop = new AbortController();
      const data = {width: 320, height: 320, duration: 1, times: [0, .25, .5, .75]};
      try {
        await trackPracticeHands(document.querySelector('input').files[0], data, {
          signal: stop.signal,
          onProgress: fraction => { if (fraction > .25) stop.abort(); }
        });
      } catch (error) { return error.name; }
    }""")
    assert name == "AbortError"
