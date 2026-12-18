"""File-only browser import, with no server, devices or personal footage."""

import base64
import subprocess
from pathlib import Path

import numpy as np
import pytest
from playwright.sync_api import sync_playwright
from test_build import make_clip


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as p:
        app = p.chromium.launch(channel="chrome", headless=True)
        yield app
        app.close()


@pytest.fixture
def page(browser, tmp_path):
    script = Path(__file__).parents[1] / "media.js"
    html = tmp_path / "select.html"
    html.write_text(f'<input type="file"><script src="{script.as_uri()}"></script>')
    p = browser.new_page()
    remote = []
    p.on(
        "request", lambda r: remote.append(r.url) if r.url.startswith("http") else None
    )
    p.goto(html.as_uri())
    assert p.evaluate("typeof preparePracticeVideo") == "function"
    yield p
    assert p.locator("video,canvas").count() == 0
    p.close()
    assert not remote


def load_clip(page, path, sound):
    make_clip(path, sound)
    page.locator("input").set_input_files(path)
    data = page.locator("input").evaluate("""async input => {
      const progress = [];
      const clip = await preparePracticeVideo(input.files[0], {
        onProgress: p => progress.push(p)
      });
      return {clip, progress};
    }""")
    progress = data["progress"]
    assert progress == sorted(progress) and progress[0] == 0 and progress[-1] == 1
    clip = data["clip"]
    assert (clip["width"], clip["height"]) == (640, 320)
    assert clip["duration"] == pytest.approx(1.5, abs=0.03)
    assert clip["times"][0] == 0 and clip["times"][-1] > 1.44
    assert np.all(np.diff(clip["times"]) > 0)
    assert clip["tips"] == [[] for _ in clip["times"]]
    return clip


def test_audio_matches_both_visible_taps(page, tmp_path):
    data = load_clip(page, tmp_path / "practice with spaces.mp4", True)
    assert data["taps"] == pytest.approx([0.25, 0.75], abs=0.012)
    activity = data["activity"]
    w, h = activity["width"], activity["height"]
    assert (w, h) == (192, 96)
    for sample, x in zip(activity["samples"], [60, 582], strict=True):
        pixels = np.frombuffer(base64.b64decode(sample, validate=True), np.uint8)
        ys, xs = np.where(pixels.reshape(h, w) > 128)
        assert xs.mean() == pytest.approx(x * w / 640, abs=1)
        assert ys.mean() == pytest.approx(80 * h / 320, abs=1)


def test_silent_video_retains_timeline(page, tmp_path):
    data = load_clip(page, tmp_path / "silent.mp4", False)
    assert data["taps"] == data["activity"]["samples"] == []


def test_abort_while_sampling(page, tmp_path):
    path = tmp_path / "cancel.mp4"
    make_clip(path)
    page.locator("input").set_input_files(path)
    failure = page.locator("input").evaluate("""async input => {
      const cancel = new AbortController();
      try {
        await preparePracticeVideo(input.files[0], {
          signal: cancel.signal,
          onProgress: p => { if (p > .4) cancel.abort(); }
        });
      } catch (error) { return error.name; }
    }""")
    assert failure == "AbortError"


def test_unplayable_file_fails_cleanly(page):
    error = page.evaluate("""async () => {
      try { await preparePracticeVideo(new File(['broken'], 'bad.mp4')); }
      catch (error) { return error.message; }
    }""")
    assert error


def test_taps_in_second_audio_channel(page, tmp_path):
    original = tmp_path / "mono.mp4"
    stereo = tmp_path / "stereo.mp4"
    make_clip(original)
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            original,
            "-c:v",
            "copy",
            "-af",
            "pan=stereo|c0=0*c0|c1=c0",
            "-c:a",
            "aac",
            stereo,
        ],
        check=True,
    )
    page.locator("input").set_input_files(stereo)
    taps = page.locator("input").evaluate(
        "async input => (await preparePracticeVideo(input.files[0])).taps"
    )
    assert taps == pytest.approx([0.25, 0.75], abs=0.012)


def test_cancelled_request_never_starts(page):
    state = page.evaluate("""async () => {
      const signal = AbortSignal.abort();
      const progress = [];
      try {
        await preparePracticeVideo(new File([], "unused.mp4"), {
          signal, onProgress: p => progress.push(p)
        });
      } catch (error) { return [error.name, progress]; }
    }""")
    assert state == ["AbortError", []]
