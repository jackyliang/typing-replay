"""Exercise the static player with a generated clip and simple sample words."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as runtime:
        engine = runtime.chromium.launch(channel="chrome", headless=True)
        yield engine
        engine.close()


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    folder = tmp_path_factory.mktemp("media")
    for size in ["320x180", "180x320"]:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=s={size}:r=10:d=3",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(folder / f"{size}.mp4"),
            ],
            check=True,
        )
    return folder


SAMPLE = [
    {"t": 0.2, "kind": "key", "text": "S", "guess": "S", "target": [64, 72, 30]},
    {"t": 0.5, "kind": "key", "text": "u", "guess": "i", "close": True},
    {"t": 0.7, "kind": "key", "text": "n", "guess": "n"},
    {"t": 1.0, "kind": "return", "text": "\n", "guess": "\n"},
    {"t": 1.6, "kind": "key", "text": "Sea", "guess": ""},
]


@pytest.fixture
def replay(tmp_path, browser, clips):
    assets = tmp_path / "assets"
    assets.mkdir()
    for file in ["index.html", "replay.js", "replay.css", "assets/layout.css"]:
        if file == "assets/layout.css" and not (ROOT / file).exists():
            continue
        src = ROOT / ("player.html" if file == "index.html" else file)
        assert src.exists(), f"The replay needs {file}."
        shutil.copyfile(src, tmp_path / file)

    page = browser.new_page()
    errors, network = [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on(
        "request",
        lambda req: network.append(req.url) if req.url.startswith("http") else None,
    )

    def load(events=SAMPLE, size="320x180", tracks=True, supplied=False):
        width, height = map(int, size.split("x"))
        data = {
            "width": width,
            "height": height,
            "duration": 3,
            "times": [i / 10 for i in range(30)],
            "tips": [[[64, 72]] if tracks else [] for _ in range(30)],
            "events": events,
            "supplied": supplied,
        }
        (assets / "replay.js").write_text(
            "window.TYPING_REPLAY = " + json.dumps(data) + ";"
        )
        shutil.copyfile(clips / f"{size}.mp4", assets / "keyboard.mp4")
        page.goto((tmp_path / "index.html").as_uri())
        page.wait_for_function(
            "document.querySelector('video').readyState >= 2", timeout=5000
        )
        page.locator("video").evaluate("v => { v.autoplay = false; v.pause(); }")
        return page

    yield load
    page.close()
    assert not errors
    assert not network


def seek(page, value):
    page.locator("video").evaluate(
        """(v, t) => new Promise(done => {
          if (v.currentTime === t && !v.seeking) return done();
          v.addEventListener('seeked', done, { once: true });
          v.currentTime = t;
        })""",
        value,
    )


def test_seeking_and_single_frame_steps_follow_the_clip(replay):
    page = replay()
    seek(page, 0.22)
    assert page.locator("#markers .active").text_content() == "S"
    assert page.locator("#total").text_content() == "0:03"
    seek(page, 0.8)
    assert page.locator("#words").text_content() == "Sun"
    page.locator("#seek").focus()
    page.keyboard.press("ArrowLeft")
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(
        0.7, abs=0.01
    )
    seek(page, 0.1)
    assert page.locator("#words").text_content() == ""


def test_comparison_and_paragraph_navigation(replay):
    page = replay()
    seek(page, 2.1)
    assert page.locator("#words").text_content() == "Sun\nSea"
    page.get_by_label("Text version").select_option("guess")
    assert page.locator("#words").text_content() == "Sin\n·"
    assert page.locator("video").evaluate("v => v.currentTime") == pytest.approx(2.1)
    page.get_by_label("Text version").select_option("text")
    page.locator("#read").click()
    assert page.locator("#passages button").count() == 2
    page.locator("#passages button").last.click()
    page.wait_for_function("!document.querySelector('video').paused", timeout=3000)
    assert 1.2 < page.locator("video").evaluate("v => v.currentTime") < 2.0


def test_empty_replay_links_to_setup_and_keeps_video_usable(replay):
    page = replay([], tracks=False)
    assert page.locator('a[href="setup.html"]').is_visible()
    assert not page.locator("#read").is_visible()
    assert page.locator("#transcript").inner_text().strip()
    page.get_by_label("Playback speed").select_option("0.5")
    page.locator("#play").click()
    page.wait_for_function(
        "document.querySelector('video').currentTime > .2", timeout=3000
    )
    page.locator("#play").click()
    assert page.locator("video").evaluate("v => v.paused && v.playbackRate === 0.5")


def test_single_version_has_no_redundant_picker_and_escapes_text(replay):
    page = replay(
        [{"t": 0.2, "kind": "key", "text": "<b>Blue</b>", "guess": "<b>Blue</b>"}]
    )
    seek(page, 1.0)
    assert not page.locator("#version").is_visible()
    assert page.locator("#words").text_content() == "<b>Blue</b>"
    assert not page.locator("#words b").count()


@pytest.mark.parametrize("size", ["320x180", "180x320"])
@pytest.mark.parametrize("viewport", [(320, 320), (390, 844), (1280, 720), (844, 390)])
def test_video_and_markers_share_the_same_visible_area(replay, size, viewport):
    page = replay(size=size)
    w, h = viewport
    page.set_viewport_size({"width": w, "height": h})
    seek(page, 0.22)
    page.locator("#markers .active circle").wait_for(timeout=2000)
    # ResizeObserver may replace the SVG between separate browser calls.
    # Read both rectangles from one displayed frame.
    video, marker = page.evaluate(
        """() => ['video', '#markers .active circle'].map(selector =>
            document.querySelector(selector).getBoundingClientRect().toJSON())"""
    )
    width, height = map(int, size.split("x"))
    assert video["width"] / video["height"] == pytest.approx(width / height, rel=0.01)
    assert marker["x"] + marker["width"] / 2 == pytest.approx(
        video["x"] + 64 * video["width"] / width, abs=1
    )
    assert marker["y"] + marker["height"] / 2 == pytest.approx(
        video["y"] + 72 * video["height"] / height, abs=1
    )
    assert page.evaluate("document.documentElement.scrollWidth") <= w
    assert page.evaluate("document.documentElement.scrollHeight") <= h + 1
    assert (
        page.evaluate(
            "document.querySelector('#transcript').getBoundingClientRect().bottom"
        )
        <= h + 1
    )


def test_optional_supplied_text_is_named_and_null_targets_are_safe(replay):
    page = replay(
        [{"t": 0.2, "text": "Blue", "guess": "·", "target": None, "rawTarget": None}],
        tracks=False,
        supplied=True,
    )
    seek(page, 0.25)
    assert page.locator("#versionText").text_content() == "Provided text"
    assert page.locator("#words").text_content() == "Blue"
    assert page.locator("#markers").text_content() == ""
    page.locator("#read").click()
    assert page.locator("#fullTitle").text_content() == "Provided text"
    assert "provided" in page.locator("#explain").text_content().lower()


def test_unknown_key_guesses_alone_show_setup_instructions(replay):
    page = replay([{"t": 0.2, "text": "·", "guess": "·", "target": None}])
    seek(page, 0.4)
    assert page.locator('a[href="setup.html"]').is_visible()
    assert not page.locator("#read").is_visible()


def test_marked_contact_without_tip_has_a_distinct_ring(replay):
    page = replay(tracks=False)
    seek(page, 0.24)
    assert page.locator("#markers .contact").count() == 1
    assert page.locator("#markers .active").count() == 0
    seek(page, 0.5)
    assert not page.locator("#markers .contact").count()


def test_preview_can_refresh_without_duplicating_controls(replay):
    page = replay()
    page.goto(page.url + "?preview")
    page.evaluate("""() => {
      window.startTypingReplay(window.TYPING_REPLAY);
      window.startTypingReplay({...window.TYPING_REPLAY, events: [{t: .1, text: "New"}]});
      document.querySelector('video').pause();
    }""")
    seek(page, 0.8)
    assert page.locator("#words").text_content() == "New"
    page.locator("#play").click()
    page.wait_for_function("!document.querySelector('video').paused", timeout=3000)


def test_ready_video_is_unobstructed_and_clickable(replay):
    page = replay()
    assert page.locator("#problem").is_hidden()
    page.locator("#film").click(timeout=2000)
    page.get_by_role("button", name="Pause", exact=True).wait_for(timeout=3000)
    adjust = page.locator('a[href="setup.html"]').bounding_box()
    read = page.locator("#read").bounding_box()
    assert read["x"] - adjust["x"] - adjust["width"] >= 8
