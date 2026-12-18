"""The fixture is a schematic keyboard. It contains no camera or microphone data."""

import subprocess
import sys
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright


def make_clip(path, sound=True):
    # Two separate visible taps at Q and P on a 640 x 320 practice board.
    picture = (
        "color=c=white:s=640x320:r=24:d=1.5,"
        "drawbox=x=34:y=54:w=52:h=52:c=black:t=fill:enable='between(t,0.25,0.34)',"
        "drawbox=x=556:y=54:w=52:h=52:c=black:t=fill:enable='between(t,0.75,0.84)'"
    )
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", picture]
    if sound:
        tone = "aevalsrc=0.4*sin(2*PI*3100*t)*(between(t\\,0.25\\,0.259)+between(t\\,0.75\\,0.759)):s=48000:d=1.5"
        cmd.extend(["-f", "lavfi", "-i", tone, "-c:a", "aac"])
    subprocess.run(
        [*cmd, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True
    )


def build(folder, sound=True, reference=None):
    clip = folder / "sample with spaces.mp4"
    make_clip(clip, sound)
    output = folder / "session.html"
    cmd = [sys.executable, "-m", "analysis.build", str(clip), "-o", str(output)]
    if reference:
        ref = folder / "example.txt"
        ref.write_text(reference)
        cmd.extend(["--text", str(ref)])
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert output.exists()
    assert str(clip) not in output.read_text()
    return output


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as pl:
        b = pl.chromium.launch(channel="chrome", headless=True)
        yield b
        b.close()


@pytest.fixture
def page(browser):
    p = browser.new_page(viewport={"width": 1200, "height": 850})
    p.set_default_timeout(5500)
    errors = []
    p.on(
        "request",
        lambda r: (
            errors.append("external request") if r.url.startswith("http") else None
        ),
    )
    p.on("pageerror", lambda e: errors.append(str(e)))
    yield p
    p.close()
    assert not errors


def mark_board(page, coords=((60, 80), (582, 80), (103.5, 196), (451.5, 196))):
    canvas = page.locator("#board")
    box = canvas.bounding_box()
    for x, y in coords:
        canvas.click(
            position={"x": x * box["width"] / 640, "y": y * box["height"] / 320}
        )


def test_visible_taps_and_standalone_player(page, tmp_path):
    page.goto(build(tmp_path).as_uri())
    page.wait_for_function("document.querySelector('video').readyState>=2")
    mark_board(page)
    assert page.locator("#result").text_content().lower() == "qp"
    page.locator("#preview").click()
    frame = page.frame_locator("#player")
    frame.locator("#film").wait_for(state="visible")
    frame.locator("#film").evaluate("v=>v.pause()")
    page.locator("#back").click()
    with page.expect_download() as download:
        page.locator("#save").click()
    file = tmp_path / "elsewhere" / "output.html"
    download.value.save_as(file)
    page.goto(file.as_uri())
    page.wait_for_function("document.querySelector('video').readyState>=2")
    page.locator("#film").evaluate("v=>{v.pause();v.currentTime=1.1}")
    page.wait_for_function("document.querySelector('#words').textContent.length>=2")
    assert page.locator("#words").text_content().lower() == "qp"
    assert page.locator('a[href="setup.html"]').count() == 0


def test_reference_is_labelled_and_html_is_treated_as_text(page, tmp_path):
    words = "one <b>two</b> </script><script>window.unexpected=1</script>"
    page.goto(build(tmp_path, False, words).as_uri())
    assert page.locator("#reference").input_value() == words
    assert not page.evaluate("!!window.unexpected")
    page.locator("#preview").click()
    frame = page.frame_locator("#player")
    assert frame.locator("#versionText").text_content() == "Provided text"
    assert not frame.locator("body").evaluate("()=>!!window.unexpected")
    frame.locator("#film").evaluate("v=>{v.pause();v.currentTime=1.49}")
    frame.locator("#read").click()
    assert words in frame.locator("#passages").text_content()


def test_silent_video_supports_manual_taps(page, tmp_path):
    page.goto(build(tmp_path, False).as_uri())
    page.wait_for_function("document.querySelector('video').readyState>=2")
    assert page.locator("#preview").is_disabled()
    page.locator("#add").click()
    page.locator("#key").fill("Q")
    assert page.locator("#result").text_content() == "Q"
    page.locator("#remove").click()
    assert page.locator("#preview").is_disabled()


def test_invalid_map_can_be_reset(page, tmp_path):
    page.goto(build(tmp_path).as_uri())
    mark_board(page, [(20, 20), (80, 20), (120, 20), (150, 20)])
    assert page.locator("#map-error").is_visible()
    page.locator("#reset").click()
    assert not page.locator("#map-error").is_visible()
    mark_board(page)
    assert page.locator("#result").text_content().lower() == "qp"


def test_browser_entry_works_with_local_video_and_no_install(page, tmp_path):
    path = Path(__file__).resolve().parents[1] / "index.html"
    assert path.exists()
    clip = tmp_path / "sample.mp4"
    make_clip(clip)
    page.goto(path.as_uri())
    page.locator("#pick").set_input_files(clip)
    page.locator("#editor").wait_for(state="visible", timeout=12000)
    mark_board(page)
    assert page.locator("#result").text_content().lower() == "qp"
    page.locator("#preview").click()
    frame = page.frame_locator("#player")
    frame.locator("video").evaluate("v=>{v.pause();v.currentTime=1.2}")
    frame.locator("#film").wait_for(state="visible")


def test_review_jump_and_correction_preserve_first_guess(page, tmp_path):
    page.goto(build(tmp_path).as_uri())
    mark_board(page)
    page.locator("#result button").last.click()
    assert abs(page.locator("#source").evaluate("v=>v.currentTime") - 0.75) < 0.04
    page.locator("#key").fill("x")
    assert page.locator("#result").text_content() == "qx"
    page.locator("#preview").click()
    frame = page.frame_locator("#player")
    frame.locator("#film").evaluate("v=>{v.pause();v.currentTime=1.22}")
    frame.locator("#version").select_option("guess")
    assert frame.locator("#words").text_content() == "qp"


def test_existing_output_is_preserved(tmp_path):
    from analysis.build import build as create

    path = tmp_path / "session.html"
    path.write_text("untouched")
    with pytest.raises(FileExistsError):
        create(tmp_path / "missing.mp4", path)
    assert path.read_text() == "untouched"


def test_generated_entry_is_current():
    from analysis.build import editor

    assert (Path(__file__).resolve().parents[1] / "index.html").read_text() == editor()


def test_custom_labels_are_validated_before_export(tmp_path):
    from analysis.build import build as create

    source = tmp_path / "clip.mp4"
    make_clip(source, False)
    labels = tmp_path / "points.json"
    labels.write_text('{"frames":[]}')
    destination = tmp_path / "session.html"
    with pytest.raises(ValueError, match="labelled frame"):
        create(source, destination, labels=labels)
    assert not destination.exists()


def test_upload_and_download_stay_local_without_a_server(page, tmp_path):
    clip = tmp_path / "sample-original.mp4"
    make_clip(clip)
    page.goto((Path(__file__).resolve().parents[1] / "index.html").as_uri())
    page.locator("#pick").set_input_files(clip)
    page.locator("#editor").wait_for(state="visible", timeout=12000)
    mark_board(page)
    with page.expect_download() as download:
        page.locator("#save").click()
    dest = tmp_path / "copy" / "standalone.html"
    download.value.save_as(dest)
    assert clip.name not in dest.read_text()
    page.goto(dest.as_uri())
    page.wait_for_function("document.querySelector('video').readyState>=2")
    page.locator("#film").evaluate("v => {v.pause();v.currentTime=1.2}")
    page.wait_for_function("document.querySelector('#words').innerText.length>=2")
    assert page.locator("#words").text_content().lower() == "qp"
    assert page.locator("script[src],link[rel=stylesheet]").count() == 0
