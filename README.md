# Typing Replay

Try a short video of your own hands typing. Mark four keys, inspect the possible taps and save an interactive HTML replay. No account, API key, OpenRouter connection or original transcript is required.

## Try it with your video

1. Open [index.html](index.html) on GitHub and choose **Download raw file**. Open the saved file in Chrome or Safari. Everything needed for the basic editor is in that one file.
2. Choose a video or drop it onto the page. A short H.264 MP4 with AAC sound works well. Use a fixed camera, clear key clicks and a visible QWERTY keyboard. Start with a few slow words filmed from above.
3. Pause on a clear frame. Click the centers of **Q**, **P**, **Z**, then **M**. Check the projected letters and use **Reset** if they miss the keys.
4. Select a guessed letter to inspect its frame. Change it by selecting a different key on the image or editing the selected letter. Add missed taps, remove extra clicks and mark spaces or line breaks.
5. Choose **Preview** to watch the text appear as you type. **Save replay** downloads a separate HTML file containing your video and the replay. Open it without a server.

For moving fingertip markers, open **Track fingertips** and choose **Download and track**. The browser fetches the pinned MediaPipe runtime and model from jsDelivr and Google, then runs them locally. The first download is about 22 MB. This step is optional.

**Privacy matters.** Use a practice passage and footage you have permission to use. Avoid passwords, private messages, visible screens and personal information. The basic path makes no external requests. The optional tracker requests software and model files. Your recording is processed on your device. A saved replay includes the recording, its audio, any metadata in the selected file and your text. Review it before sharing.

## How the estimates work

- Short, sharp sounds suggest **when** a key might have been pressed. A release, desk noise or two overlapping presses can fool the timing pass.
- The four marked keys place a letter grid on the image. The editor compares visible changes around the projected keys at each candidate tap. An optional hand detector adds evidence from nearby fingertips.
- A middle dot means the evidence was too weak. Select a letter to check it. The replay distinguishes a tracked finger from a dashed ring at an estimated key position.
- **Use your own text** aligns a passage you supply to the available timings. It is labelled **Provided text**. Timing is approximate if the counts differ. With no usable audio you can add taps manually or spread supplied text across the clip.

This is a visual experiment. A side view, moving camera, fingers covering the keycaps, fast typing, or a different keyboard layout can produce mostly incorrect letters. The automatic grid covers the English letters. Review spacing, case, punctuation and corrections yourself. There is no accuracy guarantee. A hand-reviewed replay with a detector trained on one recording can look much better than the first pass on a new video.

## Optional Python workflow

If the browser cannot decode your video or its audio, use Python 3.12 with FFmpeg and ffprobe on your PATH. Run these commands from the repository folder.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m analysis.build "practice.mov" -o session.html
```

Open the new `session.html` file and mark the four keys as above. Use a fresh output name for each run. The converter builds an upright playback copy and reads actual presentation times. It leaves the input untouched. For a known passage, add `--text practice.txt` with your own UTF-8 text.

### Local hand model

To run the pretrained model in Python, install MediaPipe and download Google's [Hand Landmarker model](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker). No model weights are included here.

```sh
python -m pip install mediapipe
curl -fL -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
python -m analysis.build "practice.mov" --model hand_landmarker.task -o session-hands.html
```

### Train on your own camera angle

For an unusual view, you can fit a small detector to a single recording using your own examples.

1. Open [label.html](label.html) locally from the downloaded repository. Choose the same video you will process. For an incompatible format, convert it to a browser-readable MP4 first and use that copy for both steps.
2. Mark the center of every visible fingertip and click **Keep frame**. Repeat across a range of poses, speeds and lighting. Skip hidden fingertips. Keeping an empty frame records an example with no visible fingers.
3. Choose **Save labels**. The file contains only frame times and normalized points. Install PyTorch and OpenCV and pass that file to the builder.

```sh
python -m pip install torch opencv-python-headless
python -m analysis.build "practice.mp4" --labels labels.json -o session-trained.html
```

Use one detector per run. The training path learns fingertip locations and uses optical flow to stabilize them. It does not train a language model. Keep your annotations and recordings outside the source tree.

## Development

`setup.html`, `setup.css`, `setup.js`, `media.js` and `hands.js` implement the editor. `player.html`, `replay.css`, `replay.js` and `assets/layout.css` implement the replay. After changing these sources, rebuild the self-contained browser file.

```sh
python -m analysis.bundle
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The tests use generated footage and expect Chrome, FFmpeg and ffprobe. Set `TEST_HAND_DOWNLOAD=1` to test the optional browser downloads and `HAND_LANDMARKER_MODEL` to the local model path to test the Python detector. Optional training tests use PyTorch and OpenCV.

The player includes compiled [Tailwind CSS](https://github.com/tailwindlabs/tailwindcss) utilities under the MIT license. The optional hand tracker uses [MediaPipe](https://github.com/google-ai-edge/mediapipe).
