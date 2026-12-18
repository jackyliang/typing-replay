"""Learn visible fingertip centers from examples on one local practice clip."""

import json
from itertools import chain, islice
from pathlib import Path

import numpy as np


def _labels(path, times):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError("Provide UTF-8 JSON with a list of labelled frames.") from exc
    rows = data.get("frames") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("Add at least one labelled frame.")
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Provide increasing playback times for this video.")
    end = float(times[-1] + (times[-1] - times[-2] if len(times) > 1 else 1))

    def number(value):
        return type(value) in (int, float)

    result = {}
    for n, row in enumerate(rows, 1):
        t = row.get("t") if isinstance(row, dict) else None
        if not number(t) or not 0 <= t <= end:
            raise ValueError(
                f"Frame {n} needs a time in seconds within this recording."
            )
        index = int(np.abs(times - t).argmin())
        if index in result:
            raise ValueError(
                f"Merge the points for frame {n} with the earlier entry at this time."
            )
        points = row.get("points")
        if not isinstance(points, list) or not all(
            isinstance(p, list)
            and len(p) == 2
            and all(number(c) and 0 <= c <= 1 for c in p)
            for p in points
        ):
            raise ValueError(
                f"Frame {n} needs [x, y] points with coordinates from 0 to 1."
            )
        result[index] = np.asarray(points, np.float32).reshape(-1, 2)
    if not any(len(p) for p in result.values()):
        raise ValueError("Mark at least one visible fingertip.")
    return result


def _read(video, count, cv2, selected=None):
    """Decode in order so a variable frame rate cannot change label placement."""
    cap = cv2.VideoCapture(str(video))
    try:
        for index in range(count):
            if not cap.grab():
                raise ValueError("Check that the video and frame times match.")
            if selected is not None and index not in selected:
                continue
            ok, image = cap.retrieve()
            if not ok:
                raise ValueError(f"Could not read video frame {index}.")
            h, w = image.shape[:2]
            shrink = min(1, 384 / max(w, h))
            size = tuple(max(16, 2 * round(v * shrink / 2)) for v in (w, h))
            yield index, cv2.resize(image, size, interpolation=cv2.INTER_AREA), (w, h)
        if cap.grab():
            raise ValueError("The video contains more frames than the supplied times.")
    finally:
        cap.release()


def _train(samples, size, batch, torch, cv2, device, steps):
    w, h = size
    rng = np.random.default_rng(42)
    nn = torch.nn
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        layers = []
        for i in range(6):
            layers.extend(
                [
                    nn.Conv2d(
                        16 if i else 5,
                        16,
                        3,
                        stride=1 if i else 2,
                        padding=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(16),
                    nn.ReLU(),
                ]
            )
        model = nn.Sequential(*layers, nn.Conv2d(16, 1, 1)).to(
            device, memory_format=torch.channels_last
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, steps, eta_min=0.0002
    )

    def example(index):
        frame, points = samples[index]
        transform = cv2.getRotationMatrix2D(
            (w / 2, h / 2), rng.uniform(-5, 5), rng.uniform(0.95, 1.05)
        )
        transform[:, 2] += rng.uniform(-4, 4, 2)
        image = cv2.warpAffine(frame, transform, size, borderMode=cv2.BORDER_REFLECT)
        # Paint small Gaussian peaks at the transformed half-resolution targets.
        target = np.zeros((h // 2, w // 2), np.float32)
        for x, y in (points @ transform[:, :2].T + transform[:, 2]) / 2:
            left, top = max(0, round(x) - 6), max(0, round(y) - 6)
            patch = target[top : max(0, round(y) + 7), left : max(0, round(x) + 7)]
            yy, xx = np.ogrid[: patch.shape[0], : patch.shape[1]]
            peak = np.exp(-((xx + left - x) ** 2 + (yy + top - y) ** 2) / 6)
            np.maximum(patch, peak, out=patch)
        return image, target

    for _ in range(steps):
        images, maps = zip(*(example(i) for i in rng.integers(len(samples), size=4)))
        target = torch.from_numpy(np.stack(maps)).to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch(images)).squeeze(1)
        loss = ((prediction - target).square() * (1 + 12 * target)).mean()
        loss.backward()
        optimizer.step()
        schedule.step()
    return model.eval()


def _peaks(heat, cv2):
    mask = cv2.dilate(heat, np.ones((7, 7), np.uint8))
    ys, xs = np.where((heat >= mask) & (heat >= 0.25))
    points = []
    for i in np.argsort(-heat[ys, xs])[:24]:
        x, y = xs[i], ys[i]
        left, top = max(0, x - 3), max(0, y - 3)
        patch = np.maximum(heat[top : y + 4, left : x + 4], 0) ** 2
        moments = cv2.moments(patch)
        u = left + moments["m10"] / moments["m00"]
        v = top + moments["m01"] / moments["m00"]
        points.append((2 * u, 2 * v, heat[y, x]))
    return np.asarray(points, np.float32).reshape(-1, 3)


def _stabilize(current, neighbors, cv2):
    """Use forward and backward flow to support peaks, never fill a hidden tip."""
    gray, peaks = current
    if not len(peaks):
        return peaks[:, :2]
    support = np.zeros_like(peaks)
    for neighbor in neighbors:
        if neighbor is None:
            support[:, 2] += peaks[:, 2]
            continue
        other, old = neighbor
        if not len(old):
            continue
        projected, valid, error = cv2.calcOpticalFlowPyrLK(
            other, gray, old[:, :2].copy(), None, winSize=(13, 13), maxLevel=3
        )
        delta = projected[:, None, :] - peaks[None, :, :2]
        d2 = (delta**2).sum(axis=2)
        d2[(valid.ravel() == 0) | (error.ravel() > 24)] = np.inf
        src = d2.argmin(axis=0)
        dest = np.arange(len(peaks))
        weight = old[src, 2] * np.exp(-d2[src, dest] / 64)
        weight[d2.argmin(axis=1)[src] != dest] = 0
        support[:, :2] += delta[src, dest] * weight[:, None]
        support[:, 2] += weight
    score = 0.6 * peaks[:, 2] + 0.2 * support[:, 2]
    positions = peaks[:, :2] + 0.25 * support[:, :2]
    kept = []
    for i in np.argsort(-score):
        if score[i] < 0.42 or len(kept) == 10:
            break
        if all(np.linalg.norm(positions[i] - p) > 9 for p in kept):
            kept.append(positions[i])
    return np.asarray(kept, dtype=np.float32).reshape(-1, 2)


def train_tips(
    video: Path, times: list[float], labels: Path, *, steps=500, device=None
):
    """Fit locally and return a list of [x, y] pixel centers per upright frame."""
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("The number of training steps must be a positive integer.")
    annotations = _labels(labels, times)
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(video)
    try:
        import cv2
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Install torch and opencv-python-headless for labelled tracking."
        ) from exc
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    samples = []
    for i, frame, original in _read(video, len(times), cv2, annotations):
        h, w = frame.shape[:2]
        samples.append((frame, annotations[i] * [w, h]))
    yy, xx = np.mgrid[:h, :w]
    coordinates = np.stack([xx / w, yy / h], axis=-1).astype(np.float32) * 2 - 1

    def batch(images):
        color = np.stack(images).astype(np.float32) / 127.5 - 1
        coords = np.broadcast_to(coordinates, (len(images), h, w, 2))
        features = np.concatenate([color, coords], axis=-1)
        return torch.from_numpy(features).permute(0, 3, 1, 2).to(device)

    model = _train(samples, (w, h), batch, torch, cv2, device, steps)

    def predictions():
        frames = _read(video, len(times), cv2)
        with torch.inference_mode():
            while group := list(islice(frames, 8)):
                inputs = batch([frame for _, frame, _ in group])
                maps = model(inputs).squeeze(1).cpu().numpy()
                for (_, frame, _), heat in zip(group, maps, strict=True):
                    yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), _peaks(heat, cv2)

    output = []
    stream = predictions()
    previous, current = None, next(stream)
    for i, following in enumerate(chain(stream, [None])):
        if i in annotations:
            points = annotations[i]
        else:
            points = _stabilize(current, (previous, following), cv2) / [w, h]
        pixels = np.clip(points * original, 0, np.asarray(original) - 1)
        output.append(pixels.round(2).tolist())
        previous, current = current, following
    return output
