// Optional local processing. Nothing is fetched until the user starts tracking.
(() => {
  'use strict';

  const cdn = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0/';
  const model =
    'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
  // Subresource integrity checks against the published runtime and model.
  const assets = [
    [cdn + 'vision_bundle.mjs', 'sha256-hBJD+ubodaq8FO4VeO24yj63GKqikUaF3tua0Zil5D4='],
    [cdn + 'wasm/vision_wasm_internal.js', 'sha256-Z7StZ5RJcSs3EfKXmlgPiTmA4F5szsdMiRSQlDh+2LQ='],
    [cdn + 'wasm/vision_wasm_internal.wasm', 'sha256-GaUhI/EwEbwQZVbVxA9d7aki4BIg67msypsscpK9ASI='],
    [model, 'sha256-+8KjAIDDxVcJO13fwzRpgTLrNBBEzO4yLM+LzzYHzeE='],
  ];

  // The worker only receives verified bytes and image bitmaps. Terminating it
  // releases the detector and its WebAssembly memory even during cancellation.
  function detectorWorker() {
    let detector;
    self.onmessage = async ({ data }) => {
      try {
        if (data.bundle) {
          const script = (bytes) =>
            'data:text/javascript,' + encodeURIComponent(new TextDecoder().decode(bytes));
          const bundle = script(data.bundle);
          const wasmLoaderPath = script(data.loader);
          const { HandLandmarker } = await import(bundle);
          // Use the verified binary directly. File URLs in WebKit can reject
          // a second fetch of a worker-created blob with an opaque origin.
          const compiled = await WebAssembly.compile(data.wasm);
          self.Module = {
            instantiateWasm(imports, receive) {
              const instance = new WebAssembly.Instance(compiled, imports);
              receive(instance, compiled);
              return instance.exports;
            },
          };
          detector = await HandLandmarker.createFromOptions(
            { wasmLoaderPath, wasmBinaryPath: '' },
            {
              baseOptions: { modelAssetBuffer: new Uint8Array(data.weights) },
              runningMode: 'VIDEO',
              numHands: 2,
            },
          );
          self.postMessage({ ready: true });
          return;
        }
        const result = detector.detectForVideo(data.image, data.timestamp);
        const points = result.landmarks.flatMap((hand) => [4, 8, 12, 16, 20].map((i) => hand[i]));
        self.postMessage({ points: points.map(({ x, y }) => [x, y]) });
      } catch (error) {
        self.postMessage({ error: error.message || 'Could not run the hand detector.' });
      } finally {
        data.image?.close();
      }
    };
  }

  function waitFor(target, event, signal) {
    signal.throwIfAborted();
    return new Promise((resolve, reject) => {
      const listeners = new AbortController();
      const options = { signal: listeners.signal };
      const finish = (callback, value) => {
        listeners.abort();
        clearTimeout(timeout);
        callback(value);
      };
      const timeout = setTimeout(
        () => finish(reject, new Error('Tracking timed out. Try a shorter clip.')),
        60000,
      );
      signal.addEventListener('abort', () => finish(reject, signal.reason), options);
      target.addEventListener(
        'error',
        () =>
          finish(
            reject,
            new Error(
              event === 'message'
                ? 'Could not start the hand detector.'
                : 'This browser cannot read the selected video.',
            ),
          ),
        options,
      );
      target.addEventListener(
        event,
        (e) => {
          if (e.data?.error) finish(reject, new Error(e.data.error));
          else finish(resolve, e.data);
        },
        options,
      );
    });
  }

  window.trackPracticeHands = async function (file, data, { onProgress = () => {}, signal } = {}) {
    signal?.throwIfAborted();
    if (!(file instanceof File) || !file.size || !(data.width > 0 && data.height > 0)) {
      throw new Error('Choose a local video before tracking.');
    }
    const stop = new AbortController();
    const cancel = () => stop.abort(signal.reason);
    signal?.addEventListener('abort', cancel, { once: true });
    const urls = [];
    function local(blob) {
      const url = URL.createObjectURL(blob);
      urls.push(url);
      return url;
    }
    let worker;
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    try {
      onProgress(0);
      const loaded = waitFor(video, 'loadeddata', stop.signal);
      video.src = local(file);
      await loaded;
      if (!Number.isFinite(video.duration) || video.duration <= 0)
        throw new Error('Check the video duration.');

      const samples = data.times?.length
        ? data.times
        : Array.from({ length: Math.ceil(video.duration * 24) }, (_, i) => i / 24);
      // MediaPipe timestamps must strictly increase in whole milliseconds.
      const times = [];
      for (const t of samples) {
        if (
          Number.isFinite(t) &&
          t >= 0 &&
          t < video.duration &&
          Math.round(t * 1000) > Math.round((times.at(-1) ?? -1) * 1000)
        ) {
          times.push(t);
        }
      }
      if (!times.length) throw new Error('No video frames were available to track.');

      const [module, loader, wasm, weights] = await Promise.all(
        assets.map(async ([url, integrity]) => {
          const response = await fetch(url, {
            signal: stop.signal,
            integrity,
            referrerPolicy: 'no-referrer',
            credentials: 'omit',
          });
          if (!response.ok) throw new Error('Could not download the optional hand detector.');
          return response.arrayBuffer();
        }),
      );
      stop.signal.throwIfAborted();
      const script = (bytes) => local(new Blob([bytes], { type: 'text/javascript' }));
      worker = new Worker(script('(' + detectorWorker.toString() + ')()'));
      const request = (payload, transfer) => {
        stop.signal.throwIfAborted();
        worker.postMessage(payload, transfer);
        return waitFor(worker, 'message', stop.signal);
      };
      await request({ bundle: module, loader, wasm, weights }, [module, loader, wasm, weights]);
      onProgress(0.1);

      // Seek by clip time rather than wall time. Slower devices still process
      // each selected frame, and video playback remains under the user's control.
      const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
      const canvas = document.createElement('canvas');
      canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
      canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
      const context = canvas.getContext('2d');
      const tips = [];
      for (const t of times) {
        stop.signal.throwIfAborted();
        if (video.currentTime !== t) {
          const sought = waitFor(video, 'seeked', stop.signal);
          video.currentTime = t;
          await sought;
        }
        context.drawImage(video, 0, 0, canvas.width, canvas.height);
        const image = await createImageBitmap(canvas);
        if (stop.signal.aborted) {
          image.close();
          throw stop.signal.reason;
        }
        const { points } = await request({ image, timestamp: Math.round(t * 1000) }, [image]);
        tips.push(
          points
            .filter(([x, y]) => x >= 0 && x < 1 && y >= 0 && y < 1)
            .map(([x, y]) => [x * data.width, y * data.height]),
        );
        onProgress(0.1 + 0.9 * (tips.length / times.length));
      }
      stop.signal.throwIfAborted();
      return { times, tips };
    } finally {
      signal?.removeEventListener('abort', cancel);
      stop.abort();
      worker?.terminate();
      video.removeAttribute('src');
      video.load();
      urls.forEach((url) => URL.revokeObjectURL(url));
    }
  };
})();
