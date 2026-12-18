// Local practice clips only. Audio suggests timestamps, never characters.
(() => {
  'use strict';

  function waitFor(video, name, signal) {
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
      const group = new AbortController();
      const options = { signal: group.signal };
      const finish = (error) => {
        group.abort();
        if (error) reject(error);
        else resolve();
      };
      video.addEventListener(name, () => finish(), options);
      video.addEventListener(
        'error',
        () => finish(new Error('This video could not be read. Try an H.264 MP4.')),
        options,
      );
      signal?.addEventListener('abort', () => finish(signal.reason), options);
    });
  }

  // Decoding is browser-owned. Stop waiting immediately if the file changes.
  async function interruptible(work, signal) {
    if (!signal) return work;
    const stop = new AbortController();
    const aborted = new Promise((_, reject) => {
      signal.addEventListener('abort', () => reject(signal.reason), { signal: stop.signal });
    });
    try {
      return await Promise.race([work, aborted]);
    } finally {
      stop.abort();
    }
  }

  async function findTaps(file, duration, signal) {
    const rate = 24000;
    const context = new OfflineAudioContext(1, 1, rate);
    const bytes = await file.arrayBuffer();
    signal?.throwIfAborted();
    let audio;
    try {
      audio = await context.decodeAudioData(bytes);
    } catch (error) {
      // Browsers report a video without a decodable audio track as an error.
      if (error.name === 'EncodingError' || error.name === 'NotSupportedError') return [];
      throw error;
    }
    signal?.throwIfAborted();
    const block = rate / 1000;
    const level = new Float32Array(Math.floor(audio.length / block));
    for (let ch = 0; ch < audio.numberOfChannels; ++ch) {
      const sound = audio.getChannelData(ch);
      let previous = 0;
      for (let i = 0; i < level.length; ++i) {
        let power = 0;
        for (let j = i * block; j < (i + 1) * block; ++j) {
          const slope = sound[j] - previous;
          power += slope * slope;
          previous = sound[j];
        }
        level[i] = Math.max(level[i], Math.sqrt(power / block));
      }
    }
    // Keep strong local attacks above the surrounding median. A second peak
    // within 55 ms usually belongs to the same impact.
    const peaks = [];
    for (let i = 1; i < level.length - 1 && i < duration * 1000; ++i) {
      if (i % 30000 === 0) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        signal?.throwIfAborted();
      }
      if (level[i] < 0.0006 || level[i] <= level[i - 1] || level[i] < level[i + 1]) continue;
      const nearby = level.slice(Math.max(0, i - 40), i + 41).sort();
      if (level[i] <= 3.5 * nearby[Math.floor(nearby.length / 2)]) continue;
      const last = peaks.at(-1);
      if (last === undefined || i - last >= 55) peaks.push(i);
      else if (level[i] > level[last]) peaks[peaks.length - 1] = i;
    }
    return peaks.map((i) => i / 1000);
  }

  async function visibleChanges(video, taps, progress, signal) {
    const scale = 192 / Math.max(video.videoWidth, video.videoHeight);
    const canvas = document.createElement('canvas');
    const width = (canvas.width = Math.max(1, Math.round(video.videoWidth * scale)));
    const height = (canvas.height = Math.max(1, Math.round(video.videoHeight * scale)));
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    const samples = Array(taps.length);
    // Seek in chronological order even when two measurement windows overlap.
    const frames = taps.flatMap((t, i) => [
      [t - 0.075, i],
      [t + 0.015, i],
    ]);
    frames.sort((a, b) => a[0] - b[0]);
    let done = 0;
    for (const [offset, i] of frames) {
      const t = Math.max(0, Math.min(offset, video.duration - 0.0001));
      if (Math.abs(t - video.currentTime) > 0.00001) {
        const ready = waitFor(video, 'seeked', signal);
        video.currentTime = t;
        await ready;
      }
      ctx.drawImage(video, 0, 0, width, height);
      const rgba = ctx.getImageData(0, 0, width, height).data;
      const before = samples[i];
      const pixels = before || new Uint8Array(width * height);
      for (let j = 0; j < pixels.length; ++j) {
        const k = 4 * j;
        const y = (77 * rgba[k] + 150 * rgba[k + 1] + 29 * rgba[k + 2] + 128) >> 8;
        pixels[j] = Math.abs(y - pixels[j]);
      }
      samples[i] = before ? btoa(String.fromCharCode(...pixels)) : pixels;
      progress(0.25 + (0.74 * ++done) / frames.length);
    }
    return { width, height, samples };
  }

  window.preparePracticeVideo = async function (file, { onProgress, signal } = {}) {
    const progress = (fraction) => {
      onProgress?.(fraction);
      signal?.throwIfAborted();
    };
    signal?.throwIfAborted();
    if (!(file instanceof File)) throw new TypeError('Choose a local video file.');
    progress(0);
    const video = document.createElement('video');
    const url = URL.createObjectURL(file);
    try {
      video.preload = 'auto';
      video.muted = true;
      video.playsInline = true;
      const ready = waitFor(video, 'loadeddata', signal);
      video.src = url;
      await ready;
      const { videoWidth: width, videoHeight: height, duration } = video;
      if (!width || !height || !Number.isFinite(duration) || duration <= 0) {
        throw new Error('Choose a video with a picture and a known duration.');
      }
      progress(0.05);
      const taps =
        video.audioTracks?.length === 0
          ? []
          : await interruptible(findTaps(file, duration, signal), signal);
      progress(0.25);
      const activity = await visibleChanges(video, taps, progress, signal);
      // HTML video provides no source frame index. Use a uniform seek grid
      // without changing playback speed or re-encoding the original file.
      const times = Array.from({ length: Math.ceil(duration * 30) }, (_, i) => i / 30);
      const tips = times.map(() => []);
      progress(1);
      return { width, height, duration, times, tips, taps, activity };
    } finally {
      video.removeAttribute('src');
      video.load();
      URL.revokeObjectURL(url);
    }
  };
})();
