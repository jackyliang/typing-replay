window.startTypingReplay = function startTypingReplay(data) {
  'use strict';
  const byId = (id) => document.getElementById(id);
  const video = byId('film');
  const seek = byId('seek');
  const play = byId('play');
  const sound = byId('sound');
  const rate = byId('rate');
  const version = byId('version');
  const markers = byId('markers');
  const words = byId('words');
  const box = byId('window');
  const dialog = byId('full');

  function showProblem(message) {
    byId('problem').hidden = false;
    byId('problem').textContent = message;
    video.pause();
    for (const control of byId('controls').querySelectorAll('button, select, input')) {
      control.disabled = true;
    }
  }

  startTypingReplay.dispose?.();
  const controller = new AbortController();
  function on(node, type, callback) {
    node.addEventListener(type, callback, { signal: controller.signal });
  }
  startTypingReplay.dispose = () => controller.abort();
  if (!data || !data.times?.length || !(data.width > 0 && data.height > 0)) {
    showProblem('Rebuild the replay and keep the assets folder next to this page.');
    box.hidden = byId('read').hidden = byId('picker').hidden = true;
    return;
  }

  byId('problem').hidden = true;
  byId('picker').hidden = false;
  for (const control of byId('controls').querySelectorAll('button, select, input')) {
    control.disabled = false;
  }
  version.value = 'text';
  words.replaceChildren();
  const { width, height, times, tips = [], supplied } = data;
  const shape = width / height;
  document.documentElement.style.setProperty('--frame-ratio', shape);
  document.body.classList.toggle('vertical', shape < 0.95);
  markers.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
  const duration = data.duration || times.at(-1);
  const reviewedName = supplied ? 'Provided text' : 'Estimated text';
  version.options[0].text = reviewedName;
  byId('versionText').textContent = reviewedName;

  function normalize(event) {
    const special = { return: '\n', shift: '', space: ' ' };
    const fallback = Object.hasOwn(special, event.kind) ? special[event.kind] : undefined;
    const text = event.text ?? fallback ?? event.guess ?? '';
    const guess = event.guess || fallback || (text.trim() ? '·' : text);
    return { ...event, text, guess };
  }
  const events = (data.events || []).map(normalize);
  const eventTimes = events.map((e) => e.t);
  const hasText = (mode) => events.some((e) => /[^\s·]/u.test(e[mode]));
  const hasReviewed = hasText('text');
  const hasGuesses = hasText('guess');
  const hasContent = hasReviewed || hasGuesses;
  const canCompare = hasReviewed && events.some((e) => e.text !== e.guess);
  if (!hasReviewed && hasGuesses) {
    version.value = 'guess';
    byId('versionText').textContent = 'Raw key guesses';
  }
  byId('picker').classList.toggle('single', !canCompare);
  version.hidden = !canCompare;
  box.hidden = byId('read').hidden = !hasContent;
  byId('empty').hidden = hasContent;
  if (!hasContent) byId('versionText').textContent = 'No text yet';

  function lastAt(sequence, t) {
    let low = 0,
      high = sequence.length;
    while (low < high) {
      const mid = (low + high) >>> 1;
      if (sequence[mid] <= t + 0.000001) low = mid + 1;
      else high = mid;
    }
    return low - 1;
  }

  function clock(seconds) {
    const whole = Math.floor(Math.max(0, seconds));
    return Math.floor(whole / 60) + ':' + String(whole % 60).padStart(2, '0');
  }

  function element(type, attributes = {}) {
    const node = document.createElementNS('http://www.w3.org/2000/svg', type);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }

  // Start with the closest measured point at the tap, then follow nearby
  // detections just long enough to read the letter. Stop on occlusion.
  function activeTip(target, event, frame) {
    let [x, y, keyWidth = width / 20] = target;
    const start = Math.max(0, lastAt(times, event.t));
    let selected = -1;
    for (let f = start; f <= frame; f++) {
      selected = -1;
      let limit = keyWidth * (f === start ? 0.6 : 0.8);
      for (const [i, [u, v]] of (tips[f] || []).entries()) {
        const distance = Math.hypot(u - x, v - y);
        if (distance < limit) {
          limit = distance;
          selected = i;
        }
      }
      if (selected === -1 && f === start && f < frame) continue;
      if (selected === -1) break;
      [x, y] = tips[f][selected];
    }
    return selected;
  }

  let markerScale = 1;
  function drawFingers(t, frame, current) {
    const event = events[current];
    const target =
      event && t - event.t < 0.15
        ? version.value === 'guess' && 'rawTarget' in event
          ? event.rawTarget
          : event.target
        : null;
    const points = tips[frame] || [];
    const highlight = target ? activeTip(target, event, frame) : -1;
    const group = document.createDocumentFragment();
    let focus;
    for (const [i, [x, y]] of points.entries()) {
      const dot = element('g', {
        transform: 'translate(' + x + ' ' + y + ') scale(' + markerScale + ')',
      });
      if (i === highlight) {
        dot.setAttribute('class', 'active');
        const label = element('text', { y: 13 });
        const glyph = event[version.value].trim().toUpperCase();
        if (Array.from(glyph).length === 1) label.textContent = glyph;
        dot.append(element('circle', { r: 34 }), label);
        focus = dot;
      } else {
        dot.append(
          element('circle', { class: 'orbit', r: 15 }),
          element('circle', { class: 'tip', r: 6.8 }),
        );
        group.append(dot);
      }
    }
    if (focus) {
      group.append(focus);
    } else if (target) {
      // A manually marked location is not a tracked finger.
      group.append(
        element('circle', {
          class: 'contact',
          cx: target[0],
          cy: target[1],
          r: 24 * markerScale,
        }),
      );
    }
    markers.replaceChildren(group);
  }

  function appendText(parent, entries) {
    const fragment = document.createDocumentFragment();
    let plain = '';
    for (const e of entries) {
      const char = e[version.value];
      const uncertain = version.value === 'guess' && (e.close || char === '·');
      if (e.text === e.guess && !uncertain) {
        plain += char;
      } else {
        const edit = document.createElement('span');
        edit.textContent = char;
        if (uncertain) edit.classList.add('uncertain');
        if (e.text !== e.guess) {
          edit.classList.add('amended');
          edit.title = 'Key guess “' + e.guess + '” · ' + reviewedName + ' “' + e.text + '”';
        }
        fragment.append(plain, edit);
        plain = '';
      }
    }
    fragment.append(plain);
    parent.append(fragment);
  }

  function paragraphs(last) {
    const lines = [[]];
    for (let i = 0; i <= last; i++) {
      const event = events[i];
      if (event.kind === 'return' || event[version.value] === '\n') {
        if (lines.at(-1).length) lines.push([]);
      } else if (event[version.value]) {
        lines.at(-1).push(event);
      }
    }
    return lines;
  }

  function drawWords(last) {
    const lines = paragraphs(last);
    const line = lines.pop();
    const past = document.createElement('span');
    past.className = 'past';
    for (const entries of lines) {
      appendText(past, entries);
      past.append('\n');
    }
    words.classList.toggle('raw', version.value === 'guess');
    words.replaceChildren(past);
    appendText(words, line);
    box.scrollTop = box.scrollHeight;
  }

  let previousFrame = -1;
  let previousKey = -2;
  let previousMode;
  function render(t) {
    const frame = Math.max(0, lastAt(times, t));
    const last = lastAt(eventTimes, t);
    const changed = last !== previousKey || previousMode !== version.value;
    if (frame !== previousFrame || changed) drawFingers(t, frame, last);
    if (changed && hasContent) drawWords(last);
    previousMode = version.value;
    previousFrame = frame;
    previousKey = last;
    document.body.classList.toggle('done', video.ended);
    const end = video.duration || duration;
    const position = Math.min(t, end);
    seek.value = t >= end ? times.length : frame;
    byId('elapsed').style.transform = 'scaleX(' + position / end + ')';
    const label = clock(video.ended ? Math.round(end) : t);
    byId('now').textContent = label;
    seek.setAttribute('aria-valuetext', label + ' of ' + clock(Math.round(end)));
  }

  function togglePlayback() {
    if (video.paused) {
      if (video.ended) seekTo(0);
      video.play().catch(updateTransport);
    } else video.pause();
  }

  const playPath = (byId('playIcon').dataset.start ??= byId('playIcon').getAttribute('d'));
  const mutePath = (byId('soundIcon').dataset.start ??= byId('soundIcon').getAttribute('d'));
  const pausePath =
    'M5 5a2 2 0 0 1 2-2h1a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2zm9 0a2 2 0 0 1 2-2h1a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2z';
  const replayPath =
    'M13 3a9 9 0 1 1-8.8 11h2.6a6.5 6.5 0 1 0 1.7-6.6L12 11H3V2l3.7 3.6A9 9 0 0 1 13 3Z';

  function updateTransport() {
    play.setAttribute('aria-label', video.ended ? 'Replay' : video.paused ? 'Play' : 'Pause');
    byId('playIcon').setAttribute('d', video.ended ? replayPath : video.paused ? playPath : pausePath);
    sound.setAttribute('aria-label', video.muted ? 'Unmute' : 'Mute');
    byId('soundIcon').setAttribute(
      'd',
      video.muted ? mutePath : 'M17 8.5a5 5 0 0 1 0 7M20 5.5a9.5 9.5 0 0 1 0 13',
    );
  }

  function seekTo(t) {
    video.currentTime = t;
    render(t);
  }

  on(play, 'click', togglePlayback);
  on(video, 'click', togglePlayback);
  on(sound, 'click', () => {
    video.muted = !video.muted;
  });
  on(seek, 'input', () => seekTo(times[Number(seek.value)] ?? video.duration));
  on(rate, 'change', () => {
    video.playbackRate = Number(rate.value);
    byId('rateText').textContent = rate.selectedOptions[0].text;
  });
  on(version, 'change', () => {
    byId('versionText').textContent = version.selectedOptions[0].text;
    render(video.currentTime);
  });

  let resume = false;
  on(byId('read'), 'click', () => {
    resume = !video.paused;
    video.pause();
    byId('fullTitle').textContent = version.selectedOptions[0].text;
    const guide = supplied
      ? 'The provided text comes from your input. It does not verify the guesses.'
      : 'Key guesses use visible contacts and may be wrong.';
    const details = canCompare
      ? ' Dotted underlines show differences. A middle dot means the key is unknown.'
      : '';
    byId('explain').textContent = guide + details + ' Select a passage to play it.';
    const list = byId('passages');
    list.replaceChildren();
    for (const entries of paragraphs(events.length - 1)) {
      if (!entries.length) continue;
      const start = entries[0].t;
      const button = document.createElement('button');
      const time = document.createElement('time');
      const phrase = document.createElement('span');
      time.textContent = clock(start);
      appendText(phrase, entries);
      button.append(time, phrase);
      button.addEventListener('click', () => {
        resume = false;
        dialog.close();
        seekTo(Math.max(0, start - 0.18));
        video.play().catch(updateTransport);
      });
      list.append(button);
    }
    dialog.showModal();
  });

  on(dialog, 'close', () => {
    if (resume) video.play().catch(updateTransport);
    resume = false;
  });
  on(dialog, 'click', (event) => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (
      event.clientX < rect.left ||
      event.clientX > rect.right ||
      event.clientY < rect.top ||
      event.clientY > rect.bottom
    )
      dialog.close();
  });

  function metadata() {
    seek.max = times.length;
    byId('total').textContent = clock(Math.round(video.duration || duration));
  }
  function fileError() {
    showProblem('Keep keyboard.mp4 in the assets folder next to this page, then reopen the page.');
  }
  on(video, 'error', fileError);
  if (video.error) fileError();
  metadata();
  on(video, 'loadedmetadata', metadata);
  for (const name of ['play', 'pause', 'ended', 'volumechange']) on(video, name, updateTransport);
  for (const name of ['pause', 'ended', 'seeked', 'loadeddata']) {
    on(video, name, () => render(video.currentTime));
  }
  const observer = new ResizeObserver(() => {
    const displayed = Math.max(1, markers.getBoundingClientRect().width);
    const radius = Math.min(17, Math.max(10, displayed * 0.018));
    markerScale = ((radius / 34) * width) / displayed;
    previousFrame = -1;
    render(video.currentTime);
    box.scrollTop = box.scrollHeight;
  });
  observer.observe(video);
  controller.signal.addEventListener('abort', () => observer.disconnect());

  if (video.requestVideoFrameCallback) {
    function onFrame(_, meta) {
      if (controller.signal.aborted) return;
      if (!video.paused && !video.seeking) render(meta.mediaTime);
      video.requestVideoFrameCallback(onFrame);
    }
    video.requestVideoFrameCallback(onFrame);
  } else {
    function tick() {
      if (controller.signal.aborted || video.paused) return;
      render(video.currentTime);
      requestAnimationFrame(tick);
    }
    on(video, 'playing', tick);
  }
  updateTransport();
  render(video.currentTime);
};

if (!new URLSearchParams(location.search).has('preview')) {
  window.startTypingReplay(window.TYPING_REPLAY);
} else {
  document.getElementById('film').pause();
}
