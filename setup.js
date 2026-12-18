(() => {
  'use strict';
  const get = (id) => document.getElementById(id);
  const video = get('source');
  const board = get('board');
  const seek = get('seek');
  const reference = get('reference');
  const letters = get('key');
  const order = 'qpzm';
  const layout = {};
  ['qwertyuiop', 'asdfghjkl', 'zxcvbnm'].forEach((row, y) => {
    [...row].forEach((key, x) => {
      layout[key] = [x + [0, 0.25, 0.75][y], y];
    });
  });
  let clip, file, controller, handJob;
  let anchors = [],
    keys = [],
    taps = [],
    cursor = 0,
    events = [];

  function show(id) {
    for (const panel of ['welcome', 'loading', 'editor', 'view']) get(panel).hidden = id !== panel;
  }

  function message(element, text) {
    element.hidden = !text;
    element.textContent = text;
  }

  // Solve the planar transform from four measured QWERTY centers.
  function projection(points) {
    const polygon = [points[0], points[1], points[3], points[2]];
    const turns = polygon.map(([x, y], i) => {
      const [u, v] = polygon[(i + 1) % 4],
        [a, b] = polygon[(i + 2) % 4];
      return (u - x) * (b - y) - (v - y) * (a - x);
    });
    if (turns.some((area) => Math.abs(area) < 1 || area * turns[0] <= 0)) return null;
    const equations = [];
    points.forEach(([u, v], i) => {
      const [x, y] = layout[order[i]];
      equations.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]);
    });
    for (let i = 0; i < 8; i++) {
      let best = i;
      for (let k = i + 1; k < 8; k++)
        if (Math.abs(equations[k][i]) > Math.abs(equations[best][i])) best = k;
      [equations[i], equations[best]] = [equations[best], equations[i]];
      const divisor = equations[i][i];
      if (Math.abs(divisor) < 1e-8) return null;
      equations[i] = equations[i].map((n) => n / divisor);
      for (let j = 0; j < 8; j++) {
        if (j === i) continue;
        const multiple = equations[j][i];
        equations[j] = equations[j].map((n, k) => n - multiple * equations[i][k]);
      }
    }
    const [a, b, c, d, e, f, g, h] = equations.map((row) => row[8]);
    return (x, y) => [
      (a * x + b * y + c) / (g * x + h * y + 1),
      (d * x + e * y + f) / (g * x + h * y + 1),
    ];
  }

  function keyMap() {
    if (anchors.length !== 4) return [];
    const project = projection(anchors);
    if (!project) return [];
    const result = [];
    for (const [key, [x, y]] of Object.entries(layout)) {
      const [u, v] = project(x, y);
      const [nx, ny] = project(x + 0.5, y);
      const width = 2 * Math.hypot(nx - u, ny - v);
      if (!(u >= 0 && v >= 0 && u < clip.width && v < clip.height && width > 1)) return [];
      const samples = [];
      for (let row = -2; row <= 2; row++)
        for (let col = -2; col <= 2; col++) {
          const [px, py] = project(x + col * 0.16, y + row * 0.16);
          if (clip.activity?.width) {
            const sx = Math.floor((px * clip.activity.width) / clip.width);
            const sy = Math.floor((py * clip.activity.height) / clip.height);
            if (sx >= 0 && sx < clip.activity.width && sy >= 0 && sy < clip.activity.height) {
              samples.push(sy * clip.activity.width + sx);
            }
          }
        }
      result.push({ key, target: [u, v, width], samples });
    }
    return result;
  }

  function frameAt(t) {
    let lo = 0,
      hi = clip.times.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (clip.times[mid] <= t) lo = mid + 1;
      else hi = mid;
    }
    return Math.max(0, lo - 1);
  }

  // Timing comes from the sound. Only visible motion and optional local
  // fingertip estimates vote on a letter. Leave unsupported taps unknown.
  function estimate(tap) {
    tap.guess = '·';
    tap.rawTarget = null;
    tap.close = true;
    if (!keys.length) return;
    const encoded = clip.activity?.samples?.[tap.sample];
    const changes = encoded ? atob(encoded) : '';
    const frame = frameAt(tap.t + 0.035);
    const tips = clip.tips[frame] || [];
    const scores = keys
      .map((item) => {
        const [x, y, w] = item.target;
        let motion = 0,
          position = 0;
        if (changes && item.samples.length) {
          for (const i of item.samples) motion += changes.charCodeAt(i);
          motion = Math.min(1, motion / (65 * item.samples.length));
        }
        for (const [u, v] of tips) {
          position = Math.max(position, Math.exp(-((u - x) ** 2 + (v - y) ** 2) / (0.4 * w * w)));
        }
        return { item, score: motion * (0.75 + 0.25 * position) + 0.55 * position };
      })
      .sort((a, b) => b.score - a.score);
    const [top, second] = scores;
    if (top.score < 0.105 || top.score - second.score < 0.008) return;
    tap.guess = top.item.key;
    tap.rawTarget = top.item.target;
    tap.close = top.score - second.score < 0.11;
  }

  function drawBoard() {
    const ns = 'http://www.w3.org/2000/svg';
    const radius = clip.width / 58;
    const group = document.createDocumentFragment();
    function marker(x, y, label, active, r) {
      const dot = document.createElementNS(ns, 'circle');
      dot.setAttribute('cx', x);
      dot.setAttribute('cy', y);
      dot.setAttribute('r', r);
      dot.setAttribute('fill', active ? '#007aff' : '#202027aa');
      dot.setAttribute('stroke', 'white');
      dot.setAttribute('stroke-width', Math.max(0.65, r * 0.1));
      const text = document.createElementNS(ns, 'text');
      text.setAttribute('x', x);
      text.setAttribute('y', y + r * 0.36);
      text.setAttribute('font-size', r * 1.12);
      text.setAttribute('font-weight', '600');
      text.setAttribute('fill', 'white');
      text.setAttribute('text-anchor', 'middle');
      text.textContent = label.toUpperCase();
      group.append(dot, text);
    }
    const selected = taps[cursor];
    if (keys.length) {
      for (const {
        key,
        target: [x, y, w],
      } of keys) {
        const active = key === (selected?.edit || selected?.guess)?.toLowerCase();
        marker(x, y, key, active, Math.min(radius * (active ? 1.4 : 1), w * 0.31));
      }
    } else {
      anchors.forEach(([x, y], i) => marker(x, y, order[i], true, radius * 1.15));
    }
    board.replaceChildren(group);
    [...get('steps').children].forEach((el, i) => {
      el.classList.toggle('active', i === anchors.length);
      el.classList.toggle('set', i < anchors.length);
    });
    board.style.cursor = keys.length ? 'pointer' : 'crosshair';
    get('instruction').textContent = keys.length
      ? 'Check that each dot sits on its letter. Select a dot to correct the current tap.'
      : 'Pause on a clear frame. Select the center of each letter in order.';
    message(
      get('map-error'),
      anchors.length === 4 && !keys.length
        ? 'The letters do not form a keyboard. Reset and mark Q, P, Z and M in that order.'
        : '',
    );
  }

  function buildEvents() {
    const input = Array.from(reference.value);
    const guided = input.length > 0;
    const total = guided ? input.length : taps.length;
    // A supplied passage is an alignment aid, never evidence for a guess.
    const output = [];
    for (let i = 0; i < total; i++) {
      const ratio = total > 1 ? i / (total - 1) : 0;
      const pos = ratio * Math.max(0, taps.length - 1);
      const index = Math.round(pos);
      const tap = taps[index];
      let t;
      if (!tap || (taps.length === 1 && total > 1)) t = (clip.duration * (i + 0.5)) / total;
      else if (!guided || total === taps.length) t = tap.t;
      else {
        const left = taps[Math.floor(pos)].t;
        t = left + (taps[Math.ceil(pos)].t - left) * (pos - Math.floor(pos));
      }
      const sameCount = !guided || total === taps.length;
      const guess = sameCount ? tap.guess : '·';
      const text = guided ? input[i] : tap.edit || guess;
      const target = keys.find((k) => k.key === text.toLowerCase())?.target || null;
      output.push({
        t,
        kind: text === '\n' ? 'return' : text === ' ' ? 'space' : 'key',
        text,
        guess,
        target,
        rawTarget: sameCount ? tap.rawTarget : null,
        close: !sameCount || tap.close,
      });
    }
    return output;
  }

  function update() {
    events = buildEvents();
    const text = events.map((e) => e.text).join('');
    const supplied = !!reference.value;
    const usable = /[^\s·]/u.test(text);
    const tap = taps[cursor];
    get('count').textContent = tap ? cursor + 1 + ' of ' + taps.length : 'No taps';
    get('result-label').textContent = supplied ? 'Provided text' : 'Estimated text';
    const result = get('result');
    if (supplied || !usable) {
      result.textContent = usable ? text : '';
    } else {
      const group = document.createDocumentFragment();
      for (const [i, event] of events.entries()) {
        const btn = document.createElement('button');
        btn.textContent = event.text;
        const label =
          event.text === ' '
            ? 'Space'
            : event.text === '\n'
              ? 'Return'
              : event.text === '·'
                ? 'Unknown'
                : event.text;
        btn.title = label + ' at ' + event.t.toFixed(2) + 's';
        btn.setAttribute('aria-label', btn.title);
        btn.classList.toggle('chosen', i === cursor);
        btn.classList.toggle('soft', event.close);
        btn.classList.toggle('changed', event.text !== event.guess);
        btn.onclick = () => selectTap(i);
        group.append(btn);
      }
      result.replaceChildren(group);
      const picked = result.children[cursor];
      if (picked) {
        const box = result.getBoundingClientRect(),
          spot = picked.getBoundingClientRect();
        if (spot.top < box.top) result.scrollTop += spot.top - box.top;
        if (spot.bottom > box.bottom) result.scrollTop += spot.bottom - box.bottom;
      }
    }
    const key = tap?.edit || tap?.guess || '';
    letters.value = key === '·' ? '' : key === ' ' ? '␣' : key === '\n' ? '↵' : key;
    letters.disabled = !tap || supplied;
    get('prev').disabled = cursor <= 0;
    get('next').disabled = cursor >= taps.length - 1;
    get('space').disabled = get('enter').disabled = !tap || supplied;
    get('remove').disabled = !tap;
    get('preview').disabled = !usable;
    get('save').disabled = !usable;
    const hint = supplied
      ? events.length === taps.length
        ? 'One character per tap.'
        : 'Different counts. Character timing is approximate.'
      : !taps.length
        ? 'No clear clicks found. Add taps or use your own text.'
        : !keys.length
          ? 'Mark Q, P, Z and M to estimate letters, or provide your own text.'
          : 'Select a letter to check its frame. A dot marks an unclear tap.';
    get('hint').textContent = hint;
    drawBoard();
  }

  function seekTo(t) {
    const time = Math.min(Math.max(t, 0), clip.duration);
    video.pause();
    video.currentTime = time;
    seek.value = time;
    clock();
  }
  function clock() {
    const t = video.currentTime;
    seek.value = t;
    get('clock').textContent = Math.floor(t / 60) + ':' + (t % 60).toFixed(2).padStart(5, '0');
  }
  function selectTap(i) {
    if (!taps[i]) return;
    cursor = i;
    seekTo(taps[i].t);
    update();
  }
  function amend(key) {
    if (!taps[cursor] || reference.value) return;
    taps[cursor].edit = key;
    update();
  }
  function calibrate() {
    keys = keyMap();
    taps.forEach(estimate);
    update();
  }

  function mount(data) {
    clip = data;
    anchors = [];
    keys = [];
    taps = clip.taps.map((t, sample) => ({ t, sample, guess: '·', rawTarget: null, close: true }));
    cursor = 0;
    reference.value = clip.reference || '';
    get('input-panel').open = !!reference.value;
    get('again').hidden = !!startingClip;
    get('hand-panel').hidden = !!startingClip || typeof window.trackPracticeHands !== 'function';
    get('hands').disabled = false;
    message(get('hand-status'), '');
    board.setAttribute('viewBox', '0 0 ' + clip.width + ' ' + clip.height);
    document.documentElement.style.setProperty('--ratio', clip.width / clip.height);
    seek.max = clip.duration;
    message(get('save-error'), '');
    if (file) video.src = URL.createObjectURL(file);
    show('editor');
    update();
  }
  board.addEventListener('click', (e) => {
    const rect = board.getBoundingClientRect();
    const x = ((e.clientX - rect.left) * clip.width) / rect.width;
    const y = ((e.clientY - rect.top) * clip.height) / rect.height;
    video.pause();
    if (keys.length) {
      const point = keys.find((k) => Math.hypot(x - k.target[0], y - k.target[1]) < k.target[2] * 0.4);
      if (point) amend(point.key);
    } else if (anchors.length < 4) {
      anchors.push([x, y]);
      calibrate();
      if (keys.length && taps.length) selectTap(cursor);
    }
  });
  get('reset').onclick = () => {
    anchors = [];
    calibrate();
  };
  get('play').onclick = () => {
    if (video.paused)
      video
        .play()
        .catch(() =>
          message(get('save-error'), 'This browser cannot play this video. Try an H.264 MP4.'),
        );
    else video.pause();
  };
  video.onplay = () => (get('play').textContent = 'Pause');
  video.onpause = () => (get('play').textContent = 'Play');
  video.ontimeupdate = clock;
  seek.oninput = () => {
    seekTo(Number(seek.value));
    if (taps.length) {
      cursor = taps.reduce(
        (best, tap, i) =>
          Math.abs(tap.t - video.currentTime) < Math.abs(taps[best].t - video.currentTime) ? i : best,
        0,
      );
      update();
    }
  };
  get('prev').onclick = () => selectTap(cursor - 1);
  get('next').onclick = () => selectTap(cursor + 1);
  get('add').onclick = () => {
    video.pause();
    const t = video.currentTime;
    let i = taps.findIndex((tap) => Math.abs(tap.t - t) < 0.012);
    if (i < 0) {
      const tap = { t };
      estimate(tap);
      taps.push(tap);
      taps.sort((a, b) => a.t - b.t);
      i = taps.indexOf(tap);
    }
    selectTap(i);
    if (!reference.value) letters.focus();
  };
  get('remove').onclick = () => {
    taps.splice(cursor, 1);
    cursor = Math.max(0, Math.min(cursor, taps.length - 1));
    if (taps.length) selectTap(cursor);
    else update();
  };
  letters.onfocus = () => letters.select();
  letters.oninput = () => amend(Array.from(letters.value).at(-1) || '');
  get('space').onclick = () => amend(' ');
  get('enter').onclick = () => amend('\n');
  reference.oninput = update;

  function playerHTML(url) {
    const { width, height, duration, times, tips } = clip;
    const data = JSON.stringify({
      width,
      height,
      duration,
      times,
      tips,
      events,
      supplied: !!reference.value,
    }).replaceAll('<', '\\u003c');
    return playerTemplate
      .replace('assets/keyboard.mp4', () => url)
      .replace('__REPLAY_DATA__', () => data);
  }
  get('preview').onclick = () => {
    video.pause();
    show('view');
    get('player').srcdoc = playerHTML(video.src);
  };
  get('back').onclick = () => {
    get('player').removeAttribute('srcdoc');
    show('editor');
  };
  get('save').onclick = async () => {
    const btn = get('save');
    btn.disabled = true;
    try {
      const url = file
        ? await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = () => resolve(reader.result);
            reader.onerror = reject;
            reader.readAsDataURL(file);
          })
        : video.src;
      const link = document.createElement('a');
      link.download = 'typing-replay.html';
      const blob = new Blob([playerHTML(url)], { type: 'text/html;charset=utf-8' });
      link.href = URL.createObjectURL(blob);
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    } catch {
      message(get('save-error'), 'Could not save the replay. Try a shorter clip.');
    } finally {
      btn.disabled = false;
    }
  };
  async function load(newFile) {
    if (!newFile) return;
    const job = new AbortController();
    controller = job;
    message(get('load-error'), '');
    show('loading');
    get('progress').value = 0;
    try {
      const data = await window.preparePracticeVideo(newFile, {
        signal: job.signal,
        onProgress: (v) => (get('progress').value = v),
      });
      if (!job.signal.aborted) {
        file = newFile;
        mount(data);
      }
    } catch (err) {
      if (job.signal.aborted) return;
      show('welcome');
      message(
        get('load-error'),
        'Could not read this video. Try a short H.264 MP4 or use the local converter.',
      );
    }
  }
  get('cancel').onclick = () => {
    controller?.abort();
    show('welcome');
  };
  get('again').onclick = () => {
    video.pause();
    handJob?.abort();
    controller?.abort();
    if (file) URL.revokeObjectURL(video.src);
    video.removeAttribute('src');
    video.load();
    file = clip = null;
    get('pick').value = '';
    show('welcome');
  };
  get('choose').onclick = () => get('pick').click();
  get('pick').onchange = (e) => load(e.target.files[0]);
  const welcome = get('welcome');
  welcome.ondragover = (e) => {
    e.preventDefault();
    welcome.classList.add('drag');
  };
  welcome.ondragleave = () => welcome.classList.remove('drag');
  welcome.ondrop = (e) => {
    e.preventDefault();
    welcome.classList.remove('drag');
    load(e.dataTransfer.files[0]);
  };
  get('hands').onclick = async () => {
    const run = new AbortController();
    handJob = run;
    video.pause();
    const progress = get('hand-progress');
    get('hands').disabled = true;
    progress.value = 0;
    progress.hidden = false;
    message(get('hand-status'), 'Tracking the visible fingers…');
    try {
      const found = await window.trackPracticeHands(file, clip, {
        signal: run.signal,
        onProgress: (v) => (progress.value = v),
      });
      if (run.signal.aborted) return;
      if (found.tips.some((points) => points.length)) {
        clip.tips = found.tips;
        clip.times = found.times;
        calibrate();
        message(get('hand-status'), 'Fingertip markers are ready. Open Preview to check them.');
      } else {
        message(get('hand-status'), 'No clear hands found. The video and tap review still work.');
      }
    } catch {
      if (!run.signal.aborted)
        message(
          get('hand-status'),
          'Tracking could not start. Check the connection or use the local model option.',
        );
    } finally {
      progress.hidden = true;
      get('hands').disabled = false;
    }
  };
  if (startingClip) mount(startingClip);
  else show('welcome');
})();
