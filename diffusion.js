// Frame 0 is Gaussian noise. Frames 1–100 come from LitDiffusionModel.sample.
// The coordinate layout is documented in tools/export_samples.py.
const points = 2048;
const steps = 100;
const scale = 4096;
const viewer = document.querySelector('.viewer');
const canvas = viewer.querySelector('#samples');
const context = canvas.getContext('2d');
const timeline = viewer.querySelector('#step');
const frameText = viewer.querySelector('#frame');
const play = viewer.querySelector('#play');
const turn = viewer.querySelector('#turn');
const tabs = viewer.querySelectorAll('[data-model]');
const message = viewer.querySelector('#viewer-status');
const cover = viewer.querySelector('#sample-cover');
const labels = viewer.querySelector('.comparison-labels');
const stride = points * 3;
const data = new Map();
const descriptions = { helix: 'Helix', sine: 'Sine surface', both: 'Helix on the left and sine surface on the right' };

// Orthographic views. Each tuple gives azimuth, elevation and roll in degrees.
const views = {
  helix: [[225, 26, -28], [0, -25, 0], [0, 90, 0], [0, 0, 85]],
  sine: [[38, 22, 0], [0, 0, 90], [0, 90, 0], [90, 25, 0]],
  both: [[35, 21, 0], [120, 14, 55], [0, 90, 0], [90, 25, 0]],
};
const palette = Array.from({ length: 32 }, (_, i) =>
  'hsla(' + (195 + i * 4.2) + ', 100%, 70%, 0.79)');
let model = 'helix';
let samples;
let extents;
let view = 0;
let animation = 0;
let frame = steps;
let yaw = 0;
let busy = false;
let sequence = 0;
let onScreen = false;

// The sampler never sorts rows. The same zero-based row in each recording
// therefore follows one of the identical starting points through the run.
const follow = document.getElementById('follow');
const followLabel = follow.querySelector('span');
const tracking = viewer.querySelector('#tracking');
const number = viewer.querySelector('#dot-index');
const clearDot = viewer.querySelector('#clear-dot');
const apart = viewer.querySelector('#apart');
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
const projected = new Float32Array(2 * points * 2);
let selected = null;
let traceBound = 0;

function distance(t) {
  const i = t * stride + selected * 3;
  const [a, b] = samples;
  return Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2]) / scale;
}

function syncTracking(row) {
  selected = row;
  tracking.hidden = row === null;
  followLabel.textContent = row === null ? 'Follow a dot' : 'Another dot';
  if (row !== null) number.value = row + 1;
}

function frameStart(trajectory, t) {
  return trajectory.length === stride ? 0 : t * stride;
}

// Enclose every point at every viewing angle. Limit the change in zoom between
// neighboring frames so that individual outliers can't jerk the camera around.
function cameraBounds(trajectory) {
  const limits = new Float64Array(steps + 1);
  const first = trajectory.length === stride ? steps : 0;
  for (let t = first; t <= steps; t++) {
    let r2 = 0;
    const start = frameStart(trajectory, t);
    for (let i = start; i < start + stride; i += 3) {
      r2 = Math.max(r2, trajectory[i] ** 2 + trajectory[i + 1] ** 2 + trajectory[i + 2] ** 2);
    }
    limits[t] = Math.sqrt(r2) / scale;
  }
  for (let t = 1; t <= steps; t++) limits[t] = Math.max(limits[t], limits[t - 1] * .987);
  for (let t = steps - 1; t >= 0; t--) limits[t] = Math.max(limits[t], limits[t + 1] * .987);
  return limits;
}

function render() {
  if (!samples) return;
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(width * ratio) || canvas.height !== Math.round(height * ratio)) {
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
  }
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  const [azimuth, elevation, roll] = views[model][view].map(deg => deg * Math.PI / 180);
  const ca = Math.cos(azimuth + yaw), sa = Math.sin(azimuth + yaw);
  const ce = Math.cos(elevation), se = Math.sin(elevation);
  const cr = Math.cos(roll), sr = Math.sin(roll);

  // Both panels use the same rotation and scale, including at the initial frame.
  const panelWidth = width / samples.length;
  // Freeze zoom for a trace so all previous positions stay on the plot.
  const tracing = selected !== null;
  const fit = tracing ? (Math.min(panelWidth, height) / 2 - 9) / traceBound
                      : .48 * Math.min(panelWidth, height) / extents[frame];
  const radius = Math.max(.72, Math.min(1.88, panelWidth / 242));
  function project(trajectory, i, centre) {
    const x = trajectory[i] / scale, y = trajectory[i + 1] / scale, z = trajectory[i + 2] / scale;
    const horizontal = ca * x - sa * y;
    const vertical = ce * z - se * (sa * x + ca * y);
    return [centre + (cr * horizontal + sr * vertical) * fit,
            height / 2 - (cr * vertical - sr * horizontal) * fit];
  }

  samples.forEach((trajectory, panel) => {
    const start = frameStart(trajectory, frame);
    const bins = palette.map(() => new Path2D());
    const centre = (panel + .5) * panelWidth;
    for (let i = start; i < start + points * 3; i += 3) {
      const [u, v] = project(trajectory, i, centre);
      const index = 2 * (panel * points + (i - start) / 3);
      projected[index] = u;
      projected[index + 1] = v;
      const z = trajectory[i + 2] / scale;
      const bin = Math.max(0, Math.min(31, Math.floor(16 + z * 8)));
      const path = bins[bin];
      path.moveTo(u + radius, v);
      path.arc(u, v, radius, 0, 2 * Math.PI);
    }
    context.save();
    context.globalCompositeOperation = 'lighter';
    context.globalAlpha = tracing ? .50 : 1;
    bins.forEach((path, i) => {
      context.fillStyle = palette[i];
      context.fill(path);
    });
    context.restore();
    if (!tracing) return;

    const [startU, startV] = project(trajectory, selected * 3, centre);
    let u = startU, v = startV;
    context.save();
    context.lineCap = 'round';
    context.lineJoin = 'round';
    context.beginPath();
    context.moveTo(u, v);
    for (let t = 1; t <= frame; t++) {
      [u, v] = project(trajectory, t * stride + selected * 3, centre);
      context.lineTo(u, v);
    }
    context.strokeStyle = '#0d0c1fda';
    context.lineWidth = 4;
    context.stroke();
    context.strokeStyle = '#ffd894';
    context.lineWidth = 1.65;
    context.stroke();
    const ring = panelWidth < 212 ? 5.4 : 7.5;
    context.beginPath();
    context.arc(u, v, ring, 0, 2 * Math.PI);
    context.fillStyle = '#14111c';
    context.fill();
    context.strokeStyle = '#fff0c4';
    context.lineWidth = 1.5;
    context.stroke();
    context.beginPath();
    context.arc(u, v, ring * .48, 0, 2 * Math.PI);
    context.fillStyle = '#ffce6a';
    context.fill();
    context.restore();
  });
}

function setFrame(next) {
  frame = next;
  timeline.value = next;
  timeline.style.setProperty('--progress', next + '%');
  frameText.textContent = next;
  const extra = selected === null ? '' : model === 'both'
    ? distance(frame).toFixed(3) + ' units apart' : 'of 2,048';
  apart.textContent = extra;
  timeline.setAttribute('aria-valuetext', next + ' of ' + steps + ' denoising steps' +
    (selected === null ? '' : ', dot ' + (selected + 1) + ', ' + extra));
  canvas.setAttribute('aria-label', descriptions[model] +
    (selected !== null ? ', dot ' + (selected + 1) + ', ' + extra : '') +
    ', step ' + next + ' of 100, view ' + (view + 1) + ' of 4' +
    (yaw ? ', rotated ' + Math.round(yaw * 180 / Math.PI) + ' degrees' : ''));
  if (!animation) play.setAttribute('aria-label', next === steps ? 'Replay denoising' : 'Play denoising');
  render();
}

function pause() {
  cancelAnimationFrame(animation);
  animation = 0;
  play.classList.remove('playing');
  play.setAttribute('aria-label', frame === steps ? 'Replay denoising' : 'Play denoising');
}

function startPlayback() {
  if (document.hidden) return;
  // A link inside a note may scroll the viewer back on screen a frame before
  // IntersectionObserver reports the change.
  if (!onScreen) {
    const rect = viewer.getBoundingClientRect();
    if (rect.bottom <= 0 || rect.top >= innerHeight) return;
  }
  if (frame === steps) setFrame(0);
  const start = performance.now() - frame * 60;
  const tick = now => {
    const next = Math.min(steps, Math.max(frame, Math.floor((now - start) / 60)));
    if (frame !== next) setFrame(next);
    if (frame < steps) animation = requestAnimationFrame(tick);
    else pause();
  };
  play.setAttribute('aria-label', 'Pause denoising');
  play.classList.add('playing');
  animation = requestAnimationFrame(tick);
}

play.addEventListener('click', () => {
  if (animation) return pause();
  if (busy) return;
  if (samples.every(run => run.length > stride)) startPlayback();
  else selectModel(model, frame, true);
});

timeline.addEventListener('input', () => {
  pause();
  const next = timeline.valueAsNumber;
  if (busy || samples.some(run => run.length === stride)) {
    timeline.style.setProperty('--progress', next + '%');
    timeline.setAttribute('aria-valuetext', next + ' of 100, loading');
    selectModel(model, next);
  } else {
    setFrame(next);
  }
});

turn.addEventListener('click', () => {
  if (busy) return;
  view = (view + 1) % views[model].length;
  yaw = 0;
  setFrame(frame);
});

// Horizontal dragging turns the points about their vertical axis. Keep native
// vertical scrolling and pinch zoom. The Rotate button also works by keyboard.
function inspect(row, replay) {
  if (busy || !Number.isInteger(row) || row < 0 || row >= points) return;
  const auto = replay && !reduceMotion.matches;
  const target = replay ? (auto ? 0 : steps) : frame;
  const rect = viewer.getBoundingClientRect();
  if (rect.top < 0 || rect.bottom + 48 > innerHeight) {
    viewer.scrollIntoView({ block: 'center', behavior: 'instant' });
  }
  selectModel('both', target, auto, row);
}

follow.addEventListener('click', () => {
  // The first example has the same number as the two runs' random seed.
  const row = selected === null ? 1617 : (selected + 1 + Math.floor(Math.random() * (points - 1))) % points;
  inspect(row, true);
});
number.addEventListener('focus', () => { pause(); number.select(); });
function chooseNumber() {
  if (selected === null) return;
  const id = number.valueAsNumber;
  if (busy || !Number.isInteger(id) || id < 1 || id > points) {
    number.value = selected + 1;
    return;
  }
  syncTracking(id - 1);
  setFrame(frame);
}
number.addEventListener('change', chooseNumber);
number.addEventListener('keydown', event => {
  if (event.key === 'Enter') chooseNumber();
  if (event.key === 'Escape') number.value = selected + 1;
});
clearDot.addEventListener('click', () => {
  if (busy) return;
  pause();
  syncTracking(null);
  setFrame(frame);
  play.focus({ preventScroll: true });
});

function pointAt(event) {
  const box = canvas.getBoundingClientRect();
  const x = event.clientX - box.x, y = event.clientY - box.y;
  const panel = model === 'both' && x >= box.width / 2 ? 1 : 0;
  let best = event.pointerType === 'touch' ? 24 ** 2 : 15 ** 2;
  let row = null;
  for (let i = 0; i < points; i++) {
    const j = 2 * (panel * points + i);
    const d = (x - projected[j]) ** 2 + (y - projected[j + 1]) ** 2;
    if (d < best) {
      best = d;
      row = i;
    }
  }
  return row;
}
let drag;
canvas.addEventListener('pointerdown', event => {
  if (busy || !event.isPrimary || event.button !== 0) return;
  canvas.setPointerCapture(event.pointerId);
  drag = { id: event.pointerId, x: event.clientX, y: event.clientY, initial: yaw, moved: false };
});
canvas.addEventListener('pointermove', event => {
  if (!drag || event.pointerId !== drag.id) return;
  if (!drag.moved && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) return;
  drag.moved = true;
  yaw = (drag.initial + (event.clientX - drag.x) * Math.PI * 2 / canvas.clientWidth) % (2 * Math.PI);
  render();
});
canvas.addEventListener('pointerup', event => {
  if (!drag || event.pointerId !== drag.id || drag.moved) return;
  drag = null;
  const row = pointAt(event);
  if (row !== null) inspect(row, false);
});
canvas.addEventListener('lostpointercapture', event => {
  if (drag && event.pointerId === drag.id) {
    drag = null;
    setFrame(frame);
  }
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden) pause();
});

async function loadSamples(name) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  try {
    const response = await fetch('assets/' + name + '.bin', { signal: controller.signal });
    if (!response.ok) throw new Error('Sample data unavailable');
    const buffer = await response.arrayBuffer();
    const count = name.endsWith('-end') ? 1 : steps + 1;
    if (buffer.byteLength !== count * stride * 2) throw new Error('Incomplete samples');
    return new Int16Array(buffer);
  } finally {
    clearTimeout(timeout);
  }
}

// Store in-flight loads too. A scrub while a request is pending only changes
// the requested step. It never starts another download of the same run.
function recording(name, finalOnly) {
  const key = finalOnly && !data.has(name) ? name + '-end' : name;
  if (!data.has(key)) {
    data.set(key, loadSamples(key).catch(error => {
      data.delete(key);
      throw error;
    }));
  }
  return data.get(key);
}

async function selectModel(name, next = frame, autoplay = false, row = selected) {
  const ticket = ++sequence;
  pause();
  const restoreFocus = message.contains(document.activeElement);
  busy = true;
  viewer.setAttribute('aria-busy', 'true');
  message.textContent = 'Loading samples…';
  follow.setAttribute('aria-disabled', 'true');
  clearDot.setAttribute('aria-disabled', 'true');
  play.setAttribute('aria-disabled', 'true');
  turn.setAttribute('aria-disabled', 'true');
  tabs.forEach(tab => tab.setAttribute('aria-disabled', 'true'));
  try {
    const names = name === 'both' ? ['helix', 'sine'] : [name];
    const runs = await Promise.all(names.map(key => recording(key, row === null && next === steps && !autoplay)));
    if (ticket !== sequence) return;
    samples = runs;
    extents = cameraBounds(samples[0]);
    if (samples.length > 1) {
      const other = cameraBounds(samples[1]);
      for (let i = 0; i <= steps; i++) extents[i] = Math.max(extents[i], other[i]);
    }
    traceBound = Math.max(...extents);
    syncTracking(row);
    follow.hidden = false;
    if (model !== name) {
      view = 0;
      yaw = 0;
    }
    model = name;
    if (model === 'both') {
      apart.href = '#one-dot';
      apart.title = 'How the 3D distance is measured';
    } else {
      apart.removeAttribute('href');
      apart.removeAttribute('title');
    }
    labels.hidden = name !== 'both';
    tabs.forEach(tab => tab.setAttribute('aria-pressed', String(tab.dataset.model === name)));
    viewer.classList.remove('waiting');
    cover.hidden = true;
    canvas.hidden = false;
    viewer.querySelector('.transport').hidden = false;
    viewer.querySelector('.view-options').hidden = false;
    message.textContent = '';
    setFrame(next);
    if (autoplay) startPlayback();
    if (restoreFocus && document.activeElement === document.body) play.focus({ preventScroll: true });
  } catch {
    if (ticket !== sequence) return;
    if (samples) setFrame(frame);
    message.textContent = 'Could not load these samples. ';
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.textContent = 'Retry';
    retry.addEventListener('click', () => selectModel(name, next, autoplay, row));
    message.append(retry);
    if (restoreFocus && document.activeElement === document.body) retry.focus({ preventScroll: true });
  } finally {
    if (ticket === sequence) {
      busy = false;
      [play, turn, follow, clearDot, ...tabs].forEach(control => control.removeAttribute('aria-disabled'));
      viewer.removeAttribute('aria-busy');
    }
  }
}

tabs.forEach(tab => tab.addEventListener('click', () => {
  if (!busy && tab.dataset.model !== model) selectModel(tab.dataset.model);
}));

if (context && 'ResizeObserver' in window && 'IntersectionObserver' in window && 'AbortController' in window) {
  viewer.classList.add('waiting');
  new ResizeObserver(render).observe(canvas);
  window.addEventListener('resize', render);
  const params = new URLSearchParams(location.search);
  const target = Number(params.get('dot'));
  const initialRow = Number.isInteger(target) && target >= 1 && target <= points ? target - 1 : null;
  const compare = initialRow !== null || params.get('view') === 'compare';
  const showInitial = () => selectModel(initialModel, steps, false, initialRow);
  apart.addEventListener('click', () => {
    if (model === 'both') document.getElementById('one-dot').open = true;
  });
  document.querySelectorAll('[data-follow]').forEach(link => {
    link.hidden = false;
    link.addEventListener('click', event => {
      if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      if (!samples && navigator.connection?.saveData) return;
      event.preventDefault();
      started = true;
      viewer.scrollIntoView({ block: 'center', behavior: 'instant' });
      viewer.tabIndex = -1;
      viewer.focus({ preventScroll: true });
      inspect(Number(link.dataset.follow) - 1, true);
    });
  });
  const initialModel = compare ? 'both' : 'helix';
  let started = false;
  const observer = new IntersectionObserver(([entry]) => {
    onScreen = entry.isIntersecting;
    if (!onScreen) pause();
    else if (!started) {
      started = true;
      if (navigator.connection?.saveData) {
        const load = document.createElement('button');
        load.type = 'button';
        load.textContent = initialRow !== null ? 'Load both recordings (2.4 MiB)' : compare ? 'Load both shapes (24 KiB)' : 'Load shape (12 KiB)';
        load.addEventListener('click', showInitial);
        message.append(load);
      } else {
        showInitial();
      }
    }
  });
  observer.observe(viewer);
}
