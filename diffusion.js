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
const hint = document.querySelector('#compare-hint');
const data = new Map();
const descriptions = { helix: 'Helix', sine: 'Sine surface', both: 'Helix on the left and sine surface on the right' };

// Orthographic views. Each tuple gives azimuth, elevation and roll in degrees.
const views = {
  helix: [[0, -25, 0], [120, 14, 55], [0, 90, 0], [0, 0, 85]],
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

// Enclose every point at every viewing angle. Limit the change in zoom between
// neighboring frames so that individual outliers can't jerk the camera around.
function cameraBounds(trajectory) {
  const limits = new Float64Array(steps + 1);
  for (let t = 0; t <= steps; t++) {
    let r2 = 0;
    for (let i = t * points * 3; i < (t + 1) * points * 3; i += 3) {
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
  const ca = Math.cos(azimuth), sa = Math.sin(azimuth);
  const ce = Math.cos(elevation), se = Math.sin(elevation);
  const cr = Math.cos(roll), sr = Math.sin(roll);

  // Both panels use the same rotation and scale, including at the initial frame.
  const panelWidth = width / samples.length;
  const fit = .48 * Math.min(panelWidth, height) / extents[frame];
  const radius = Math.max(.74, Math.min(1.55, panelWidth / 245));
  const start = frame * points * 3;
  context.globalCompositeOperation = 'lighter';
  samples.forEach((trajectory, panel) => {
    const bins = palette.map(() => new Path2D());
    const centre = (panel + .5) * panelWidth;
    for (let i = start; i < start + points * 3; i += 3) {
      const x = trajectory[i] / scale;
      const y = trajectory[i + 1] / scale;
      const z = trajectory[i + 2] / scale;
      const horizontal = ca * x - sa * y;
      const vertical = ce * z - se * (sa * x + ca * y);
      const u = centre + (cr * horizontal + sr * vertical) * fit;
      const v = height / 2 - (cr * vertical - sr * horizontal) * fit;
      const bin = Math.max(0, Math.min(31, Math.floor(16 + z * 8)));
      const path = bins[bin];
      path.moveTo(u + radius, v);
      path.arc(u, v, radius, 0, 2 * Math.PI);
    }
    bins.forEach((path, i) => {
      context.fillStyle = palette[i];
      context.fill(path);
    });
  });
}

function setFrame(next) {
  frame = next;
  timeline.value = next;
  timeline.style.setProperty('--progress', next + '%');
  timeline.setAttribute('aria-valuetext', next + ' of ' + steps + ' denoising steps');
  frameText.textContent = next;
  canvas.setAttribute('aria-label', descriptions[model] +
    ', step ' + next + ' of 100, view ' + (view + 1) + ' of 4');
  if (!animation) play.setAttribute('aria-label', next === steps ? 'Replay denoising' : 'Play denoising');
  render();
}

function pause() {
  cancelAnimationFrame(animation);
  animation = 0;
  play.classList.remove('playing');
  play.setAttribute('aria-label', frame === steps ? 'Replay denoising' : 'Play denoising');
}

play.addEventListener('click', () => {
  if (animation) return pause();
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
});

timeline.addEventListener('input', () => {
  pause();
  setFrame(timeline.valueAsNumber);
});
turn.addEventListener('click', () => {
  view = (view + 1) % views[model].length;
  setFrame(frame);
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
    if (buffer.byteLength !== (steps + 1) * points * 3 * 2) throw new Error('Incomplete samples');
    return new Int16Array(buffer);
  } finally {
    clearTimeout(timeout);
  }
}

async function selectModel(name) {
  if (viewer.hasAttribute('aria-busy')) return;
  pause();
  // Loading replaces the opt-in or retry button. Keep keyboard users in the
  // viewer unless they move elsewhere while waiting for the request.
  const restoreFocus = message.contains(document.activeElement);
  viewer.setAttribute('aria-busy', 'true');
  message.textContent = 'Loading samples…';
  tabs.forEach(tab => tab.setAttribute('aria-disabled', 'true'));
  try {
    const names = name === 'both' ? ['helix', 'sine'] : [name];
    for (const key of names) {
      if (!data.has(key)) data.set(key, await loadSamples(key));
    }
    pause();
    samples = names.map(key => data.get(key));
    extents = cameraBounds(samples[0]);
    if (samples.length > 1) {
      const other = cameraBounds(samples[1]);
      for (let i = 0; i <= steps; i++) extents[i] = Math.max(extents[i], other[i]);
    }
    model = name;
    labels.hidden = name !== 'both';
    hint.hidden = false;
    view = 0;
    tabs.forEach(tab => tab.setAttribute('aria-pressed', String(tab.dataset.model === name)));
    viewer.classList.remove('waiting');
    cover.hidden = true;
    canvas.hidden = false;
    viewer.querySelector('.transport').hidden = false;
    viewer.querySelector('.view-options').hidden = false;
    message.textContent = '';
    setFrame(frame);
    if (restoreFocus && document.activeElement === document.body) play.focus({ preventScroll: true });
  } catch {
    message.textContent = 'Could not load these samples. ';
    const retry = document.createElement('button');
    retry.type = 'button';
    retry.textContent = 'Retry';
    retry.addEventListener('click', () => selectModel(name));
    message.append(retry);
    if (restoreFocus && document.activeElement === document.body) retry.focus({ preventScroll: true });
  } finally {
    tabs.forEach(tab => tab.removeAttribute('aria-disabled'));
    viewer.removeAttribute('aria-busy');
  }
}

tabs.forEach(tab => tab.addEventListener('click', () => {
  if (tab.dataset.model !== model) selectModel(tab.dataset.model);
}));

if (context && 'ResizeObserver' in window && 'IntersectionObserver' in window && 'AbortController' in window) {
  viewer.classList.add('waiting');
  new ResizeObserver(render).observe(canvas);
  window.addEventListener('resize', render);
  const compare = new URLSearchParams(location.search).get('view') === 'compare';
  const initialModel = compare ? 'both' : 'helix';
  let started = false;
  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
    else if (!started) {
      started = true;
      if (navigator.connection?.saveData) {
        const load = document.createElement('button');
        load.type = 'button';
        load.textContent = compare ? 'Load both samples (2.5 MB)' : 'Load interactive samples (1.2 MB)';
        load.addEventListener('click', () => selectModel(initialModel));
        message.append(load);
      } else {
        selectModel(initialModel);
      }
    }
  });
  observer.observe(viewer);
}
