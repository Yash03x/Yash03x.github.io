"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const data = handData,
    n = data.size;
  const decode = (encoded) => Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0));
  const samples = data.cases.map((s) => ({
    name: s.name,
    grey: decode(s.image),
    truth: decode(s.reference),
    prob: decode(s.probability),
  }));
  const canvas = $("hand"),
    ctx = canvas.getContext("2d");
  const base = document.createElement("canvas");
  const mask = document.createElement("canvas");
  for (const c of [base, mask]) c.width = c.height = n;
  const backdrop = base.getContext("2d"),
    layer = mask.getContext("2d");
  const image = backdrop.createImageData(n, n);
  const prediction = layer.createImageData(n, n);
  const limits = [255, 99],
    stored = [86, data.cutoffs[1]];
  let method = 0,
    scene = 0;
  const divider = $("wipe"),
    slider = $("cut");
  const fmt = (v) => (method ? (v / 100).toFixed(2) : String(v));

  function draw() {
    const f = divider.valueAsNumber / 100;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(1, Math.round(rect.width * Math.min(2, window.devicePixelRatio || 1)));
    const h = Math.max(1, Math.round(rect.height * Math.min(2, window.devicePixelRatio || 1)));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const side = 0.93 * Math.min(w, h),
      left = (w - side) / 2,
      top = (h - side) / 2;
    ctx.fillStyle = "#090b10";
    ctx.fillRect(0, 0, w, h);
    ctx.drawImage(base, left, top, side, side);
    ctx.save();
    ctx.beginPath();
    ctx.rect(f * w, 0, w * (1 - f), h);
    ctx.clip();
    ctx.drawImage(mask, left, top, side, side);
    ctx.restore();
    $("marker").style.left = f * 100 + "%";
    divider.setAttribute(
      "aria-valuetext",
      Math.round(100 * f) +
        " percent original, " +
        Math.round(100 - 100 * f) +
        " percent prediction",
    );
  }

  function paint() {
    const input = samples[scene],
      threshold = stored[method];
    const values = method ? input.prob : input.grey;
    let hits = 0,
      miss = 0,
      extra = 0;
    for (let i = 0; i < n * n; ++i) {
      const h = input.grey[i];
      const intensity = Math.max(0, h - 19);
      const v = Math.min(1, 1.17 * Math.pow(intensity / 218, 0.92));
      const g = [9 + 218 * v, 11 + 225 * v, 16 + 231 * v];
      const pred = values[i] >= threshold,
        ref = input.truth[i] === 1;
      let color = g;
      if (pred && ref) {
        hits++;
        color = [23 + 142 * v, 117 + 133 * v, 111 + 128 * v];
      } else if (ref) {
        miss++;
        color = [247, 184 + 28 * v, 84 + 60 * v];
      } else if (pred) {
        extra++;
        color = [246, 112 + 38 * v, 117 + 36 * v];
      }
      const p = 4 * i;
      for (let k = 0; k < 3; k++) {
        image.data[p + k] = g[k];
        prediction.data[p + k] = color[k];
      }
      image.data[p + 3] = prediction.data[p + 3] = 255;
    }
    backdrop.putImageData(image, 0, 0);
    layer.putImageData(prediction, 0, 0);
    const dice = ((2 * hits) / (2 * hits + miss + extra)).toFixed(3);
    $("local-score").textContent = dice;
    canvas.setAttribute(
      "aria-label",
      input.name +
        " simulation. Dice " +
        dice +
        ". " +
        hits +
        " correctly included pixels, " +
        miss +
        " missed, " +
        extra +
        " extra.",
    );
    draw();
  }

  function chart() {
    const which = method ? data.unet : data.brightness;
    const t = stored[method],
      idx = t - 1;
    const x = (i) => 8 + (384 * i) / (which.length - 1);
    const y = (v) => 83 - 74 * v;
    const line = which
      .map((v, i) => (i ? "L" : "M") + x(i).toFixed(2) + " " + y(v).toFixed(2))
      .join("");
    $("area").setAttribute("d", line + " L392 83 H8 Z");
    $("graph").setAttribute("d", line);
    $("point").setAttribute("cx", x(idx));
    $("point").setAttribute("cy", y(which[idx]));
    $("line").setAttribute("d", "M" + x(idx) + " 9V83");
    $("curve").setAttribute(
      "aria-label",
      "Mean Dice at " +
        fmt(t) +
        " is " +
        which[idx].toFixed(3) +
        ". The horizontal axis spans all cutoffs and the vertical axis ranges from zero to one.",
    );
    $("score").textContent = which[idx].toFixed(3);
    slider.setAttribute("aria-valuetext", fmt(t) + ", mean Dice " + which[idx].toFixed(3));
  }

  function update() {
    slider.max = limits[method];
    slider.value = stored[method];
    slider.style.setProperty("--pct", (100 * (stored[method] - 1)) / (limits[method] - 1) + "%");
    $("current").textContent = fmt(stored[method]);
    $("low").textContent = $("chartLow").textContent = fmt(1);
    $("high").textContent = $("chartHigh").textContent = fmt(limits[method]);
    $("cut-label").textContent = method ? "Model score cutoff" : "Brightness cutoff";
    $("rule").textContent = method
      ? "Lower it to include more pixels."
      : "Lower it to keep faint edges.";
    $("use").textContent = "Try " + fmt(data.cutoffs[method]);
    $("use").setAttribute("aria-label", "Use validation cutoff " + fmt(data.cutoffs[method]));
    for (const b of document.querySelectorAll("[data-model]"))
      b.setAttribute("aria-pressed", Number(b.dataset.model) === method);
    for (const b of document.querySelectorAll("[data-case]"))
      b.setAttribute("aria-pressed", Number(b.dataset.case) === scene);
    paint();
    chart();
  }

  slider.addEventListener("input", () => {
    stored[method] = slider.valueAsNumber;
    update();
  });
  divider.addEventListener("input", draw);
  for (const b of document.querySelectorAll("[data-model]"))
    b.onclick = () => {
      method = Number(b.dataset.model);
      update();
    };
  for (const b of document.querySelectorAll("[data-case]"))
    b.onclick = () => {
      scene = Number(b.dataset.case);
      update();
    };
  $("use").onclick = () => {
    stored[method] = data.cutoffs[method];
    update();
  };
  $("lab").hidden = false;
  new ResizeObserver(draw).observe(canvas);
  update();
})();
