"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const D = roomsData,
    engine = fourRooms(D);
  const hues = ["#bca4ff", "#ffd185"];
  const names = {
    Steps: "Steps only",
    Doors: "Doors only",
    Both: "Both",
    Gated: "Gated",
    Intra: "Intra",
    Custom: "Custom…",
  };
  const gates = ["north", "west", "east", "south"];
  const arrows = ["↑", "→", "↓", "←"];
  const labels = ["Up", "Right", "Down", "Left"];
  const [startA, startB] = ["Steps", "Doors"];
  const cfg = { mode: 0, goal: D.tasks.Doorway, noise: 0, cost: 0, run: 0, budget: 2, seed: 2023 };
  const menus = [startA, startB],
    masks = [0, 255];
  const el = (tag, attrs, inside = "") => "<" + tag + " " + attrs + ">" + inside + "</" + tag + ">";
  const svg = (content) => el("svg", 'viewBox="0 0 350 350" aria-hidden="true"', content);
  const xy = (s) => D.cells[s].map((n) => 25 + 30 * n);
  const stateAt = (x, y) => D.cells.findIndex((p) => p[0] === x && p[1] === y);
  const tick = $("time");
  const menuName = (o) => (o < 4 ? labels[o] : "To " + gates[D.options[o - 4][1]] + " door");
  const gateName = (o) => gates[D.options[o - 4][1]];
  const icon = (p, r, c, b = 0, stroke = "none") =>
    el(
      "circle",
      'cx="' +
        p[0] +
        '" cy="' +
        p[1] +
        '" r="' +
        r +
        '" fill="' +
        c +
        '" stroke="' +
        stroke +
        '" stroke-width="' +
        b +
        '"',
    );
  const diamond = (p, r, c) =>
    el(
      "path",
      'd="M' +
        p[0] +
        " " +
        (p[1] - r) +
        "l" +
        r +
        " " +
        r +
        " -" +
        r +
        " " +
        r +
        " -" +
        r +
        " -" +
        r +
        'Z" fill="' +
        c +
        '"',
    );
  const block = (p, size, style) =>
    el(
      "rect",
      'x="' +
        (p[0] - size / 2) +
        '" y="' +
        (p[1] - size / 2) +
        '" width="' +
        size +
        '" height="' +
        size +
        '" ' +
        style,
    );
  let tracks = [],
    t = 0,
    max = 0,
    timer = 0;
  const boardBase = D.cells
    .map((_, i) => {
      const p = xy(i),
        door = D.room[i] < 0;
      return (
        block(
          p,
          28,
          'rx="5" fill="' +
            (door ? "#323548" : "#1a1c28") +
            '" ' +
            (door ? 'stroke="#878bad" stroke-width="1.25"' : ""),
        ) + icon(p, 1.5, door ? "#b5b9d1" : "#3a3d51")
      );
    })
    .join("");

  function draw(i) {
    const track = tracks[i],
      frames = track.frames;
    const idx = Math.min(t, frames.length - 1),
      frame = frames[idx];
    const here = xy(frame.s),
      goal = xy(cfg.goal),
      color = hues[i];
    const route = frames
      .slice(0, idx + 1)
      .map((f) => xy(f.s).join(","))
      .join(" ");
    let content = boardBase;
    if (idx > 0) {
      content += el(
        "polyline",
        'points="' +
          route +
          '" fill="none" stroke="' +
          color +
          '" stroke-linecap="round" stroke-linejoin="round" stroke-width="5" opacity=".86"',
      );
      frames.slice(1, idx + 1).forEach((f, j) => {
        if (f.boundary) content += icon(xy(frames[j].s), 5.6, "#141420", 2.9, color);
      });
    }
    content +=
      icon(goal, 14, "#73e0c525") + diamond(goal, 11, "#73e0c5") + diamond(goal, 5, "#143631");
    if (frame.goal) content += icon(here, 13.5, "none", 3, color);
    else
      content +=
        icon(here, 14, color + "24") +
        (i ? diamond(here, 10, color) : icon(here, 9, color)) +
        icon(here, 3, "#11111b");
    const b = $("board" + i);
    b.innerHTML = svg(content);
    $("moves" + i).textContent = idx;
    $("decisions" + i).textContent = frame.decisions;
    $("moveWord" + i).textContent = idx === 1 ? "move" : "moves";
    $("choiceWord" + i).textContent = frame.decisions === 1 ? "decision" : "decisions";
    const atEnd = idx === frames.length - 1;
    const available = engine.allowed(menus[i], cfg.goal, frame.s, masks[i]);
    const going = frame.ended ? track.policy[frame.s] : frame.option;
    let msg;
    if (atEnd)
      msg = frame.goal
        ? "Goal reached"
        : track.reason === "Loop"
          ? "Route repeats"
          : "Move limit reached";
    else if (!idx) msg = "First choice · " + menuName(going);
    else if (frame.ended) msg = "Choose again · " + menuName(going);
    else msg = menuName(going) + " · " + arrows[D.command[frame.s][going]];
    $("doing" + i).textContent = msg;
    let detail;
    if (atEnd) {
      if (frame.goal) detail = "Final choice · " + menuName(frame.option);
      else if (track.reason === "Loop") detail = "Same square and same policy.";
      else detail = "This replay stops at 100 moves.";
    } else if (!frame.ended) {
      detail = "Skill in progress. No new choice yet.";
    } else {
      const choices = available.filter((o) => o >= 4).map(gateName);
      detail =
        "Available · " +
        (available.some((o) => o < 4) ? "4 steps" : "") +
        (available.length > 4 ? " + " : "") +
        (choices.length ? choices.join(" / ") + (choices.length === 1 ? " door" : " doors") : "");
    }
    if (idx > 0 && frame.intended !== frame.actual)
      detail =
        "Slip from " +
        labels[frame.intended].toLowerCase() +
        " to " +
        labels[frame.actual].toLowerCase() +
        ". " +
        detail;
    $("available" + i).textContent = detail;
    b.setAttribute(
      "aria-label",
      "Actor " +
        (i ? "B" : "A") +
        ". " +
        names[menus[i]] +
        ". Column " +
        (D.cells[frame.s][0] + 1) +
        ", row " +
        (D.cells[frame.s][1] + 1) +
        ". " +
        msg +
        ". " +
        (!cfg.mode ? "Arrow keys move the destination." : ""),
    );
  }

  function paint() {
    draw(0);
    draw(1);
    tick.value = t;
    $("position").textContent = t + " / " + max;
    tick.style.setProperty("--pct", (100 * t) / Math.max(max, 1) + "%");
    $("play").textContent = timer ? "Pause" : t === max ? "Replay" : "Run";
    $("next").disabled = !!timer;
    $("reset").disabled = !t && !timer;
    const ends = tracks.map((r) => r.frames[r.frames.length - 1]);
    let desc = "Each ring marks a high-level choice.";
    if (t === max) {
      if (ends.every((f) => f.goal)) {
        const m = tracks.map((r) => r.frames.length - 1);
        const ds = ends.map((f) => f.decisions);
        desc =
          m[0] === m[1]
            ? "Both arrived in " +
              m[0] +
              (m[0] === 1 ? " move." : " moves.") +
              " Decisions · " +
              ds[0] +
              " vs " +
              ds[1]
            : "Actor " +
              (m[0] < m[1] ? "A" : "B") +
              " arrived first by " +
              Math.abs(m[0] - m[1]) +
              (Math.abs(m[0] - m[1]) === 1 ? " move." : " moves.");
      } else if (ends.some((f) => f.goal))
        desc = "Only actor " + (ends[0].goal ? "A" : "B") + " reached the goal in this replay.";
      else desc = "Neither actor reached the goal in this replay.";
    }
    if ($("verdict").textContent !== desc) $("verdict").textContent = desc;
  }

  function stop() {
    clearInterval(timer);
    timer = 0;
  }

  function rebuild(showEnd = true) {
    stop();
    cfg.noise = Number($("slippery").value);
    cfg.cost = Number($("charge").value);
    cfg.run = Number($("run").value);
    cfg.budget = Number($("budget").value);
    const all = cfg.mode ? D.study.methods : [...D.menu, "Custom"];
    for (let i = 0; i < 2; i++) {
      const sel = $("menu" + i);
      if (!all.includes(menus[i])) menus[i] = "Both";
      sel.replaceChildren(...all.map((key) => new Option(names[key], key)));
      sel.value = menus[i];
      const edit = $("custom" + i);
      edit.hidden = !!cfg.mode;
      edit.textContent =
        menus[i] === "Custom" ? "Edit skills · " + bits(masks[i]) + "/8" : "Choose skills";
      edit.setAttribute("aria-label", "Choose individual skills for actor " + (i ? "B" : "A"));
      const trained = $("trained" + i);
      trained.hidden = !cfg.mode;
      if (cfg.mode) {
        const stats =
          D.study.results[cfg.goal][menus[i]].hits_at_budget[D.study.budgets[cfg.budget]];
        trained.textContent =
          "Training median · " + stats[1] + (stats[1] === 1 ? " arrival" : " arrivals");
      }
    }
    tracks = menus.map((menu, i) => engine.trace({ ...cfg, menu, mask: masks[i] }));
    max = Math.max(...tracks.map((r) => r.frames.length - 1));
    tick.max = max;
    t = showEnd ? max : 0;
    document
      .querySelectorAll("[data-mode]")
      .forEach((b) => b.setAttribute("aria-pressed", +b.dataset.mode === cfg.mode));
    document.querySelectorAll("[data-dest]").forEach((b) => {
      b.setAttribute("aria-pressed", D.tasks[b.dataset.dest] === cfg.goal);
      b.hidden = !!cfg.mode && b.dataset.dest === "Inside";
    });
    $("physics").hidden = !!cfg.mode;
    $("training").hidden = !cfg.mode;
    $("shuffle").hidden = !cfg.mode && !cfg.noise;
    $("location").textContent =
      "Col " + (D.cells[cfg.goal][0] + 1) + " · Row " + (D.cells[cfg.goal][1] + 1);
    const help = menus.includes("Gated")
      ? D.room[cfg.goal] === -1
        ? "Gated matches Both for a doorway goal."
        : "Gated keeps just steps in the goal room and at its entrances."
      : menus.includes("Intra")
        ? "Intra learns from every move."
        : "";
    $("context").textContent = cfg.mode
      ? "One greedy replay, with a ⅓ slip chance. Training medians cover 32 seeds. " + help
      : "Pick a new goal on either map. The planner knows the maze. " +
        (help ||
          "A skill stops after a move outside its room, including either door, or on reaching the goal.");
    updateURL();
    for (const i of [0, 1]) {
      const b = $("board" + i);
      if (cfg.mode) b.removeAttribute("tabindex");
      else b.tabIndex = 0;
    }
    paint();
  }

  function setGoal(g) {
    if (g > 0 && !cfg.mode) {
      cfg.goal = g;
      rebuild();
    }
  }
  function start() {
    if (timer) {
      stop();
      paint();
      return;
    }
    if (t >= max) t = 0;
    const speed = max > 48 ? 117 : 300;
    timer = setInterval(() => {
      t += 1;
      if (t >= max) stop();
      paint();
    }, speed);
    paint();
  }

  for (let n = 0; n < D.study.seeds; n++) $("run").add(new Option(String(n), n));
  for (let i = 0; i < 2; i++) {
    $("menu" + i).onchange = (e) => {
      if (e.target.value === "Custom") {
        e.target.value = menus[i];
        customize(i, e.target);
      } else {
        menus[i] = e.target.value;
        rebuild();
      }
    };
    $("custom" + i).onclick = (e) => customize(i, e.currentTarget);
    const b = $("board" + i);
    b.onclick = (e) => {
      const rect = b.getBoundingClientRect();
      const x = Math.round((((e.clientX - rect.left) * 350) / rect.width - 25) / 30);
      const y = Math.round((((e.clientY - rect.top) * 350) / rect.height - 25) / 30);
      setGoal(stateAt(x, y));
    };
    b.onkeydown = (e) => {
      const dir = ["ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft"].indexOf(e.key);
      if (dir === -1 || cfg.mode) return;
      e.preventDefault();
      const [x, y] = D.cells[cfg.goal];
      for (let j = 1; j <= 11; j++) {
        const s = stateAt(x + [0, 1, 0, -1][dir] * j, y + [-1, 0, 1, 0][dir] * j);
        if (s > 0) {
          setGoal(s);
          break;
        }
      }
    };
  }
  for (const b of document.querySelectorAll("[data-mode]")) {
    b.onclick = () => {
      cfg.mode = Number(b.dataset.mode);
      if (cfg.mode && !D.study.goals.includes(cfg.goal)) cfg.goal = D.tasks.Corner;
      rebuild();
    };
  }
  for (const b of document.querySelectorAll("[data-dest]")) {
    b.onclick = () => {
      cfg.goal = D.tasks[b.dataset.dest];
      rebuild();
    };
  }
  for (const name of ["slippery", "charge", "budget", "run"]) $(name).onchange = () => rebuild();
  $("shuffle").onclick = () => {
    cfg.seed = (cfg.seed + 7919) >>> 0;
    rebuild();
  };
  $("play").onclick = start;
  $("next").onclick = () => {
    stop();
    t = t === max ? 1 : t + 1;
    paint();
  };
  $("reset").onclick = () => {
    stop();
    t = 0;
    paint();
  };
  tick.oninput = () => {
    stop();
    t = tick.valueAsNumber;
    paint();
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stop();
      paint();
    }
  });
  new IntersectionObserver(([e]) => {
    if (!e.isIntersecting && timer) {
      stop();
      paint();
    }
  }).observe($("lab"));

  function example(b) {
    cfg.mode = 0;
    cfg.goal = D.tasks.Corner;
    menus[0] = "Steps";
    menus[1] = b;
    $("slippery").value = "0";
    $("charge").value = "0";
    rebuild();
    $("lab").scrollIntoView({ block: "center" });
    $("play").focus({ preventScroll: true });
  }
  $("cornerExample").onclick = () => example("Doors");
  $("fixExample").onclick = () => example("Both");

  // Each checkbox corresponds to one (origin room, doorway) pair.
  // Changes are committed only when the dialog is accepted.
  const editor = $("editor");
  const rooms = ["Top left", "Top right", "Bottom left", "Bottom right"];
  const checkboxes = [];
  let editing = 0,
    trigger = null;
  const bits = (n) => n.toString(2).split("1").length - 1;
  rooms.forEach((label, r) => {
    const row = document.createElement("fieldset");
    row.innerHTML = "<legend>" + label + "</legend>";
    D.options.forEach(([room, g], j) => {
      if (r !== room) return;
      const item = document.createElement("label");
      const box = document.createElement("input");
      box.type = "checkbox";
      box.value = j;
      box.id = "pick" + j;
      box.onchange = updateBuilder;
      const gate = gates[g];
      item.append(box, gate[0].toUpperCase() + gate.slice(1) + " door");
      row.append(item);
      checkboxes[j] = box;
    });
    $("skillSets").append(row);
  });
  function editorMask() {
    return checkboxes.reduce((a, box, j) => a | (Number(box.checked) << j), 0);
  }
  function setBoxes(mask) {
    checkboxes.forEach((b, j) => {
      b.checked = !!(mask & (1 << j));
    });
    updateBuilder();
  }
  function updateBuilder() {
    const mask = editorMask();
    $("totalSkills").textContent = bits(mask) + " of 8 selected";
    const preview = engine.trace({ ...cfg, menu: "Custom", mask }).frames.at(-1);
    $("predicted").textContent = preview.goal
      ? "This route takes " +
        preview.decisions +
        (preview.decisions === 1 ? " decision." : " decisions.")
      : "Over 100 moves in this run.";
  }
  function customize(i, origin) {
    if (cfg.mode) return;
    stop();
    paint();
    trigger = origin;
    editing = i;
    $("editTitle").textContent = "Actor " + (i ? "B" : "A") + "’s skills";
    editor.style.setProperty("--accent", hues[i]);
    const menu = menus[i];
    let mask = menu === "Custom" ? masks[i] : menu === "Steps" ? 0 : 255;
    if (menu === "Gated" && D.room[cfg.goal] >= 0) {
      D.options.forEach(([r], j) => {
        if (r === D.room[cfg.goal]) mask &= ~(1 << j);
      });
    }
    setBoxes(mask);
    editor.returnValue = "cancel";
    editor.showModal();
    checkboxes[0].focus({ preventScroll: true });
  }
  $("allSkills").onclick = () => setBoxes(255);
  $("clearSkills").onclick = () => setBoxes(0);
  editor.onclose = () => {
    if (editor.returnValue === "apply") {
      masks[editing] = editorMask();
      menus[editing] = "Custom";
      rebuild();
    }
    trigger?.focus({ preventScroll: true });
  };
  // Deep links reproduce both the policy and the random draws.
  function fromURL() {
    const query = new URLSearchParams(location.search);
    const key = query.get("goal");
    const named = Object.keys(D.tasks).find((s) => s.toLowerCase() === key);
    if (named) cfg.goal = D.tasks[named];
    else if (/^[0-9]{1,3}$/.test(key) && +key > 0 && +key < D.cells.length) cfg.goal = +key;
    if (query.get("mode") === "learned") {
      cfg.mode = 1;
      if (!D.study.goals.includes(cfg.goal)) cfg.goal = D.tasks.Corner;
    }
    if (query.get("slip") === "1") $("slippery").value = "1";
    if (query.get("cost") === "2") $("charge").value = "1";
    const budget = D.study.budgets.indexOf(Number(query.get("moves")));
    if (budget >= 0) $("budget").value = budget;
    if (/^\d{1,2}$/.test(query.get("run")) && +query.get("run") < D.study.seeds)
      $("run").value = +query.get("run");
    if (/^\d{1,10}$/.test(query.get("seed"))) cfg.seed = Number(query.get("seed")) >>> 0;
    for (const [i, key] of ["a", "b"].entries()) {
      const v = query.get(key);
      const m = D.study.methods.find((k) => k.toLowerCase() === v);
      if (m) menus[i] = m;
      else if (!cfg.mode && /^custom-\d{1,3}$/.test(v) && Number(v.slice(7)) <= 255) {
        menus[i] = "Custom";
        masks[i] = Number(v.slice(7));
      }
    }
  }
  function updateURL() {
    if (!/^https?:$/.test(location.protocol)) return;
    const p = new URLSearchParams();
    if (cfg.goal !== D.tasks.Doorway)
      p.set(
        "goal",
        Object.keys(D.tasks)
          .find((k) => D.tasks[k] === cfg.goal)
          ?.toLowerCase() || cfg.goal,
      );
    if (cfg.mode) {
      p.set("mode", "learned");
      if (cfg.run) p.set("run", cfg.run);
      if (cfg.budget !== 2) p.set("moves", D.study.budgets[cfg.budget]);
    } else {
      if (cfg.noise) p.set("slip", "1");
      if (cfg.cost) p.set("cost", "2");
    }
    if ((cfg.noise || cfg.mode) && cfg.seed !== 2023) p.set("seed", cfg.seed);
    menus.forEach((k, i) => {
      if (k !== [startA, startB][i])
        p.set(i ? "b" : "a", k === "Custom" ? "custom-" + masks[i] : k.toLowerCase());
    });
    const extra = new URLSearchParams(location.search);
    const skillMask = Number(extra.get("skills"));
    if (Number.isInteger(skillMask) && skillMask > 0 && skillMask <= 255 && skillMask !== 69)
      p.set("skills", skillMask);
    if (["each", "never"].includes(extra.get("stop"))) p.set("stop", extra.get("stop"));
    const game = extra.get("game");
    if (Object.hasOwn(D.arcade, game) && game !== "Seaquest") p.set("game", game);
    if (["0", "1", "2"].includes(extra.get("actor"))) {
      p.set("actor", extra.get("actor"));
      const keep = Number(extra.get("keep"));
      if (Number.isInteger(keep) && keep >= 1 && keep < 255) p.set("keep", keep);
      else if (/^[1-9][0-9]{0,2}$/.test(extra.get("decision"))) p.set("decision", extra.get("decision"));
    }
    const url = location.pathname + (p.size ? "?" + p : "") + location.hash;
    if (url !== location.pathname + location.search + location.hash)
      history.replaceState(null, "", url);
  }
  const cells = D.sweep.cells;
  const diff = (r) => r.medians.Gated[2] - r.medians.Both[2];
  const maximum = Math.max(...cells.map(diff));
  function selectCell(j) {
    const r = cells[j];
    $("square").textContent = "Col " + (r.xy[0] + 1) + " · Row " + (r.xy[1] + 1);
    for (const [id, k] of [
      ["only", "Steps"],
      ["both", "Both"],
      ["gated", "Gated"],
    ])
      $(id).textContent = r.medians[k][2];
    for (const [name, value] of Object.entries(r.controls)) $(name).textContent = value;
    [...$("cells").children].forEach((b, i) => b.setAttribute("aria-pressed", i === j));
  }
  cells.forEach((r, j) => {
    const button = document.createElement("button");
    const v = diff(r);
    button.textContent = (v > 0 ? "+" : "") + v;
    button.classList.toggle("negative", v < 0);
    button.style.setProperty("--heat", String(0.12 + (0.38 * Math.max(0, v)) / maximum));
    button.setAttribute(
      "aria-label",
      "Column " +
        (r.xy[0] + 1) +
        ", row " +
        (r.xy[1] + 1) +
        ", difference " +
        button.textContent +
        " arrivals",
    );
    button.onclick = () => selectCell(j);
    $("cells").append(button);
  });
  $("exception").onclick = () => {
    const i = cells.findIndex((c) => diff(c) < 0);
    selectCell(i);
    $("cells").children[i].focus();
  };
  selectCell(24);

  function skills() {
    const r = D.actor[$("penalty").valueAsNumber];
    $("penaltyText").textContent = r.cost.toFixed(2);
    $("penalty").style.setProperty("--pct", (100 * $("penalty").valueAsNumber) / 7 + "%");
    $("penalty").setAttribute(
      "aria-valuetext",
      "Cost " + r.cost + ", " + (r.p * 100).toFixed(1) + " percent successful",
    );
    $("success").textContent = (r.p * 100).toFixed(1) + "%";
    $("calls").textContent = r.n.toFixed(1);
    for (let i = 0; i < 2; i++) {
      const maps = D.cells
        .map((_, s) => {
          const p = xy(s),
            beta = r.beta[i][s],
            dir = r.directions[i][s];
          const ink = beta > 0.55 ? "#151322" : "#faf9ff";
          return (
            block(p, 27, 'rx="4" fill="' + hues[i] + '" opacity="' + (0.09 + 0.91 * beta) + '"') +
            el(
              "path",
              'transform="translate(' +
                p.join(" ") +
                ") rotate(" +
                90 * dir +
                ')" d="M0 7V-7M-5-2 0-7 5-2" stroke="' +
                ink +
                '" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round" opacity="' +
                (0.35 + 0.65 * r.strength[i][s]) +
                '"',
            )
          );
        })
        .join("");
      const box = $("skill" + i);
      box.innerHTML = svg(maps);
      box.setAttribute("role", "img");
      box.setAttribute(
        "aria-label",
        "Skill " +
          (i + 1) +
          ", " +
          r.beta[i].filter((p) => p >= 0.5).length +
          " cells out of 104 with a stopping probability of at least one half.",
      );
    }
  }
  $("penalty").oninput = skills;
  $("lab").hidden = false;
  fromURL();
  rebuild();
  skills();
})();

(() => {
  const $ = (id) => document.getElementById(id);
  const games = roomsData.arcade;
  const names = { Hero: "H.E.R.O.", MsPacman: "Ms. Pac-Man" };
  for (const id of Object.keys(games).sort()) {
    $("game").add(new Option(names[id] || id, id));
  }
  const params = new URLSearchParams(location.search);
  const initial = params.get("game");
  $("game").value = Object.hasOwn(games, initial) ? initial : "Seaquest";
  $("gameSeed").value = ["0", "1", "2"].includes(params.get("actor")) ? params.get("actor") : "all";
  const scores = () => {
    const seed = $("gameSeed").value;
    const view = arcadeScores(games[$("game").value], seed === "all" ? null : Number(seed));
    const max = Math.max(1, ...Object.values(view.scores));
    for (const [id, value] of Object.entries(view.scores)) {
      const row = $("score-" + id);
      row.querySelector("strong").textContent = value.toFixed(2);
      row.style.setProperty("--width", (100 * value / max) + "%");
    }
    const cmd = "python -m options_lab.sets";
    const main = view.main[0];
    const ids = Array.from({length: 8}, (_, i) => i);
    const base = cmd + " --game " + $("game").value + " --seed " + seed;
    $("gameCommand").textContent = seed === "all" ? cmd + " --study --jobs 2" : [
      base, base + " --keep " + main,
      base + " --keep " + ids.filter((i) => i !== main).join(" "),
      base + " --keep " + ids.filter((i) => i !== (main + 4) % 8).join(" "),
    ].join("\n");
    const detail = seed === "all" ? "Busiest options by seed · " + view.main.join(", ")
                                  : "Busiest option · " + view.main[0];
    $("exposure").textContent = detail + ". " + (100 * view.share).toFixed(1) +
      "% of the calibration moves on average. Each score averages " + view.episodes + " new episodes.";
  };
  const boxes = Array.from({ length: 8 }, (_, i) => {
    const box = document.createElement("input");
    box.type = "checkbox";
    box.setAttribute("aria-label", "Arcade skill " + i);
    const label = document.createElement("label");
    label.append(box, String(i));
    $("gameBoxes").append(label);
    return box;
  });
  function showEpisode(episode, requested) {
    const slider = $("launchAt"), events = episode.trace;
    const start = [];
    let move = 1;
    for (const event of events) {
      start.push(move);
      move += event.moves;
    }
    const count = (n, one, many) => n + " " + (n === 1 ? one : many);
    $("decisionTitle").textContent = "Episode 1 · " +
      count(events.length, "decision", "decisions") + ", " +
      count(episode.switches, "switch", "switches");
    const n = Number(requested);
    const linked = Number.isInteger(n) && n >= 1 && n <= events.length;
    slider.max = events.length;
    slider.disabled = events.length === 1;
    slider.value = linked ? n : 1;
    $("fullEpisode").open = linked;
    function show(write = true) {
      const j = Number(slider.value) - 1;
      const event = events[j], prev = events[j - 1];
      const next = events.findIndex((e, i) => i > j && e.option !== event.option);
      $("launchPosition").textContent = (j + 1) + " of " + events.length;
      $("launchRange").textContent = event.moves === 1 ? "Move " + start[j] :
        "Moves " + start[j] + "–" + (start[j] + event.moves - 1);
      const state = !prev ? "Start" : prev.option === event.option ? "Reselect" : "Switch";
      $("launchSkill").textContent = state + " · Skill " + event.option;
      const stop = !prev ? "" : "Skill " + prev.option + " stopped with probability " +
        (event.stop_probability * 100).toFixed(2) + "%. ";
      const choose = event.explore ? "The actor explored. Its greedy choice was " +
        event.greedy + ". " : "The actor chose the highest-valued skill. ";
      $("launchDetail").textContent = stop + choose + "It scored " +
        count(event.score, "point", "points") + " before this run of the skill ended.";
      slider.setAttribute("aria-valuetext", $("launchPosition").textContent + ". " +
        $("launchSkill").textContent + ". " + $("launchRange").textContent);
      $("nextSwitch").hidden = !episode.switches;
      $("nextSwitch").textContent = next < 0 ? "Back to the start" : "Next switch";
      $("nextSwitch").onclick = () => { slider.value = next < 0 ? 1 : next + 1; show(); };
      if (!write || !/^https?:$/.test(location.protocol)) return;
      const link = new URL(location.href);
      link.searchParams.set("decision", j + 1);
      link.hash = "games";
      history.replaceState(null, "", link);
    }
    slider.oninput = () => show();
    show(false);
  }
  function refresh(mask, write = true) {
    const game = $("game").value, actor = $("gameSeed").value;
    scores();
    $("arcadeMenu").hidden = actor === "all";
    $("openActor").hidden = actor !== "all";
    if (actor !== "all") {
      const run = games[game][Number(actor)];
      const result = arcadeMenu(run, mask);
      $("fullEpisode").hidden = mask !== 255;
      if (mask === 255) showEpisode(run.episode, write ? null : params.get("decision"));
      boxes.forEach((box, i) => {
        box.checked = Boolean(mask & (1 << i));
        box.disabled = box.checked && result.ids.length === 1;
      });
      $("mainSkill").onclick = () => refresh(1 << run.steps.indexOf(Math.max(...run.steps)));
      $("searchPick").onclick = () => refresh(run.masks.selected);
      $("yourScore").textContent = result.mean.toFixed(2);
      $("fullScore").textContent = result.baseline.toFixed(2);
      $("gamePaired").textContent = "Compared with all eight skills, your set scored higher in " +
        result.wins + " episodes, tied in " + result.ties + " and scored lower in " +
        (result.scores.length - result.wins - result.ties) + ".";
      $("gameFresh").textContent = "On 32 fresh episodes, the top set (" + result.picked.join(", ") +
        ") averaged " + result.fresh.toFixed(2) + " points. All eight averaged " +
        result.freshAll.toFixed(2) + ".";
      $("setCommand").textContent = "python -m options_lab.sets --game " + game + " --seed " +
        actor + " --keep " + result.ids.join(" ");
      const body = $("pairedScores").tBodies[0];
      body.replaceChildren();
      result.scores.forEach((value, i) => {
        const row = body.insertRow();
        const heading = document.createElement("th");
        heading.scope = "row";
        heading.textContent = i + 1;
        row.append(heading);
        row.insertCell().textContent = value;
        row.insertCell().textContent = result.full[i];
      });
    }
    if (!write || !/^https?:$/.test(location.protocol)) return;
    const link = new URL(location.href);
    for (const field of ["game", "actor", "keep", "decision"]) link.searchParams.delete(field);
    if (game !== "Seaquest") link.searchParams.set("game", game);
    if (actor !== "all") {
      link.searchParams.set("actor", actor);
      if (mask !== 255) link.searchParams.set("keep", mask);
    }
    link.hash = "games";
    history.replaceState(null, "", link);
  }
  $("tryActor").onclick = () => {
    $("gameSeed").value = "0";
    refresh(255);
    boxes[0].focus();
  };
  $("allArcadeSkills").onclick = () => refresh(255);
  $("game").onchange = $("gameSeed").onchange = () => refresh(255);
  boxes.forEach((box) => {
    box.onchange = () => refresh(boxes.reduce((m, b, i) => b.checked ? m | (1 << i) : m, 0));
  });
  const kept = Number(params.get("keep"));
  refresh(Number.isInteger(kept) && kept >= 1 && kept <= 255 ? kept : 255, false);
  $("scores").hidden = false;

  const { layout, runs } = roomsData.pinball;
  const colors = ["#bdabff", "#ffd185", "#73e0c5", "#ff958a"];
  const points = (rows) => rows.map(([x, y]) => x * 400 + "," + y * 400).join(" ");
  const mark = ([x, y], radius, fill, stroke = "none") =>
    '<circle cx="' + x * 400 + '" cy="' + y * 400 + '" r="' + radius +
    '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="1.6"/>';
  const board = layout.obstacles.map((vertices) =>
    '<polygon points="' + points(vertices) + '" fill="#35354d" stroke="#666985"/>').join("") +
    mark(layout.goal, layout.goal_radius * 400, "#13463e", "#73e0c5");
  const slider = $("pinMove");
  let run;
  function draw() {
    const move = Number(slider.value);
    const frame = pinballFrame(run, move);
    const trail = run.options.slice(0, move).map((opt, i) =>
      '<polyline points="' + points(run.states.slice(i, i + 2)) + '" stroke="' +
      colors[opt] + '" stroke-width="2.6" stroke-linecap="round" fill="none"/>').join("");
    const rings = frame.decisions.map((i) =>
      mark(run.states[i], frame.switches.includes(i) ? 7 : 4, "#101117", colors[run.options[i]])).join("");
    $("trajectory").innerHTML = board + trail + rings + mark(frame.position, layout.radius * 400, "#fff");
    const status = move ? "Skill " + (frame.option + 1) + " · " + layout.actions[frame.action] : "Start";
    $("pinStatus").textContent = status;
    $("pinStep").textContent = "Move " + move + " of " + run.steps;
    $("pinCalls").textContent = frame.decisions.length;
    $("pinSwitch").textContent = frame.switches.length;
    slider.setAttribute("aria-valuetext", $("pinStep").textContent + ". " + status + ". " +
      frame.decisions.length + " decisions, " + frame.switches.length + " switches.");
  }
  function replay() {
    run = runs.find((r) => r.count === Number($("pinCount").value));
    slider.max = run.steps;
    // Set the value after max so shorter previous trajectories cannot clamp it.
    slider.value = run.steps;
    draw();
  }
  $("pinCount").onchange = replay;
  slider.oninput = draw;
  replay();
  $("pinReplay").hidden = false;
})();

(() => {
  const $ = (id) => document.getElementById(id);
  const rule = $("trainedStop");
  const url = new URL(location.href);
  const requested = Number(url.searchParams.get("skills"));
  const start = Number.isInteger(requested) && requested > 0 && requested <= 255 ? requested : 69;
  if (["each", "never"].includes(url.searchParams.get("stop"))) rule.value = url.searchParams.get("stop");
  const choices = Array.from({ length: 8 }, (_, i) => {
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = Boolean(start & (1 << i));
    box.setAttribute("aria-label", "Skill " + i);
    const label = document.createElement("label");
    label.append(box, String(i));
    $("trainedBoxes").append(label);
    return box;
  });

  function evaluate(update = true) {
    const ids = choices.flatMap((box, i) => box.checked ? [i] : []);
    const mask = ids.reduce((m, id) => m | (1 << id), 0);
    choices.forEach((box) => { box.disabled = ids.length === 1 && box.checked; });
    const score = scoreSkills(roomsData, mask, rule.value);
    $("trainedSuccess").textContent = (score.success * 100).toFixed(2) + "%";
    $("trainedCalls").textContent = score.calls.toFixed(2);
    $("trainedCommand").textContent =
      "python -m options_lab.frozen --skills 8 --keep " + ids.join(" ") + " --stop " + rule.value;
    if (!update || !/^https?:$/.test(location.protocol)) return;
    const link = new URL(location.href);
    if (mask === 69) link.searchParams.delete("skills");
    else link.searchParams.set("skills", mask);
    if (rule.value === "learned") link.searchParams.delete("stop");
    else link.searchParams.set("stop", rule.value);
    link.hash = "trained";
    history.replaceState(null, "", link);
  }
  rule.onchange = () => evaluate();
  choices.forEach((box) => { box.onchange = () => evaluate(); });
  for (const button of document.querySelectorAll("#trainedMenu [data-set]")) {
    button.onclick = () => {
      const mask = Number(button.dataset.set);
      choices.forEach((box, i) => { box.checked = Boolean(mask & (1 << i)); });
      evaluate();
    };
  }
  $("trainedMenu").hidden = false;
  evaluate(false);
})();
