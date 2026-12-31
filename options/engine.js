"use strict";

// Shared by the interactive page and the independent Python / JavaScript checks.
function fourRooms(data) {
  const N = data.cells.length;
  const plans = Uint8Array.from(atob(data.planned), (c) => c.charCodeAt(0));
  const learned = Uint8Array.from(atob(data.learned), (c) => c.charCodeAt(0));
  const study = data.study;
  const allowed = (menu, goal, s, mask) => {
    const choices = data.init[s];
    if (menu === "Custom") return choices.filter((o) => o < 4 || mask & (1 << (o - 4)));
    if (menu === "Doors") return choices.slice(0, 2);
    const room = data.room[goal];
    const byGoal =
      room >= 0 &&
      (data.room[s] === room ||
        (data.room[s] === -1 && data.steps[s].some((t) => data.room[t] === room)));
    if (menu === "Steps" || (menu === "Gated" && byGoal)) return choices.slice(2);
    return choices;
  };

  // A custom mask switches each directed skill on independently. Primitive
  // steps stay available. Re-plan locally, even when the page is offline.
  function customPlan({ goal, mask, noise, cost }) {
    if (!Number.isInteger(mask) || mask < 0 || mask > 255) throw RangeError("Invalid skill set");
    const choices = data.init.map((_, s) => allowed("Custom", goal, s, mask));
    const slip = data.slips[noise],
      charge = data.costs[cost];
    const P = 12;
    const policy = new Uint8Array(N);
    let q = new Float64Array(P * N),
      next = new Float64Array(P * N);
    const v = new Float64Array(N);
    const edges = [];
    for (let s = 0; s < N; s++) {
      if (s === goal) continue;
      for (const o of choices[s]) {
        const a = data.command[s][o];
        const outcomes = [];
        for (let d = 0; d < 4; d++) {
          const p = d === a ? 1 - slip : slip / 3;
          const t = data.steps[s][d];
          if (p > 0 && t !== goal) outcomes.push({ p, t, stop: data.end[t][o] });
        }
        edges.push({ index: s * P + o, o, outcomes });
      }
    }
    for (let iteration = 1; iteration <= 5000; iteration++) {
      let residual = 0;
      for (const { index, o, outcomes } of edges) {
        let expected = 0;
        for (const { p, t, stop } of outcomes) expected += p * (stop ? v[t] : q[t * P + o]);
        next[index] = 1 + data.gamma * expected;
        residual = Math.max(residual, Math.abs(next[index] - q[index]));
      }
      [q, next] = [next, q];
      for (let s = 0; s < N; s++) {
        if (s === goal) continue;
        let best = Infinity;
        for (const o of choices[s]) best = Math.min(best, q[s * P + o]);
        v[s] = charge + best;
      }
      if (residual < 1e-10) {
        // Match the Python ordering on 8-decimal ties.
        for (let s = 0; s < N; s++) {
          let best = Infinity;
          for (const o of choices[s]) {
            const rounded = Math.round(q[s * P + o] * 1e8);
            if (rounded < best) {
              policy[s] = o;
              best = rounded;
            }
          }
        }
        return { policy, value: v, iteration, residual };
      }
    }
    throw Error("Custom planner did not converge");
  }

  function selector(cfg) {
    const { goal, menu, mode, run, budget, noise, cost } = cfg;
    if (mode === 0 && menu === "Custom") return customPlan(cfg).policy;
    if (mode === 0) {
      const block = (noise * data.costs.length + cost) * data.menu.length + data.menu.indexOf(menu);
      const offset = (block * N + goal) * N;
      return plans.subarray(offset, offset + N);
    }
    const condition =
      study.goals.indexOf(goal) * study.methods.length + study.methods.indexOf(menu);
    const offset = ((condition * study.seeds + run) * study.budgets.length + budget) * N;
    return learned.subarray(offset, offset + N);
  }

  function trace(cfg) {
    const { goal, menu, seed } = cfg;
    const slip = cfg.mode ? study.slip : data.slips[cfg.noise];
    const choose = selector(cfg);
    const frames = [{ s: 0, option: null, decisions: 0, ended: true, goal: goal === 0 }];
    let s = 0,
      option = null,
      decisions = 0,
      random = seed >>> 0;
    const visited = new Set();
    let reason = "100 moves";
    for (let i = 0; i < 100; i++) {
      if (s === goal) {
        reason = "Goal";
        break;
      }
      const boundary = option === null;
      if (boundary) {
        option = choose[s];
        decisions++;
      }
      if (!allowed(menu, goal, s, cfg.mask).includes(option))
        throw Error("Unavailable option at " + s);
      const key = s * 12 + option;
      if (!slip && visited.has(key)) {
        reason = "Loop";
        break;
      }
      visited.add(key);
      const intended = data.command[s][option];
      random = (Math.imul(1664525, random) + 1013904223) >>> 0;
      const u = random / 4294967296;
      const actual = u >= slip ? intended : (intended + 1 + Math.floor((3 * u) / slip)) % 4;
      const next = data.steps[s][actual];
      const ended = !!data.end[next][option] || next === goal;
      frames.push({
        s: next,
        option,
        decisions,
        ended,
        boundary,
        intended,
        actual,
        goal: next === goal,
      });
      s = next;
      if (s === goal) {
        reason = "Goal";
        break;
      }
      if (ended) option = null;
    }
    return { frames, reason, policy: choose };
  }
  return { allowed, selector, trace, customPlan };
}

// Summarize one or all trained actors using the same trials as the paper notes.
function arcadeScores(runs, seed = null) {
  const rows = seed === null ? runs : runs.filter((row) => row.seed === seed);
  if (!rows.length) throw new RangeError("unknown training seed");
  const sum = (values) => values.reduce((a, b) => a + b, 0);
  const mean = (values) => sum(values) / values.length;
  const scores = {};
  for (const key of Object.keys(rows[0].scores)) {
    scores[key] = mean(rows.map((row) => mean(row.scores[key])));
  }
  const shares = rows.map(({ steps }) => Math.max(...steps) / sum(steps));
  const main = rows.map(({ steps }) => steps.indexOf(Math.max(...steps)));
  return { scores, main, share: mean(shares), episodes: sum(rows.map((r) => r.scores.full.length)) };
}

// Look up one actor only. The integer IDs have no shared meaning across fits.
function arcadeMenu(run, mask) {
  if (!Number.isInteger(mask) || mask < 1 || mask > 255) throw RangeError("Invalid skill set");
  const mean = (values) => values.reduce((a, b) => a + b, 0) / values.length;
  const scores = run.menus[mask - 1], full = run.menus[254];
  const ids = run.steps.map((_, i) => i).filter((i) => mask & (1 << i));
  const picked = run.steps.map((_, i) => i).filter((i) => run.masks.selected & (1 << i));
  return {
    ids, scores, full, picked, mean: mean(scores), baseline: mean(full),
    wins: scores.filter((s, i) => s > full[i]).length,
    ties: scores.filter((s, i) => s === full[i]).length,
    fresh: mean(run.test.selected), freshAll: mean(run.test.full),
  };
}

// A decision is recorded at the start of a move. State t follows t moves.
function pinballFrame(run, move) {
  if (!Number.isInteger(move) || move < 0 || move > run.steps) throw new RangeError("unknown move");
  const decisions = run.starts.filter((index) => index < move);
  const switches = decisions.filter((i) => i > 0 && run.options[i] !== run.options[i - 1]);
  return {
    position: run.states[move],
    option: move ? run.options[move - 1] : null,
    action: move ? run.actions[move - 1] : null,
    decisions, switches,
  };
}

// Propagate probability mass over (cell, active option) for one frozen agent.
// No retraining or simulation. Commands slip with probability 1/3.
function scoreSkills(data, mask, rule = "learned", horizon = 100) {
  const { goal, values, policy, beta } = data.frozen;
  const n = data.cells.length, k = values[0].length, size = n * k;
  if (!Number.isInteger(mask) || mask < 1 || mask >= 1 << k) throw RangeError("Empty or invalid menu");
  if (!Number.isInteger(horizon) || horizon < 1) throw RangeError("Invalid horizon");
  if (!["learned", "each", "never"].includes(rule)) throw RangeError("Invalid rule");
  const selector = new Float64Array(size), stop = new Float64Array(size);
  const movement = new Float64Array(size * 4), target = new Int32Array(size * 4);
  let active = new Float64Array(size), arrival = new Float64Array(size);
  for (let cell = 0; cell < n; cell++) {
    const ids = values[cell].map((q, i) => mask & (1 << i) ? q : -Infinity);
    const high = Math.max(...ids);
    const ties = ids.filter((q) => q === high).length;
    for (let o = 0; o < k; o++) {
      const i = cell * k + o;
      selector[i] = ids[o] === high ? 1 / ties : 0;
      active[i] = cell === goal ? 0 : selector[i] / (n - 1);
      stop[i] = rule === "learned" ? beta[cell][o] : Number(rule === "each");
      const total = policy[cell][o].reduce((a,b) => a + b, 0);
      for (let d = 0; d < 4; d++) {
        // Each unintended direction gets 1/9 of every other command.
        movement[4 * i + d] = (1 + 5 * policy[cell][o][d] / total) / 9;
        target[4 * i + d] = data.steps[cell][d] * k + o;
      }
    }
  }
  let success = 0, calls = 1, moves = 0;
  for (let t = 1; t <= horizon; t++) {
    arrival.fill(0);
    for (let i = 0; i < size; i++) {
      const p = active[i];
      if (p === 0) continue;
      moves += p;
      for (let j = i * 4; j < i * 4 + 4; j++) arrival[target[j]] += p * movement[j];
    }
    for (let cell = 0; cell < n; cell++) {
      const start = cell * k, end = start + k;
      if (cell === goal) {
        for (let i = start; i < end; i++) success += arrival[i];
        arrival.fill(0, start, end);
      } else if (t < horizon) {
        let choose = 0;
        for (let i = start; i < end; i++) choose += stop[i] * arrival[i];
        calls += choose;
        for (let i = start; i < end; i++) {
          arrival[i] = (1 - stop[i]) * arrival[i] + choose * selector[i];
        }
      }
    }
    [active, arrival] = [arrival, active];
  }
  return { success: Math.min(1, success), calls, moves };
}
