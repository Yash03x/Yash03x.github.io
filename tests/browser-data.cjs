// Node 18+ checks, without network access or browser dependencies.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const vm = require("node:vm");
const load = (name) => readFileSync(join(__dirname, "..", "demo", name), "utf8");
const { data, engine } = vm.runInNewContext(
  load("data.js") + "\n" + load("engine.js") + "\n({data: roomsData,engine: fourRooms(roomsData)})",
  { atob },
);
let count = 0;
const cfg = { seed: 2023, mode: 0, noise: 0, cost: 0, goal: data.tasks.Doorway };
function check(c) {
  const t = engine.trace(c);
  assert.equal(t.frames[0].s, 0);
  assert(t.frames.length >= 2 && t.frames.length <= 101);
  assert.equal(t.frames.at(-1).goal, t.reason === "Goal");
  for (let i = 1; i < t.frames.length; i++) {
    const a = t.frames[i - 1],
      b = t.frames[i];
    assert.equal(b.s, data.steps[a.s][b.actual]);
    assert.equal(b.intended, data.command[a.s][b.option]);
    assert.equal(b.decisions - a.decisions, Number(a.ended));
    if (!a.ended) assert.equal(a.option, b.option);
    if (a.ended) assert.equal(t.policy[a.s], b.option);
    if (
      c.menu === "Gated" &&
      a.ended &&
      c.goal === data.tasks.Corner &&
      [2, 3].some(
        (k) => data.gates[k][0] === data.cells[a.s][0] && data.gates[k][1] === data.cells[a.s][1],
      )
    ) {
      assert(b.option < 4);
    }
  }
  count++;
  return t;
}
for (const menu of data.menu) {
  for (let goal = 1; goal < data.cells.length; goal++) {
    for (let cost = 0; cost < 2; cost++)
      for (let noise = 0; noise < 2; noise++) {
        const t = check({ ...cfg, goal, cost, noise, menu });
        if (!noise && menu !== "Doors") assert.equal(t.reason, "Goal");
      }
  }
}
for (const goal of data.study.goals)
  for (const menu of data.study.methods)
    for (let run = 0; run < data.study.seeds; run++)
      for (let budget = 0; budget < data.study.budgets.length; budget++)
        check({ ...cfg, mode: 1, run, menu, budget, goal });
assert.equal(check({ ...cfg, menu: "Steps" }).frames.at(-1).decisions, 13);
assert.equal(check({ ...cfg, menu: "Doors" }).frames.at(-1).decisions, 2);
assert.equal(check({ ...cfg, menu: "Doors", goal: data.tasks.Corner }).reason, "Loop");
assert.equal(check({ ...cfg, menu: "Both", goal: data.tasks.Corner }).reason, "Goal");
console.log(count, "replay configurations passed.");

// The 256 subsets share the same four primitive actions. Check the menu
// invariant, then compare the two extremes with saved Python plans.
for (let mask = 0; mask <= 255; mask++) {
  const c = {
    ...cfg,
    menu: "Custom",
    mask,
    goal: data.study.goals[mask % 2],
    noise: (mask >> 1) & 1,
    cost: (mask >> 2) & 1,
  };
  const t = check(c);
  for (const o of t.policy) assert(o < 4 || (1 << (o - 4)) & mask);
}
for (const goal of Object.values(data.tasks)) {
  for (const noise of [0, 1])
    for (const cost of [0, 1]) {
      for (const [mask, menu] of [
        [0, "Steps"],
        [255, "Both"],
      ]) {
        const c = { ...cfg, goal, cost, noise };
        assert.deepEqual(
          [...engine.customPlan({ ...c, mask }).policy],
          [...engine.selector({ ...c, menu })],
        );
      }
    }
}
console.log("All 256 subsets passed. Empty and full sets agree with saved Python plans.");

const reports = vm.runInNewContext(load("engine.js") + "\n({arcadeScores,pinballFrame})");
const result = (name) => JSON.parse(readFileSync(join(__dirname, "..", "results", name + ".json"), "utf8"));
const sets = result("sets");
assert.equal(Object.keys(data.arcade).length, 7);
for (const [game, runs] of Object.entries(data.arcade)) {
  const all = reports.arcadeScores(runs);
  assert.equal(all.episodes, 24);
  const ref = sets.summary[game];
  for (const [key, mean] of Object.entries(ref.mean_scores)) {
    assert(Math.abs(all.scores[key] - mean) < 1e-6);
  }
  assert(Math.abs(all.share - ref.main_fraction) < 1e-6);
  for (let i = 0; i < 3; i++) {
    const source = sets.runs.find((r) => r.game === game && r.seed === i);
    const view = reports.arcadeScores(runs, i);
    assert.equal(view.episodes, 8);
    assert.equal(view.main[0], source.calibration.main);
    assert.deepEqual(JSON.parse(JSON.stringify(runs[i].scores)), source.scores);
    assert.deepEqual([...runs[i].steps], source.calibration.usage);
  }
}
assert.deepEqual(JSON.parse(JSON.stringify(data.pinball)), result("pinball-replay"));
for (const run of data.pinball.runs) {
  for (let move = 0; move <= run.steps; move++) {
    const state = reports.pinballFrame(run, move);
    assert.equal(state.position, run.states[move]);
    assert.equal(state.action, run.actions[move - 1] ?? null);
    assert.equal(state.option, run.options[move - 1] ?? null);
    assert.equal(state.decisions.length, run.starts.filter((s) => s < move).length);
    if (move === run.steps) {
      assert.equal(state.decisions.length, run.calls);
      assert.equal(state.switches.length, run.switches);
    }
  }
}
console.log("Verified all seven games, 21 fits and four Pinball traces against the raw records.");

const htmlIds = Array.from(load("index.html").matchAll(/\sid="([^"]+)"/g), (m) => m[1]);
assert.equal(htmlIds.length, new Set(htmlIds).size, "repeated element ID");
const arcadeMenu = vm.runInNewContext(load("engine.js") + "\narcadeMenu");
const launches = result("launches");
for (const record of launches) {
  const episode = data.arcade[record.game][record.seed].episode;
  assert.deepEqual(JSON.parse(JSON.stringify(episode)), record.episode);
  assert.equal(episode.trace.length, episode.launches);
}
const menus = result("menus");
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
let tested = 0;
for (const record of menus.runs) {
  const run = data.arcade[record.game][record.seed];
  assert.deepEqual(JSON.parse(JSON.stringify(run.masks)), record.masks);
  assert.deepEqual(JSON.parse(JSON.stringify(run.test)), record.test);
  for (let m = 1; m <= 255; m++) {
    const r = arcadeMenu(run, m), expected = record.scores[m - 1];
    assert.deepEqual([...r.scores], expected);
    assert.deepEqual([...r.full], record.scores[254]);
    assert.equal(r.baseline, mean(record.scores[254]));
    assert.equal(r.mean, mean(expected));
    assert.equal(r.fresh, mean(record.test.selected));
    assert.equal(r.freshAll, mean(record.test.full));
    assert.equal(r.ids.reduce((a, i) => a + (1 << i), 0), m);
    assert.equal(r.picked.reduce((a, i) => a + (1 << i), 0), record.masks.selected);
    assert.equal(r.wins, expected.filter((s, i) => s > record.scores[254][i]).length);
    assert.equal(r.ties, expected.filter((s, i) => s === record.scores[254][i]).length);
    tested++;
  }
}
for (const m of [-1, 0, 1.5, 256]) assert.throws(() => arcadeMenu(data.arcade.Hero[0], m));
assert.equal(tested, 5355);
console.log("Every arcade skill set matched its eight saved scores across 21 agents.");

const evaluateSkills = vm.runInNewContext(load("engine.js") + "\nscoreSkills");
const fit = result("subsets").runs.find((r) => r.seed === 10000);
for (let mask = 1; mask <= 255; mask++) {
  const score = evaluateSkills(data, mask);
  assert(Math.abs(score.success - fit.success_by_mask[mask - 1]) < 5.1e-9);
  assert(score.calls >= 1 && score.calls < score.moves);
}
for (const mask of [0, 256, -1, 0.5]) assert.throws(() => evaluateSkills(data, mask));
assert.throws(() => evaluateSkills(data, 1, "unknown"));
assert.throws(() => evaluateSkills(data, 1, "learned", 0));
console.log("All 255 learned subsets matched Python at the saved 100-move horizon.");
