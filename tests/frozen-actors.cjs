// Return scores for every menu. Python compares these with independent recurrences.
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');
const load = name => readFileSync(join(__dirname, '..', 'demo', name), 'utf8');
const score = vm.runInNewContext(
  load('data.js') + '\n' + load('engine.js') + '\n(mask, mode, h) => scoreSkills(roomsData, mask, mode, h)',
  { Math }
);
const results = {};
for (const mode of ['learned', 'each', 'never']) {
  results[mode] = Array.from({length:255}, (_, i) => score(i + 1, mode, 100));
}
process.stdout.write(JSON.stringify(results));
