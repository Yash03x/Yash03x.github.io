// Evaluate a batch in the same JavaScript environment as the replay tests.
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const vm = require('node:vm');

const load = name => readFileSync(join(__dirname, '..', 'demo', name), 'utf8');
const plan = vm.runInNewContext(
  load('data.js') + '\n' + load('engine.js') + '\nfourRooms(roomsData).customPlan',
  { atob, Math }
);
const cases = JSON.parse(readFileSync(0, 'utf8'));
const plans = cases.map(config => {
  const { policy, value } = plan(config);
  return { policy: Array.from(policy), value: Array.from(value) };
});
process.stdout.write(JSON.stringify(plans));
