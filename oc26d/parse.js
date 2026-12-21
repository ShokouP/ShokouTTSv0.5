'use strict';
const query = require('node:fs').readFileSync(0, 'utf8');
const plan = require('../index.js').parse(0, query);
if (!plan.ok || plan.partial || plan.uncertain) {
  process.stderr.write(plan.why || 'Use an unambiguous transcription without omitted material.');
  process.exitCode = 2;
} else {
  process.stdout.write(JSON.stringify(plan));
}
