// SPDX-License-Identifier: LicenseRef-MITNC-1.0
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const fs = require('node:fs');
const crypto = require('node:crypto');
const meta = require('../package.json');
const manifest = require('../sktts/manifest.json');
const root = path.resolve(__dirname, '../sktts');
const file = name => fs.readFileSync(path.join(root, name));
const digest = buf => crypto.createHash('sha256').update(buf).digest('hex');

test('发行版本、授权标记、控制权重和试听文件均与清单相符', () => {
  assert.equal(meta.version, manifest.version);
  assert.equal(meta.spdxLicenseId, manifest.license);
  const names = Object.keys(manifest.files);
  assert.equal(names.filter(f => f.endsWith('.safetensors')).length, 12);
  assert.equal(names.filter(f => f.endsWith('.wav')).length, 6);
  for (const name of names) {
    const bytes = file(name);
    assert.equal(bytes.length, manifest.files[name].bytes, name);
    assert.equal(digest(bytes), manifest.files[name].sha256, name);
  }
});

test('九种方案的 300 音与五组设备基准保持对应', () => {
  const buf = file('data/panel.json');
  const panel = JSON.parse(buf);
  assert.equal(panel.length, 300);
  assert.equal(new Set(panel.map(r => r.scheme)).size, 9);
  assert.equal(new Set(panel.map(r => JSON.stringify([r.ipa, r.tone]))).size, 300);
  assert.equal(panel.filter(r => r.tone).length, 170);
  for (const g of ['male', 'female']) {
    assert.equal(panel.filter(r => r.voice === g).length, 150);
  }
  for (const id of ['R110', 'R110-cpu', 'R116', 'R116-cpu', 'R124-cpu']) {
    const audit = JSON.parse(file('checks/' + id + '.json'));
    assert.equal(audit.panel, digest(buf));
    assert.equal(audit.version, id.split('-')[0]);
    assert.equal(audit.sha256.length, 300);
    assert.equal(audit.span.length, 300);
  }
});

test('三首五言诗的正文字序与合成谱一致', () => {
  const poems = JSON.parse(file('data/poems.json'));
  for (const id of ['tower', 'spring', 'snow']) {
    const {rows, info} = poems[id];
    assert.equal(rows.length, 20);
    assert.equal(rows.map(r => r.char).join(''), info.lines.join(''));
    assert.ok(rows.every(r => r.scheme === 'm2' && r.ipa === r.plan.ipa));
  }
});
