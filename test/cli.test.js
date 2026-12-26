'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { spawnSync } = require('node:child_process');
const { parse, render, toWav } = require('..');

const cli = path.resolve(__dirname, '../tools/render.js');
function inFolder(t) {
  const dir = fs.mkdtempSync(path.join(__dirname, '.render-'));
  const file = path.join(dir, 'sample.wav');
  t.after(() => {
    if (fs.existsSync(file)) fs.unlinkSync(file);
    fs.rmdirSync(dir);
  });
  return {
    file,
    run(...args) {
      const result = spawnSync(process.execPath, [cli, ...args], { cwd: dir, encoding: 'utf8' });
      if (result.error) throw result.error;
      return result;
    }
  };
}

test('CLI 默认四个拟式，只有三个静音间隔', t => {
  const { file, run } = inFolder(t);
  const result = run(file);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stderr, /清化/);
  const wav = fs.readFileSync(file);
  assert.equal(wav.length, 44 + (12781 + 18419 + 11388 + 14565 + 3 * 6000) * 2);
});

test('命令行与 API 相同，拒绝意外覆盖', t => {
  const { file, run } = inFolder(t);
  const args = [file, 'ŋa', 'kʰaːk', '--gap-ms', '130', '--pitch', '141',
    '--rate', '0.84', '--scale', '1.12', '--seed', '29', '--tone', '˧˥'];
  const result = run(...args);
  assert.equal(result.status, 0, result.stderr);
  const settings = { rate: 0.84, scale: 1.12, pitch: 141, tone: '˧˥', seed: 29 };
  const clips = ['ŋa', 'kʰaːk'].map(x => render(parse(0, x), settings));
  const expected = toWav(clips, 130);
  assert.deepEqual(fs.readFileSync(file), expected);
  assert.notEqual(run(file, 'pa').status, 0);
  assert.deepEqual(fs.readFileSync(file), expected);
  assert.equal(run(file, 'pa', '--force').status, 0);
  assert.deepEqual(fs.readFileSync(file), toWav(render(parse(0, 'pa'))));
});

test('CLI 遇到非法输入不留下半成品，允许明确选择存疑读法', t => {
  const { file, run } = inFolder(t);
  assert.match(run('--help').stdout, /--allow-marked/);
  assert.equal(run('--version').stdout.trim(), require('../package.json').version);
  for (const args of [['ka', 'ɯ/ʊ'], ['4:*C.ka'], ['8:'], ['--bad'],
    ['--pitch', 'bad'], ['--gap-ms'], ['--rate', '0'], ['--tone', '˩']]) {
    assert.equal(run(file, ...args).status, 1);
    assert.equal(fs.existsSync(file), false);
  }
  assert.equal(run(file, '4:*C.ka', '--allow-marked').status, 0);
  assert.deepEqual(fs.readFileSync(file), toWav(render(parse(0, 'ka'))));
});
