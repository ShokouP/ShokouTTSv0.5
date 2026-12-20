'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { parse, makeScore, render, toWav, defaults, sampleRate, systems } = require('..');

// SHA-256 covers the mono PCM payload only, with the reference listening settings.
const water = [
  [1, '*ɕǐwei', 'ɕjwei', 12781, '57b78f637af0c14b9d3f9ceddad3452dc9781d887daf9cd06674684f6b49600a'],
  [2, '*qʰʷljilʔ', 'qʰʷljilʔ', 18419, 'e189b90c1b8faf4b8bcac5a22e6a8db76d9ddc3cf3c0e35f748139826278f45e'],
  [3, '*lhuiʔ', 'l̥uiʔ', 11388, 'd852fe4dfcd3a830529391eaccf97fc2ec01f30a5bb97314e4e15301c61c1880'],
  [4, '*s.turʔ', 'sturʔ', 14565, '40c7e3184afe62ad2f3adf012b8e48e27816426491dcf1b3d47fb6044f3f281f']
];

for (const [id, raw, ipa, frames, digest] of water) {
  test('“水” ' + systems[id] + ' 的解析、音量和逐样本回归', () => {
    const plan = parse(id, raw);
    assert.equal(plan.ok, true);
    assert.equal(plan.ipa, ipa);
    const result = render(plan);
    assert.equal(result.sampleRate, 24000);
    assert.equal(result.samples.length, frames);
    assert.equal(result.seconds, frames / sampleRate);
    let peak = 0;
    let energy = 0;
    for (const x of result.samples) {
      assert.ok(Number.isFinite(x));
      peak = Math.max(peak, Math.abs(x));
      energy += x * x;
    }
    const rms = Math.sqrt(energy / frames);
    assert.ok(peak >= 0.12 && peak <= 1);
    assert.ok(rms >= 0.01 && rms <= 0.5);
    const pcm = toWav(result).subarray(44);
    assert.equal(createHash('sha256').update(pcm).digest('hex'), digest);
  });
}

test('显式选择解析规则，保留音节分界和附标解释', () => {
  assert.equal(systems.length, 13);
  assert.equal(parse(0, '[ɡɒ]').ipa, 'ɡɒ');
  assert.equal(parse(0, 'lhuiʔ').ipa, 'lhuiʔ');
  assert.match(parse(3, '*lhuiʔ').notes[0], /清化/);
  assert.equal(parse(4, '*s.turʔ').parts[1].sep, true);
  assert.equal(parse(0, 't͡sɐ').parts[0].aff, true);
  assert.equal(parse(0, 't.sɐ').parts[0].aff, undefined);
  assert.equal(parse(3, '*tâ').ipa, 'ta');
});

test('拒绝歧义串、无核音节、未知记号、过长输入和标误项', () => {
  const forms = [[0, 'ka/ku'], [0, 'ka ku'], [0, 'kt'], [0, 'aːː'], [0, 'a#'],
    [0, 'a˥'], [0, 'a-.n'], [0, 'a'.repeat(69)], [0, '(p)a'], [4, '*[ka'],
    [1, '*ku', 'ⓧ'], [13, 'kɛ'], [0, '水']];
  for (const input of forms) {
    const plan = parse(...input);
    assert.equal(plan.ok, false);
    assert.ok(plan.why);
    assert.throws(() => render(plan));
  }
  assert.throws(() => parse(null, 'ka'), TypeError);
  assert.throws(() => parse(0, 12), TypeError);
});

test('存疑和部分省略默认停下，明确同意后可听到所取近似值', () => {
  for (const [sys, raw] of [[4, '*C.ka'], [4, '*[s]i'], [2, '*kʰu?']]) {
    const plan = parse(sys, raw);
    assert.ok(plan.partial || plan.uncertain);
    assert.throws(() => render(plan), /存疑/);
    assert.throws(() => makeScore(plan), /存疑/);
    assert.ok(render(plan, { allowMarked: true }).seconds > 0.1);
  }
});

test('时间轴连续，送气、长音、咽化、喉塞触发相应处理', () => {
  const score = x => makeScore(parse(0, x));
  const segment = (x, k) => score(x).segments.find(s => s.kind === k);
  const duration = (x, k) => segment(x, k).dur;
  assert.ok(duration('kʰa', 'aspiration') > duration('ka', 'aspiration') + 50);
  assert.ok(duration('kaː', 'vowel') > duration('ka', 'vowel'));
  assert.ok(segment('kˤa', 'vowel').f[1] < segment('ka', 'vowel').f[1]);
  assert.ok(segment('paʔ', 'glottal'));
  const timeline = score('ŋˤaːʔ');
  let end = 0;
  for (const seg of timeline.segments) {
    assert.equal(seg.start, end);
    assert.ok(seg.dur > 0);
    end += seg.dur;
  }
  assert.equal(timeline.ms, end);
  assert.equal(timeline.spans.length, 3);
  assert.equal(render(parse(0, 'ŋˤaːʔ')).samples.length, Math.ceil(end * sampleRate / 1000));
});

// A relative pitch check on a steady vowel. No corpus or pretrained estimator.
function centralPitch({ samples, sampleRate }) {
  const lo = Math.floor(samples.length * 0.35);
  const hi = Math.floor(samples.length * 0.59);
  let best = -Infinity;
  let bestLag;
  for (let lag = Math.ceil(sampleRate / 250); lag <= sampleRate / 90; lag++) {
    let cross = 0;
    let a = 0;
    let b = 0;
    for (let i = lo; i < hi; i++) {
      const x = samples[i];
      const y = samples[i + lag];
      cross += x * y;
      a += x * x;
      b += y * y;
    }
    const r = cross / Math.sqrt(a * b);
    if (r > best) {
      best = r;
      bestLag = lag;
    }
  }
  return sampleRate / bestLag;
}

test('测量合成波形中央的周期，检查基准音高设置生效', () => {
  const p = parse(0, 'aː');
  const low = centralPitch(render(p, { pitch: 100 }));
  const high = centralPitch(render(p, { pitch: 160 }));
  assert.ok(low > 96 && low < 120);
  assert.ok(high > 150 && high < 190);
  assert.ok(high / low > 1.45 && high / low < 1.75);
});

test('重复渲染可以复现，参数生效且不改动输入计划', () => {
  const p = parse(0, 'sa');
  const snapshot = JSON.stringify(p);
  const a = toWav(render(p));
  assert.deepEqual(a, toWav(render(p, defaults)));
  assert.deepEqual(a, toWav(render(p)));
  assert.notDeepEqual(a, toWav(render(p, { seed: 31 })));
  assert.notDeepEqual(a, toWav(render(p, { tone: '˧˥' })));
  assert.notDeepEqual(a, toWav(render(p, { scale: 1.08 })));
  assert.ok(render(p, { rate: 1.3 }).seconds < render(p, { rate: 0.8 }).seconds);
  assert.equal(JSON.stringify(p), snapshot);
});

test('参数拼写和范围检查', () => {
  const p = parse(0, 'pa');
  for (const opts of [{ pitch: 0 }, { rate: 1.5 }, { pitch: NaN }, { scale: Infinity },
    { seed: -1 }, { seed: 0 }, { seed: 0.5 }, { tone: '˦' }, { allowMarked: 1 }, { speed: 1 }]) {
    assert.throws(() => render(p, opts));
  }
});

test('WAV 头、端序、四舍五入、间隔和结尾', () => {
  const clip = { sampleRate, samples: Float32Array.of(-1, 0, 0.5, 1) };
  const x = toWav(clip);
  assert.equal(x.length, 52);
  assert.equal(x.toString('ascii', 0, 4), 'RIFF');
  assert.equal(x.readUInt32LE(4), x.length - 8);
  assert.equal(x.toString('ascii', 8, 16), 'WAVEfmt ');
  assert.equal(x.readUInt32LE(16), 16);
  assert.equal(x.readUInt16LE(20), 1);
  assert.equal(x.readUInt16LE(22), 1);
  assert.equal(x.readUInt32LE(24), 24000);
  assert.equal(x.readUInt32LE(28), 48000);
  assert.equal(x.readUInt16LE(32), 2);
  assert.equal(x.readUInt16LE(34), 16);
  assert.equal(x.toString('ascii', 36, 40), 'data');
  assert.equal(x.readUInt32LE(40), 8);
  assert.deepEqual([44, 46, 48, 50].map(o => x.readInt16LE(o)), [-32767, 0, 16384, 32767]);
  const joined = toWav([clip, clip], 25);
  assert.equal(joined.length, 44 + 16 + 1200);
  assert.deepEqual(joined.subarray(52, 1252), Buffer.alloc(1200));
  assert.deepEqual(joined.subarray(1252), x.subarray(44));
  assert.throws(() => toWav([]));
  assert.throws(() => toWav(clip, -1));
  assert.throws(() => toWav({ ...clip, sampleRate: 16000 }));
  assert.throws(() => toWav({ ...clip, samples: Float32Array.of(NaN) }));
  assert.throws(() => toWav({ ...clip, samples: Float32Array.of(2) }));
});
