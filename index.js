'use strict';

// Keep the two standalone browser scripts unchanged. Capture their handles once.
require('./engine/notation.js');
require('./engine/voice.js');
const notation = globalThis.HZNotation;
const voice = globalThis.HZVoice;
const sampleRate = voice.sampleRate;
const systems = Object.freeze([...notation.name]);
const defaults = Object.freeze({
  rate: 0.94, pitch: 124, scale: 1, seed: 1572535, tone: '', allowMarked: false
});

function parse(system, text, flag = '') {
  if (!Number.isInteger(system)) throw new TypeError('音系编号须为整数');
  if (typeof text !== 'string' || typeof flag !== 'string') {
    throw new TypeError('拟式和标记须为字符串');
  }
  return notation.parse(system, text, flag);
}

function range(key, value, min, max) {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(key + ' 超出范围 ' + min + ' ～ ' + max);
  }
}

function prepare(plan, options) {
  if (!plan?.ok) throw new Error(plan?.why || '缺少成功解析的拟式');
  for (const key of Object.keys(options)) {
    if (!Object.hasOwn(defaults, key)) throw new Error('未知参数 ' + key);
  }
  const opts = { ...defaults, ...options };
  range('rate', opts.rate, 0.55, 1.45);
  range('pitch', opts.pitch, 80, 208);
  range('scale', opts.scale, 0.89, 1.19);
  if (!Number.isInteger(opts.seed) || opts.seed < 1 || opts.seed > 0xffffffff) {
    throw new RangeError('seed 须为 1 ～ 4294967295 的整数');
  }
  if (!['', '˧', '˧˥', '˥˩'].includes(opts.tone)) {
    throw new RangeError('tone 只接受空字符串、˧、˧˥ 或 ˥˩');
  }
  if (typeof opts.allowMarked !== 'boolean') throw new TypeError('allowMarked 须为布尔值');
  if ((plan.partial || plan.uncertain) && !opts.allowMarked) {
    throw new Error('拟式有省略或存疑，需明确允许演示。' + plan.notes.join(''));
  }
  return [{ ...plan, tone: opts.tone }, opts];
}

function makeScore(plan, options = {}) {
  return voice.makeScore(...prepare(plan, options));
}

function render(plan, options = {}) {
  return voice.render(...prepare(plan, options));
}

// The original batch pipeline rounds each sample exactly once, without extra gain.
function toWav(clips, gapMs = 250) {
  const sequence = Array.isArray(clips) ? clips : [clips];
  if (sequence.length === 0) throw new RangeError('需要至少一条音频');
  range('gapMs', gapMs, 0, 5000);
  if (!Number.isInteger(gapMs)) throw new RangeError('gapMs 须为整数毫秒');
  const gapSamples = gapMs * sampleRate / 1000;
  let frames = gapSamples * (sequence.length - 1);
  for (const clip of sequence) {
    if (clip?.sampleRate !== sampleRate || !(clip.samples instanceof Float32Array) ||
        clip.samples.length === 0) {
      throw new TypeError('需要 render() 生成的 24 kHz 单声道音频');
    }
    frames += clip.samples.length;
  }
  const bytes = frames * 2;
  if (bytes + 36 > 0xffffffff) throw new RangeError('超过 RIFF 长度限制');
  const wav = Buffer.alloc(44 + bytes);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(36 + bytes, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(sampleRate, 24);
  wav.writeUInt32LE(2 * sampleRate, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(bytes, 40);
  let offset = 44;
  for (let n = 0; n < sequence.length; n++) {
    if (n > 0) offset += 2 * gapSamples;
    for (const value of sequence[n].samples) {
      if (!Number.isFinite(value) || Math.abs(value) > 1) throw new RangeError('采样值超出 [-1, 1]');
      wav.writeInt16LE(Math.round(32767 * value), offset);
      offset += 2;
    }
  }
  return wav;
}

module.exports = { parse, makeScore, render, toWav, defaults, sampleRate, systems };
