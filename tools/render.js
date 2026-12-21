#!/usr/bin/env node
'use strict';

const fs = require('node:fs');
const { parse, render, toWav } = require('..');
const { version } = require('../package.json');

const demo = ['1:*ɕǐwei', '2:*qʰʷljilʔ', '3:*lhuiʔ', '4:*s.turʔ'];
const usage = [
  'ShokouTTS ' + version + ' · 规则兼容模式。OC26D 请用 python -m oc26d。',
  'node tools/render.js [输出.wav [音系编号:拟式 ...]] [参数]',
  'node tools/render.js water.wav',
  'node tools/render.js pair.wav ka kʰa --gap-ms 300',
  '无参数时把四家“水”的示例写入 demo.wav。无编号时按 0 号 IPA 子集解析。',
  '--rate 0.94   --pitch 124    --scale 1    --seed 1572535',
  '--gap-ms 250  仅在相邻两条之间插入静音',
  '--tone ˧      可另选 ˧˥ 或 ˥˩，默认使用自然起伏',
  '--allow-marked  同意试听有省略或存疑的拟式',
  '--force         允许覆盖同名 WAV 文件',
  '--help          显示帮助',
  '--version       显示版本'
].join('\n');

function run(args) {
  if (args.includes('--help') || args.includes('-h')) return console.log(usage);
  if (args.includes('--version')) return console.log(version);
  const options = {};
  const inputs = [];
  let force = false;
  let gapMs = 250;
  for (let i = 0; i < args.length; i++) {
    const key = args[i];
    if (key === '--force') force = true;
    else if (key === '--allow-marked') options.allowMarked = true;
    else if (['--rate', '--pitch', '--scale', '--seed', '--gap-ms', '--tone'].includes(key)) {
      const value = args[++i];
      if (!value || value.startsWith('--')) throw new Error(key + ' 缺少值');
      if (key === '--tone') options.tone = value;
      else if (key === '--gap-ms') gapMs = Number(value);
      else options[key.slice(2)] = Number(value);
    } else if (key.startsWith('-')) throw new Error('未知参数 ' + key);
    else inputs.push(key);
  }
  const out = inputs.shift() || 'demo.wav';
  if (!/\.wav$/iu.test(out)) throw new Error('请先给出扩展名为 .wav 的输出路径');
  const list = inputs.length ? inputs : demo;
  if (list.length > 256) throw new Error('一次最多演示 256 条拟式');
  const clips = list.map(item => {
    const match = item.match(/^(\d+):(.*)$/u);
    const plan = match ? parse(Number(match[1]), match[2]) : parse(0, item);
    if (!plan.ok) throw new Error(item + '　' + plan.why);
    if (plan.notes.length) console.error(item + '　' + plan.notes.join(''));
    const clip = render(plan, options);
    console.log([item, plan.ipa, clip.seconds.toFixed(3) + ' s'].join('\t'));
    return clip;
  });
  const wav = toWav(clips, gapMs);
  fs.writeFileSync(out, wav, { flag: force ? 'w' : 'wx' });
  console.log('已写入 ' + out);
}

try {
  run(process.argv.slice(2));
} catch (error) {
  console.error(error.code === 'EEXIST' ? '文件已存在，请另选路径或指定 --force' : error.message);
  process.exitCode = 1;
}
