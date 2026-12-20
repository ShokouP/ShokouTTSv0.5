# ShokouTTSv0.5

这是 [汉藏语言对照大全](https://github.com/ShokouP/historical-linguistics-lab) 制作拟音点读素材所用的离线规则式语音合成器。输入一个拟音或音标串，得到一段 24 kHz 单声道 WAV。想听清送气或元音长短的区别，可以只改一个符号，再把两段声音放在一起比较。

**0.5.0 使用声源与共振峰模型。** 音段、时长、基频和滤波参数由程序给定。本版没有训练权重、录音库或联网请求。后续模型训练将单独开展。

## 一分钟试听

使用 Node.js 18.17 或更高版本。在项目根目录运行，无需安装依赖。

```sh
node tools/render.js water.wav
node tools/render.js pair.wav ka kʰa kaː --gap-ms 300
npm test
```

第一条按下表顺序生成四家“水”。第二条用三个自拟音节比较不送气、送气和长元音。再次写入同名文件须加 `--force`。若命令行终端显示特殊字符有误，请检查是否使用 UTF-8。

| 音系 | 原拟式 | 本版演示串 | 需要留意的处理 |
|---|---|---|---|
| 1 · 王力系 | `*ɕǐwei` | `ɕjwei` | 这里把 ǐ 处理成短介音 [j]。 |
| 2 · 郑张尚芳 | `*qʰʷljilʔ` | `qʰʷljilʔ` | 送气、圆唇和后续音段由规则分配时长，连续发音的协调方式有多种可能。 |
| 3 · 许思莱 OCM | `*lhuiʔ` | `l̥uiʔ` | 此处的 lh 按清化的边音演示。 |
| 4 · 白一平、沙加尔 | `*s.turʔ` | `sturʔ` | 点号作为边界保留在分析结果中，不在 s 和 t 之间补元音。 |

星号表示拟构。表中仅取同一字头的四个引例，按各自的记号约定解读。播放时，每个方案都用了同一套合成器。听感能帮助定位差别，无法据此判定哪一家更接近实际古音。这里没有历史录音或专家听辨鉴定。请结合相应学者的原作理解拟式。

## 单独生成一个版本

```sh
node tools/render.js one.wav '3:*lhuiʔ'
node tools/render.js slow.wav '4:*s.turʔ' --rate 0.76 --pitch 112
node tools/render.js --help
```

在 PowerShell 或 POSIX shell 中，给含星号的输入加单引号。Windows 命令提示符请用双引号。省去编号时只按本版支持的 IPA 子集解析。程序不负责从汉字查找读音。多个候选须分开传入。

## 在自己的程序里使用

```js
const fs = require('node:fs');
const tts = require('./');
const plan = tts.parse(3, '*lhuiʔ');
if (!plan.ok) throw new Error(plan.why);
console.log(plan.ipa, plan.notes);
const clip = tts.render(plan);
console.table(clip.spans);
fs.writeFileSync('one-api.wav', tts.toWav(clip), { flag: 'wx' });
```

参见 [API 说明、音系编号和模型限制](API.md)。原始脚本位于 [engine/notation.js](engine/notation.js) 与 [engine/voice.js](engine/voice.js)。命令行实现在 [tools/render.js](tools/render.js)。

## 如何复现

`node --test` 或 `npm test` 会检查四条示例的 PCM 摘要、WAV 结构、输入校验、音段时长、相对音高与命令行行为。默认参数与点读批处理一致。单条音频写入前没有额外的增益调整或补尾静音。多条连播时只在相邻两条之间增加间隔。

本项目使用 [MIT 许可](LICENSE)，版权所有 © 2026 ShokouP。各家拟音作为学术引例列出，本项目不包含其词表或著作。

