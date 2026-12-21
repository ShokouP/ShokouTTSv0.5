# SkTTS v0.7 的规则前端

[返回首页](README.md) · 兼容 v0.5.0 · CommonJS · 直接调用规则接口不会执行 OC26D

## 先区分输入和输出

输入是一条按指定方案书写的拟式。解析器先处理记号，再把音段及附标交给合成器。返回的 `ipa` 概括演示串，边界和省略等信息另存在 `parts`、`notes` 中。若要重放某次试验，请同时保存原拟式、音系编号和合成选项。只存 `ipa` 可能丢失决定发音的边界。

```js
const { parse, makeScore, render, toWav } = require('./');
const plan = parse(0, 'kʰaːk');
if (!plan.ok) throw new Error(plan.why);
const options = { rate: 0.85, pitch: 128, seed: 31 };
const score = makeScore(plan, options);
console.table(score.spans);
const clip = render(plan, options);
const wav = toWav(clip);
console.log(clip.seconds, wav.length);
```

### `parse(system, text, flag = '')`

`system` 为整数，`text` 和 `flag` 为字符串。编号名称也可以从导出的只读数组 `systems` 查询。

| 编号 | 记号 | 编号 | 记号 |
|---|---|---|---|
| 0 | 国际音标子集 | 7 | 许思莱后汉音 |
| 1 | 王力系 | 8 | 许氏混编 |
| 2 | 郑张尚芳 | 9 | 周法高 |
| 3 | 许思莱 OCM | 10 | 金理新 |
| 4 | 白一平、沙加尔 | 11 | 斯塔罗斯金·晚期上古 |
| 5 | 李方桂 | 12 | 斯塔罗斯金·诗经韵脚 |
| 6 | 白一平 1992 系 | | |

编号选择已有的记号处理规则。各方案均只覆盖部分记法，某些方案沿用通用音段处理。库内没有字头索引或自动判别方案的功能。

- **成功**时，`ok` 为真。`sys`、`label`、`raw` 分别保留编号、方案名和原串。`parts` 按发音顺序列出音段，`first` 是主要元音在数组中的下标，从 0 算起。`parts[i]` 包含字符 `c`、附标串 `mods`、元音标记 `v`、前有边界标记 `sep`，部分记录还有 `weak`、`aff` 或 `final`。
- **检查说明**时请读 `notes` 数组。`partial` 提示有未明确的成分遭省略，`uncertain` 提示候选或存疑。即使二者为假，`notes` 仍可能记录近似处理。
- **失败**时，`ok` 为假，`why` 给出原因。类型错误抛出 `TypeError`。可选的来源标记 `ⓧ` 或 `Ⓧ` 会令解析失败，`Ⓛ` 添加后世拟音提示。
- 每次接收一个拟式，原串长度上限为 68 个 UTF-16 编码单元。处理后最多 18 个音段，须有 1 至 4 个元音音段。不能混入斜杠分隔的候选、空格或释义。0 号允许将清晰的音标串写在一对外层方括号内。
- 只支持有限的附标组合。输入先执行 NFC 规范化，例如 `a` 加组合鼻化符可能合为 `ã`，当前解析器会拒绝这个字符。等长字母串也可能因边界而发音不同，例如 `tsɐ` 和 `t.sɐ`。声调请另外指定。

### `makeScore(plan, options = {})`

传入成功解析的对象。返回排程的 `segments`、总时长 `ms`、末段休止前的时刻 `end`、主元音下标 `first` 和主元音长音标记 `long`。`spans` 按音段记录 `phone`、`start`、`end`，时间单位为毫秒。一个塞音可分成闭塞、爆破、送气等多个小段，因此 `segments` 与 `spans` 的长度可能不同。表中的时间来自排程，未做波形强制对齐。

### `render(plan, options = {})`

返回 `{ samples, sampleRate, spans, seconds }`。`samples` 为单声道 `Float32Array`，`sampleRate` 恒为 24000，`seconds` 用实际帧数除以采样率计算。一次合成不得超过 8 秒。传入失败的解析结果、未经允许的存疑计划、未知参数或越界值会抛错。

| 选项 | 默认值 | 范围和作用 |
|---|---|---|
| `rate` | 0.94 | 0.55 至 1.45。数值越大语速越快。爆破段的时长缩放幅度小于其他段。 |
| `pitch` | 124 | 80 至 208 Hz。基准音高随时间曲线和声门收紧变化。 |
| `scale` | 1 | 0.89 至 1.19。缩放声道共振峰频率。 |
| `seed` | 1572535 | 1 至 4294967295 的整数。每次渲染从这个种子生成气流噪声和周期扰动。 |
| `tone` | 空字符串 | 默认保留模型的基频起伏。可指定 `˧`、`˧˥`、`˥˩` 中的一条示意曲线。 |
| `allowMarked` | false | 仅在检查过省略或存疑说明后设为 true。不能使解析失败的串变得可用。 |

`defaults` 导出上表默认参数。`makeScore` 和 `render` 都校验它们，排程阶段只有 `rate` 改变时长。音高曲线用于对比实验，不自动推断历史声调。

### `toWav(clipOrArray, gapMs = 250)`

传入一条 `render` 的返回值或非空数组。返回 Node.js `Buffer`，含 44 字节 RIFF/WAVE 头和 16 位小端有符号 PCM。间隔取 0 至 5000 的整数毫秒。只在两条之间插入零采样。单条仍保留声学模型固有的起止休止段。

量化采用 `Math.round(32767 * sample)`。每个样本须有限且位于 [-1, 1]。合成器内已有平滑增益、峰值限制和终端滤波，写 WAV 时不再归一化。

## 命令行

```sh
node tools/render.js out.wav '2:*qʰʷljilʔ' '4:*s.turʔ' --gap-ms 180
node tools/render.js rise.wav '0:kaː' --tone '˧˥' --scale 1 --seed 31
node tools/render.js --version
```

输出路径是第一个位置参数，扩展名须为 `.wav`。省略所有位置参数时写入 `demo.wav`。无输入拟式时使用首页的四条例子。一次最多 256 条。输出目录须已存在。

`--rate`、`--pitch`、`--scale`、`--seed`、`--tone` 后用空格接值。整组共享同一设置。`--gap-ms` 设置间隔，`--allow-marked` 表示允许播放省略或存疑的读法，`--force` 允许覆盖。为保证复现，CLI 不读取语速、音高或共振峰环境变量。标准输出列出每条输入、演示串与秒数，标准错误流写出近似处理或失败原因。失败退出码为 1。

## 引擎与验证范围

解析和合成核心是两份可独立加载的脚本。按顺序加载 `engine/notation.js`、`engine/voice.js` 会在全局对象上注册 `HZNotation`、`HZVoice`，包括首次在 Node.js 中引入本包时。宿主若已使用同名全局变量，应隔离运行环境。上面的 CommonJS 接口负责点读参数、边界校验与 WAV 写出。直接使用底层 `HZVoice.render` 时应显式提供 `{ rate: 0.94, pitch: 124, scale: 1, seed: 1572535 }` 才能匹配这里的点读默认值。

模型以周期性的声门脉冲和噪声作激励，按短时间窗调整五级共振器。爆破和摩擦使用单独的噪声滤波。咽化、清化和声门收紧只是有限的声学近似。解析器识别的某些附标在特定音段上没有独立的合成分支。

[回归测试](test/engine.test.js)对四条“水”分别核对帧数与 PCM 的 SHA-256 摘要，并以自拟音节做时长、能量和相对音高检查。[命令行测试](test/cli.test.js)比较 API 和 CLI 输出及异常行为。在 Node.js 24.20.0、Windows x64 上核对了参考字节。更换 JavaScript 数学函数实现或处理器后，浮点舍入可能造成细微差别。摘要比对验证程序输出的一致性，不能验证历史读音的真实性。
