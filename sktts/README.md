# SkTTS 1.0 Beta · 本机推理

[首页](../README.md)　·　[评测记录](EVALUATION.md)　·　[数据与署名](SOURCES.md)　·　[许可](../LICENSE)

开始前请进入本目录。只有准备模型和安装依赖时需要联网。若只想听示例，可直接打开 [GitHub 发行页](https://github.com/ShokouP/ShokouTTSv0.5/releases/tag/v1.0.0-beta) 下载古诗点读 HTML，保存到本机后双击。

## 环境与下载

推荐 Python 3.10，已在 Windows x64、Python 3.10.20 上运行。使用虚拟环境，把渲染环境和下载工具分开。不要将其他项目的模型目录直接并入本目录。

~~~sh
python -m venv .venv
~~~

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux/macOS 运行 `source .venv/bin/activate`。接着执行以下命令。

~~~sh
python -m pip install -r requirements.txt
python prepare.py
python prepare.py --verify-only
python verify.py
~~~

若找不到适用于本机的 PyWORLD 预编译包，安装时需要 C++ 编译工具。PyTorch 请选适合本机的发行包。参考环境是 2.12.1，发布时的 CPU 复测在其 cu130 构建上禁用 CUDA 运行。不同芯片、并行库和软件版本均可能影响位级结果。

`prepare.py` 会下载指定版本的模型、配置、声线、上游说明和 Python wheel 到 `vendor/`。模型本体约 327 MB，另有环境依赖。若多个工作目录共用文件，设置环境变量 `SKTTS_BACKBONE` 指向含 `v1/`、`pkg/` 和 `dist/` 的上级目录，准备和渲染时使用同一设置。原始模型与用户生成的输出都不应加入本仓库。离线运行前可再次执行 `python prepare.py --verify-only`。

## 先听四声和字头

~~~sh
python render.py --ids 97 98 99 100 --save output-four
python render.py --ids 269 274 --save output-pai
python render.py --model R124 --ids 110 166 227 --save output-air
python render.py --model R116 --ids 111 112 --save output-vowels
~~~

|参数|含义|
|---|---|
|`--ids`|[固定面板](data/panel.json)中的一组编号，取值 1–300。默认选「東、董、凍、啄」。269 和 274 对应宁继福方案的「白、百」。|
|`--model R110`|默认单音路径。区分送气、不送气，有单独的闭塞和韵尾控制。|
|`--model R116`|在 R110 上追加高央和中央元音校正，五言诗使用这一分支。|
|`--model R124`|仅 CPU 的复核选项。对所有送气塞擦音，将气流段的计划时长增加 12 毫秒。其他音的处理与 R110 相同。|
|`--save`|写入新目录，生成三位编号的 WAV 和 `run.json`。省略时只在内存中合成并报告对照结果。|
|`--panel`|逐条合成同一份 300 音面板，覆盖 `--ids`。|
|`--verify`|与本分支、本设备的参考 WAV 摘要和计划边界严格比较。有差异时退出码为 2。|
|`--device`|默认 `cpu`。R110、R116 支持显式请求 `cuda`，实际回退设备以终端输出为准。|

`WAV False` 表示文件与随附参考的字节有差异，`span False` 表示韵核计划区间不同。两者都不能直接解释为读错。每个声学条件只关联一个参考硬件记录。`checks/R110.json` 和 `R116.json` 是原 CUDA 基准，文件名带 `-cpu` 的是 CPU 基准。

## 复测固定面板

~~~sh
python render.py --model R110 --device cpu --panel --verify --save output-300
python -m pip install praat-parselmouth==0.4.7
python pitch_check.py output-300
~~~

第二步与第三步仅用于可选的音高检查。若精确摘要不同，`run.json` 仍记录实际合成结果，可继续做独立测量。该脚本核验 300 个文件的完整性和信号范围，然后用 Praat 分析 170 项有明确音高目标的韵核。其他 130 项不会被强制套调。变调、韵尾及听感的限制见[评测](EVALUATION.md)。

## 五言诗

~~~sh
python poetry.py --poem tower --voice male --timing classic --save output-tower
python poetry.py --poem snow --voice female --timing both --save output-snow
python poetry.py --poem spring --voice both --timing solo --save output-spring
~~~

`--poem` 可选 `tower`、`spring`、`snow` 或 `all`。`--voice` 可选 `male`、`female` 或 `both`。`--timing classic` 用整句编码和神经节奏控制，`aligned` 叠加弱对齐节奏网络，`both` 同时生成这两版。`solo` 按分立音节生成并附 20 个单字 WAV。`classic` 和 `aligned` 都先生成单字声学状态，再放到整句时间轴，一句五字连续解码一次。输出中包含全诗、四个单句与计划时间戳，时间戳不是人工标注的音界。

### 自备已校读的五言谱

先导出完整示例，用新目录运行。示例使用 UTF-8 JSON，路径和输出文件名由程序控制。

~~~sh
python -c "import json,pathlib; p=pathlib.Path; d=json.loads(p('data/poems.json').read_bytes()); p('my-score.json').write_text(json.dumps(d['snow'],ensure_ascii=False,indent=2),encoding='utf8')"
python poetry.py --score my-score.json --voice female --save output-custom
~~~

`info.lines` 是四句五言，`rows` 按全文顺序列 20 个已经消歧的读音。每项需要匹配的字头、音标、分段、调类和韵尾。入门时可先整体调换两个五字句，同时调换 `rows` 中对应的两个五项区块。换字请按相同的潘悟云方案重新核对 `ipa`、`plan.parts`、`plan.first`、`coda` 和 `tone`。仅改文字会造成音字错位，程序会拒绝明显的不一致。请使用可信的谱文件。

## 模块与训练材料

发行包带有 12 个本项目训练的 safetensors 文件。全部合计 11,486,460 字节，包含模型参数和缓冲区。`air58` 的两个子目录分别控制男女气声，`place76` 与 `closure88` 处理韵尾和入声，`vocal78` 调整音质变化，`schwa86` 与 `anchor91` 处理央元音，`onset92`、`edge101`、`reed106` 处理字头，`rhythm114` 与 `meter122` 处理整句。部分分支只加载其中一部分。`synthesis.py`、`poetry.py` 包含推理网络结构和合成控制。

[训练曲线](evaluation/loss.csv)记录十个组件的开发目标。各组件的单位不同，请在同一组件内比较。两个气声模块的选择步和摘要见各自的 `done.json`。

`fit122.py` 是新节奏网络的训练入口。它接收自备的 `train.npz`、`dev.npz` 和对应的 `train.json`、`dev.json`。NPZ 中的 float32 数组为 `cond[N,5,26]`（19 项音节特征和 7 项位置及停顿特征）、`target[N,5,5]` 与 `weight[N,5,5]`。目标依次为间距、带声宽度、相对强度、音域残差、相邻低谷。JSON 需要 `sha`（对应 NPZ 的 SHA-256）、`summary` 和 `files`，后者逐项含 `text` 和 `sample`，用于检查两组不重叠。`grid122.py` 和 `phase122.py` 分别定义条件与网络。只在新的实验目录运行 `python fit122.py my-experiment`，模型和日志会写到该目录。原始录音、说话人资料、句级训练缓存及其他组件的全套训练流程没有随包分发。现有权重足以进行离线推理。

## 显存与故障处理

本版默认走 CPU。显式请求 CUDA 时，`device123.py` 检查单卡的当前显存占用，按整卡 20 GiB 的目标上限预留 2 GiB 余量，PyTorch 缓存分配器另限最多 4 GiB，预算不足 1.5 GiB 时改用 CPU。读取不到计数器或多卡设备无法唯一对应时也优先使用 CPU。运行时余量过低会停止。外部进程仍能自行分配显存，这项检查无法控制整机其他应用。严格避免 GPU 占用时使用默认 CPU 路径。

[完整许可](../LICENSE)　·　[第三方来源与使用范围](SOURCES.md)
