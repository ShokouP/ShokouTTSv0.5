# 从 300 条面板到 31,203 组读音

这里提供配套应用 v1.3.0 的选音计划和便携推理入口，使用 SkTTS 1.0 β 的 R110 单音控制权重。男女声共享冻结的 Kokoro-82M 主干。面板覆盖 239 个字的 300 条读式，每条保留当时验收使用的一种声线。扩展音库按合成用音标和目标调值去重，共 31,203 组，每组各有男、女声。字数、读音组数、音频数分别统计。

## 从一个音节开始

在完整包的根目录运行。未指定 `--save` 时只查询，使用 Python 标准库。合成需要先安装 [Python 依赖](../sktts/requirements.txt)。默认使用 CPU。

~~~sh
python atlas/render_pair.py --ipa tuŋ
python atlas/render_pair.py --ipa tuŋ --tone 33 --voice both --save dong
python atlas/render_pair.py --panel 97 98 99 100 --save tones
python atlas/render_pair.py --ipa tˤoŋ --tone - --save old-dong
python atlas/render_pair.py --numbers 6893 14565 --voice female --save velars
~~~

`--numbers` 使用音库的配对编号，`--panel` 使用原 300 条的面板编号。音标中拉丁字母 g 和 IPA 的 ɡ 均可查询。多个选中项可按序合成。省略调值会列出该音标的所有选项，`--tone -` 只选没有预设调值的读法。每次指定一个新目录。输出包含 24 kHz 单声道 WAV 和记录读式、声线、时间区间、设备和摘要的 `run.json`。

`--device cuda` 沿用发布版的显存检查，见 [device123.py](../sktts/device123.py)。CPU 已足够完成示例。使用原 300 条的参考判定时，运行 `python sktts/render.py --panel --device cpu --verify`。跨设备生成结果会有差异。原始 GPU 参考见 [reference](../reference/INDEX.csv)，固定面板两套摘要分别位于 [R110.json](../sktts/checks/R110.json) 和 [R110-cpu.json](../sktts/checks/R110-cpu.json)。

## 直接提取成品

从 [GitHub](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-voices.zip) 或 [Hugging Face](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta-voices.zip) 取得独立音库，放到当前目录。以下两条命令只用 Python 标准库，无需解压音库或载入模型。

~~~sh
python atlas/pick.py --bank SkTTS-1.0.0-beta-voices.zip --ipa tuŋ --tone 33 --save masters
python atlas/pick.py --bank SkTTS-1.0.0-beta-voices.zip --verify
~~~

母带来自实际发布的 62,406 条单音和三首五言诗的 30 份整诗或分句。若需要与应用完全相同的编解码字节，请参阅音库中 `index.csv` 的 `app_codec` 和 `app_sha256`。应用对绝大多数单音采用有损压缩。音库使用压缩前的 WAV，核对时请看 `sha256` 列。

## 输入与边界

- [plans.jsonl](plans.jsonl) 每行是一组已验证的合成条件。`id` 是固定随机激励使用的标识。`parts` 依次记录基础符号、附加符号、元音和弱化标记。`controls` 保留实际选用的声线修正参数，其余声线按默认参数运行。无附加控制的读音仍有各自的音高和时长。
- [frontend.py](frontend.py) 复用产制时的清浊、送气、长元音、腭化与调值控制逻辑。实际渲染时 `ɢ`、`ɬ`、`ɮ` 分别近似为 `ɡ`、`sl`、`zl`。女声 /kɪ/ 和 /qɪ/ 采用观测到的周期起点来确定字头位置。程序读取既定参数，未重新执行产制时的多轮筛选。
- 输入限于表中的分音和调值组合。不同构拟体系可出现同一简式。需要分期、字头、出处或切换方案时请查[配套应用](https://github.com/ShokouP/historical-linguistics-lab/releases/tag/v1.3.0)。不随此包附加原词表、原始字头对照索引或真人语料。
- 这里的调值用于演示，拟音近似也受主干音素表、现代语料及人工规则限制。适合研究怎样实现一个给定的读法。语音自然度及古音有效性需要独立听辨和音韵学证据。参阅[验收结果](../sktts/EVALUATION.md)。

## 资料来源

语音和控制层的来源见 [SOURCES.md](../sktts/SOURCES.md)。发音条件基于高频字应用中已选的音节及自主拟音单元，已转写、合并同音并重新编号。Nulll / Qwert-ly 的文献上古音 PBOC 保留 [CC BY 4.0 及署名](../sktts/licenses/PBOC.txt)。切韵系等方案保留[原 MIT 许可](../sktts/licenses/MIT-upstream.txt)。另见[各方案参考和授权范围](https://github.com/ShokouP/historical-linguistics-lab/blob/v1.3.0/compare/other-sources.md)及[分期方法](https://github.com/ShokouP/historical-linguistics-lab/tree/v1.3.0/periods/late)。自有新增脚本按 [LicenseRef-MITNC-1.0](../LICENSE) 提供。
