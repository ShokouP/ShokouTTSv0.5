# ShokouTTS 1.0 β · 古汉语拟音合成

上古「東」`tˤoŋ` 和中古「東」`tuŋ` 的主元音、声母和音高有什么不同？SkTTS 提供同一组音标的男、女声试听、按音节重合成及五言绝句连读。系统按所选构拟方案作声音示意，音高与音色都有现代合成处理。

|需要什么|GitHub 下载|Hugging Face 下载|
|---|---|---|
|用浏览器试听|[300 音](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-300.html) · [三首五言诗](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-poems.html)|[300 音](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta-300.html?download=true) · [诗读](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta-poems.html?download=true)|
|本机合成，含固定主干、声线与 12 份控制权重|[完整推理包，347 MB](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-full.zip)|[完整推理包](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta-full.zip?download=true)|
|直接取音，31,203 组双声线和 30 份诗读|[无损音库，1.20 GB](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-voices.zip)|[无损音库](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta-voices.zip?download=true)|
|已有主干，保留 300 音面板和诗读|[原轻量包，12 MB](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta.zip)|[原轻量包](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SkTTS-1.0.0-beta.zip?download=true)|
|核对文件|[SHA-256](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SHA256SUMS-FULL.txt)|[SHA-256](https://huggingface.co/Shokou1/sktts1.0beta/resolve/main/SHA256SUMS-FULL.txt?download=true)|

[发行页](https://github.com/ShokouP/ShokouTTSv0.5/releases/tag/v1.0.0-beta) · [Hugging Face 模型页](https://huggingface.co/Shokou1/sktts1.0beta) · [选音说明](atlas/README.md) · [原 GPU 参考音清单](reference/INDEX.csv) · [本次复核](VALIDATION.json) · [评测与局限](sktts/EVALUATION.md) · [材料与许可](sktts/SOURCES.md)

完整包和无损音库分别下载。完整包已含合成所需的模型、音库读音计划和原参考 WAV。无损音库提供《汉藏语言对照大全》[v1.3.0](https://github.com/ShokouP/historical-linguistics-lab/releases/tag/v1.3.0) 实际选用的 62,406 条单音母带及整诗和分句。模型权重仍是 [db7803a](https://github.com/ShokouP/ShokouTTSv0.5/tree/db7803a495ec3532cec9c60ab9dd4b5472b79c9a) 的 β 版本。新增读音索引和重合成入口放在 `atlas/`。

下载两份 HTML 放在同一目录，在浏览器中打开即可互相切换。不同声线、分期和节奏可分别试听。页面已嵌入示例，无需安装 Python。

|五言诗|男声|女声|建议听辨|
|---|---|---|---|
|王之涣《登鹳雀楼》|[听男声](sktts/samples/tower-male.wav)|[听女声](sktts/samples/tower-female.wav)|「入海」中 /p/ 的收束与下一个声母的气流|
|孟浩然《春晓》|[听男声](sktts/samples/spring-male.wav)|[听女声](sktts/samples/spring-female.wav)|二三节奏和句末的收音|
|柳宗元《江雪》|[听男声](sktts/samples/snow-male.wav)|[听女声](sktts/samples/snow-female.wav)|「绝、灭、雪」三个入声韵脚|

## 快速复现

建议用 Python 3.10 独立环境。以下命令在解压后的完整包根目录执行。先取消已有的 `SKTTS_BACKBONE` 环境变量，以便使用随包的固定版本。第一步只需要标准库。安装 PyTorch、PyWORLD 等依赖时可能需要联网或编译工具。依赖就绪后推理可离线运行。

~~~sh
python verify_full.py
python -m pip install -r sktts/requirements.txt
python sktts/render.py --ids 97 98 99 100 --device cpu --save four
python atlas/render_pair.py --ipa tuŋ --tone 33 --save dong
python sktts/poetry.py --poem snow --voice female --timing both --save verse
~~~

进入 `four` 听「東、董、凍、啄」。`dong` 含同一读音的两种声线。`verse/snow/female` 中的 `classic.wav` 与 `aligned.wav` 可比较两种节奏。每次请选择一个新目录。

直接克隆本仓库时，运行 `python -m pip install -r sktts/requirements.txt`，再运行 `python sktts/prepare.py` 和 `python sktts/verify.py`。Git 仓库和原轻量包需由准备脚本按固定版本取得单独许可的 Kokoro 资产。轻量包只带原先的单音和诗读入口。也可运行 `hf download Shokou1/sktts1.0beta --exclude "*.zip" --local-dir sktts-beta` 取得带主干的文件树。请把 Hub CLI 和渲染依赖安装在各自的环境中。

只取音频时，下载音库 ZIP 与 [pick.py](https://raw.githubusercontent.com/ShokouP/ShokouTTSv0.5/main/atlas/pick.py) 到同一目录。运行 `python pick.py --bank SkTTS-1.0.0-beta-voices.zip --panel 97 --save masters` 即可取得一对无损 WAV。无需展开整个音库。

## 能做什么

- 单音面板共 300 种读式，涉及 239 个字、9 套方案。男、女声各占 150 条。原面板每条固定一份参考声线，配套音库另有全部 300 组的双声线版本。上古与中古分别保留各自的标记规则。
- 五言整句使用潘悟云切韵音系。三首诗都有男、女声，支持输入同一格式、已校音的四句五言谱。暂未提供任意汉字自动选读、文言分词或长文朗读。
- R110 是默认单音模型，R116 用于诗句的央元音处理。声学主干采用冻结的 [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)。本项目训练了起音、韵尾、音质和节奏控制层。男、女声使用固定的合成声线组合，共用主干。
- 这是研究候选版。170 个标调样本的音高验收只检查预设走势。-t、-ŋ、塞擦音和部分央元音仍可能失真。古代实际调值、个别字的音义取舍和朗读韵律都存在不确定性。

[推理参数与自定义五言谱](sktts/README.md)　·　[训练曲线 CSV](sktts/evaluation/loss.csv)　·　[测量说明](sktts/EVALUATION.md)

## 既有接口

仓库地址保留 ShokouTTSv0.5，方便沿用已有链接。原 OC26D、规则合成、Node.js API 与命令行保持兼容。1.0 Beta 使用独立的 Python 入口，应用音库通过独立版本发布。

[0.7 使用说明](OC26D.md)　·　[Node.js API](API.md)　·　[OC26D 资料与权重](oc26d/SOURCES.md)　·　[历史发行版](https://github.com/ShokouP/ShokouTTSv0.5/releases/tag/v0.7.0)

## 许可

© 2026 一安（ShokouP）。自有部分采用 [MITNC-1.0](LICENSE)（`LicenseRef-MITNC-1.0`），含使用者限制，不符合 OSI 的开源定义。请保留完整许可和上游署名。声学主干、数据及其他第三方材料分别遵循原许可，详见 [NOTICE](NOTICE.md) 和[来源表](sktts/SOURCES.md)。
