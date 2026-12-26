# SkTTS 1.0 Beta　古汉语拟音合成

同一个「東」在上古和中古怎样读？「清」的字头怎样从摩擦过渡到送气？这个版本提供 300 个有构拟依据的读音和三首五言诗，能逐字听，也能按句比较两种节奏。输出为 24 kHz、16 位单声道 WAV。素材准备好后，推理在本机完成，无需云端语音服务或密钥。

[古诗点读页下载](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-poems.html)　·　[300 音点读页下载](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta-300.html)　·　[代码与控制权重](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v1.0.0-beta/SkTTS-1.0.0-beta.zip)　·　[Hugging Face](https://huggingface.co/Shokou1/sktts1.0beta)　·　[评测与局限](sktts/EVALUATION.md)　·　[来源与许可](sktts/SOURCES.md)

下载两份 HTML 放在同一目录，在浏览器中打开即可互相切换。300 音页比较本项目的 R110 原 GPU 样本与旧版，古诗页提供两种连读和逐字对照。点击诗句旁的三角可以试听整句，点击单字可查看反切、拟音和教学调值。切换男声、女声或节奏会留在同一句。页面中已经放入全部示例音频。

|五言诗|男声|女声|建议听辨|
|---|---|---|---|
|王之涣《登鹳雀楼》|[听男声](sktts/samples/tower-male.wav)|[听女声](sktts/samples/tower-female.wav)|「入海」中 /p/ 的收束与下一个声母的气流|
|孟浩然《春晓》|[听男声](sktts/samples/spring-male.wav)|[听女声](sktts/samples/spring-female.wav)|二三节奏和句末的收音|
|柳宗元《江雪》|[听男声](sktts/samples/snow-male.wav)|[听女声](sktts/samples/snow-female.wav)|「绝、灭、雪」三个入声韵脚|

## 快速复现

推荐使用独立的 Python 3.10 环境。下列命令在仓库或独立发行包的根目录执行。首次准备需要联网下载另行许可的声学底座和必要模块，程序按固定版本及 SHA-256 核对。已有文件摘要不符时会停止。

~~~sh
cd sktts
python -m pip install -r requirements.txt
python prepare.py
python render.py --ids 97 98 99 100 --save output-tones
python poetry.py --poem snow --voice female --timing both --save output-snow
~~~

进入 `output-tones` 听「東、董、凍、啄」。进入 `output-snow/snow/female` 听 `classic.wav` 和 `aligned.wav`，同名 JSON 列出了每句及每字的计划边界。每轮请使用新目录。

## 能做什么

- 单音面板共 300 种读式，涉及 239 个字、9 套方案。男、女声各占 150 条。同一读音没有成对录齐两种声音。上古与中古分别保留各自的标记规则。
- 五言整句使用潘悟云切韵音系。三首诗都有男、女声，支持输入同一格式、已校音的四句五言谱。暂未提供任意汉字自动选读、文言分词或长文朗读。
- R110 是默认单音模型，R116 用于诗句的央元音处理。声学主干采用冻结的 [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)。本项目训练了起音、韵尾、音质和节奏控制层。男、女声使用固定的合成声线组合，共用主干。
- 这是研究候选版。170 个标调样本的音高验收只检查预设走势。-t、-ŋ、塞擦音和部分央元音仍可能失真。古代实际调值、个别字的音义取舍和朗读韵律都存在不确定性。

[推理参数与自定义五言谱](sktts/README.md)　·　[训练曲线 CSV](sktts/evaluation/loss.csv)　·　[测量说明](sktts/EVALUATION.md)

## 既有接口

仓库地址保留 ShokouTTSv0.5，方便沿用已有链接。原 OC26D、规则合成、Node.js API 与命令行保持兼容。1.0 Beta 使用独立的 Python 入口，原有点读应用不会因本次发布自动替换音频。

[0.7 使用说明](OC26D.md)　·　[Node.js API](API.md)　·　[OC26D 资料与权重](oc26d/SOURCES.md)　·　[历史发行版](https://github.com/ShokouP/ShokouTTSv0.5/releases/tag/v0.7.0)

## 许可

© 2026 一安（ShokouP）。自有部分采用 [MITNC-1.0](LICENSE)（`LicenseRef-MITNC-1.0`），含使用者限制，不符合 OSI 的开源定义。请保留完整许可和上游署名。声学主干、数据及其他第三方材料分别遵循原许可，详见 [NOTICE](NOTICE.md) 和[来源表](sktts/SOURCES.md)。
