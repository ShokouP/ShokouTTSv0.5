# SkTTS 1.0 Beta　许可与来源

© 2026 一安（ShokouP）

自有代码、自行训练的控制模块中作者享有许可权的部分、原创文档与本次合成示例中的原创部分，采用 [MIT + NO CLAUDE License 1.0](LICENSE)，标识 `LicenseRef-MITNC-1.0`。这份自定义许可包含使用者限制，不符合 OSI 的开源定义。复制和分发时请保留署名、完整许可及其第 2 节。

上游资料各自保留原版权和许可，项目许可不缩减原有授权。此前以 MIT 取得的内容继续适用[当时的 MIT 条款](LICENSE-MIT.txt)。[1.0 Beta 资料与处理](sktts/SOURCES.md)列出语料、构拟数据、外部模型与依赖。直接克隆源码或使用轻量包时应按准备脚本另取主干。完整推理包和 Hugging Face 文件树已包含原版声学模块、主干及六份声线，保留上游 [Apache-2.0 和署名](https://huggingface.co/Shokou1/sktts1.0beta/blob/main/sktts/vendor/UPSTREAM.md)。未附训练者原录音、参考系统音频、原始训练语料或个人说话人样本。

原有 OC26D 相关说明仅适用于 GitHub 仓库中的历史组件。1.0 Beta 独立下载包和模型仓库只含 1.0 Beta 系列。

[音库补充资料](atlas/README.md) 按音标和目标调值整理了合成读式及读音计划，未附配套软件的辞书原行和字头索引。

## SkTTS v0.7.0 许可、权重与音频说明

© 2026 一安（ShokouP）

本次变更起，作者有权按自定义条款许可的原创程序、模型设计、原创说明及新生成示意中的原创部分适用随附 [MIT + NO CLAUDE License 1.0](LICENSE)，标识 LicenseRef-MITNC-1.0。复制、分发时请保留本声明、适用的完整许可和第 2 节。该许可不符合 OSI 的开源定义。

[原 MIT 全文](LICENSE-MIT.txt)与原有署名继续保留。此前在原许可下取得的材料及其他人的贡献继续适用原条件。数据、外部词表、构拟形式、依赖、原录音及权重或输出中由他人享有权利的部分，分别适用上游条款，任何上游许可均不因项目许可而缩减。不得从本项目的许可推定对全部权重、原始数据或音频享有统一的再许可权。

[模型与来源](https://github.com/ShokouP/ShokouTTSv0.5/blob/main/oc26d/SOURCES.md)逐一列出署名、链接、处理和使用范围。PBOC 简式由 Nulll 的 26.11.21 版选取并转写，保留 CC BY 4.0。音节声学材料包括粵音資料集叢及 Conneau 等的 Google FLEURS，署名与原条件见该页。程序使用 Python、PyTorch、NumPy、SciPy、safetensors、PyWORLD、WORLD 与 Node.js。发布包不捆绑它们的二进制发行版，分别遵守其版权和许可。

试听文件为新的模拟波形。四尾示例按 nan、naŋ、nat、nak 排列，“水”按 Nulll 的 *stujʔ 制作。没有使用古代录音、实时语音服务或听众录音。
