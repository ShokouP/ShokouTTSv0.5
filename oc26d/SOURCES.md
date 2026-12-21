# SkTTS v0.7 模型与来源

2026 年 12 月 21 日　·　[推理说明](../README.md)　·　[版权与许可范围](../NOTICE.md)

## 推理所需的十个文件

|组件|权重|功能|
|---|---:|---|
|OC23C|3|由音节成分预测 96 帧频谱、周期性、基频和四段时长|
|OC26D|3|校正韵尾的频谱与过渡边界，保留基模的时长预测|
|OC13|1|用谐波及噪声激励重建波形，选用 131101 号 extra 方案|
|Stage 04|3|预测局部幅度，按固定系数 0.25 做平滑增益校正|

各文件的 SHA-256 见 [manifest.json](manifest.json)。加载前核对摘要和张量名称。声明与原始校验表应随完整发行包保存。工作目录和发布目录均不需要任何用户音色样本。

## 训练与判断

OC23C 从随机参数学习音节声学预测，用相同声母、韵核与现代载调下的录音约束韵尾差异。OC26D 冻结 OC23C 和时长预测，重新训练频谱校正层。每个校正层 314,239 个可训练参数。原有 146 段辅助录音加入 7 段粤语鼻尾和 6 段塞尾，共 159 段。新增的 13 段均来自用过的贡献账号，参与汇总差分，未用于逐人模仿。按人及相同条件取平均，鼻尾目标中普通话占 65%、新粤语占 35%，粤语塞尾合并后为 4 个账号、7 个对照条件、22 段。

四组均使用 212067、212081 和 212111 三个种子，每次 1,650 步。开发得分按六尾等权，全部 432 条的误差占 55%，长 aa 子集另占 45%。每 150 步记录一次，选取第 0 步之后第一次最小值，D 三个种子分别选在 750、750、450 步。[各步损失](evaluation/training.csv)　·　[权重与入选步](evaluation/selected.json)　·　[四组统计](evaluation/evaluation.csv)

|条件|开发综合|318 条六尾|n、l 起首组四尾|
|---|---:|---:|---:|
|A　原参照|0.221398|0.222526|0.224347|
|B　增鼻尾|0.221274|0.222438|0.224220|
|C　增塞尾|0.221393|0.222523|0.224395|
|D　两路都加|0.221265|0.222437|0.224208|

318 条常规测试没有 aat。另一个 72 条组中的 n、ŋ、t、k 每类 12 条，合计 48 条用于四尾指标。旧测试曾反复观察，不能将复算当成新的独立实验。自由时长下，OC07 对 -n 的命中从 A 的 18/18 降至 D 的 15/18，另外三次判作 -k。OC17 在 A、D 都是 0/18。控制样本含同一读式的不同音高和激励。自动分类结果不能换算成真人听辨率。

## 发音资料及改动

- **粵音資料集叢** 的[音节录音](https://github.com/jyutnet/jyutnet-cantonese-syllables/tree/63cfcef984350adf691b4bef0a0c067f755d3993/sound/kt)采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。裁切、重采样，估计时长、频谱与声学参数。主训练 2,682 条，开发 432 条，来自单一现代发音人。模型采用 1、3、6 三种载调条件的中位预测，不据此补写上古声调。
- **Mozilla Common Voice 贡献者**。[22.0 固定镜像](https://huggingface.co/datasets/fsicoli/common_voice_22_0/blob/ae911de250fe9375d08e2daa2105b671d659d446/README.md)、[15.0 香港录音交叉核对](https://huggingface.co/datasets/fsicoli/common_voice_15_0/tree/09f19a8a98229c26c2c6eaf5cb6419636cc1497d/audio/zh-HK/validated)，镜像标注 [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。用粤语、香港中文、泰语、官话及印度尼西亚语的语音材料进行分区、末音节裁切、波形对齐训练或统计。未分发原声、逐人数据或用户标识。
- **台湾数位产业署 ADI 与 Common Voice 贡献者**。[Taiwan Tongues ASR CE 台湾台语示范集](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample/tree/bd6f66281acd082d26cd5e40f8d6289e2adf40d1)，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。取训练区，重采样、截切并提取声学参数。
- **Google FLEURS**，Alexis Conneau、Min Ma、Simran Khanuja、Yu Zhang、Vera Axelrod、Siddharth Dalmia、Jason Riesa、Clara Rivera、Ankur Bapna（2022）。[来源与说明](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/README.md)与[作者论文](https://arxiv.org/abs/2205.12446)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。越南语训练区按转写取词尾，从 16 kHz 重采样至 24 kHz 后训练声码器。
- **北京希尔贝壳 AISHELL-3**，[OpenSLR 93](https://www.openslr.org/93/) 标注 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)。仅从原训练区取普通话鼻尾的汇总差分，47 个说话人代码、65 对。不同数据库的身份没有相互推断或简单相加。
- 粤语词音核对采用 [CanCLID 粤拼词表](https://github.com/rime/rime-cantonese/tree/259f0e48bba840c3a2e0d117539e96937f3d89bc)、[Cantonese Wordnet](https://aclanthology.org/2019.gwc-1.26/) 与 [Unicode Unihan](https://www.unicode.org/reports/tr38/#kCantonese)。读音标签仍可能与实际口语有别。原词典不随包分发。
- **Nulll，PBOC / Philology-Based Old Chinese**。[26.11.21 版](https://github.com/Qwert-ly/xtext/releases/tag/26.11.21)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。由原表选取 101 种简单拼式，另以 *stujʔ 为“水”的规则合成示例。将初音 p、t、k 映到 b、d、g 的不送气条件，a 用 aa 条件，ŋ 用 ng，保留音节级映射。四尾对读的对照音节不逐一指认古文字。
- [Cameron Wong 的 Ekho 粤语音节录音](https://github.com/ssb22/cameron-voice/tree/6a3d8199d9f21830d65b7f3df806009f91e58d84)只用于聚合参照测量，保留 GPL-3.0-or-later。独立核验语料均未随包提供。

## 生成路径与边界

D 只用于离线核对过的简单读式，输出采用固定的谐波及噪声激励。A 保留规则音段、时长和音高，使用模型的韵尾频谱做受限校正。给定声母无法对齐时只借 n 起首预测韵尾倾向，不替换原声母。R 适用于其余可分析读式。A、R 以 WORLD 分析规则波形，随后用神经声码器重建并保留部分规则波形的清音和短暂释放声。具体条件见 [hybrid.py](hybrid.py)。D 的声学指标没有测试 A 和 R 的全部读式。

参考方法包括 [MOSS-TTS](https://arxiv.org/abs/2603.18090)、[MiniMax-Speech](https://arxiv.org/abs/2505.07916) 与 [Seed-TTS](https://arxiv.org/abs/2406.02430) 对数据质量和评估的讨论。未使用这些模型的权重或合成服务。本次训练采用监督损失，没有使用强化学习或真人偏好分数。生成音是用于比较拟式的现代制作，不能作为独立历史证据。
