# ShokouTTS 0.6a · 粤语单音节实验

**当前研究基线为 Wave。** 公开的是训练代码、验证规则和可复算的数值。根目录的 [0.5.0](https://github.com/ShokouP/ShokouTTSv0.5/tree/v0.5.0) 是独立的规则式拟音引擎。[汉藏语言对照大全 1.1.5](https://github.com/ShokouP/historical-linguistics-lab/releases/tag/v1.1.5) 沿用 0.5 的预制音频。本分支不替换应用内的任何点读。

研究模型的输入是单个粤拼音节，输出为 24 kHz 的单声道波形。它没有从汉字推断历史读音的能力。实验中的“全对”表示同一个诊断程序同时认出了预期的声母、韵核、韵尾和声调。它和人耳听辨、声音自然度、拟音的文献依据是三个需要另行检验的问题。

## 先复算结果

在本目录使用 Python 3.10 及以上版本。第一条脚本需要 NumPy，另两条只用标准库。三条命令均可离线运行，不加载模型。

~~~sh
python -B verify.py
python -B diagnostic/verify.py
python -B transfer/verify.py
~~~

- [训练记录](EXPERIMENTS.md)解释学习曲线、波形反馈与被退回的第三轮。要看原数值，请用 [loss.csv](metrics/loss.csv)、[每组得分](metrics/scores.csv)、[按拼式分组的计数](metrics/groups.csv)、[实际选步](metrics/selection.csv) 与 [八组替换实验](metrics/factorial.csv)。
- [跨来源检验](diagnostic/)检验识别器遇到其他人的录音时是否可靠。新法借助另一批无标签参考录音做校准，外部四项同时相符率仍只有 13.41%。
- [台语迁移试验](transfer/)比较台罗独立编码的两种初始化方法，不能将粤语调号直接套入台罗。
- 可复算的统计以本分支附带的汇总为起点。更换采样率、录音来源或权重后应重做评价，不能沿用本次的置信区间。

## 从公开源训练粤语模型

粤语声学模型的训练使用 [粵音資料集叢提供的粤语单音节录音](https://github.com/jyutnet/jyutnet-cantonese-syllables/tree/63cfcef984350adf691b4bef0a0c067f755d3993)，固定提交为 `63cfcef984350adf691b4bef0a0c067f755d3993`，授权为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，署名“粵音資料集叢”。本实验对录音作重采样、静音裁切、对齐和特征提取，用于学习声学映射。仓库不附原音、训练权重、服务器凭据或云服务。合成器训练过程只需本地源文件，外部真人录音不参与其梯度更新。

在独立环境中按 [依赖列表](requirements.txt) 安装与设备匹配的 PyTorch 和其余依赖。原实验使用 CPython 3.10.20、PyTorch 2.12.1+cu130。波形反馈和 Guard 训练需 CUDA。PyWORLD 若无对应的预编译轮子，需可用的 C++ 编译器。

~~~sh
git clone https://github.com/jyutnet/jyutnet-cantonese-syllables.git ../../jyutnet-audio
git -C ../../jyutnet-audio checkout --detach 63cfcef984350adf691b4bef0a0c067f755d3993
python -m pip install -r requirements.txt
python retrain.py --source ../../jyutnet-audio --work ../../sktts-run --check-source
python retrain.py --source ../../jyutnet-audio --work ../../sktts-run --device cuda --guard --plan
python retrain.py --source ../../jyutnet-audio --work ../../sktts-run --device cuda --guard
~~~

`--plan` 只打印命令。`--check-source` 检查每个录音的路径与 SHA-256。实际训练时，输出目录须在代码与语料目录外且尚未创建。去掉 `--guard` 可只跑第一阶段，改成 `--wave` 可跑到第二阶段。第一阶段支持 CPU，但可能耗时较长。复跑的浮点结果可能因硬件、线程数或依赖版本不同而变动。

完整训练成功后，进入新生成的工作目录。下面的推理从本轮自产的检查点读取，不需要原始录音。

~~~sh
cd ../../sktts-run
python -B src/next_speak.py seoi2 si1 si2 si3 si4 si5 si6 --output wave.wav
python -B src/guard_speak.py seoi2 si1 si2 si3 si4 si5 si6 --output guard.wav
python -B check_rl_contract.py
~~~

完整回放还会生成新的 `metrics/`。本分支的 `verify.py` 针对已公布实验的固定数字。复训时应直接比较两个目录中各指标和趋势。可在新工作目录中另外运行 `python -B probe/slice.py` 和 `python -B probe/analyze_factors.py`，重做仅涉及验证集的八组替换，不会改写模型。

## 可选的台语语料检查

复核台语迁移结果只需要前面的离线命令。若需自行检查样本来源，在本目录另装 `requests` 与 `av`，将[原发布方的训练清单](https://huggingface.co/datasets/adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample/blob/bd6f66281acd082d26cd5e40f8d6289e2adf40d1/train.tsv)保存到 `data/hokkien/train.tsv`。手动运行 `python -B src/get_min.py` 会联网下载四个训练分片，合计不到 2 GB。随后运行 `python -B src/min_audit.py`，程序将核对文件和标注，在 `results/min/balanced/` 中写入统计与候选录音索引。原发布方的测试集不参与本实验。

## 研究边界与许可

[训练脚本](src/)和本分支原创代码沿用仓库 [MIT 许可](../LICENSE)。原创研究说明和实验统计按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名 ShokouP，引用其他资料时还应遵守各自的许可与署名。语料及其许可分别见本页、[外部检验](diagnostic/README.md)和[台语试验](transfer/README.md)。后两项提供算法和匿名统计复查，未随附针对个人的录音或逐人记录。
