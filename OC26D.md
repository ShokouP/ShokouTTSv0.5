# SkTTS v0.7 · OC26D

**离线制作拟音点读。** 输入有明确分析的单个音节，得到 24 kHz、16 位单声道 WAV。汉藏语言对照大全 [v1.2.0](https://github.com/ShokouP/historical-linguistics-lab/releases/tag/v1.2.0) 在制作时使用这套工具，阅读器里只有预先生成的音频。仓库地址为兼容旧链接仍保留原名 ShokouTTSv0.5。

[下载 v0.7.0 代码与权重](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v0.7.0/SkTTS-0.7.0-OC26D.zip)　·　[四尾对读](https://github.com/ShokouP/ShokouTTSv0.5/releases/download/v0.7.0/SkTTS-0.7.0-four.wav)　·　[模型与来源](oc26d/SOURCES.md)　·　[开发曲线数据](oc26d/evaluation/training.csv)

## 先听一个音节

将完整发行包解压到本地。建议使用独立 Python 环境，见 [依赖版本](requirements.txt)。单个基准读式只需 PyTorch、NumPy、SciPy 和 safetensors。含规则前端的混合合成另需 Node.js 18.17+ 和 PyWORLD。装好依赖后无需网络、语音服务、密钥或真人参考录音。

~~~sh
python -m pip install -r requirements.txt
python -m oc26d --list
python -m oc26d --form naŋ --output naang.wav
python -m oc26d --form nat --output naat.wav
python -m oc26d --ipa stujʔ --output water.wav
~~~

四尾对读依次为 *nan、*naŋ、*nat、*nak。字母 ŋ 表示舌根鼻音。程序只写入新文件。输入不含星号。Windows 终端如不能显示 IPA，请在命令前启用 UTF-8。

## 三种生成方式

|入口或标记|处理|适用范围|
|---|---|---|
|--form 或 D|OC23C 单音节模型、OC26D 韵尾校正、OC13 声码器及电平校准|[101 种已核对的简式](oc26d/fixtures.json)，对应 PBOC 376 条记录。范围外的 --form 会报告不支持|
|--ipa 或 A|由规则确定音段顺序、时长及基频，使用 OC26D 的韵尾频谱调整部分元音末端，再用神经声码器重合成|有相应韵核、鼻尾或塞尾，且训练支持满足条件的拟式|
|--ipa 或 R|规则确定发音，WORLD 提取参数，OC13 神经声码器与规则波形按清浊平滑混合|其余可解析的拟式，包括部分复辅音、无辅音韵尾和喉塞尾|

--ipa 接受 [0 号 IPA 子集](API.md)。与基准读式精确相符时也可进入 D。无法确定、省略或有错误的普通输入会被拒绝。带专门注记的点读批处理由[制作脚本](https://github.com/ShokouP/historical-linguistics-lab/tree/v1.2.0/tools/replay)另行处理。保留 [Node.js 规则兼容入口](RULES.md)，单独调用它只执行规则合成。

## 已知局限

- *a* 等核的映射借用现代材料。试验采用现代粤语三种载调条件的中位预测，统一基频曲线只用于对听。示意音无法证明古代实际发音。
- 选择 D 的依据是预设开发综合误差。固定 n、l 起首组内的四尾平均声学误差从 A 的 0.224347 降到 D 的 0.224208，约 0.062%。在自由时长的 108 个控制条件中，OC07 对 -n 的命中从 18/18 降至 15/18，三次误判为 -k。OC17 在两组均为 0/18。均未进行真人听感验证。数值只涉及 OC26D 基准实验，不外推到所有混合拟音。
- 版本号标记实现与交付范围。已知有合成音色、时长和塞尾释放近似。回查异读时应优先看原表、附标及图例。

## 复核

~~~sh
python -m oc26d --verify
node --test
~~~

第一条命令先核对 [10 份权重](oc26d/manifest.json)，再生成 101 种拟式与 1 条额外控制音，逐一比较 WAV 的 SHA-256。第二条测试规则前端、参数范围和历史样例。参考环境为 Windows x64、Python 3.10.20、PyTorch 2.12.1+cu130 的 CPU 路径、NumPy 2.2.6、SciPy 1.15.3、safetensors 0.5.2、PyWORLD 0.3.5、Node 24.20.0。其他硬件和数值库上的末位舍入可能不同。

本仓库提供推理代码、校验例及匿名汇总，训练缓存和各库原始录音未随包分发。历史 v0.5.0 和研究分支仍可分别检出。

## 许可

一安（ShokouP）有权授权的原创部分采用 [MIT + NO CLAUDE License 1.0](LICENSE)（LicenseRef-MITNC-1.0）。这是自定义源码可见许可，第 2 节排除 Anthropic, PBC 及条款所列主体，不属于 OSI 开源许可。复制与分发请保留适用的版权、许可声明及第 2 节。历史 [MIT 授权](LICENSE-MIT.txt)、第三方代码、语料、转写与数据各保留原声明。参见 [NOTICE](NOTICE.md) 和[来源与处理](oc26d/SOURCES.md)。
