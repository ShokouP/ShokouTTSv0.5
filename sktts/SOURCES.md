# 数据、模型与署名

[使用说明](README.md)　·　[评测](EVALUATION.md)　·　[项目许可](../LICENSE)　·　[许可范围](../NOTICE.md)

本项目保留上游署名与原许可。`LicenseRef-MITNC-1.0` 仅用于作者有权许可的原创部分，不能据此限制上游已授予的使用权。发行包内的音频全部为新合成波形。项目未附第三方录音、说话人参考音、未授权读本、商业语音接口或第三方评测模型。

## 声学底座

使用 hexgrad 的 [Kokoro-82M，固定版本](https://huggingface.co/hexgrad/Kokoro-82M/tree/f3ff3571791e39611d31c381e3a41a3af07b4987) 和 [kokoro 0.9.4](https://pypi.org/project/kokoro/0.9.4/)，依上游 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) 及各自声明。请同时阅读上游 [VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/f3ff3571791e39611d31c381e3a41a3af07b4987/VOICES.md)。首次运行准备脚本时，另取模型、配置、六项声线、两份说明与上游 Python 发行包。脚本核对 [SHA-256 清单](data/backbone.json)，从 wheel 中读取神经声学模块并保留许可，未把原模型改标为 SkTTS。

男女两组固定合成声线分别组合 am_michael、zm_yunxi、zm_yunjian 和 af_heart、zf_xiaobei、zf_xiaoxiao。音色向量的英、中两组权重为 0.57 与 0.43，韵律向量采用另一组比例。两组同时使用本项目的男女气声参数、声域和分调计划。固定音色不对应古代说话人的身份。

Python、NumPy、SciPy、PyTorch、safetensors、transformers、huggingface-hub、PyWORLD、WORLD、attrs、loguru 与可选的 Praat/Parselmouth 均按各自许可另行安装。

## 拟音面板与诗读

|数据与原作者|版本、处理和条件|
|---|---|
|Nulll，Philology-Based Old Chinese|[PBOC 26.11.21](https://github.com/Qwert-ly/xtext/releases/tag/26.11.21)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，[原声明](licenses/PBOC.txt)。选取 52 条，保留原式，另列音段近似。|
|Axel Schuessler|[上古及后汉音表](https://zenodo.org/records/14567004)，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。选取 OCM 24 条、后汉 20 条，明确近似和声调范围。|
|Project NK2028|[切韵音系资料](https://github.com/nk2028/tshet-uinh-data/tree/258da558e9427d3e65703f85f733a4eeb2da7b08) 与[中原音韵表](https://github.com/nk2028/zhongyuan-data/tree/876fbd7ba2f4bd208c9b69f147f2d89b82a0f0cf)，[CC0 原文](licenses/CC0-1.0.txt)。摘取字头、地位、反切或韵书音类，中原音韵部分取宁继福。|
|unt、Mishiro 及 NK2028 维护者|[TshetUinh.js](https://github.com/nk2028/tshet-uinh-js/tree/6e07177cb498da8459393066b412d535576bdcd2)、[推导工具](https://github.com/nk2028/tshet-uinh-deriver-tools/tree/9eb1a4a481fd9b85e4984976eb16a59f97058d40)、[推导方案](https://github.com/nk2028/tshet-uinh-examples/tree/59142e340364947aa5089277185ba524775a670e)，[三份 MIT 声明](licenses/MIT-upstream.txt)。Mishiro 编写王力方案，unt 编写潘悟云、盛唐、中唐与北宋方案。选取算法推导结果，增加 IPA 转写、分段和试听条件。|

同一音类在不同体系中的拟音可以并存。详见[历史音项目的方案说明](https://github.com/ShokouP/historical-linguistics-lab/tree/main/periods/late)。读式保留原式并另存近似值，程序没有重印学者著作或全本词典。

五言试读使用公版诗文，另行分句、选读和标注。参见维基文库的[王之涣《登鹳雀楼》](https://zh.wikisource.org/zh/%E5%85%A8%E5%94%90%E8%A9%A9/%E5%8D%B7253)、[孟浩然《春晓》](https://zh.wikisource.org/zh/%E6%98%A5%E6%9B%89_%28%E5%AD%9F%E6%B5%A9%E7%84%B6%29)和[柳宗元《江雪》](https://zh.wikisource.org/zh-hant/%E6%B1%9F%E9%9B%AA)。《江雪》以「蓑」入表，原页面作「簑」，按雨衣义取[蘇禾切](https://ytenx.org/zim?dzih=%E8%93%91&dzyen=1&jtdt=1&jtkb=1)。诗中采用切韵系的教学读法，未将切韵、盛唐和中唐重建合为一套。

## 现代语音与文本

下表中的 CC BY 4.0 均链接到[署名 4.0 国际许可](https://creativecommons.org/licenses/by/4.0/)。本项目对语音进行分段、重采样、特征提取、统计或训练，并将词典转为辅助标签。校验集和探针中使用的材料不等于每个网络的训练输入。语料发布者未为本项目的历史拟音背书。

- **粵音資料集叢**。[KT 音节录音](https://github.com/jyutnet/jyutnet-cantonese-syllables/tree/63cfcef984350adf691b4bef0a0c067f755d3993/sound/kt)，CC BY 4.0。用于起音、气流、音色动态、收尾和声学参照。音高不会直接用作上古调值。
- **Google FLEURS**。Alexis Conneau、Min Ma、Simran Khanuja、Yu Zhang、Vera Axelrod、Siddharth Dalmia、Jason Riesa、Clara Rivera、Ankur Bapna（2022），[数据与条款](https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/README.md)，[论文](https://arxiv.org/abs/2205.12446)，CC BY 4.0。香港粤语用于语流变化、音高残差、停顿和节奏学习，越南语及泰语提供收尾窗口。筛选、对齐及分段可能引入偏差。
- **CanCLID 与贡献者**。[粤拼词表](https://github.com/CanCLID/rime-cantonese-upstream/tree/4cb67a486312e5f0f13cc842433617104d75de87)，CC BY 4.0。用于现代粤语句子的辅助音节标签。自动选音及能量低谷只作弱标注。
- **數位發展部，CNS11643中文標準交換碼全字庫網站，https://www.cns11643.gov.tw。** 按[网站资料说明](https://www.cns11643.gov.tw/pageView.jsp?ID=59&SN=&la=0&lang=tw)与[政府資料開放授權條款第 1 版](https://data.gov.tw/license)保留署名。部分现代国语音节用于起音训练和留出比较。未随包提供 MP3 或对单个录音作额外授权承诺。
- **EdUHK 语料贡献者**。[PoonYanKei](https://huggingface.co/datasets/eduhk-compling/11557577_PoonYanKei/tree/05242b4fefe0b85226f808996c16e9e219212857)、[QIUZHILIANG](https://huggingface.co/datasets/eduhk-compling/11601706_QIUZHILIANG/tree/b0de49b0b2bcdfce197b48d9ae15d7b1bb5cbe53) 的句末，以及 [LeeLeeYan](https://huggingface.co/datasets/eduhk-compling/11607279_LeeLeeYan/tree/d283325dbda37c424cda626509ff8dfff510b9ca) 的留出材料，CC BY 4.0。另取 [Lingua Libre / Luilui6666](https://commons.wikimedia.org/wiki/Special:ListFiles/Luilui6666) 公开粤语单字中的 CC0 条目，作韵尾对照。
- **Pete Warden / Google**（2018）。[Speech Commands](https://huggingface.co/datasets/google/speech_commands)，[说明](https://arxiv.org/abs/1804.03209)，CC BY 4.0。只用于辅助检验部分英语词末闭塞和鼻音。
- **Shtooka Project**，资料由 Yojik 保存。仅在有限的央元音窗口内参考共振特征。同一发音人的不同词可能分到训练与开发两组，不能据此推断跨人的泛化能力。

|元音资料|署名及许可|
|---|---|
|[俄语词音](https://www.yojik.eu/audiocollections/detailled/rus-balm-voc/readme.txt)|Gulnara Streit、Shtooka Project，[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)|
|[俄语词音](https://www.yojik.eu/audiocollections/detailled/rus-balm-voc-sakhno/readme.txt)|Сергей Сахно / Sergueï Sakhno、Shtooka Project，[CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/)|
|[沃洛夫语词音](https://www.yojik.eu/audiocollections/detailled/wol-balm-voc/readme.txt)|© 2009 Mamadou Sy、© 2009 Association Shtooka，[CC BY 2.0 FR](https://creativecommons.org/licenses/by/2.0/fr/)|
|[荷兰语词音](https://www.yojik.eu/audiocollections/detailled/nld-balm-dorenda/readme.txt)|© 2010 Association Shtooka (France)，Dorenda Snieder 发音，[CC BY 3.0 US](https://creativecommons.org/licenses/by/3.0/us/)|

## 外部测量

使用 [Wav2Vec2-XLSR-53 语音识别器](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft)取得粗略音段读出和粤语对齐特征。[WeSpeaker](https://github.com/wenet-e2e/wespeaker) 用于合成声线分组比较。[UTMOS](https://github.com/sarulab-speech/UTMOS22) 用于自然度预测。PhoneticXeus 仅作本地交叉检查，仅报告汇总计数。切韵 TTS 和汉火拟音的第三方声音未用于拟合本版本参数或随包分发。上述模型、站点及其输出各自保留原权利。
