"""Render a Chinese local research note from frozen summaries; no model or audio read."""
from pathlib import Path
import json

ROOT=Path('results/next')
def read(file):
    return json.loads((ROOT/file).read_bytes())

def main():
    stats=read('summary.json')
    audit=read('audit.json')
    lock=read('selection.json')
    table=[]
    for split,display in [('val','验证'),('test','测试')]:
        s=stats[split]
        a,b=s['direct']['means']['all'],s['wave']['means']['all']
        change=s['paired']
        lo,hi=change['cluster_ci95_points']
        table.append(f"| {display} | {a:.1f} | {b:.1f} | {b-a:+.1f} | {change['points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    rows='\n'.join(table)
    s=stats['test']
    delta=s['paired']
    selected=lock['selected']
    chosen=lock['chosen_seed']
    def pair(split,i):
        x=stats[split]
        return str(x['direct']['all'][i])+' → '+str(x['wave']['all'][i])
    seeds='\n'.join(f"| {key} | {selected[str(key)]['step']} | {pair('val',i)} | {pair('test',i)} | {delta['gains'][i]} | {delta['losses'][i]} |"
                    for i,key in enumerate(s['seeds']))
    first,second=s['direct'],s['wave']
    parts=[f"| {name}正确数 / 534 | {a:.1f} | {b:.1f} |"for name,a,b in
           zip(['声母','韵核','韵尾','声调'],first['mean_correct'],second['mean_correct'])]
    for k,name,n in [('stop','塞音韵尾正确数 / '+str(first['nstop']),1),('nll','四项平均负对数似然之和（越低越好）',4),
                     ('duration','时长平均绝对误差（毫秒，越低越好）',2)]:
        parts.append(f"| {name} | {first['means'][k]:.{n}f} | {second['means'][k]:.{n}f} |")
    details='\n'.join(parts)
    if stats['retain_direct']:decision='**保留 direct 基线。** 预先约定的验证和测试平均提升条件未同时满足。导出的策略仅供复核。'
    else:
        decision='**波形反馈策略在两份留出分区的平均全对数均有提升。** 可作为本轮实验候选，保留 direct 作为对照。'
    if delta['cluster_ci95_points'][0]<=0<=delta['cluster_ci95_points'][1]:
        decision+=' 测试集分组区间包含零，现有证据不能排除无增益。'
    data=[]
    for part in ('onset','coda'):
        for k,(a,b) in audit['test'][part].items():
            if a!=b:data.append((a-b,('声母'if part=='onset'else'韵尾')+' '+k,a,b))
    detail_comment=''
    if data:
        high=max(data)
        low=min(data)
        def tell(v):
            return f'{v[1]} 的平均错项从 {v[2]:.1f} 条变为 {v[3]:.1f} 条'
        detail_comment='分别统计声母或韵尾时，'+tell(high)+'。'
        if low[0]<0:detail_comment+='同时，'+tell(low)+'。'
        detail_comment+='这两组是按测试差值事后选出的描述性例子，不参与选优。'
    duration_change=second['means']['duration']-first['means']['duration']
    if duration_change>0:detail_comment+=f' 时长误差增加了 {duration_change:.2f} 毫秒。'
    text=TEMPLATE.format(decision=decision,rows=rows,seeds=seeds,details=details,detail_comment=detail_comment,chosen=chosen)
    (ROOT/'README.md').write_text(text,'utf8')
    print(text.split('## 训练方法')[0])

TEMPLATE=r'''# 粤语单音节训练记录 · WORLD 波形反馈

## 结果

{decision}

五组按相同种子逐一配对。主指标要求声母、韵核、韵尾、声调四项同时被独立诊断器判对，每组满分 534。以下是识别器读出的可分辨性，不能等同于真人听辨正确率、音质、自然度或方言覆盖率。

| 数据 | direct 平均全对 | 反馈训练后 | 差值（条） | 差值（百分点） | 分组自助法 95% 区间（百分点） |
|---|---:|---:|---:|---:|---:|
{rows}

| 训练种子 | 选中步数 | 验证 direct → 反馈 | 测试 direct → 反馈 | 测试新增全对 | 测试丢失全对 |
|---|---:|---:|---:|---:|---:|
{seeds}

| 测试集各项 | direct 平均 | 反馈训练后平均 |
|---|---:|---:|
{details}

{detail_comment}

每个声韵组合的六个声调互相关联。区间按 89 个组合进行 10,000 次有放回重抽样，组合内部保留全部声调和五个配对种子。这个区间反映固定五个已训练模型下的组合波动，未覆盖重新收录、跨说话人或重训奖励器的变动。五个种子共用训练材料与奖励器，不能把 2,670 条结果当成独立试验。

**测试边界**　先前的实验已看过同一测试集。因此这次是先锁定策略、再对既有留出集做一次新模型评测，不能称作全新盲测。训练、奖励器选优和策略筛选未用测试录音或测试分数。最终诊断器只在锁定后运行。以前的验证集诊断结果用于了解问题集中在哪些部位。

## 训练方法

1. **冻结已有模型。** 沿用既有的单音节声学网络、训练集控制原型和各自的 direct 控制器。训练集含 4,290 条，验证与测试各 534 条。新策略只更新 **261 个参数**，分别为 20 种声母和 9 种韵尾学习 9 个调整量，涉及同类音段的频谱反差、能量、谱倾斜、清浊与时长。初值为零时与 direct 的预测相同。
2. **另训波形奖励器。** 在训练分区再按声韵组合划出 71 组。用其余 3,864 条训练双窗 ERB 能量谱、二维卷积与双向 GRU 组成的识别器，用 426 条内部留出样本的四项负对数似然之和选优。第 1,500 步入选，四项全对 409 条。奖励器固定后，策略可以使用全部 4,290 个训练标签。最终诊断器采用另一套频谱、卷积结构与权重，二者仍共享训练人声来源。
3. **合成候选再计分。** 每步抽 20 个训练标签，每个标签取两对相反方向的高斯扰动。每个候选都经过整帧时长取整、清浊阈值、真实 WORLD 合成和 16 位 PCM 量化。冻结奖励器只从波形重提特征。各音段的代价包含交叉熵的对数压缩与硬分类错误，另惩罚时长失真及谱改动。对组内收益作中心化与尺度调整，以截断策略概率比和相对初值的 KL 惩罚更新控制器。梯度不穿过 WORLD 或奖励器。
4. **限制偏离。** 最初五组各 180 步的可行性试验允许策略自由更新，非零检查点的谱改动超过 0.055 的预设门槛，因此不采用其权重。主实验从同一 direct 重启，每 6 步用训练分区按步长 5 取出的 858 条估算干预量，必要时缩小前七个谱控制量，使平均绝对改动不超过 0.044 个标准化单位。每个种子 108 步，每步对同一批候选更新两次，共合成 43,200 条训练候选。另计可行性试验 72,000 条。两阶段候选按次数统计，包含重复的音节。
5. **验证选优。** 主实验比较 0、24、60、108 步。验证集平均谱包络改动必须不超过 0.055 个标准化单位，时长平均绝对误差最多比起点增加 8 毫秒。在合格项中最小化四项波形奖励代价的加权和（声母、韵尾各 1，韵核、声调各 0.5），再加 0.32 倍谱改动和 0.001 倍增加的时长误差毫秒数。若均不合格则保留第 0 步。五个已选策略中按同一验证分数确定独立导出模型，种子 **{chosen}**。主结论仍比较所有种子的配对均值。

## 文件和复跑

| 文件 | 用途 |
|---|---|
| `wave.safetensors` | 验证选中的完整权重。含冻结基座、原型、direct 与新策略，推理无需音频库或奖励器。 |
| `ear.safetensors`、`ear.json` | 独立波形奖励器、内部留出组合与训练轨迹。 |
| `projected/<种子>/` | 只含新控制层的权重、逐步更新、验证轨迹和选优记录。根目录五个数字子目录为先导试验。 |
| `selection.json` | 评测前锁定的种子、策略、主指标和权重及脚本摘要。 |
| `compare-val.json`、`compare-test.json` | 与原比较脚本相同口径的分项结果、逐项错误和塞音混淆。 |
| `summary.json`、`audit.json` | 配对统计、错误类型变化、文件校验与音频检查。 |
| `direct-val.wav`、`wave-val.wav` | 同一个已选种子的两种方法，依次为 ngau4、kaan3、maan6、sim1、taam4、tak1、bat1、sek6、baak3。 |
| `direct-test.wav`、`wave-test.wav` | 依次为 gaa1、kaa1、ngaa1、sam1、san1、sang1、sap1、sat1、sak1。 |

在训练根目录使用训练时的 Python 环境。单独推理只需要权重、`acoustic.py`、`adapter.py`、`speak.py`、`next_model.py` 和 `next_speak.py`，以及相应 Python 依赖。

```powershell
python -B src/next_speak.py ngau4 maan6 sek6 --output results/next/demo.wav
```

在一份尚未生成 `results/next` 的独立工作区，准备同一数据、五组 direct 权重与控制原型、声学基座和冻结诊断器，再执行下列命令。保留 `--pilot` 可复跑未投影对照，去掉则只跑主实验。入口会拒绝覆盖已有结果。

```powershell
python -B src/next_pipeline.py --pilot --threads 3
```

原实验使用 Python 3.10、PyTorch 2.12.1+cu130 和单张 RTX 5090 Laptop GPU。固定了随机种子，浮点运算与不同平台的 WORLD 实现仍可能造成差异。模型只覆盖当前粤拼清单内的孤立音节，未验证连续语流、其他方言或古音。文档、权重与试听文件供本地研究复核，未对训练录音或衍生材料作公开再分发许可承诺。
'''
if __name__=='__main__':
    main()
