"""Write a local readout of frozen metrics. Never selects or updates a model."""
import json
from pathlib import Path

OUT=Path('results/guard')

def read(name):
    return json.loads((OUT/name).read_bytes())

def report():
    s=read('summary.json')
    a=read('audit.json')
    sel=read('selection.json')
    p=read('protocol.json')
    pre=read('diagnostic.json')
    names={'joint_improved':'四项全对数增加','onset_improved':'声母正确数增加','mae_improved':'时长误差下降',
           'nucleus_safe':'韵核正确数不下降','tone_safe':'声调正确数不下降','coda_safe':'韵尾正确数平均最多下降一条'}
    fails=[names[k]for k,v in s['rules'].items()if not v]
    chosen=sel['chosen_seed']
    outcome=('**保留上一阶段 Wave。** 本次候选没有通过所有预先约定的条件。未满足的要求为“'+'”“'.join(fails)+'”。'
             if fails else '**Guard 通过了本轮预先登记的六项条件。** 已保存独立候选权重和供复听的音频。')
    lines=['# 第三阶段 · 粤语单音节 Guard 校准','',outcome,
    '原有权重保持不变。下表是已冻结的独立波形诊断器对五组配对种子的结果，不能等同于人的听辨正确率或自然度。','',
    '| 分区 | Wave 全对 | Guard 全对 | 平均增减（条） | 差值（百分点） | 95% 区间（百分点） |',
    '|---|---:|---:|---:|---:|---:|']
    for k,d in [('val','验证'),('test','复用测试')]:
        v=s[k];c=v['paired'];lo,hi=c['cluster_ci95_points']
        lines.append(f"| {d} | {v['wave']['means']['all']:.1f} / 534 | {v['guard']['means']['all']:.1f} / 534 | {c['mean_delta']:+.1f} | {c['points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines+=['','| 指标 | 验证 Wave → Guard | 测试 Wave → Guard | 测试差值 |','|---|---:|---:|---:|']
    def fmt(name,access,decimals=1):
        def item(k):
            return tuple(access(s[k][method])for method in ('wave','guard'))
        def pair(k):
            return ' → '.join(f'{v:.{decimals}f}'for v in item(k))
        old,new=item('test')
        lines.append(f"| {name} | {pair('val')} | {pair('test')} | {new-old:+.{decimals}f} |")
    for i,v in enumerate(('声母','韵核','韵尾','声调')):
        fmt(v+'正确数 / 534',lambda r:r['mean_correct'][i])
    fmt('塞音韵尾正确数（验证 198，测试 132）',lambda r:r['means']['stop'])
    fmt('四项平均负对数似然之和，越低越好',lambda r:r['means']['nll'],4)
    fmt('总时长平均绝对误差，毫秒，越低越好',lambda r:r['means']['duration'],2)
    lines+=['','| 种子 | 时长校准系数 | 所选步数 | 验证全对 | 测试全对 | 测试转对 / 转错 |',
            '|---|---:|---:|---:|---:|---:|']
    for i,k in enumerate(s['test']['seeds']):
        def compare(split):
            return ' → '.join(str(s[split][m]['all'][i])for m in ('wave','guard'))
        rec=sel['selected'][str(k)]
        phase=str(rec['step'])if rec['step']>=0 else '回退'
        f=str(rec['mix'])if rec['step']>=0 else '无'
        lines.append(f"| {k} | {f} | {phase} | {compare('val')} | {compare('test')} | {s['test']['paired']['gains'][i]} / {s['test']['paired']['losses'][i]} |")
    lines+=['',
      '四项全对要求同一个音节的声母、韵核、韵尾、声调全部判对。转对和转错分别统计前一版错误变正确、正确变错误的条数。第 0 步只有时长校准，回退表示沿用原 Wave。',
      '',
      f'**独立导出种子为 {chosen}。** 这是按验证分数选定的一个模型。表里的模型总体比较始终按五组配对均值计算。两个分区均按 89 个声韵组合进行 10,000 次配对自助重抽样。每组保留六个声调和五个种子，避免将同一声韵的多次观测当成独立试验。区间没有涵盖重新采集、换说话人或重训奖励器的变异。',
      '',
      '## 哪些地方仍会读错','',
      '| 声母 | 训练诊断器原错误 / 数量 | 独立测试平均错项 Wave → Guard |',
      '|---|---:|---:|']
    err=a['test']['onset']['errors']
    for token,n,nerr,*_ in pre['0']:
        if nerr/n>=.01:
            before,after=err.get(token,[0,0])
            lines.append(f'| {token} | {nerr} / {n} | {before:.1f} → {after:.1f} |')
    lines+=['',
       '声母列表按训练分区的原始错误率确定。左列用冻结奖励器，右列用独立诊断器，两者结构和评测材料均不同。各音类变化仅作描述，未据测试差值增删训练类别。',
       '','## 训练、约束和复核','',
       '1. **固定起点。** 保留 Wave 的五套基座、原型与控制器。沿用上一阶段只在训练分区内拟合和早停的双窗 ERB 波形奖励器。只用种子 2795 在 4,290 个训练标签上的 Wave 合成结果统计声母错误率，达到 1% 的八类参与更新。随后把选择规则写入 `protocol.json`，再开始本阶段验证。',
       '2. **拟合真实时长。** 用训练录音的总帧数减去 direct 的预测总帧数，以声母、韵核、韵尾、声调、韵母和塞尾调类交互项拟合带正则的稳健回归，迭代加权 12 次。比较校准系数 1、0.5、0 对验证时长平均绝对误差的影响。系数 0 表示只取 direct 的总时长，保留 Wave 韵尾，主要从中间段补偿，最多改动 12% 或 6 帧中的较小者。',
       '3. **仅改开头。** 八类声母各有 15 个反馈控制量，加上时长回归共 230 个有效参数。分音类调整前 32 个对齐单元的频带、初始能量、清浊与起始时长。后 64 个单元的谱包络与基频保持原预测，合成时仍可能因重采样和时长改变而影响实际韵核或韵尾。',
       '4. **用实际声音训练。** 每组 144 步，每步抽 20 个训练音节，各自尝试四个动作。五组共 57,600 条 WORLD 候选，经 16 位 PCM 量化后由冻结奖励器识别。收益还包含低频谱偏离、时长和韵核损失等惩罚。策略梯度不穿过声码器。',
       '5. **先设门槛，再比损失。** 在步骤 0、36、84、144 检查验证集。相对原 Wave，要求时长误差至少降 0.15 毫秒，声母、韵核和声调错误不增加，韵尾最多多错三条，四项全对最多下降两条，标准化谱包络平均改动不超过 0.030。合格者按预先记录的声母、韵核、韵尾、声调、时长和谱改动加权损失选优，优于原 Wave 才替换候选。',
       '6. **锁定后评测一次。** `selection.json` 保存模型与脚本摘要。旧测试集已使用过，本轮不称为全新盲测。测试前没有按测试音节改参数。锁定后仅用最终诊断器评测新候选，Wave 对照从同一诊断器的上轮存档读取。推荐条件为测试集五组均值的全对数和声母正确数均增加，时长误差下降，韵核、声调无下降，韵尾平均最多少对一条。',
       '',
       '## 本机复听和复跑','',
       '在训练根目录执行下列命令。CPU 推理无需读取录音、策略训练集或诊断器，权重 `guard.safetensors` 已包含基座和前两阶段的控制参数。',
       '',
       '```sh',
       'python -B src/guard_speak.py ngau4 maan6 sek6 --output results/guard/demo.wav','```','',
       '同一验证选定种子的两个版本可以逐项对听。采样率 24 kHz，单声道 PCM16。',
       '',
       '- 验证样例 `wave-val.wav` 与 `guard-val.wav` 依次为 ngau4、kaan3、maan6、sim1、taam4、tak1、bat1、sek6、baak3。',
       '- 测试样例 `wave-test.wav` 与 `guard-test.wav` 依次为 gaa1、kaa1、ngaa1、sam1、san1、sang1、sap1、sat1、sak1。',
       '',
       '如需复跑，请在保留冻结 Wave、已有资产、脚本和同一数据划分的独立工作区执行 `python -B src/guard_pipeline.py --threads 3`。入口要求结果目录为空，避免覆盖已有实验。每个种子目录含 `config.json`、`updates.jsonl`、`curve.json` 和 `selected.json`。总体结果与校验见 `summary.json` 和 `audit.json`。',
       '',
       '本实验仅覆盖粤拼孤立音节。未做真人盲听统计，未验证连续语流或古音。所有权重和音频仅在工作区留存。']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n','utf8')
    print('\n'.join(lines[:25]))
if __name__=='__main__':report()
