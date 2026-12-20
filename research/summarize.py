"""Export only group counts, training trajectories and validation choices. No audio."""
from __future__ import annotations
from pathlib import Path
import argparse, json, csv, statistics
from collections import defaultdict
SEEDS=(2795,4021,8481,1957,6037)
MODES=('world','sft','best','group','direct','wave','guard')

def read(p):
    return json.loads(p.read_bytes())

def records(p):
    return [json.loads(line) for line in p.read_text('utf-8-sig').splitlines() if line.strip()]

def emit(p,cols,data):
    with p.open('x',encoding='utf8',newline='')as s:
        c=csv.writer(s,lineterminator='\n')
        c.writerow(cols)
        c.writerows(data)

def main(root,output):
    if not __debug__:raise RuntimeError('Do not disable validation')
    output.mkdir(exist_ok=False,parents=True)
    meta=read(root/'data/kt/metadata.json')
    res=root/'results'
    assert len(meta)==5358
    groups={part:defaultdict(list)for part in ('train','val','test')}
    for row in meta:groups[row['split']][row['base']].append(row['id'])
    assert [len(x)for x in groups.values()]==[715,89,89]
    assert len(set().union(*(set(x)for x in groups.values())))==893
    assert all(len(v)==6 and len(set(v))==6 for b in groups.values()for v in b.values())
    pairs=[]
    scores=[]
    for part in ('val','test'):
        base=groups[part]
        fn='compare-'+part+'.json'
        stage2=read(res/'next'/fn)
        stage3=read(res/'guard'/fn)
        for seed in SEEDS:
            common=read((res if seed==2795 else res/f'post{seed}')/fn)
            key=str(seed)
            assert common['direct']==stage2[key]['direct']
            assert stage2[key]['wave']==stage3[key]['wave']
            for method in MODES:
                r=stage3[key][method] if method in ('guard','wave') else common[method]
                assert r['tot']==534 and r['all']==534-len(r['wrong'])
                assert r['correct']==[534-sum(j in e for e in r['wrong'].values())for j in range(4)]
                scores.append([part,seed,method,r['all'],*r['correct'],r['stop'],r['nstop'],round(r['duration'],7),r['nll']])
                for ordinal,k in enumerate(sorted(base)):
                    errors=[r['wrong'].get(i,[])for i in base[k]]
                    pairs.append([part,seed,method,ordinal,sum(not e for e in errors),*[sum(j not in e for e in errors)for j in range(4)]])
    cols=['all','onset','nucleus','coda','tone']
    emit(output/'scores.csv',['split','seed','method',*cols,'stop','nstop','mae_ms','nll'],scores)
    emit(output/'groups.csv',['split','seed','method','group',*cols],pairs)
    runs=records(res/'acoustic/trace.jsonl')
    repeat=records(res/'repeat/trace.jsonl')
    assert [r['step']for r in runs]==[r['step']for r in repeat]
    trace=[[a['step'],b['train_loss'],a['loss'],b['loss'],a['logmel'],a['envelope_db'],a['pitch_st'],a['duration_ms']]for a,b in zip(runs,repeat)]
    emit(output/'loss.csv',['step','train_repeat','val','val_repeat','logmel','envelope_db','pitch_st','duration_ms'],trace)
    checkpoints=[]
    for seed in SEEDS:
        for stage,folder in [('wave',res/'next'/'projected'),('guard',res/'guard')]:
            entry=read(folder/str(seed)/'selected.json')
            updates=records(folder/str(seed)/'updates.jsonl')
            assert [r['step']for r in updates]==list(range(1,109 if stage=='wave'else 145))
            checkpoints.append([stage,seed,len(updates),entry['selected'],len(updates)*20*4])
    emit(output/'selection.csv',['stage','seed','updates','selected_step','candidates'],checkpoints)
    for part in ('val','test'):
        print(part, {method:round(statistics.mean(r[3] for r in scores if r[0]==part and r[2]==method),2)for method in MODES})
    print('Written',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=Path('.'))
    p.add_argument('--output',type=Path,default=Path('metrics'))
    opt=p.parse_args()
    main(opt.run,opt.output)
