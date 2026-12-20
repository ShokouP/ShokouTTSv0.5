"""Recompute the validation-only three-factor contrast with no retraining."""
import csv,json,numpy as np,itertools
from pathlib import Path as P
from collections import Counter
D=P('probe')
def read(p):return json.loads(P(p).read_text(encoding='utf-8-sig'))
protocol=read(D/'protocol.json')
seeds=protocol['seeds']
runs=[read(D/f'{i}.json') for i in seeds]
ids=runs[0]['meta']['ids']
assert all(r['meta']['ids']==ids and r['meta']['split']=='val'for r in runs)
ref={r['id']:r for r in read('data/kt/metadata.json') if r['split']=='val'}
assert len(ids)==len(set(ids))==len(ref)==534 and sorted(ids)==sorted(ref)
names=['wave','pre','transition','pre+transition','time','pre+time','transition+time','guard']
heads=['joint','onset','nucleus','coda','tone','stop','duration']
pairs=['pre','transition','time']
m=np.zeros((len(seeds),len(names),len(ids),len(heads)-2),dtype=np.int8)
extra=np.zeros((len(seeds),len(names),2))
for si,r in enumerate(runs):
 for k in range(8):
    g=r['runs'][str(k)]
    for ni,label in enumerate(ids):
        err=g['wrong'].get(label,[])
        m[si,k,ni]=[int(not err)]+[int(c not in err)for c in range(4)]
    assert m[si,k].sum(0).tolist()==[g['all']]+g['correct']
    extra[si,k]=[g['stop'],g['duration']]
tot=np.concatenate([m.sum(2),extra],axis=-1)
effects=[]
orders=list(itertools.permutations(range(3)))
for j in range(3):
    changes=[]
    for order in orders:
        start=sum(2**v for v in order[:order.index(j)])
        changes.append(tot[:,start+2**j]-tot[:,start])
    effects.append(np.mean(changes,axis=0))
effects=np.array(effects)
assert np.allclose(effects.sum(0),tot[:,7]-tot[:,0])
def summary(a):return dict(zip(heads,a.round(4).tolist()))
def switch(k1,k2):
    d=m[:,k2]-m[:,k1]
    return {k:dict(corrected=float((d[:,:,i]>0).sum()/5),lost=float((d[:,:,i]<0).sum()/5),
       net=float(d[:,:,i].sum()/5),bases_touched=len({ids[j][:-1]for j in np.where(d[:,:,i]!=0)[1]})) for i,k in enumerate(heads[:5])}
def spectral(tag):
    s={}
    for region in ('pre','transition','stable'):
        a=np.array([v['spectrum'][tag][region]['per_id'] for v in runs])
        changed=np.array([[ref[y]['onset'] in {'b','p','d','t','g','k','h','z'}for y in ids]for _ in seeds])
        s[region]=dict(all=a.mean((0,1)).round(4).tolist(),active=a[changed].mean(0).round(4).tolist())
    return s
summary_data=dict(protocol=runs[0]['meta']['protocol'],seeds=seeds,split='val',stage='diagnosis-only',
  replay={seed:run['replay_check'] for seed,run in zip(seeds,runs)},
  means={k:summary(v)for k,v in zip(names,tot.mean(0))},shapley_mean={k:summary(v)for k,v in zip(pairs,effects.mean(1))},
  shapley_by_seed={k:{s:summary(v) for s,v in zip(seeds,t)} for k,t in zip(pairs,effects)},
  change={k:switch(0,v)for v,k in enumerate(names)if v>0},
  spectrum={'wave':spectral('wave'),'guard':spectral('guard')})
(D/'diagnosis.json').write_text(json.dumps(summary_data,indent=2,ensure_ascii=False),'utf8')
with (D/'factorial.csv').open('w',encoding='utf-8-sig',newline='')as f:
 w=csv.writer(f)
 w.writerow(['划分','配对种子','试算条件','起始段频谱及清浊','发声起点后12格频谱及清浊','时长调整','四项全对_共534','声母_共534','韵核_共534','韵尾_共534','声调_共534','塞尾_共198','总时长平均绝对误差_毫秒'])
 for k,name in enumerate(names):
    for j,seed in enumerate(seeds):
        row=tot[j,k]
        w.writerow(['验证',seed,name,*[int(bool(k&b)) for b in [1,2,4]],*[int(x)for x in row[:-1]],round(row[-1],6)])
for k in ['means','shapley_mean','spectrum']:print(k,json.dumps(summary_data[k],ensure_ascii=False))
print('switches',summary_data['change']['guard'])
print('mismatch IDs',[(s,k,v['decision_diff']) for s,r in summary_data['replay'].items()for k,v in r.items()if v['decision_diff']])
