"""Validation-only factorial diagnosis of two locked policies. No gradients or test inference."""
from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parents[1]/"src"))
import json,hashlib,time
from concurrent.futures import ThreadPoolExecutor as Pool
import torch
import numpy as np
from acoustic import labels,PART,warp,restore
from guard_model import from_seed
from next_model import SEEDS
from judge import get_classifier
from report import evaluate
from speak import world
from next_lock import verify
D=P('probe')
G=P('results/guard')
def read(p):return json.loads(P(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def write(p,obj):P(p).write_text(json.dumps(obj,ensure_ascii=False,indent=1)+'\n','utf8')
def to_reference(i,r):
    n=r['frames']
    return warp(features[i,:n],[0,r['anchor'],min(r['vstop'],n-3),n])[:,100:200]
def spectral(u,ref):
    result={}
    for name,roi in [('pre',slice(0,20)),('transition',slice(20,32)),('stable',slice(32,96))]:
        d=(u[:,roi,100:200]-ref[:,roi]).astype(float)*(20/np.log(10))
        gross=np.abs(d).mean(axis=(1,2))
        relative=np.abs(d-d.mean(axis=2,keepdims=True)).mean(axis=(1,2))
        result[name]={'mae':float(gross.mean()),'shape':float(relative.mean()),'per_id':np.stack((gross,relative),axis=1).round(6).tolist()}
    return result
def render(part):
    z,d=part
    y=world(restore(z,d))
    assert len(y) and np.isfinite(y).all() and 0.003<np.std(y)<.8 and abs(y).max()<.999
    return y
def score(waves):
    s=evaluate(waves,judge,'cpu',rows)
    s['duration']=float(np.mean([abs(len(y)/24-r['frames']*256/24) for y,r in zip(waves,rows)]))
    return {k:s[k] for k in ('correct','wrong','tot','stop','nstop','all','nll','duration')}
@torch.inference_mode()
def run(seed):
    path=D/f'{seed}.json'
    meta=dict(protocol=sha(D/'protocol.json'),selection=sha(G/'selection.json'),script=sha(__file__),judge=sha('results/judge.safetensors'),seed=seed,split='val',ids=[r['id']for r in rows])
    if path.exists():
        assert read(path)['meta']==meta
        print(seed,'exists',flush=True)
        return
    model=from_seed(seed)
    raw=[model.wave.predict(q)for q in x.split(96)]
    alt=[model.predict(q)for q in x.split(96)]
    (z,d),(q,t)=([torch.cat(h).numpy()for h in zip(*group)]for group in [raw,alt])
    assert z.shape==q.shape==(534,96,205)
    assert np.array_equal(d[:,2],t[:,2])
    assert np.array_equal(z[:,32:],q[:,32:])
    assert np.array_equal(z[:,:,:100],q[:,:,:100]) and np.array_equal(z[:,:,200:204],q[:,:,200:204])
    m={'meta':meta,'pre_changed':int((z[:,:20]!=q[:,:20]).any((1,2)).sum()),
       'next_changed':int((z[:,20:32]!=q[:,20:32]).any((1,2)).sum()),
       'timing_changed':int((np.rint(d)!=np.rint(t)).any(1).sum()),
       'spectrum':{'wave':spectral(z,ref),'guard':spectral(q,ref)},'runs':{},'replay_check':{}}
    for mask in (0,7,1,2,3,4,5,6):
        u=z.copy()
        if mask&1:u[:,:20]=q[:,:20]
        if mask&2:u[:,20:32]=q[:,20:32]
        v=t if mask&4 else d
        if mask==7:assert np.array_equal(u,q)
        # Reuse *only* numerically identical inputs from an already rendered run for this seed.
        inputs=[(a,b)for a,b in zip(u,v)]
        sig=[hashlib.sha256(a.tobytes()+b.tobytes()).digest()for a,b in inputs]
        needed=[j for j,key in enumerate(sig) if key not in cache]
        for j,y in zip(needed,pool.map(render,[inputs[i]for i in needed])):
            cache[sig[j]]=y
        run=score([cache[key]for key in sig])
        m['runs'][mask]=run
        if mask in [0,7]:
            which={0:'wave',7:'guard'}[mask]
            orig=prior[str(seed)][which]
            different=[r['id']for r in rows if run['wrong'].get(r['id'])!=orig['wrong'].get(r['id'])]
            m['replay_check'][which]={'decision_diff':different,'duration_delta':run['duration']-orig['duration'],'nll_delta':run['nll']-orig['nll']}
        print(seed,mask,len(needed),run['all'],run['correct'],round(run['duration'],3),round(time.monotonic()-t0,1),flush=True)
    cache.clear()
    write(path,m)
    print('checks',m['replay_check'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    t0=time.monotonic()
    assert PART==(20,66,10) and sha(D/'protocol.json')=='a32488adc2fbe00f5d9b46c9e33e7c7a1f3017e15282a3de0cbf2895853cdd27'
    assert tuple(read(D/'protocol.json')['seeds'])==SEEDS
    verify(read(G/'selection.json'))
    prior=read(G/'compare-val.json')
    data=read('data/kt/metadata.json')
    entries=[(i,r)for i,r in enumerate(data)if r['split']=='val']
    assert len(entries)==534 and len({r['base']for i,r in entries})==89
    rows=[r for i,r in entries]
    features=np.load('data/kt/features.npy',mmap_mode='r')
    ref=np.stack([to_reference(i,r)for i,r in entries])
    x=torch.tensor([labels(r)for r in rows])
    judge=get_classifier('results/judge.safetensors','cpu').requires_grad_(False)
    cache={}
    with Pool(max_workers=3)as pool:
        for seed in SEEDS:run(seed)
