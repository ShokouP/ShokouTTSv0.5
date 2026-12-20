"""Seal the five checkpoints and export a portable state dict before running the judge."""
from pathlib import Path
import torch,time,json
from safetensors.torch import save_file
from next_ear import digest,write
from next_lock import read,verify
from next_model import SEEDS
from guard_protocol import check,OUT,PRIOR,TRIALS
from guard_train import eligible,objective
from guard_model import from_seed,load_checkpoint
from acoustic import labels,read_jyutping

def lock():
    if (OUT/'selection.json').exists() or any(OUT.glob('compare-*.json')):raise RuntimeError('Already locked')
    protocol=check()
    torch.set_num_threads(2)
    files={}
    picked={}
    def note(path):
        files[str(path)]=digest(path)
    for seed in SEEDS:
        folder=OUT/str(seed)
        trace=read(folder/'curve.json')
        result=read(folder/'selected.json')
        assert result['protocol']==digest(OUT/'protocol.json')
        assert result['sha256']==digest(folder/'guard.safetensors')
        assert [r['step']for r in trace]==[-1,*TRIALS]
        mix=min(result['duration_comparison'],key=lambda v:v['val_ms'])['fraction']
        assert result['mix']==mix
        for item in trace:
            assert abs(item['score']-objective(item))<1e-9
            assert item['eligible']==(item['step']<0 or eligible(item,trace[0]))
            assert item['mix']==(-1 if item['step']<0 else mix)
        best=min((t for t in trace if t['eligible']),key=lambda v:v['score'])
        assert best==result['validation']
        picked[str(seed)]=best
        for x in ('guard.safetensors','config.json','curve.json','selected.json','updates.jsonl'):note(folder/x)
    chosen=min(picked,key=lambda k:picked[k]['score'])
    model=from_seed(int(chosen))
    save_file({k:v.contiguous()for k,v in model.state_dict().items()},str(OUT/'guard.safetensors'),
              metadata={'method':'frozen Wave + duration fit + bounded early calibration',
                        'seed':chosen,'sample_rate':'24000'})
    loaded=load_checkpoint()
    x=torch.tensor([labels(read_jyutping(k))for k in ('ngau4','maan6','kaan3','sek6','bat1','baak3')])
    for a,b in zip(loaded.predict(x),model.predict(x)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for f in ('diagnostic.json','protocol.json','guard.safetensors'):note(OUT/f)
    for f in ('guard_probe','guard_protocol','guard_model','guard_train','guard_speak','guard_eval','guard_lock','next_train','next_eval'):
        note(Path('src')/(f+'.py'))
    note(Path('results/judge.safetensors'))
    note(PRIOR/'selection.json')
    assert digest('results/judge.safetensors')==read(PRIOR/'summary.json')['judge_sha256']
    payload={'seeds':list(SEEDS),'chosen_seed':int(chosen),'selected':picked,'files':files,
            'protocol':digest(OUT/'protocol.json'),'decision':protocol['decision'],
            'locked_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    verify(payload)
    write(OUT/'selection.json',payload)
    print('Locked',digest(OUT/'selection.json'),chosen,{s:a['step']for s,a in picked.items()})

if __name__=='__main__':lock()
