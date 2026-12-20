"""Verify train/validation artifacts and seal the model before independent evaluation."""
from pathlib import Path
import json, time, hashlib
import torch
from safetensors.torch import save_file
from next_model import OUT,SEEDS,load_wave
from next_ear import digest,write
from next_speak import load_checkpoint
from acoustic import labels,read_jyutping

def read(path):
    return json.loads(path.read_bytes())

def verify(lock):
    for file,h in lock['files'].items():
        if digest(file)!=h:raise ValueError('Changed artifact: '+file)

def lock_selection():
    torch.set_num_threads(2)
    assert not (OUT/'selection.json').exists()
    assert not any(OUT.glob('compare-*.json'))
    proj=OUT/'projected'
    selected={}
    files={}
    for seed in SEEDS:
        folder=proj/str(seed)
        trace=read(folder/'curve.json')
        run=read(folder/'selected.json')
        assert [v['step']for v in trace]==[0,24,60,108]
        assert run['train']==4290 and run['val']==534
        assert run['parameters']==261
        for row in trace:
            assert row['eligible']==(row['duration']<=trace[0]['duration']+8 and row['motion']<=.055)
            score=row['error']+.32*row['motion']+.001*max(0,row['duration']-trace[0]['duration'])
            assert abs(row['selection']-score)<1.e-8
        winner=min((r for r in trace if r['eligible']),key=lambda v:v['selection'])
        assert winner==run['validation'] and winner['step']==run['selected']
        selected[str(seed)]=winner
        files.update(run['hashes'])
        files.update({str(f):digest(f)for f in (folder/'curve.json',folder/'selected.json')})
    assert all(digest(f)==h for f,h in files.items())
    chosen=min(selected,key=lambda k:selected[k]['selection'])
    model=load_wave(int(chosen))
    save_file({k:v.contiguous()for k,v in model.state_dict().items()},str(OUT/'wave.safetensors'),
              metadata={'method':'direct + projected waveform feedback RL','seed':chosen,'sample_rate':'24000'})
    loaded=load_checkpoint()
    x=torch.tensor([labels(read_jyutping(v))for v in ('ngau4','maan6','sek6','baak3')])
    for a,b in zip(model.predict(x),loaded.predict(x)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    for file in [OUT/'wave.safetensors',OUT/'ear.json',proj/'policy.json',
                 *(Path('src')/f for f in ['next_model.py','next_ear.py','next_train.py','next_speak.py','next_eval.py',
                                            'acoustic.py','adapter.py','speak.py','judge.py','report.py'])]:
        files[str(file)]=digest(file)
    result=dict(seeds=list(SEEDS),chosen_seed=int(chosen),selected=selected,
           primary='mean number of fully recognized syllables across all matched seeds; wave minus direct',
           uncertainty='paired bootstrap 10000 draws of 89 initial-final groups, 6 tones and 5 seeds kept together',
           decision='retain direct if validation or test mean paired gain is not positive; do not reselect by test score',
           prior_test_access='Evaluation split was previously used by earlier experiments; not a fresh blind holdout.',
           files=files,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    write(OUT/'selection.json',result)
    print('SELECTION LOCKED',chosen,dict((s,m['step'])for s,m in selected.items()),digest(OUT/'selection.json'))

if __name__=='__main__':
    lock_selection()
