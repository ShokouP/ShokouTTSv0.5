"""Artifact-level checks and paired descriptive statistics. Never performs new model selection."""
from pathlib import Path
from collections import Counter
import json,math,wave
import numpy as np
from next_ear import digest,write
from next_model import SEEDS,OUT,post
from next_lock import verify,read
from acoustic import read_jyutping

def audio(path):
    with wave.open(str(path),'rb')as stream:
        assert stream.getframerate()==24000 and stream.getnchannels()==1 and stream.getsampwidth()==2
        y=np.frombuffer(stream.readframes(stream.getnframes()),'<i2').astype(float)/32768
    peak=float(abs(y).max())
    rms=float(np.sqrt(np.mean(y*y)))
    assert .03<rms<.5 and .2<peak<1
    return dict(seconds=len(y)/24000,peak=peak,rms=rms,sha256=digest(path))

def audit():
    summary=read(OUT/'summary.json')
    lock=read(OUT/'selection.json')
    assert summary['seal']==digest(OUT/'selection.json')
    verify(lock)
    assert summary['judge_sha256']==digest('results/judge.safetensors')
    results={'checkpoints_match':True,'audio':{},'training':{}}
    total=0
    for name in SEEDS:
        folder=OUT/'projected'/str(name)
        record=read(folder/'selected.json')
        trace=[json.loads(row)for row in (folder/'updates.jsonl').read_text('utf8').splitlines()]
        assert [v['step']for v in trace]==list(range(1,109))
        assert sum('projection'in v for v in trace)==18
        assert len(trace)*80==record['candidates']
        total+=record['candidates']
        results['training'][str(name)]=dict(selected=record['selected'],candidate_count=record['candidates'],
            projected_updates=sum(v.get('projection',1.)<1 for v in trace),
            waveform_std_reward=float(np.mean([v['spread']for v in trace])))
    assert total==43200
    for split in ('val','test'):
        results[split]={}
        baseline_checks={}
        results[split]['direct_recheck']=baseline_checks
        runs=read(OUT/f'compare-{split}.json')
        for part in ['onset','nucleus','coda','tone']:
            def counts(method):
                return Counter(str(read_jyutping(x)[part]) or '∅' for s in runs.values()
                    for x in s[method][part+'_errors'])
            a,b=counts('direct'),counts('wave')
            # Repeated seeds share each item; counts here are descriptive means, not independent trials.
            results[split][part]={k:[a[k]/len(runs),b[k]/len(runs)]for k in sorted(set(a)|set(b))}
        for seed,v in runs.items():
            # Verify against previous diagnostics only AFTER the sealed evaluation.
            previous=(post(int(seed)) if seed!='2795' else Path('results'))/f'compare-{split}.json'
            if previous.exists():
                prior=read(previous)['direct']
                baseline_checks[seed]={k:prior[k]==v['direct'][k] for k in
                              ['all','correct','stop','nll','duration','wrong']}
            for name in ('direct','wave'):
                row=v[name]
                assert row['tot']==534 and 534-len(row['wrong'])==row['all']
                assert row['stop']+row['stop_errors']==row['nstop']
                for j in range(4):
                    assert sum(j in v for v in row['wrong'].values())+row['correct'][j]==534
        for name in ('direct','wave'):
            results['audio'][f'{name}-{split}']=audio(OUT/f'{name}-{split}.wav')
            assert summary[split][name]['all']==[v[name]['all']for v in runs.values()]
        expected=np.array(summary[split]['wave']['all'])-np.array(summary[split]['direct']['all'])
        assert np.array_equal(expected,summary[split]['paired']['delta'])
        print(split,summary[split]['paired'])
    write(OUT/'audit.json',results)
    print('Checked',total,'main training candidates, 5 seeds, 4 PCM demos, 20 prediction sets.')

if __name__=='__main__':
    audit()
