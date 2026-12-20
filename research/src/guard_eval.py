"""Final evaluation in one pass. Frozen Wave scores are read from the prior stage."""
from pathlib import Path
import time,json,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from next_ear import digest,write,rows_for
from next_eval import DEMOS
from next_lock import read,verify
from next_model import load_wave
from guard_model import load_checkpoint,from_seed
from guard_protocol import OUT,PRIOR,check
from judge import get_classifier
from report import evaluate
from speak import synth,world,save_sequence

def stats(results,rows):
    seeds=list(results)
    keys=[r['id']for r in rows]
    bases=sorted(set(r['base']for r in rows))
    groups=[[i for i,r in enumerate(rows)if r['base']==name]for name in bases]
    assert len(groups)==89 and all(len(g)==6 for g in groups)
    fields=['all','stop','nll','duration']
    result={'seeds':list(map(int,seeds)),'n':len(keys),'n_groups':len(groups)}
    for method in ('wave','guard'):
        records=[results[k][method]for k in seeds]
        result[method]={
            'all':[r['all']for r in records],
            'means':{k:float(np.mean([r[k]for r in records]))for k in fields},
            'sd':float(np.std([r['all']for r in records],ddof=1)),
            'mean_correct':np.mean([r['correct']for r in records],axis=0).tolist(),
            'nstop':records[0]['nstop']}
    delta=np.array([[int(key not in methods['guard']['wrong'])-
                     int(key not in methods['wave']['wrong']) for key in keys]
                     for methods in results.values()])
    cluster=delta[:,np.array(groups)].mean(axis=(0,2))
    draws=np.random.default_rng(30941).choice(cluster,(10000,len(groups))).mean(1)
    result['paired']={
       'gains':(delta==1).sum(1).tolist(),'losses':(delta==-1).sum(1).tolist(),
       'delta':delta.sum(1).tolist(),'mean_delta':float(delta.sum(1).mean()),
       'points':float(delta.mean()*100),'cluster_ci95_points':(np.quantile(draws,[.025,.975])*100).tolist()}
    return result

def criteria(summary):
    w=summary['test']['wave']
    g=summary['test']['guard']
    a,b=w['mean_correct'],g['mean_correct']
    return {'joint_improved':g['means']['all']>w['means']['all'],'onset_improved':b[0]>a[0],
            'mae_improved':g['means']['duration']<w['means']['duration'],
            'nucleus_safe':b[1]>=a[1],'tone_safe':b[3]>=a[3],'coda_safe':b[2]>=a[2]-1}

@torch.inference_mode()
def evaluate_guard(threads):
    if (OUT/'summary.json').exists():raise RuntimeError('Evaluation already complete')
    protocol=check()
    sealed=read(OUT/'selection.json')
    verify(sealed)
    assert sealed['protocol']==digest(OUT/'protocol.json')
    seal=digest(OUT/'selection.json')
    chosen=sealed['chosen_seed']
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    dev='cuda'
    start=time.monotonic()
    folder=OUT/'evaluation'
    folder.mkdir(exist_ok=True)
    metadata={'seal':seal,'judge_sha256':digest('results/judge.safetensors'),'chosen_seed':chosen,
              'demos':DEMOS,'decision_rule':protocol['decision'],'prior_metrics':'results/next/compare-{val,test}.json',
              'created':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    stamp=folder/'start.json'
    if stamp.exists():assert read(stamp)['seal']==seal
    else:write(stamp,metadata)
    judge=get_classifier('results/judge.safetensors',dev)
    with ThreadPoolExecutor(max_workers=threads)as pool:
        for split in ('val','test'):
            assert digest(OUT/'selection.json')==seal
            rows=[r for _,r in rows_for(split)]
            assert len(rows)==534
            prior=read(PRIOR/('compare-'+split+'.json'))
            names=[r['id']for r in rows]
            demo=[names.index(k) for k in DEMOS[split]]
            results={}
            for seed in sealed['seeds']:
                key=str(seed)
                baseline=prior[key]['wave']
                assert baseline['tot']==len(names)
                record=folder/f'{split}-{seed}.json'
                if record.exists():
                    result=read(record)
                else:
                    if seed==chosen:
                        guard=load_checkpoint(device=dev)
                        ref=load_wave(seed,dev)
                        base_audio=list(pool.map(world,synth(ref,DEMOS[split],dev)))
                        save_sequence(OUT/f'wave-{split}.wav',base_audio)
                        del ref
                    else:guard=from_seed(seed,dev)
                    if sealed['selected'][key]['step']<0:
                        # An exact unmodified Wave fallback has already been evaluated.
                        result=baseline
                        if seed==chosen:save_sequence(OUT/f'guard-{split}.wav',base_audio)
                    else:
                        feats=synth(guard,names,dev)
                        clips=list(pool.map(world,feats))
                        if not all(np.isfinite(y).all()and .02<np.std(y)and np.abs(y).max()<=1 for y in clips):
                            raise ArithmeticError('Invalid clips')
                        result=evaluate(clips,judge,dev,rows)
                        result['duration']=float(np.mean([abs(len(y)/24-r['frames']*256/24) for y,r in zip(clips,rows)]))
                        result['stop_errors']=result['nstop']-result['stop']
                        assert result['tot']==len(rows)
                        if seed==chosen:save_sequence(OUT/f'guard-{split}.wav',[clips[i]for i in demo])
                        del feats,clips
                    write(record,result)
                    del guard
                results[key]={'wave':baseline,'guard':result}
                print(split,seed,'joint',baseline['all'],'->',result['all'],result['correct'],
                      'stop',result['stop'],'nll',result['nll'],'mae',round(result['duration'],2),flush=True)
            write(OUT/f'compare-{split}.json',results)
            metadata[split]=stats(results,rows)
    metadata['rules']=criteria(metadata)
    metadata['retain_wave']=not all(metadata['rules'].values())
    metadata['seconds']=time.monotonic()-start
    metadata['peak_mb']=torch.cuda.max_memory_allocated()/1048576
    write(OUT/'summary.json',metadata)
    print('Result',metadata['rules'],'retain_wave',metadata['retain_wave'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=3)
    evaluate_guard(**vars(p.parse_args()))
