"""Single locked evaluation on a held-back classifier; results never feed the policy."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time, json, argparse
import numpy as np
import torch
from next_lock import verify, read
from next_model import direct, load_wave, OUT
from next_ear import digest,write,rows_for
from next_speak import load_checkpoint
from speak import synth,world,save_sequence
from judge import get_classifier
from report import evaluate

DEMOS={
 'val':'ngau4 kaan3 maan6 sim1 taam4 tak1 bat1 sek6 baak3'.split(),
 'test':'gaa1 kaa1 ngaa1 sam1 san1 sang1 sap1 sat1 sak1'.split(),
}

def stats(results,rows):
    seeds=list(results)
    keys=[r['id']for r in rows]
    bases=sorted(set(r['base']for r in rows))
    groups=[[i for i,r in enumerate(rows)if r['base']==name]for name in bases]
    assert len(groups)==89 and all(len(g)==6 for g in groups)
    fields=['all','stop','nll','duration']
    result={'seeds':list(map(int,seeds)),'n':len(keys),'n_groups':len(groups)}
    for method in ('direct','wave'):
        records=[results[k][method]for k in seeds]
        result[method]={
            'all':[r['all']for r in records],
            'means':{k:float(np.mean([r[k]for r in records]))for k in fields},
            'sd':float(np.std([r['all']for r in records],ddof=1)),
            'mean_correct':np.mean([r['correct']for r in records],axis=0).tolist(),
            'nstop':records[0]['nstop']}
    delta=np.array([[int(key not in methods['wave']['wrong'])-
                     int(key not in methods['direct']['wrong']) for key in keys]
                     for methods in results.values()])
    cluster=delta[:,np.array(groups)].mean(axis=(0,2))
    draws=np.random.default_rng(30941).choice(cluster,(10000,len(groups))).mean(1)
    result['paired']={
       'gains':(delta==1).sum(1).tolist(),'losses':(delta==-1).sum(1).tolist(),
       'delta':delta.sum(1).tolist(),'mean_delta':float(delta.sum(1).mean()),
       'points':float(delta.mean()*100),'cluster_ci95_points':(np.quantile(draws,[.025,.975])*100).tolist()}
    return result

@torch.inference_mode()
def evaluate_once(lock,threads):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    models=lock['seeds']
    chosen=lock['chosen_seed']
    device='cuda'
    judge_path='results/judge.safetensors'
    seal=digest(OUT/'selection.json')
    log=dict(seal=seal,judge_sha256=digest(judge_path),torch=str(torch.__version__),
             demos=DEMOS,chosen_seed=chosen,created=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    root=OUT/'evaluation'
    root.mkdir(exist_ok=True)
    marker=root/'start.json'
    if marker.exists():
        prior=read(marker)
        assert prior['seal']==seal and prior['judge_sha256']==log['judge_sha256']
    else:write(marker,log)
    rec=get_classifier(judge_path,device)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=threads)as pool:
        for split in ('val','test'):
            # Only enter the previously exposed test partition after sealing the source and weights.
            assert digest(OUT/'selection.json')==seal
            gold=[r for _,r in rows_for(split)]
            assert len(gold)==534
            names=[r['id']for r in gold]
            demos=[names.index(k) for k in DEMOS[split]]
            results={}
            for seed in models:
                per_seed={}
                for mode in ('direct','wave'):
                    file=root/f'{split}-{seed}-{mode}.json'
                    if file.exists():
                        per_seed[mode]=read(file)
                        continue
                    if mode=='direct':
                        model=direct(seed,device)
                    elif seed==chosen:
                        model=load_checkpoint(device=device)
                    else:
                        model=load_wave(seed,device)
                    fs=synth(model,names,device)
                    clips=list(pool.map(world,fs))
                    assert all(np.isfinite(x).all()and .03<float(np.std(x)) and float(abs(x).max())<=1 for x in clips)
                    result=evaluate(clips,rec,device,gold)
                    result['duration']=float(np.mean([abs(len(y)/24-r['frames']*256/24)for y,r in zip(clips,gold)]))
                    result['stop_errors']=result['nstop']-result['stop']
                    assert result['tot']==len(names)
                    if seed==chosen:
                        save_sequence(OUT/f'{mode}-{split}.wav',[clips[i]for i in demos])
                    write(file,result)
                    per_seed[mode]=result
                    print(split,seed,mode,result['all'],result['correct'],result['stop'],result['nll'],
                          round(result['duration'],2),round(time.monotonic()-start,2),flush=True)
                    del model,fs,clips
                results[str(seed)]=per_seed
            write(OUT/f'compare-{split}.json',results)
            log[split]=stats(results,gold)
    log['retain_direct']=not all(log[s]['paired']['mean_delta']>0 for s in ('val','test'))
    log['seconds']=round(time.monotonic()-start,2)
    log['peak_mb']=round(torch.cuda.max_memory_allocated()/1048576,2)
    write(OUT/'summary.json',log)
    print('Final',log['test']['paired'],'retain_direct',log['retain_direct'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=3)
    args=p.parse_args()
    if (OUT/'summary.json').exists():raise SystemExit('Already evaluated. Read summary.json.')
    lock=read(OUT/'selection.json')
    verify(lock)
    evaluate_once(lock,args.threads)
