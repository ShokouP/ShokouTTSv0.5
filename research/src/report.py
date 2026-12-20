"""Evaluate waveform recognition. Never optimize a synthesizer against this model."""
from pathlib import Path
import json, argparse, math, time
import numpy as np
import torch
from judge import features,get_classifier,metrics,classify
from acoustic import labels,partitions,load_model,restore,read_jyutping
from speak import world,synth,vocos,vocos_weights,normalize,save_sequence
from concurrent.futures import ThreadPoolExecutor

def evaluate(wavs,recog,dev,rows):
    x=features(wavs,dev)
    y=torch.tensor([labels(r)[:4]for r in rows],device=dev)
    log=classify(recog,x)
    m=metrics(log,y)
    classes=torch.stack([x.argmax(-1)for x in log],1)
    decoded=classes.cpu().numpy()
    expected=y.cpu().numpy()
    m['wrong']={r['id']:[int(i)for i in np.flatnonzero(a!=b)]for r,a,b in zip(rows,decoded,expected)if np.any(a!=b)}
    m['mean_logp']=[round(float(torch.log_softmax(s,1).gather(1,y[:,i:i+1]).mean()),4)for i,s in enumerate(log)]
    m['nll']=round(-sum(m['mean_logp']),5)
    for i,c in enumerate(['onset','nucleus','coda','tone']):
        m[c+'_errors']=[rows[j]['id'] for j in np.flatnonzero(decoded[:,i]!=expected[:,i])]
    return m

@torch.inference_mode()
def run(a):
    X=json.loads((a.root/'metadata.json').read_bytes())
    ids=partitions(X)[a.split]
    rows=[X[i] for i in ids]
    net=get_classifier(a.judge,a.device)
    result={}
    for method in a.method:
        if method=='real':
            data=np.load(a.root/'audio.npy',mmap_mode='r')
            clips=[np.array(data[i,:X[i]['frames']*256])for i in ids]
        elif method.startswith('folder:'):
            import soundfile as sf
            clips=[sf.read(Path(method[7:])/(r['id']+'.wav'),dtype='float32')[0]for r in rows]
        else:
            q=load_model(a.model,a.device)
            z=synth(q,[r['id']for r in rows],a.device)
            if method=='vocos':
                w=vocos_weights(a.vocos,a.device)
                clips=[vocos(s,w)for s in z]
            elif method=='world':
                with ThreadPoolExecutor(4)as pool:clips=list(pool.map(world,z))
            else:raise ValueError(method)
        stats=evaluate(clips,net,a.device,rows)
        result[method]=stats
        print(method,stats['correct'],stats['all'],stats['stop'],stats['nstop'],stats['nll'],stats['confusion'],flush=True)
        print('errors',list(stats['wrong'])[:14],flush=True)
        if a.save:
            from soundfile import write
            dest=a.save/method
            dest.mkdir(exist_ok=True,parents=True)
            for r,y in zip(rows,clips):
                write(dest/(r['id']+'.wav'),y,24000)
    a.out.write_text(json.dumps(result,indent=2,ensure_ascii=False),'utf8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/kt'))
    p.add_argument('--judge',type=Path,default=Path('results/judge.safetensors'))
    p.add_argument('--model',type=Path,default=Path('results/acoustic/acoustic.safetensors'))
    p.add_argument('--out',type=Path,default=Path('results/baseline-val.json'))
    p.add_argument('--device',default='cuda')
    p.add_argument('--split',choices=['train','val','test'],default='val')
    p.add_argument('--method',nargs='+',default=['real','world'])
    p.add_argument('--save',type=Path);p.add_argument('--vocos',default='cache/vocos-pytorch_model.bin')
    run(p.parse_args())
