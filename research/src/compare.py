"""Matched end-to-end comparison with a held-back waveform recognizer."""
from pathlib import Path
import argparse,time,json
import numpy as np
import torch
from report import evaluate
from judge import get_classifier
from speak import synth,world,save_sequence,vocos,vocos_weights
from acoustic import load_model,partitions,labels
from adapter import attach
from concurrent.futures import ThreadPoolExecutor
@torch.inference_mode()
def run(args):
    dev=args.device
    root=Path(args.root)
    rows=json.loads((root/'metadata.json').read_bytes())
    ids=partitions(rows)[args.split]
    gold=[rows[i]for i in ids]
    names=[r['id']for r in gold]
    real=np.load(root/'audio.npy',mmap_mode='r')
    net=get_classifier(args.judge,dev)
    baseline=load_model(args.model,dev)
    modes=['real','world','sft','best','group','direct']
    if args.vocos:modes.append('vocos')
    results={}
    for mode in modes:
        if mode=='real':
            clips=[np.array(real[i,:rows[i]['frames']*256])for i in ids]
        else:
            model=baseline if mode in ('world','vocos')else attach(baseline,args.post,mode,dev)
            features=synth(model,names,dev)
            if mode=='vocos':
                w=vocos_weights(args.vocos,dev)
                clips=[vocos(z,w)for z in features]
            else:
                with ThreadPoolExecutor(max_workers=4)as pool:clips=list(pool.map(world,features))
        info=evaluate(clips,net,dev,gold)
        info['duration']=float(np.mean([abs(len(y)/24-r['frames']*256/24)for y,r in zip(clips,gold)]))
        info['stop_errors']=sum(sum(t)for t in info['confusion'])-info['stop']
        results[mode]=info
        print(mode,info['correct'],info['all'],info['stop'],info['nstop'],info['nll'],round(info['duration'],2),flush=True)
        if args.split=='val' and mode not in ('real','world','vocos'):
            demo='ngau4 kaan3 maan6 sim1 taam4 tak1 bat1 sek6 baak3'.split()
            save_sequence(Path(args.folder)/(mode+'-val.wav'),[clips[names.index(s)] for s in demo])
        if args.split=='test':
            demo='gaa1 kaa1 ngaa1 sam1 san1 sang1 sap1 sat1 sak1'.split()
            save_sequence(Path(args.folder)/(mode+'-test.wav'),[clips[names.index(s)] for s in demo])
    out=Path(args.folder)/('compare-'+args.split+'.json')
    out.write_text(json.dumps(results,indent=2,ensure_ascii=False),'utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--split',default='val',choices=['val','test'])
    p.add_argument('--root',default='data/kt');p.add_argument('--folder',default='results')
    p.add_argument('--judge',default='results/judge.safetensors')
    p.add_argument('--post',default='results/post')
    p.add_argument('--model',default='results/acoustic/acoustic.safetensors')
    p.add_argument('--device',default='cuda');p.add_argument('--vocos')
    run(p.parse_args())
