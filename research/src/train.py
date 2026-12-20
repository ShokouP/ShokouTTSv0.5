"""Train the acoustic model from random initialization using aligned real speech."""
import json, os, math, argparse,time,random,sys
import numpy as np
from pathlib import Path
import torch
from safetensors.torch import save_file
from acoustic import Acoustic,load_features,norm_stats,acoustic_loss,configuration

def atomic_save(model,out):
    tmp=out.with_suffix('.part')
    save_file({k:t.detach().cpu().contiguous()for k,t in model.state_dict().items()},str(tmp))
    tmp.replace(out)

@torch.no_grad()
def validate(model,x,target,dur,indices):
    model.eval()
    a,ld=model(x[indices])
    y=target[indices]
    diff=(a-y).abs()*model.scale
    mask=(y[:,:,-1]+1)/2
    metrics={'loss':float(acoustic_loss(a,y,ld,dur[indices])),
             'logmel':float(diff[:,:,:100].mean()),
             'envelope_db':float(diff[:,:,100:200].mean()*8.68589),
             'pitch_st':float((diff[:,:,-2]*mask).sum()/mask.sum()*12/math.log(2)),
             'duration_ms':float((ld.exp().sum(1)-dur[indices].sum(1)).abs().mean()*256/24)}
    model.train()
    return metrics

@torch.no_grad()
def full_training_loss(model,x,target,dur,indices):
    # Calculate the same loss with dropout off. Fixed partitions and equal
    # per-sample weight; each record has the same canonical frame count.
    model.eval()
    acc=torch.zeros((),device=x.device)
    for ids in indices.split(128):
        a,ld=model(x[ids])
        acc+=acoustic_loss(a,target[ids],ld,dur[ids])*len(ids)
    model.train()
    return float(acc/len(indices))

def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed);np.random.seed(args.seed)
    dev=args.device
    gpu=dev.startswith('cuda')
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    if gpu:torch.backends.cudnn.allow_tf32=True
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    rows,groups,x,y,d=load_features(Path(args.root),dev)
    print('Groups:',[(name,len(indices))for name,indices in groups.items()],flush=True)
    train=torch.from_numpy(groups['train']).to(dev);val=torch.from_numpy(groups['val']).to(dev)
    model=Acoustic(args.width).to(dev)
    model.mean[:],model.scale[:]=norm_stats(y[train])
    y=(y-model.mean)/model.scale
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.012,betas=(.9,.98),fused=gpu)
    print('Model',sum(p.numel()for p in model.parameters()),dev,flush=True)
    conf=configuration()|vars(args)|{'torch':str(torch.__version__),'parameters':sum(p.numel()for p in model.parameters())}
    (out/'config.json').write_text(json.dumps(conf,indent=2)+'\n','utf8')
    start=time.monotonic();best=float('inf')
    stream=(out/'trace.jsonl').open('w',encoding='utf8')
    for step in range(args.steps+1):
        lr=args.lr*min(1,(step+1)/min(150,args.steps*.12))*(.06+.94*(1+math.cos(math.pi*step/args.steps))/2)
        opt.param_groups[0]['lr']=lr
        if step:
            ids=train[torch.randint(len(train),(args.batch,),device=dev)]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=gpu):
                pred,ld=model(x[ids])
            loss=acoustic_loss(pred,y[ids],ld,d[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if step in (0,10,50,args.steps)or step%args.interval==0:
            metrics=validate(model,x,y,d,val)
            if args.trace_train:metrics['train_loss']=full_training_loss(model,x,y,d,train)
            if not math.isfinite(metrics['loss']):raise RuntimeError('invalid metrics')
            ok=metrics['loss']<best
            if ok:
                best=metrics['loss'];atomic_save(model,out/'acoustic.safetensors')
            item={'step':step,'seconds':round(time.monotonic()-start,2),'best':ok,'lr':round(lr,8),
                  **{k:round(v,6)for k,v in metrics.items()}}
            stream.write(json.dumps(item)+'\n');stream.flush()
            print(item,flush=True)
    stream.close()
    print('Peak allocated MiB',torch.cuda.max_memory_allocated()//(1024**2) if gpu else 0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='results/acoustic')
    p.add_argument('--root',default='data/kt')
    p.add_argument('--width',type=int,default=160)
    p.add_argument('--steps',type=int,default=4800)
    p.add_argument('--interval',type=int,default=200)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=.0016)
    p.add_argument('--seed',type=int,default=6511)
    p.add_argument('--device',default='cuda')
    p.add_argument('--trace-train',action='store_true')
    train(p.parse_args())
