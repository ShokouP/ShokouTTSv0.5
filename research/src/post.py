"""Matched supervised, best-of-group, group-relative and direct-gradient post-training."""
from pathlib import Path
import argparse,time,json,math
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from acoustic import load_model,load_features,acoustic_loss
from adapter import Policy,Controls
from group_opt import draw,aggregate,group_loss,best_loss
from reward import reader

# Larger always means better. All six components are on human training references.
# These weights are not fit to the waveform recognizer.
WEIGHTS=[.27,.10,.27,.08,.18,.10]
def measures(critic,z,ld,x,t,d):
    logits=critic(z)
    out=[]
    for i,v in enumerate(logits):
        # Temperature scaling avoids rewarding model confidence above all else.
        q=F.cross_entropy(v.float()/1.55,x[:,i],reduction='none')
        out.append(-torch.log1p(q))
    err=(z-t).abs()
    spec=err[:,:,:200].mean((1,2))
    change=(torch.diff(z[:,:,:200],dim=1)-torch.diff(t[:,:,:200],dim=1)).abs().mean((1,2))
    out.append(-spec-.30*change-.15*err[:,:,200:203].mean((1,2)))
    # Safeguard against the trivial solution of hyper-slow pronunciations.
    duration=(ld-d.log()).abs().mean(1)
    total=(ld.exp().sum(1)/d.sum(1)).log().abs()
    f0=err[:,:,203].mean(1)
    out.append(-duration-.7*total-.6*f0-.2*err[:,:,204].mean(1))
    return torch.stack(out,1)

def objective(values):
    return (values*values.new_tensor(WEIGHTS)).sum(-1)

def main(args):
    torch.manual_seed(args.seed)
    dev=args.device
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    base=load_model(args.model,dev).requires_grad_(False)
    critic=reader(args.reader,dev)
    # The frozen, single-layer GRU has no dropout. cuDNN requires a training
    # forward pass to retain buffers for input gradients. All weights remain frozen.
    critic.context.train()
    rows,groups,x,y,d=load_features(root,dev)
    train=torch.tensor(groups['train'],device=dev)
    val=torch.tensor(groups['val'],device=dev)
    y=(y-base.mean)/base.scale
    ctrl=Controls().to(dev)
    ctrl.fit(x[train],y[train])
    save_file(ctrl.state_dict(),str(out/'controls.safetensors'))
    with torch.no_grad():
        preds=[base(a)for a in x.split(128)]
        yp,dp=[torch.cat(v)for v in zip(*preds)]
        all_terms=torch.cat([ctrl.terms(a,b)for a,b in zip(x.split(192),yp.split(192))])
    def apply(ids,actions):
        return ctrl(yp[ids],dp[ids],all_terms[ids],actions)
    def score(ids,z,ld):
        return measures(critic,z,ld,x[ids],y[ids],d[ids])
    @torch.no_grad()
    def validate(pi):
        z,ld=apply(val,pi(x[val]))
        q=score(val,z,ld)
        return {'proxy':float(objective(q).mean()),'fit':float(acoustic_loss(z,y[val],ld,d[val])),
                'terms':[round(a,5)for a in q.mean(0).tolist()],'control':float(pi(x[val]).square().mean().sqrt())}
    params=vars(args)|{'weights':WEIGHTS,'train':len(train),'val':len(val)}
    (out/'config.json').write_text(json.dumps(params,indent=2)+'\n','utf8')
    for mode in args.modes:
        torch.manual_seed(args.seed)
        pi=Policy().to(dev)
        best=-1.e8
        start=time.monotonic()
        rng=torch.Generator(device=dev).manual_seed(args.seed+2026)
        exploration=torch.Generator(device=dev).manual_seed(args.seed+70)
        lr={'sft':.0014,'best':.0011,'group':.00032,'direct':.0008}[mode]
        opt=torch.optim.AdamW(pi.parameters(),lr=lr,weight_decay=.025,fused=dev=='cuda')
        stream=(out/(mode+'.jsonl')).open('w',encoding='utf8')
        def update(loss):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pi.parameters(),1.)
            opt.step()
        for step in range(args.steps+1):
            opt.param_groups[0]['lr']=lr*(.1+.9*(.5+.5*math.cos(step/args.steps*math.pi)))
            if step:
                ids=train[torch.randint(len(train),(args.batch,),generator=rng,device=dev)]
                if mode in ('sft','direct'):
                    action=pi(x[ids])
                    z,ld=apply(ids,action)
                    if mode=='sft':
                        loss=acoustic_loss(z,y[ids],ld,d[ids])+.0005*action.square().mean()
                    else:
                        loss=-objective(score(ids,z,ld)).mean()+.4*acoustic_loss(z,y[ids],ld,d[ids])+.009*action.square().mean()
                    update(loss)
                else:
                    g=args.group
                    with torch.no_grad():
                        previous=pi(x[ids])
                        proposals=draw(previous,g,args.sigma,generator=exploration)
                        expanded=ids.repeat_interleave(g)
                        z,ld=apply(expanded,proposals.flatten(0,1))
                        quality=score(expanded,z,ld).view(len(ids),g,-1)
                        adv=aggregate(quality,WEIGHTS,eps=.001)
                    if mode=='best':
                        update(best_loss(pi(x[ids]),proposals,adv))
                    elif mode=='group':
                        for _ in range(3):
                            update(group_loss(pi(x[ids]),previous,proposals,adv,args.sigma,weight=.011))
            if step%100==0 or step in (25,args.steps):
                stats=validate(pi)
                # One shared proxy for selection across all methods. No waveform
                # judge or final test score is accessible to this script.
                quality=stats['proxy']-.44*stats['fit']
                if not math.isfinite(quality):raise ValueError('Invalid quality')
                if quality>best:
                    best=quality
                    save_file(pi.state_dict(),str(out/(mode+'.safetensors')))
                item={'step':step,'seconds':round(time.monotonic()-start,2),'best':quality==best,**stats}
                stream.write(json.dumps(item)+'\n');stream.flush()
                print(mode,step,round(quality,5),round(stats['proxy'],5),round(stats['fit'],5),round(stats['control'],4),'*' if quality==best else '-',item['seconds'],flush=True)
        stream.close()
    print('Max allocated GPU MiB:',torch.cuda.max_memory_allocated()//1048576 if dev=='cuda'else 0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='data/kt');p.add_argument('--out',default='results/post')
    p.add_argument('--model',default='results/acoustic/acoustic.safetensors')
    p.add_argument('--reader',default='results/reader.safetensors')
    p.add_argument('--steps',type=int,default=900);p.add_argument('--batch',type=int,default=48)
    p.add_argument('--group',type=int,default=6);p.add_argument('--sigma',type=float,default=.39)
    p.add_argument('--modes',nargs='+',choices=['sft','best','group','direct'],default=['sft','best','group','direct'])
    p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,default=2795)
    main(p.parse_args())
