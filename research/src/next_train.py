"""Bandit post-training with non-differentiable, quantized WORLD waveform feedback.
No downstream evaluation models or test examples are used in this file.
"""
import math,json,time,argparse
from concurrent.futures import ThreadPoolExecutor
import torch
import torch.nn.functional as F
import numpy as np
from safetensors.torch import save_file
from next_ear import OUT,rows_for,digest,write,Front,frozen
from next_model import SEEDS, direct, post, Edges, D
from acoustic import labels, restore
from speak import world

INTERVALS=(0,36,84,132,180)
SIGMA=.35
BATCH=20
K=4
LR=.034
KL=.008

def from_wave(pair):
    z,d=pair
    # Discrete durations, thresholded voicing, WORLD and PCM16 quantization.
    wav=world(restore(z,d))
    return np.rint(wav*32767).astype(np.int16).astype(np.float32)/32767.

class Feedback:
    def __init__(self,threads):
        self.net=frozen('cuda')
        self.front=Front().cuda()
        self.pool=ThreadPoolExecutor(max_workers=threads)
    def close(self):
        self.pool.shutdown()
    @torch.no_grad()
    def __call__(self,model,x,z,d):
        physical=(z*model.base.scale+model.base.mean).cpu().numpy()
        duration=d.exp().cpu().numpy()
        waves=list(self.pool.map(from_wave,zip(physical,duration)))
        q=self.net(self.front(waves))
        err=torch.stack([F.cross_entropy(l/1.40,x[:,j],reduction='none')for j,l in enumerate(q)],1)
        hard=torch.stack([l.argmax(1)!=x[:,j]for j,l in enumerate(q)],1).float()
        # Log scale limits influence from confidently wrong segments.
        return torch.log1p(err)+.075*hard,hard

@torch.no_grad()
def apply(model,edge,x,z,d,a):
    return edge.apply_action(model.bank,x,z,d,a)

@torch.no_grad()
def validate(model,edge,fb,x,z,d,truth):
    checks=[]
    for b in range(0,len(x),84):
        sl=slice(b,b+84)
        q,ld=apply(model,edge,x[sl],z[sl],d[sl],edge(x[sl]))
        err,incorrect=fb(model,x[sl],q,ld)
        # Distance from the frozen starting point in normalized WORLD units.
        motion=(q[:,:,100:200]-z[sl,:,100:200]).abs().mean((1,2))
        dur=(ld.exp().round().sum(1)-truth[sl]).abs()*(256/24)
        checks.append(torch.cat((err,incorrect,motion[:,None],dur[:,None]),1))
    v=torch.cat(checks)
    cost=float((v[:,:4]*v.new_tensor([1,.50,1,.50])).sum(1).mean())
    return dict(error=cost,errors=v[:,4:8].sum(0).int().tolist(),
                all=int((v[:,4:8].sum(1)==0).sum()),motion=float(v[:,8].mean()),
                duration=float(v[:,9].mean()))

def subtract_loss(current,previous,act,adv):
    # Factorized clipped REINFORCE. Each of the two edge blocks has an
    # independent Gaussian policy. Clip block ratios, not individual coordinates.
    old=((act-previous[:,None])/SIGMA).square().sum(-1)
    now=((act-current[:,None])/SIGMA).square().sum(-1)
    ratio=((old-now)*.5).clamp(-10,10).exp()
    reinforce=torch.minimum(ratio*adv,ratio.clamp(.82,1.18)*adv)
    return -reinforce.mean()+KL*.5*(current/SIGMA).square().sum(-1).mean()

@torch.no_grad()
def project(model,policy,x,z,ld):
    # Use a deterministic, label-blind subset of train (stride 5 across bundled
    # tones) to keep the expected envelope intervention inside a trust region.
    # Leave duration and source/voicing dimensions untouched.
    moments=policy(x)
    def change(scale):
        action=moments.clone()
        action[:,:,:7]*=scale
        q,_=apply(model,policy,x,z,ld,action)
        return float((q[:,:,100:200]-z[:,:,100:200]).abs().mean())
    magnitude=change(1.)
    if magnitude<=.044:
        return 1.,magnitude
    lo,hi=0.,1.
    for _ in range(7):
        v=(lo+hi)/2
        if change(v)<=.044:lo=v
        else:hi=v
    policy.on[:,:7].mul_(lo)
    policy.tail[:,:7].mul_(lo)
    return lo,magnitude

def run(seed,fb,folder,projected):
    dest=folder/str(seed)
    intervals=(0,24,60,108) if projected else INTERVALS
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed+291)
    model=direct(seed,'cuda')
    policy=Edges().cuda()
    train=rows_for('train')
    val=rows_for('val')
    assert len(train)==4290 and len(val)==534
    assert not ({r['base']for _,r in train}&{r['base']for _,r in val})
    n=len(train)
    data=train+val
    x=torch.tensor([labels(r)for _,r in data],device='cuda')
    duration=torch.tensor([r['frames']for _,r in data],device='cuda')
    with torch.no_grad():
        z,d=[torch.cat(a) for a in zip(*(model(v)for v in x.split(128)))]
    assert torch.isfinite(z).all() and torch.isfinite(d).all()
    # Prioritize less frequent categories without querying any external scores.
    weights=sum(x[:n,j].bincount()[x[:n,j]].float().rsqrt()for j in (0,2))
    rng=torch.Generator(device='cuda').manual_seed(81131+seed)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=LR,weight_decay=.01,fused=True)
    t0=time.monotonic()
    best=math.inf
    trace=[]
    saved=None
    stream=(dest/'updates.jsonl').open('w',encoding='utf8')
    for step in range(intervals[-1]+1):
        if step:
            ids=torch.multinomial(weights,BATCH,replacement=True,generator=rng)
            optimizer.param_groups[0]['lr']=LR*(.20+.80*math.cos(.5*math.pi*step/intervals[-1])**2)
            with torch.no_grad():
                previous=policy(x[ids])
                noise=torch.randn(BATCH,K//2,2,D,device='cuda',generator=rng)
                actions=previous[:,None]+SIGMA*torch.cat([noise,-noise],1)
                j=ids.repeat_interleave(K)
                q,ld=apply(model,policy,x[j],z[j],d[j],actions.flatten(0,1))
                cost,hard=fb(model,x[j],q,ld)
                temporal=(ld.exp().round().sum(1)-duration[j]).abs()/duration[j].clamp_min(30)
                delta=(q[:,:,100:200]-z[j,:,100:200]).abs().mean((1,2))
                # Shared nucleus/tone and timing guard. More weight goes to the
                # head corresponding to each local action.
                values=-(cost[:,[0,2]]+.075*cost[:,[2,0]]+
                         (.14*cost[:,1]+.09*cost[:,3]+.16*temporal+.18*delta)[:,None])
                values=values.view(BATCH,K,2)
                centered=values-values.mean(1,keepdim=True)
                spread=centered.square().mean(1,keepdim=True).sqrt()
                adv=(centered/spread.clamp_min(.017)).clamp(-2.,2.)
            for _ in range(2):
                loss=subtract_loss(policy(x[ids]),previous,actions,adv)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),.90)
                optimizer.step()
            if not torch.isfinite(loss):raise RuntimeError('invalid policy loss')
            tr=dict(step=step,reward=values.mean((0,1)).tolist(),spread=spread.mean().item(),
                    loss=loss.item(),candidate_errors=hard.sum(0).int().tolist())
            if projected and step%6==0:
                strength,before=project(model,policy,x[:n:5],z[:n:5],d[:n:5])
                tr['projection']=strength
                tr['train_before']=before
            stream.write(json.dumps(tr)+'\n')
            if step%12==0:
                stream.flush()
                print('update',seed,step,round(tr['loss'],4),round(time.monotonic()-t0,2),flush=True)
        if step in intervals:
            stat=validate(model,policy,fb,x[n:],z[n:],d[n:],duration[n:])
            if step==0:base_duration=stat['duration']
            eligible=stat['duration']<=base_duration+8 and stat['motion']<=.055
            selection=stat['error']+.32*stat['motion']+.001*max(0,stat['duration']-base_duration)
            state=bool(eligible and selection<best)
            if state:
                best=selection
                saved=step
                save_file(policy.state_dict(),str(dest/'wave.safetensors'))
            row=dict(seed=seed,step=step,seconds=round(time.monotonic()-t0,2),saved=state,
                     eligible=eligible,selection=selection,**stat)
            trace.append(row)
            print('validate',row,flush=True)
            write(dest/'curve.json',trace)
    stream.close()
    result=dict(seed=seed,steps=intervals[-1],selected=saved,validation=min((r for r in trace if r['eligible']),key=lambda r:r['selection']),
                train=len(train),val=len(val),candidates=BATCH*K*intervals[-1],seconds=round(time.monotonic()-t0,2),
                parameters=sum(p.numel()for p in policy.parameters()))
    result['hashes']={str(path):digest(path)for path in [dest/'wave.safetensors',OUT/'ear.safetensors',
              post(seed)/'controls.safetensors',post(seed)/'direct.safetensors','results/acoustic/acoustic.safetensors']}
    write(dest/'selected.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),choices=SEEDS)
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--pilot',action='store_true',help='Run the feasibility pilot, before projection')
    args=p.parse_args()
    folder=OUT if args.pilot else OUT/'projected'
    folder.mkdir(parents=True,exist_ok=True)
    if any((folder/str(s)/'selected.json').exists()for s in args.seeds):
        raise SystemExit('Already trained. Use a clean output directory to rerun.')
    if (OUT/'selection.json').exists():raise SystemExit('Selection already locked.')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    assert digest(OUT/'ear.safetensors')==json.loads((OUT/'ear.json').read_bytes())['sha256']
    write(folder/'policy.json',dict(batch=BATCH,candidates=K,sigma=SIGMA,lr=LR,kl=KL,eval_steps=INTERVALS if args.pilot else (0,24,60,108),
           score='min error + .32 motion + .001 max(0, duration - reference)',
           guards='motion <= .055, duration <= reference+8ms',seeds=SEEDS,train_only=True))
    fb=Feedback(args.threads)
    try:
        for seed in args.seeds:
            print('start',seed,flush=True)
            result=run(seed,fb,folder,not args.pilot)
            print('done',seed,result['selected'],result['seconds'],flush=True)
    finally:
        fb.close()
