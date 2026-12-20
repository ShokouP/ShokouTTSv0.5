"""Closed-set diagnostic classifier trained exclusively on real training waveforms."""
from pathlib import Path
import numpy as np,math,torch
from torch import nn
import torch.nn.functional as F
import argparse,time,json
from safetensors.torch import save_file,load_file
from acoustic import VOCABS,labels,partitions
from analyze import filters
OUTS=[len(v)for v in VOCABS[:4]]
def logmel(batch,bank):
    spec=torch.stft(batch,1024,256,window=torch.hann_window(1024,device=batch.device),return_complex=True)
    return (spec.abs().transpose(-1,-2)@bank).clamp(min=1e-5).log()
def spectrograms(batch,bank):
    # Only the waveform is provided. Resample the full recording including both
    # edges. No access to the acoustic model, durations or F0 labels.
    tidy=torch.zeros((len(batch),168*256),device=bank.device)
    frames=[]
    for i,x in enumerate(batch):
        x=torch.as_tensor(x,device=bank.device)
        n=min(len(x),tidy.size(1))
        x=x[:n]
        frame_rms=(x[:n//256*256].reshape(-1,256).square().mean(1)+1e-10).sqrt()
        act=frame_rms>frame_rms.max()*.050
        h=torch.arange(len(act),device=bank.device)
        first=torch.where(act,h,len(act)).min()-3
        last=torch.where(act,h,-1).max()+4
        frames.append(torch.stack((first.clamp(min=0),last.clamp(max=len(act)))))
        tidy[i,:n]=x
    frames=torch.stack(frames)
    f=logmel(tidy,bank)
    pos=frames[:,:1]+(frames[:,1:]-frames[:,:1]-1)*torch.linspace(0,1,96,device=f.device)[None]
    ix=torch.arange(len(f),device=f.device)[:,None]
    start=pos.long().clamp(0,166)
    frac=(pos-start).unsqueeze(-1)
    x=f[ix,start]*(1-frac)+f[ix,start+1]*frac
    return ((x+3.)/2.7).transpose(1,2)
def features(waves,device):
    bank=torch.tensor(filters,device=device)
    return torch.cat([spectrograms(waves[i:i+100],bank)for i in range(0,len(waves),100)])

class Recognizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Conv1d(100,144,3,padding=1)
        self.blocks=nn.ModuleList([
            nn.Sequential(nn.BatchNorm1d(144),nn.GELU(),nn.Conv1d(144,144,5,padding=d*2,dilation=d),
                          nn.BatchNorm1d(144),nn.GELU(),nn.Dropout(.13),nn.Conv1d(144,144,1))
            for d in (1,2,4,8,4,2)])
        self.combine=nn.Sequential(nn.BatchNorm1d(144),nn.GELU(),nn.AvgPool1d(16),
                                 nn.Flatten(),nn.Dropout(.22),nn.Linear(864,sum(OUTS)))
    def forward(self,x):
        h=self.project(x)
        for f in self.blocks:h=h+f(h)
        return self.combine(h.float()).split(OUTS,-1)
def metrics(logits,y):
    y=y[:,:4]
    pred=torch.stack([s.argmax(-1)for s in logits],1)
    eq=(pred==y)
    k=(y[:,2]>=4)&(y[:,2]<=6)
    a,b=y[:,2][k],pred[:,2][k]
    conf=torch.bincount(((a-4)*9+b),minlength=27).reshape(3,9)
    return {'correct':eq.sum(0).tolist(),'tot':len(eq),'all':int(eq.all(-1).sum()),
        'stop':int((a==b).sum()),'nstop':int(k.sum()),'confusion':conf.tolist()}
@torch.inference_mode()
def classify(net,x):
    return tuple(map(torch.cat,zip(*[net(z)for z in x.split(96)])))
def train(args):
    dev=args.device
    rows=json.loads((args.root/'metadata.json').read_bytes())
    x=np.load(args.root/'audio.npy',mmap_mode='r')
    y=torch.tensor([labels(r)[:4]for r in rows],device=dev)
    groups=partitions(rows)
    # Test recordings are never opened by the training loop.
    both=np.r_[groups['train'],groups['val']]
    xs=features([np.array(x[i,:rows[i]['frames']*256])for i in both],dev)
    targets=y[both]
    n=len(groups['train'])
    yv=targets[n:]
    print('Real audio, train/val',n,len(yv),xs.shape,flush=True)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    net=Recognizer().to(dev)
    optim=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.016,fused=dev=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,.0018,total_steps=args.steps,pct_start=.08)
    best=0;start=time.monotonic()
    for step in range(1,args.steps+1):
        ids=torch.randint(n,(64,),device=dev)
        b=xs[ids].clone()
        b=b+.06*torch.randn_like(b)+.09*torch.randn(64,100,1,device=dev)
        mask=(torch.arange(96,device=dev)[None,None]-torch.randint(96,(64,1,1),device=dev)).abs()<=2
        b=torch.where(mask,torch.zeros_like(b),b)
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=dev=='cuda'):
            z=net(b)
            loss=sum(F.cross_entropy(p,targets[ids,j],label_smoothing=.032)for j,p in enumerate(z))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        optim.step();sched.step()
        if step%150==0 or step==args.steps:
            net.eval()
            stats=metrics(classify(net,xs[n:]),yv)
            score=sum(stats['correct'])+stats['stop']
            if score>best:
                save_file(net.state_dict(),str(args.out))
                best=score
            print(step,round(time.monotonic()-start,1),stats['correct'],stats['all'],stats['stop'],stats['nstop'],best==score,flush=True)
            net.train()
def get_classifier(path,device):
    net=Recognizer()
    net.load_state_dict(load_file(str(path)))
    return net.eval().to(device)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/kt'))
    p.add_argument('--out',type=Path,default=Path('results/judge.safetensors'))
    p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=2471)
    train(p.parse_args())
