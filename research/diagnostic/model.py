"""Core routines for local experiments on separately prepared, licensed data.

Run directly for a CPU shape/consistency test using fabricated tensors only.
The offline numerical check in verify.py has no dependency on this module.
"""
from pathlib import Path
import sys, math, hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from judge import metrics, Recognizer, OUTS
from scipy import ndimage, signal
from scipy.fft import rfft
import parselmouth as pm
from analyze import filters

STEPS=2000
BATCH=64
CHECKS=list(range(150,STEPS,150))+[STEPS]
SEEDS=(3721,5573,8933)
HOP=120
WIN=signal.windows.hann(672,sym=False).astype(np.float32)
def prepare(x):
    x=np.asarray(x,dtype=np.float32).copy()
    x/=max(1e-8,np.max(abs(x)))
    assert len(x)>=1920 and np.isfinite(x).all()
    raw=np.lib.stride_tricks.sliding_window_view(np.pad(x,336,'reflect'),672)[::HOP]
    spectrum=abs(rfft(raw*WIN,n=1024))
    mel=spectrum@filters
    mel=np.log(np.maximum(mel,np.max(mel)*.00032))
    mel=ndimage.gaussian_filter1d(mel,1.45,axis=1)
    energy=np.sqrt((raw[:,216:456]**2).mean(1)+1.e-12)
    db=20*np.log10(energy/max(1e-8,np.quantile(energy,.97)))
    core=np.flatnonzero(db>-22)
    assert len(core)>0
    pitch=pm.Sound(x.astype(float),sampling_frequency=24000).to_pitch_ac(time_step=.005,pitch_floor=65,pitch_ceiling=504,voicing_threshold=.45,silence_threshold=.065)
    p=pitch.selected_array['frequency']
    t=np.arange(len(db))*.005
    k=np.clip(np.rint((t-pitch.x1)/pitch.dx).astype(int),0,len(p)-1)
    f0=p[k]
    good=(f0>0)&(db>-25)&(t>=pitch.x1-.0025)&(t<=(pitch.xs()[-1]+.0025))
    good&=(ndimage.uniform_filter1d(good.astype(float),5,mode='constant')>.49) if good.sum()>5 else True
    v=np.flatnonzero(good)
    edge_min=max(core[0]-5,0)
    edge_max=min(core[-1]+5,len(db)-1)
    if len(v)>=3:
        lo,hi=int(v[0]),int(v[-1])
        logf=12*np.log2(f0[v]/150.)
        logf=ndimage.median_filter(logf,5,mode='nearest')
        ref=float(np.median(logf))
        contour=np.interp(np.linspace(lo,hi,32),v,logf)
        contour=ndimage.gaussian_filter1d(contour,1.15)
    else:
        lo=core[min(len(core)-1,len(core)//6)]
        hi=core[5*len(core)//6]
        ref=None
        contour=np.zeros(32)
    # Anchor using voicing onset / offset, with a short context for both edges.
    pre=max(0,min(edge_min,lo-7))
    end=min(len(db)-1,max(edge_max,hi+6))
    ts=np.r_[np.linspace(pre,lo,22,endpoint=False),np.linspace(lo,hi,60,endpoint=False),np.linspace(hi,end,14)]
    ix=ts.astype(int).clip(0,len(db)-2)
    feat=mel[ix]+(mel[ix+1]-mel[ix])*(ts-ix)[:,None]
    profile=mel[db>-15].mean(0)
    peak=np.quantile(mel.max(1),.95)
    curves=np.stack([np.interp(ts,np.arange(len(db)),v)for v in [np.clip(db/24,-2,.5),good.astype(float)]])
    rel=np.asarray([np.log((lo-pre+1)/16),np.log((hi-lo+1)/90),np.log((end-hi+1)/12)])
    assert feat.shape==(96,100)and np.isfinite(feat).all()
    return dict(s=feat-peak,pitch=contour,median=ref,profile=profile-peak,curves=curves,rel=rel)
def calibrate(rows):
    f=np.array([z['median']for z in rows if z['median'] is not None])
    q=np.quantile(f,[.1,.9])
    shape=ndimage.gaussian_filter1d(np.mean([z['profile']for z in rows],axis=0),3.)
    return dict(n=len(rows),pitched=len(f),mid=float(q.mean()),spread=float(np.clip((q[1]-q[0])*.5,2.15,7.)),profile=shape.tolist())
def adjust(obj,cal,home):
    freq=np.clip(np.array(cal['profile'])-np.array(home['profile']),-1.75,1.75)
    s=(obj['s']+.0-freq+4.)/2.1
    use=obj['median']is not None
    lp=(obj['pitch']-cal['mid'])/cal['spread'] if use else np.zeros(32)
    lp=np.clip(lp,-2.4,2.4)
    q=np.stack((lp,lp-lp.mean(),np.gradient(lp)*5,np.full_like(lp,float(use))))
    return s.T,obj['curves'],obj['rel'],q
def as_tensors(items,keys,calib):
    import torch
    home=calib['kt']
    out=[adjust(obj,calib[k],home)for obj,k in zip(items,keys)]
    return tuple(torch.tensor(np.stack(v),dtype=torch.float32)for v in zip(*out))
METHODS=('classic','aligned')


def build(method):
    if method=='classic':
        return Recognizer()
    if method!='aligned':
        raise ValueError(method)
    return Aligned()


def original_augment(b):
    # Identical augmentation to src/judge.py with an external paired sampler.
    b=b+.06*torch.randn_like(b)+.09*torch.randn(64,100,1,device=b.device)
    mask=(torch.arange(96,device=b.device)[None,None]-torch.randint(96,(64,1,1),device=b.device)).abs()<=2
    return torch.where(mask,torch.zeros_like(b),b)


def augment(s,curves,rel,f0):
    # s: B x 100 Mel bands x 96 time cells. grid_sample coordinates are time, frequency.
    n=s.size(0)
    device=s.device
    def jitter():
        return torch.rand(n,1,1,device=device)*2.-1.
    t=torch.linspace(-1.,1.,96,device=device).view(1,1,-1)
    f=torch.linspace(-1.,1.,100,device=device).view(1,-1,1)
    tx=t+.047*jitter()+.078*jitter()*(1.-t*t)+.044*jitter()*t
    fy=f+.029*jitter()+.108*jitter()*(1.-.62*f*f)
    grid=torch.stack((tx.expand(-1,100,-1),fy.expand(-1,-1,96)),dim=-1)
    def sample(x,g):
        return F.grid_sample(x,g,mode='bilinear',padding_mode='border',align_corners=True)
    s=sample(s[:,None],grid)[:,0]
    curves=sample(curves[:,:,None],torch.stack((tx,torch.zeros_like(tx)),dim=-1))[:,:,0]
    # Broad channel response, gain, additive measurement error and local erasure.
    ch=F.interpolate(torch.randn(n,1,7,device=device),size=100,mode='linear',align_corners=True)
    s=s*(1.+.12*jitter())+.21*ch.transpose(1,2)+.095*jitter()+.05*torch.randn_like(s)
    time_mask=(t-jitter()).abs()<.045
    freq_mask=(f-jitter()).abs()<.041
    s=s.masked_fill(time_mask|freq_mask,0.)
    curves=curves+.042*torch.randn_like(curves)
    rel=rel+.14*torch.randn_like(rel)
    # Pitch: shift affects only absolute contour, gain affects all three voiced signals.
    u=torch.linspace(-1.,1.,32,device=device).view(1,1,-1)
    tu=u+.08*jitter()*(1.-u*u)
    p=sample(f0[:,:,None],torch.stack((tu,torch.zeros_like(tu)),dim=-1))[:,:,0]
    pp=p[:,:3]*(1.+.115*jitter())+.027*torch.randn_like(p[:,:3])
    p=torch.cat((pp[:,:1]+.18*jitter(),pp[:,1:],p[:,3:]),1)
    return s,curves,rel,p


class Block(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.path=nn.Sequential(nn.BatchNorm1d(width),nn.GELU(),
            nn.Conv1d(width,width,5,dilation=dilation,padding=2*dilation,bias=False),
            nn.BatchNorm1d(width),nn.GELU(),nn.Dropout(.13),nn.Conv1d(width,width,1))

    def forward(self,x):
        return x+self.path(x)


class Aligned(nn.Module):
    def __init__(self):
        super().__init__()
        # Local frequency patterns plus a frequency-resolved temporal sequence.
        self.spec=nn.Sequential(
            nn.Conv2d(2,16,(5,3),stride=(2,1),padding=(2,1),bias=False),
            nn.BatchNorm2d(16),nn.GELU(),
            nn.Conv2d(16,24,(5,3),stride=(2,2),padding=(2,1),bias=False),
            nn.BatchNorm2d(24),nn.GELU(),
            nn.Conv2d(24,24,3,padding=1,bias=False),nn.BatchNorm2d(24),nn.GELU())
        self.aux=nn.Sequential(nn.Conv1d(2,16,5,stride=2,padding=2),nn.BatchNorm1d(16),nn.GELU())
        self.duration=nn.Sequential(nn.Linear(3,32),nn.BatchNorm1d(32),nn.GELU(),nn.Dropout(.22))
        self.body=nn.Sequential(nn.Conv1d(24*25+16,160,1),
                    *(Block(160,d) for d in (1,2,4,1,2,1)),nn.BatchNorm1d(160),nn.GELU(),
                    nn.AvgPool1d(6),nn.Flatten(),nn.Dropout(.26))
        self.speech=nn.Linear(8*160+32,sum(OUTS[:3]))
        # No character, source identifier or segment-class logits enter this head.
        self.tone=nn.Sequential(nn.Conv1d(4,48,5,padding=2),Block(48,1),Block(48,2),
                    nn.BatchNorm1d(48),nn.GELU(),nn.AvgPool1d(4),nn.Flatten(),nn.Dropout(.16),
                    nn.Linear(48*8,OUTS[3]))

    def forward(self,s,curves,rel,pitch):
        # Keep the calibrated profile and supplement it with local spectral contrast.
        local=s-F.avg_pool1d(s.transpose(1,2),15,stride=1,padding=7,count_include_pad=False).transpose(1,2)
        x=self.spec(torch.stack((s,local),dim=1)).flatten(1,2)
        x=self.body(torch.cat((x,self.aux(curves)),dim=1))
        three=self.speech(torch.cat((x,self.duration(rel)),dim=1)).split(OUTS[:3],-1)
        return (*three,self.tone(pitch))


@torch.inference_mode()
def classify(net,xs):
    logits=[net(*(x[i:i+96] for x in xs)) for i in range(0,len(xs[0]),96)]
    return tuple(torch.cat(p) for p in zip(*logits))

def batches(seed,n):
    generator=torch.Generator(device='cpu').manual_seed(seed)
    ids=torch.randint(n,(STEPS,BATCH),generator=generator)
    return ids,hashlib.sha256(ids.numpy().astype('<i8').tobytes()).hexdigest()


def fit(seed, method, dev, n, device='cpu'):
    """Train from tensor dict ordered train then validation. Returns best state and validation history."""
    if seed not in SEEDS or method not in METHODS or n != 3054 or len(dev['labels']) != 3588:
        raise ValueError('Expected a preregistered seed, model and development dimensions')
    cuda=torch.device(device).type=='cuda'
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    ts={k:v.to(device) for k,v in dev.items()}
    history=[]
    ids,digest=batches(seed,n)
    schedule=ids.to(device)
    inputs=['classic'] if method=='classic' else ['x0','x1','x2','x3']
    x=tuple(ts[k] for k in inputs)
    val=tuple(a[n:] for a in x)
    y=ts['labels']
    torch.manual_seed(seed)
    model=build(method).to(device)
    params=sum(p.numel() for p in model.parameters())
    optim=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.016,fused=cuda)
    sched=torch.optim.lr_scheduler.OneCycleLR(optim,.0018,total_steps=STEPS,pct_start=.08)
    best=-1
    prev=0
    pooled=0.
    for step in range(1,STEPS+1):
        i=schedule[step-1]
        raw=tuple(a[i] for a in x)
        b=(original_augment(raw[0].clone()),) if method=='classic' else augment(*raw)
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=cuda):
            logits=model(*b)
            loss=sum(F.cross_entropy(p,y[i,j],label_smoothing=.032) for j,p in enumerate(logits))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        optim.step()
        sched.step()
        pooled=pooled+loss.detach()
        if step not in CHECKS:
            continue
        model.eval()
        pred=classify(model,val)
        stats=metrics(pred,y[n:])
        stats['segments']=int(torch.stack([a.argmax(1) for a in pred[:3]],1).eq(y[n:,:3]).all(1).sum())
        score=sum(stats['correct'])+stats['stop']
        row=dict(step=step,score=score,loss=float(pooled/(step-prev)),validation=stats)
        history.append(row)
        prev=step
        pooled=0.
        if score>best:
            best=score
            chosen={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.train()
    return chosen, history


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(7)
    inputs=(torch.zeros(64,100,96),torch.zeros(64,2,96),torch.zeros(64,3),torch.zeros(64,4,32))
    with torch.inference_mode():
        for name in METHODS:
            data=(original_augment(inputs[0]),) if name=='classic' else augment(*inputs)
            logits=classify(build(name).eval(),data)
            assert all(t.shape==(64,k) and t.isfinite().all() for t,k in zip(logits,OUTS))
            print(name, [tuple(t.shape) for t in logits])
