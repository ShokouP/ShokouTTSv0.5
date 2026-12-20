"""Isolated waveform reward for WORLD-in-the-loop experiments.
All optimization and early stopping for this recognizer are inside the train partition.
No downstream evaluation code or checkpoints are imported here.
"""
from pathlib import Path
import json, math, time, hashlib, argparse
import torch
import torch.nn.functional as F
from torch import nn
from safetensors.torch import save_file, load_file
import numpy as np
from acoustic import VOCABS, labels

OUT=Path('results/next')
DATA=Path('data/kt')
SIZES=[len(x) for x in VOCABS[:4]]

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n','utf8')

def rows_for(split):
    return [(i,r) for i,r in enumerate(json.loads((DATA/'metadata.json').read_bytes())) if r['split']==split]

class Front(nn.Module):
    """Time-normalized 80-band ERB log-energy, two different window widths.
    Activity is measured on 8 ms bins. No acoustic-model durations or pitch labels.
    """
    def __init__(self):
        super().__init__()
        f=torch.linspace(0,12000,513)
        nodes=228.83*(torch.exp(torch.linspace(math.log1p(36/228.83),math.log1p(10600/228.83),82))-1)
        slope=f[:,None]-nodes[None]
        d=torch.diff(nodes)
        bank=torch.minimum(slope[:,:-2]/d[:-1],-slope[:,2:]/d[1:]).relu()
        self.register_buffer('bank',bank/bank.sum(0).clamp_min(.001))
        self.register_buffer('times',torch.linspace(0,1,80))
        self.register_buffer('win1',torch.hann_window(896))
        self.register_buffer('win2',torch.hann_window(384))

    @torch.no_grad()
    def forward(self,waves):
        n=max(1024,max(map(len,waves)))
        a=np.zeros((len(waves),192*math.ceil(n/192)),np.float32)
        for i,x in enumerate(waves):a[i,:len(x)]=x
        x=torch.from_numpy(a).to(self.bank.device)
        rms=x.view(len(x),-1,192).square().mean(-1).sqrt()
        mask=rms>rms.amax(1,keepdim=True)*.035
        tick=torch.arange(mask.size(1),device=x.device)
        lo=(torch.where(mask,tick,len(tick)).amin(1)-2).clamp_min(0)
        hi=(torch.where(mask,tick,-1).amax(1)+3).clamp_max(len(tick)-1)
        p=lo[:,None]+(hi-lo)[:,None]*self.times
        batch=torch.arange(len(x),device=x.device)[:,None]
        j=p.long()
        def bands(win):
            c=torch.stft(x,1024,192,win_length=len(win),window=win,return_complex=True)
            f=(c.abs().transpose(1,2).square()@self.bank).clamp_min(1.e-9)
            f=.5*f.log()
            f=torch.lerp(f[batch,j],f[batch,j+1],(p-j).unsqueeze(-1))
            return (f-f.mean((1,2),keepdim=True))/2.65
        return torch.stack([bands(self.win1),bands(self.win2)],1).contiguous(memory_format=torch.channels_last)

class Ear(nn.Module):
    """Time-frequency CNN, then a bidirectional recurrent layer and positional heads."""
    def __init__(self):
        super().__init__()
        layers=[]
        for a,b,stride in [(2,32,(1,2)),(32,48,(2,2)),(48,64,(1,2)),(64,96,(2,1))]:
            layers += [nn.Conv2d(a,b,3,stride,1,bias=False),nn.BatchNorm2d(b),nn.SiLU(),
                       nn.Conv2d(b,b,3,1,1,bias=False),nn.BatchNorm2d(b),nn.SiLU()]
        self.conv=nn.Sequential(*layers)
        self.proj=nn.Sequential(nn.Linear(960,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.15))
        self.seq=nn.GRU(192,112,bidirectional=True,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(1120),nn.Dropout(.2),nn.Linear(1120,sum(SIZES)))
    def forward(self,x):
        h=self.conv(x).transpose(1,2).flatten(2)
        h=self.seq(self.proj(h).float())[0]
        return self.head(h.reshape(len(x),5,4,224).mean(2).flatten(1)).float().split(SIZES,-1)

def frozen(device='cuda'):
    model=Ear()
    model.load_state_dict(load_file(str(OUT/'ear.safetensors')))
    return model.eval().requires_grad_(False).to(device=device,memory_format=torch.channels_last)

def fit(steps=1750,seed=97031):
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision('high')
    data=rows_for('train')
    assert len(data)==4290
    bases=sorted({r['base']for _,r in data})
    rng=np.random.default_rng(seed)
    # Partition whole onset/rime combinations inside train. Inspect no val/test waveforms.
    hold=set(rng.choice(bases,len(bases)//10,replace=False))
    fit_ids=[k for k,(_,r) in enumerate(data)if r['base']not in hold]
    hold_ids=[k for k,(_,r) in enumerate(data)if r['base']in hold]
    ny=len(fit_ids)
    ordering=fit_ids+hold_ids
    assert ny==3864 and len(hold_ids)==426
    source=np.load(DATA/'audio.npy',mmap_mode='r')
    y=torch.tensor([labels(data[k][1])[:4]for k in ordering],device='cuda')
    front=Front().cuda()
    start=time.monotonic()
    def get(k):
        i,r=data[k]
        return source[i,:r['frames']*256]
    feats=torch.cat([front([get(k)for k in ordering[i:i+96]])for i in range(0,len(data),96)])
    del source
    print('Ear data',ny,len(hold_ids),feats.shape,round(time.monotonic()-start,2),flush=True)
    model=Ear().to(device='cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(model.parameters(),lr=.0018,weight_decay=.021,fused=True)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0017,total_steps=steps,pct_start=.09)
    best=math.inf
    trace=[]
    t=torch.arange(80,device='cuda')
    for step in range(1,steps+1):
        sample=torch.randint(ny,(56,),device='cuda')
        v=feats[sample]
        v=v+.025*torch.randn_like(v)+.08*torch.randn(len(v),1,1,80,device='cuda')
        tmask=(t[None,None,:,None]-torch.randint(0,85,(len(v),1,1,1),device='cuda')).abs()<2
        fmask=(t[None,None,None,:]-torch.randint(0,95,(len(v),1,1,1),device='cuda')).abs()<2
        v=v.masked_fill(tmask|fmask,0)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=model(v.contiguous(memory_format=torch.channels_last))
        loss=sum(F.cross_entropy(s,y[sample,i],label_smoothing=.019)for i,s in enumerate(logits))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        opt.step()
        sched.step()
        if step%125==0 or step==steps:
            model.eval()
            with torch.no_grad():
                logits=[torch.cat(s)for s in zip(*(model(v)for v in feats[ny:].split(80)))]
                ok=torch.stack([s.argmax(1)==y[ny:,i]for i,s in enumerate(logits)],1)
                nll=float(sum(F.cross_entropy(s,y[ny:,i])for i,s in enumerate(logits)))
            item={'step':step,'correct':ok.sum(0).tolist(),'all':int(ok.all(1).sum()),
                  'nll':nll,'saved':nll<best,'seconds':round(time.monotonic()-start,2)}
            if item['saved']:
                save_file({k:v.contiguous()for k,v in model.state_dict().items()},str(OUT/'ear.safetensors'))
                best=nll
            trace.append(item)
            print(item,flush=True)
            model.train()
    write(OUT/'ear.json',dict(seed=seed,source='train',n_fit=ny,n_hold=len(hold_ids),
         hold_bases=sorted(hold),best=min(trace,key=lambda x:x['nll']),trace=trace,
         sha256=digest(OUT/'ear.safetensors'),parameters=sum(p.numel()for p in model.parameters())))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1750)
    fit(**vars(p.parse_args()))
