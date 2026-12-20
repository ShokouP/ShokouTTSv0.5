"""Guarded small update to one of the five frozen waveform policies."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from acoustic import Acoustic,VOCABS
from adapter import Controls, Policy, Adapted
from next_model import Edges,Wave,load_wave

K=15
OUT=Path('results/guard')
def basis(x):
    # An additive duration model with a separate tone effect for checked syllables.
    heads=[F.one_hot(x[:,j],num_classes=len(v)).float()for j,v in enumerate(VOCABS)]
    stop=((x[:,2]>=4)&(x[:,2]<=6)).float()[:,None]
    return torch.cat([torch.ones_like(stop),*heads,stop*heads[3]],1)

def counts(logd):
    return logd.exp().round().clamp(min=logd.new_tensor([3,6,3]),max=logd.new_tensor([60,138,46]))

class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.on=nn.Parameter(torch.zeros(len(VOCABS[0]),K))
        self.register_buffer('enabled',torch.ones(len(VOCABS[0])))
        self.register_buffer('mix',torch.tensor(-1.))
        self.register_buffer('beta',torch.zeros(sum(map(len,VOCABS))+7))
        t=torch.arange(32.)
        # The central vowel and all final cells remain spectrally identical.
        self.register_buffer('early',(torch.sigmoid((18-t)/2.3))[:,None])
        self.register_buffer('ridge',torch.exp(-.5*((t-7)/3.3)**2)[:,None])
        self.register_buffer('transition',(torch.sin(torch.pi*t/31)**2)[:,None])
        self.register_buffer('tail',torch.sigmoid((28-t)/1.4)[:,None])
        f=torch.linspace(-1,1,100)
        self.register_buffer('bands',torch.stack([torch.exp(-.5*((f-v)/.20)**2)for v in torch.linspace(-.94,.94,7)]))
        self.register_buffer('tilt',f)

    @torch.no_grad()
    def fit(self,x,direct_logd,frames):
        # Iteratively reweighted least squares on additive frame-count residuals.
        X=basis(x).double()
        y=frames.double()-counts(direct_logd).sum(1)
        reg=torch.eye(X.size(1),device=X.device,dtype=X.dtype)*33
        reg[0,0]=.1
        b=torch.zeros_like(self.beta,dtype=torch.float64)
        for _ in range(12):
            w=(1+((y-X@b)/2.35).square()).rsqrt()
            xw=X.T*w
            b=torch.linalg.solve(xw@X+reg,xw@y)
        self.beta.copy_(b.float())
        return b

    def action(self,x):
        return self.on[x[:,0]]*self.enabled[x[:,0],None]

    def duration(self,x,dd,wd,u):
        if self.mix.item()<0:return wd
        fs=counts(wd)
        desired=(counts(dd).sum(1)+(basis(x)@self.beta)*self.mix).round()
        # Realize the desired whole duration by compensating in the centre only.
        # Constrain changes to not exceed 12% of the starting length.
        adjusted0=wd[:,0]+.110*u[:,14]
        early=adjusted0.exp().round().clamp(3,60)
        lim=(fs[:,1]*.12).floor().clamp(max=6)
        centre=(desired-early-fs[:,2]).clamp(min=fs[:,1]-lim,max=fs[:,1]+lim).clamp(6,138)
        return torch.stack([adjusted0,centre.log(),wd[:,2]],1)

    def residual(self,wave,x,z,wd,dd,raw):
        if self.mix.item()<0:return z,wd
        u=raw.tanh()*self.enabled[x[:,0],None]
        d=self.duration(x,dd,wd,u)
        ids=x[:,0]
        # Matched-place contrasts reuse only previously fitted training prototypes.
        proto=wave.model.bank.proto0[:,:32,100:200]
        group=(wave.edges.contrast0@proto.flatten(1)).reshape_as(proto)[ids]
        color=(group-group.mean(-1,keepdim=True)).clamp(-.75,.75)
        v=z[:,:32,100:200]
        local=(v-F.avg_pool1d(v.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2)).clamp(-.75,.75)
        band=(u[:,:7]@self.bands)[:,None,:]
        a=u[:,:,None,None]
        edit=(.66*self.early*band +
            .46*self.ridge*(a[:,7]+a[:,8]*self.tilt)+
            .62*a[:,9]*color+.43*a[:,10]*local+
            .37*a[:,11]*self.transition*self.tilt+
            .45*a[:,12]*self.early)
        q=z.clone()
        q[:,:32,100:200]=v+self.tail*.49*torch.tanh(edit/.49)
        q[:,:32,204]=z[:,:32,204]+.29*u[:,13:14]*self.early.T
        return q,d

class Guard(nn.Module):
    def __init__(self,wave,cal):
        super().__init__()
        self.wave=wave
        self.cal=cal

    def frozen(self,x):
        s,dd=self.wave.model(x)
        z,wd=self.wave.edges.apply_action(self.wave.model.bank,x,s,dd,self.wave.edges(x))
        return z,wd,dd

    def forward(self,x):
        return self.cal.residual(self.wave,x,*self.frozen(x),self.cal.action(x))

    @torch.inference_mode()
    def predict(self,x):
        z,d=self(x)
        return z*self.wave.model.base.scale+self.wave.model.base.mean,d.exp()

def from_seed(seed,device='cpu'):
    cal=Calibrator()
    cal.load_state_dict(load_file(str(OUT/str(seed)/'guard.safetensors')))
    return Guard(load_wave(seed,device),cal.to(device)).eval().requires_grad_(False)

def load_checkpoint(path=OUT/'guard.safetensors',device='cpu'):
    state=load_file(str(path),device='cpu')
    width=state['wave.model.base.embedding'].shape[2]
    wave=Wave(Adapted(Acoustic(width),Controls(),Policy()),Edges())
    model=Guard(wave,Calibrator())
    model.load_state_dict(state,strict=True)
    return model.to(device).eval().requires_grad_(False)
