"""A small continuous policy over spectral, timing and source adjustments."""
from pathlib import Path
import torch,math
from torch import nn
import torch.nn.functional as F
from acoustic import VOCABS,restore,labels,read_jyutping

K=21
def smooth_time(x,k=7):
    return F.avg_pool1d(x.transpose(1,2),k,stride=1,padding=k//2,count_include_pad=False).transpose(1,2)
def smooth_band(x,k=7):
    b,t,f=x.shape
    return F.avg_pool1d(x.reshape(b*t,2,100),k,stride=1,padding=k//2,count_include_pad=False).reshape(b,t,f)
def compact(x):
    # Compress the redundant two spectral views for a generic controller.
    return F.avg_pool1d(x.transpose(1,2),16,stride=16).flatten(1)
class Controls(nn.Module):
    def __init__(self):
        super().__init__()
        for j in (0,4,2,3):
            self.register_buffer('proto'+str(j),torch.zeros(len(VOCABS[j]),96,205))
        t=torch.arange(96,dtype=torch.float32)
        # Smoothly overlapping early, steady and late regions.
        on=torch.sigmoid((32-t)/4)
        tail=torch.sigmoid((t-66)/5)
        mask=torch.stack((on,1-on-tail,tail),1)
        self.register_buffer('mask',mask)
        self.register_buffer('tilt',torch.linspace(-1,1,100).repeat(2))
    def fit(self,x,y):
        # x and y MUST be indexed by the training partition only.
        for j in (0,4,2,3):
            proto=getattr(self,'proto'+str(j))
            agg=torch.zeros_like(proto)
            agg.index_add_(0,x[:,j],y)
            count=x[:,j].bincount(minlength=len(proto))
            if not torch.all(count):raise ValueError('Unseen control class')
            proto.copy_(agg/count[:,None,None])
    def terms(self,x,y):
        s=y[:,:,:200]
        f=smooth_band(s,7)
        t=smooth_time(s,7)
        proto_on=self.proto0[x[:,0]]
        proto_f=self.proto4[x[:,4]]
        proto_c=self.proto2[x[:,2]]
        protos=(proto_on,proto_f,proto_c)
        ds=[(smooth_band(v[:,:,:200],7)-f)for v in protos]
        # Shape changes and broad-band energy are separated.
        align=[(ds[j]-ds[j].mean(-1,keepdim=True)).clamp(-.95,.95)*.63
               *self.mask[None,:,j:j+1]for j in range(3)]
        sharp=(s-f).clamp(-.8,.8)*.66
        transient=(s-t).clamp(-.65,.65)*.7
        delta=(torch.roll(t,1,dims=1)-torch.roll(t,-1,dims=1)).clamp(-.65,.65)*.59
        delta[:,0]=0;delta[:,-1]=0
        return torch.stack([*align,sharp,transient,delta],1)
    def forward(self,y,d,terms,action):
        # y is normalized in exactly the same units as the acoustic network.
        # a bounded smooth transform keeps the applied effects finite. Stochastic
        # policy gradients use the density BEFORE the common transform.
        u=action.tanh()
        region=(u[:,:15].reshape(len(u),5,3)@self.mask.T).transpose(1,2)
        s=y[:,:,:200]+torch.bmm(u[:,None,:3],terms[:,:3].flatten(2)).reshape(-1,96,200)
        s=s+region[:,:,0:1]*terms[:,3]+region[:,:,1:2]*terms[:,4]+region[:,:,2:3]*terms[:,5]
        s=s+.19*region[:,:,3:4]+.21*region[:,:,4:5]*self.tilt
        ap=y[:,:,200:203]+u[:,None,15:16]*.24
        pitch=y[:,:,203:204]+u[:,None,16:17]*.12
        vuv=y[:,:,204:205]+u[:,None,17:18]*.14
        corrected=torch.cat([s,ap,pitch,vuv],-1)
        corrected_d=d+.13*u[:,18:21]
        return corrected,corrected_d

class Policy(nn.Module):
    def __init__(self,h=128):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(sum(len(v)for v in VOCABS),h),nn.SiLU(),nn.LayerNorm(h),
                          nn.Linear(h,h),nn.SiLU(),nn.Linear(h,K))
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.encoder[-1].bias)
        self.register_buffer('table',torch.eye(sum(len(v)for v in VOCABS)))
        self.register_buffer('offset',torch.tensor([0]+[sum(map(len,VOCABS[:i]))for i in range(1,len(VOCABS))]))
    def forward(self,x):
        h=self.table[x+self.offset].sum(1)
        return 1.4*torch.tanh(self.encoder(h)/1.4)

class Adapted(nn.Module):
    def __init__(self,base,bank,policy):
        super().__init__()
        self.base=base
        self.bank=bank
        self.policy=policy
    def forward(self,x):
        s,d=self.base(x)
        z,ld=self.bank(s,d,self.bank.terms(x,s),self.policy(x))
        return z,ld
    @torch.inference_mode()
    def predict(self,x):
        y,d=self(x)
        return y*self.base.scale+self.base.mean,d.exp()
def attach(model,folder,mode,device):
    from safetensors.torch import load_file
    ctrl=Controls();ctrl.load_state_dict(load_file(str(Path(folder)/'controls.safetensors')))
    pi=Policy();pi.load_state_dict(load_file(str(Path(folder)/(mode+'.safetensors'))))
    return Adapted(model,ctrl,pi).to(device).eval()
