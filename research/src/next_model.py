"""A residual policy for the two edges of an isolated Cantonese syllable."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from acoustic import VOCABS, load_model
from adapter import Controls, Policy, Adapted

D=9
SEEDS=(2795,4021,8481,1957,6037)
OUT=Path('results/next')

def post(seed):
    return Path('results')/('post' if seed==2795 else 'post'+str(seed))

def direct(seed,device):
    folder=post(seed)
    base=load_model('results/acoustic/acoustic.safetensors','cpu')
    c=Controls()
    c.load_state_dict(load_file(str(folder/'controls.safetensors')))
    pi=Policy()
    pi.load_state_dict(load_file(str(folder/'direct.safetensors')))
    return Adapted(base,c,pi).requires_grad_(False).to(device).eval()

def smooth(s,k=5):
    return F.avg_pool1d(s,k,1,k//2,count_include_pad=False)

class Edges(nn.Module):
    """Nine bounded actions per edge. Prototypes reuse the train-only control bank."""
    def __init__(self):
        super().__init__()
        self.on=nn.Parameter(torch.zeros(len(VOCABS[0]),D))
        self.tail=nn.Parameter(torch.zeros(len(VOCABS[2]),D))
        # Contrast means are computed within broad segment classes.
        groups=(('b d g gw','p t k kw','m n ng l','h f s','z c','w j',''),
                ('m n ng','p t k','i u',''))
        for i,(section,j) in enumerate(zip(groups,(0,2))):
            size=len(VOCABS[j])
            weights=torch.eye(size)
            seen=set()
            for nodes in section:
                ids=[VOCABS[j].index(c) for c in nodes.split(' ')]
                seen.update(ids)
                for a in ids:weights[a,ids]-=1./len(ids)
            assert len(seen)==size
            self.register_buffer('contrast'+str(i),weights)
        t=torch.arange(96)
        self.register_buffer('mask',torch.stack((torch.sigmoid((26-t)/3.5),torch.sigmoid((t-65)/5.))))
        self.register_buffer('body',torch.stack((torch.sigmoid((17-t)/1.8),torch.sigmoid((84-t)/1.9))))
        self.register_buffer('tilt',torch.linspace(-1,1,100))

    def forward(self,x):
        return torch.stack((self.on[x[:,0]],self.tail[x[:,2]]),1)

    def apply_action(self,bank,x,z,ld,action):
        # z stores both a mel prediction and the WORLD envelope. The residual
        # edits only the envelope used for synthesis, voicing and durations.
        a=action.tanh()
        spec=z[:,:,100:200]
        out=spec
        voiced=z[:,:,204]
        for i,(proto,labels) in enumerate([(bank.proto0,x[:,0]),(bank.proto2,x[:,2])]):
            u=a[:,i,:,None,None]
            proto=proto[:,:,100:200]
            palette=(getattr(self,'contrast'+str(i))@proto.flatten(1)).reshape_as(proto)
            shape=palette[labels]
            volume=shape.mean(-1,keepdim=True)
            color=smooth(shape-volume).clamp(-.8,.8)
            prior=proto[labels]-spec
            prior=(prior-prior.mean(-1,keepdim=True)).clamp(-.9,.9)
            mask=self.mask[i,:,None]
            body=self.body[i,:,None]
            residual=(u[:,0]*color*.94+u[:,1]*(shape-volume-color).clamp(-.6,.6)*.82+
                      u[:,2]*volume.clamp(-.62,.62)*.76+u[:,3]*prior*.50+
                      u[:,4]*(spec-smooth(spec)).clamp(-.88,.88)*.65+
                      u[:,5]*.54*body+u[:,6]*.41*self.tilt*body)
            out=out+mask*.73*torch.tanh(residual/.73)
            voiced=voiced+.30*mask.T*a[:,i,7:8]
        dt=torch.stack([a[:,0,8],torch.zeros_like(a[:,0,8]),a[:,1,8]],1)
        return torch.cat([z[:,:,:100],out,z[:,:,200:204],voiced[:,:,None]],2),ld+.20*dt

class Wave(nn.Module):
    def __init__(self,model,edges):
        super().__init__()
        self.model=model
        self.edges=edges
    def forward(self,x):
        z,d=self.model(x)
        return self.edges.apply_action(self.model.bank,x,z,d,self.edges(x))
    @torch.inference_mode()
    def predict(self,x):
        z,d=self(x)
        return z*self.model.base.scale+self.model.base.mean,d.exp()

def load_wave(seed=2795,device='cpu',path=None):
    edges=Edges()
    edges.load_state_dict(load_file(str(path or OUT/'projected'/str(seed)/'wave.safetensors')))
    return Wave(direct(seed,device),edges.to(device)).eval().requires_grad_(False)
