"""Phonological conditioning and the acoustic baseline for ShokouTTS / 0.6-lab."""
from pathlib import Path
import math, json, numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# These are romanisation components, not a narrow IPA transcription.
ONSETS=['','b','p','m','f','d','t','n','l','g','k','ng','h','gw','kw','w','z','c','s','j']
NUCLEI=['aa','a','i','e','o','u','oe','eo','yu','m0','ng0']
CODAS=['','m','n','ng','p','t','k','i','u']
TONES=list(range(1,7))
FINALS='aa aai aak aam aan aang aap aat aau ai ak am an ang ap at au e ei ek em en eng eoi eon eot ep eu i ik im in ing ip it iu m ng o oe oek oeng oi ok on ong ot ou u ui uk un ung ut yu yun yut'.split()
VOCABS=(ONSETS,NUCLEI,CODAS,TONES,FINALS)
SLOTS=('onset','nucleus','coda','tone','final')
L=96
PART=(20,66,10)
def decompose(final):
    if final in ('m','ng'):return final+'0',''
    for end in CODAS[1:]:
        if final.endswith(end) and end!=final and final!='yu':
            return final[:-len(end)],end
    return final,''

def read_jyutping(spelling):
    if not spelling or spelling[-1] not in '123456':
        raise ValueError('Expected one Jyutping syllable ending in 1–6')
    head=spelling[:-1]
    for onset in sorted(ONSETS,key=len,reverse=True):
        if head.startswith(onset) and head[len(onset):] in FINALS:
            final=head[len(onset):]
            a,b=decompose(final)
            return dict(zip(SLOTS,(onset,a,b,int(spelling[-1]),final)))
    raise ValueError('Unsupported onset or final: '+head)
def labels(r):
    return [v.index(r[k])for k,v in zip(SLOTS,VOCABS)]
def configuration():
    return {'name':'ShokouTTS-0.6-lab','sample_rate':24000,'hop':256,'vocabs':VOCABS,'slots':SLOTS,'cells':PART}
def partitions(rows):
    return {s:np.array([i for i,r in enumerate(rows)if r['split']==s],np.int64)for s in ['train','val','test']}
def warp(y,positions,output=None):
    # Piecewise linear resampling. The time axis is frames, not waveform.
    output=PART if output is None else output
    t=np.concatenate([np.linspace(a,b,size,endpoint=False) for a,b,size in zip(positions[:-1],positions[1:],output)])
    t=np.clip(t,0,len(y)-1)
    j=t.astype(int)
    frac=(t-j).astype(np.float32)[:,None]
    return y[j]*(1-frac)+y[np.minimum(j+1,len(y)-1)]*frac
def restore(y,d):
    if isinstance(y,torch.Tensor):y=y.detach().float().cpu().numpy()
    t=np.clip(np.rint(d).astype(int),[3,6,3],[60,138,46])
    return warp(y,np.cumsum([0,*PART]),t)

def load_features(root,device):
    rows=json.loads((root/'metadata.json').read_bytes())
    groups=partitions(rows)
    for r in rows:assert labels(r)==labels(read_jyutping(r['id'])),r['id']
    base=np.load(root/'features.npy',mmap_mode='r')
    arr=np.empty((len(rows),L,205),np.float32)
    dur=np.empty((len(rows),3),np.float32)
    for i,r in enumerate(rows):
        n=r['frames'];p=[0,r['anchor'],min(r['vstop'],n-3),n]  # Preserve the tapered last 3 frames.
        arr[i]=warp(base[i,:n],p)
        dur[i]=np.diff(p)
    assert dur.min()>0 and np.isfinite(arr).all()
    x=torch.tensor([labels(r)for r in rows],dtype=torch.long,device=device)
    return rows,groups,x,torch.from_numpy(arr).to(device),torch.from_numpy(dur).to(device)
def norm_stats(y):
    mean=y.mean((0,1))
    scale=torch.cat([torch.full((100,),2.4),torch.full((100,),2.4),torch.full((3,),18.),torch.tensor([.24,.5])]).to(y.device)
    mean[-1]=.5
    return mean,scale

class Residual(nn.Module):
    def __init__(self,c,dilation=1,drop=.07):
        super().__init__()
        self.ln=nn.LayerNorm(c)
        self.conv=nn.Conv1d(c,c,3,padding=dilation,dilation=dilation)
        self.mix=nn.Sequential(nn.SiLU(),nn.Linear(c,c),nn.Dropout(drop))
        self.gate=nn.Parameter(torch.ones(c)*.32)
    def forward(self,x):
        h=self.conv(self.ln(x).transpose(1,2)).transpose(1,2)
        return x+self.gate*self.mix(h)

class Phonology(nn.Module):
    def __init__(self,h=160):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(len(v),n)for v,n in zip(VOCABS,[40,32,24,24,24])])
        # Properties shared across categories, used for onset and closure timing.
        props=[
          [[x in s for s in (('p','t','k','kw','c'),('f','s','h','c','z'),('m','n','ng','l','w','j'),('gw','kw','w'),('b','p','m','f'),('g','k','ng','gw','kw'),('t','d','l','n','z','c','s'),('',))] for x in ONSETS],
          [[x in s for s in (('a','eo'),('u','yu','o','oe','eo'),('i','u','yu'),('ng0','m0'))] for x in NUCLEI],
          [[x in s for s in (('p','t','k'),('m','n','ng'),('u','i'),('',))] for x in CODAS]]
        for i,v in enumerate(props):self.register_buffer('properties'+str(i),torch.tensor(v,dtype=torch.float32))
        self.out=nn.Sequential(nn.Linear(160,h),nn.SiLU(),nn.Linear(h,h),nn.LayerNorm(h))
    def forward(self,x):
        terms=[layer(x[:,i])for i,layer in enumerate(self.emb)]
        terms.extend([getattr(self,'properties'+str(i))[x[:,i]]*2. for i in range(3)])
        return self.out(torch.cat(terms,dim=1))

class Acoustic(nn.Module):
    def __init__(self,width=160):
        super().__init__()
        self.width=width
        self.encode=Phonology(width)
        self.duration=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Dropout(.1),nn.Linear(width,3))
        self.register_buffer('base_dur',torch.tensor([[10.,54.,8.]]))
        self.embedding=nn.Parameter(torch.randn(1,L,width)*.16)
        x=(torch.arange(L)+.5)/L
        pos=torch.stack([f(x*math.pi*j)for j in range(1,17)for f in (torch.cos,torch.sin)],dim=1)
        self.register_buffer('pos',pos)
        self.project=nn.Linear(32,width)
        self.blocks=nn.Sequential(*[Residual(width,d) for d in [1,2,4,8,4,2,1]])
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,205))
        self.register_buffer('mean',torch.zeros(205))
        self.register_buffer('scale',torch.ones(205))
    def forward(self,x,hidden=False):
        code=self.encode(x)
        logd=self.duration(code)+self.base_dur.log()
        h=code.unsqueeze(1)+self.embedding+self.project(self.pos).unsqueeze(0)
        h=self.blocks(h)
        y=self.head(h)
        if hidden:return y,logd,h
        return y,logd
    @torch.inference_mode()
    def predict(self,x):
        y,d=self(x)
        return y.float()*self.scale+self.mean,d.float().exp()

def acoustic_loss(pred,y,logd,d):
    a=pred.float()
    b=y
    term=F.smooth_l1_loss(a,b,reduction='none',beta=.19)
    err=term.mean((0,1))
    voiced=(b[:,:,-1]+1).clamp(0,1)
    pitch=(term[:,:,-2]*(voiced+.1)).mean()
    loss=err[:100].mean()+.75*err[100:200].mean()+.13*err[200:203].mean()+.32*pitch+.07*err[-1]
    loss=loss+.32*F.smooth_l1_loss(logd.float(),d.log(),beta=.22)
    delta=a[:,1:,:200]-a[:,:-1,:200]-(b[:,1:,:200]-b[:,:-1,:200])
    return loss+.06*delta.abs().mean()

def load_model(path,device='cpu'):
    from safetensors.torch import load_file
    state=load_file(str(path),device='cpu')
    net=Acoustic(state['embedding'].shape[2])
    net.load_state_dict(state,strict=True)
    return net.eval().to(device)
