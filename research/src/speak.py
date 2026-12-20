"""Generate isolated research syllables, with no reference audio at inference."""
from pathlib import Path
import numpy as np
from scipy import ndimage,signal
import soundfile as sf
import torch
import torch.nn.functional as F
import argparse,json, math,hashlib
from acoustic import labels,read_jyutping,restore,load_model

SR=24000
H=256
FREQ=700*(10**(np.linspace(0,2595*np.log10(1+SR/1400),102)/2595)-1)
GRID=np.linspace(0,SR/2,513)
def normalize(y):
    y=np.asarray(y).astype('float64')
    if not np.isfinite(y).all() or np.std(y)<1e-5:raise ValueError('Invalid audio')
    y=signal.sosfiltfilt(signal.butter(2,65,btype='highpass',fs=SR,output='sos'),y)
    y*=min(.164/(np.mean(y*y)**.5),.936/abs(y).max())
    y[:192]*=np.linspace(0,1,192)
    y[-408:]*=np.linspace(1,0,408)
    return y.astype(np.float32)
def world(z,contrast=1.12):
    import pyworld as pw
    f0=150*np.exp(z[:,203].astype(float))
    f0[z[:,204]<.52]=0
    s=z[:,100:200].astype(float)
    s=s+(contrast-1)*(s-ndimage.gaussian_filter1d(s,4,axis=-1))
    sp=np.exp(2*np.stack([np.interp(GRID,FREQ[1:-1],q)for q in s]))
    ap=pw.decode_aperiodicity(np.clip(z[:,200:203].astype(float),-60,-.00001),SR,1024)
    ap[f0==0]=1-1e-12
    return normalize(pw.synthesize(f0,sp,ap,SR,1000*H/SR))
def vocos_weights(path,device):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!='97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a':
        raise ValueError('Wrong checkpoint for the optional Vocos comparison')
    return torch.load(path,map_location=device,weights_only=True)
@torch.inference_mode()
def vocos(z,w):
    def params(name):
        return w[name+'.weight'],w[name+'.bias']
    def ln(x,name):return F.layer_norm(x,(512,),*params(name),eps=1e-6)
    t=torch.as_tensor(z[:,:100],device=w['head.out.bias'].device,dtype=torch.float32).T[None]
    x=ln(F.conv1d(t,*params('backbone.embed'),padding=3).transpose(1,2),'backbone.norm')
    for i in range(8):
        p=f'backbone.convnext.{i}.'
        v=F.conv1d(x.transpose(1,2),*params(p+'dwconv'),padding=3,groups=512).transpose(1,2)
        h=F.gelu(F.linear(ln(v,p+'norm'),*params(p+'pwconv1')))
        x=x+w[p+'gamma']*F.linear(h,*params(p+'pwconv2'))
    h=ln(x,'backbone.final_layer_norm')
    mag,phase=F.linear(h,*params('head.out')).transpose(1,2).chunk(2,1)
    spec=torch.polar(mag.exp().clamp(max=100),phase)
    y=torch.istft(spec,1024,hop_length=256,window=w['head.istft.window'])
    return normalize(y[0].cpu().numpy())
def save_sequence(out,clips,gap=.26):
    boundary=np.zeros(int(SR*gap),dtype=np.float32)
    audio=[boundary[:int(.085*SR)]]
    for y in clips:audio.extend((y,boundary))
    sf.write(out,np.concatenate(audio),SR,subtype='PCM_16')
@torch.inference_mode()
def synth(model,items,device,rate=1):
    x=torch.tensor([labels(read_jyutping(s)) for s in items],device=device)
    v,d=model.predict(x)
    return [restore(y,ds.cpu().numpy()/rate) for y,ds in zip(v,d)]
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('items',nargs='+')
    parser.add_argument('--model',default='results/acoustic/acoustic.safetensors')
    parser.add_argument('--output',type=Path,default=Path('demo.wav'))
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--rate',type=float,default=1.)
    parser.add_argument('--vocos',type=Path)
    opt=parser.parse_args()
    if not .7<=opt.rate<=1.5:raise ValueError('Rate must be 0.7–1.5')
    model=load_model(opt.model,opt.device)
    features=synth(model,opt.items,opt.device,opt.rate)
    if opt.vocos:
        w=vocos_weights(opt.vocos,opt.device)
        clips=[vocos(q,w)for q in features]
    else:
        clips=[world(q)for q in features]
    save_sequence(opt.output,clips)
    print('Rendered',opt.items,opt.output,flush=True)
