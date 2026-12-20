"""Extract singer-independent speech features. Each row is processed in isolation."""
import numpy as np, json, argparse, time
import pyworld as pw
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy import signal
from scipy.fft import rfft

SR=24000
H=256
FFT=1024
M=100
F=168
# HTK mel frequencies and triangular filters.
freq=700*(10**(np.linspace(0,2595*np.log10(1+SR/1400),M+2)/2595)-1)
grid=np.arange(FFT//2+1)*SR/FFT
sl=freq[None,:]-grid[:,None]
dx=np.diff(freq)
filters=np.maximum(0,np.minimum(-sl[:,:-2]/dx[:-1],sl[:,2:]/dx[1:])).astype(np.float32)
win=signal.windows.hann(FFT,sym=False).astype(np.float32)
hop=1000*H/SR

def analyze(data):
    x,f0=data
    n=len(f0)
    t=np.arange(n)*H/SR
    y=x.astype('float64')
    pit=f0.astype('float64')
    # WORLD features and independent mel target.
    sp=pw.cheaptrick(y,pit,t,SR,f0_floor=72,fft_size=FFT)
    ap=pw.d4c(y,pit,t,SR,fft_size=FFT)
    ss=np.log(np.maximum(1e-12,sp))*.5
    sps=np.stack([np.interp(freq[1:-1],grid,r) for r in ss])
    bands=pw.code_aperiodicity(ap,SR)
    xpack=np.lib.stride_tricks.sliding_window_view(np.pad(x,(FFT//2,FFT//2),mode='reflect'),FFT)[::H][:n]
    mag=np.abs(rfft(win*xpack))
    mel=np.log(np.maximum(1e-5,mag@filters))
    vuv=f0>0
    xp=np.arange(n)
    lp=np.interp(xp,xp[vuv],np.log(f0[vuv]/150.))
    out=np.column_stack((mel,sps,bands,lp,vuv))
    assert out.shape==(n,205)and np.isfinite(out).all()
    return out

def extract(root,jobs):
    rec=json.loads((root/'metadata.json').read_bytes())
    wav=np.load(root/'audio.npy',mmap_mode='r')
    f0=np.load(root/'pitch.npy')
    targets=np.lib.format.open_memmap(root/'features.npy',mode='w+',dtype=np.float32,shape=(len(rec),F,205))
    data=((wav[i,:r['frames']*H],f0[i,:r['frames']])for i,r in enumerate(rec))
    st=time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs)as pool:
        for i,row in enumerate(pool.map(analyze,data)):
            targets[i,:len(row)]=row
            if i%500==0:print(i,round(time.monotonic()-st,1),flush=True)
    targets.flush()
    print('Features ready',targets.shape,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default='data/kt')
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    extract(a.root,a.jobs)
