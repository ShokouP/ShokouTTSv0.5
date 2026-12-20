"""Index the CC BY 4.0 Jyutnet corpus and align the recorded syllables.

All paths are explicit. No model or metadata is fetched at runtime.
"""
from pathlib import Path
import numpy as np
import soundfile as sf
import parselmouth as pm
from scipy import signal, ndimage
import csv, argparse, hashlib, json, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

SR=24000
H=256
FMAX=168
VERSION='63cfcef984350adf691b4bef0a0c067f755d3993'
HAND={'gaa','kaa','ngaa','sam','san','sang','sap','sat','sak'}
ONSETS=['','b','p','m','f','d','t','n','l','g','k','ng','h','gw','kw','w','z','c','s','j']
def segments(final):
    if final in ('m','ng'):return final+'0',''
    for coda in ['ng','p','t','k','m','n','i','u']:
        if final.endswith(coda) and final!=coda and final!='yu':
            return final[:-len(coda)],coda
    return final,''

def split_table(meta):
    bybase={r['base']:r for r in meta}
    assert len(bybase)==893 and HAND <= set(bybase)
    quotas=Counter({'val':89,'test':89})
    split={k:'test'for k in HAND}
    counts=Counter(r['final']for r in bybase.values()if r['base']not in HAND)
    rng=np.random.default_rng(311206)
    for key in rng.permutation(sorted(bybase)).tolist():
        r=bybase[key]
        if key in split or counts[r['final']]<3:continue
        if len(split)==sum(quotas.values()):break
        which='val' if list(split.values()).count('val')<len(split)/2 else 'test'
        if list(split.values()).count(which)>=quotas[which]:which='test' if which=='val'else 'val'
        split[key]=which;counts[r['final']]-=1
    assert Counter(split.values())==quotas
    for r in meta:r['split']=split.get(r['base'],'train')
    for k in ('onset','nucleus','coda','final','tone'):
        assert {r[k]for r in meta}=={r[k]for r in meta if r['split']=='train'}

def catalog(path):
    records=[]
    for p in sorted((path/'sound'/'kt').rglob('*.opus'),key=lambda x:x.stem):
        base=p.stem[:-1];tone=p.stem[-1];fin=p.parent.parent.name
        assert base.endswith(fin) and p.parent.name==tone and tone in '123456'
        ini=base[:-len(fin)]
        assert ini in ONSETS,(ini,fin,p)
        nucleus,coda=segments(fin)
        records.append(dict(id=p.stem,base=base,onset=ini,final=fin,nucleus=nucleus,coda=coda,tone=int(tone),
                     path=p.relative_to(path).as_posix(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    assert len(records)==len({r['id']for r in records})==5358
    assert set(Counter(r['base']for r in records).values())=={6}
    split_table(records)
    return records

def estimate_pitch(x,lo=70,hi=310):
    p=pm.Sound(x,sampling_frequency=SR).to_pitch_ac(time_step=H/SR,pitch_floor=lo,
        pitch_ceiling=hi,voicing_threshold=.48,silence_threshold=.082)
    t=np.arange(len(x)//H)*H/SR
    a=p.selected_array['frequency']
    f=np.interp(t,p.xs(),a,left=0,right=0)
    # Resample voiced frames without interpolating across a silent boundary.
    ix=np.clip(np.rint((t-p.x1)/p.dx).astype(int),0,len(a)-1)
    f[(a[ix]==0)|(t<p.x1)|(t>p.xs()[-1]+p.dx/2)]=0
    f[(f>0)&(f<lo)]=a[ix][(f>0)&(f<lo)]
    return f

hp=signal.butter(3,68,fs=SR,btype='highpass',output='sos')
def measure(x,ini,hi=310):
    x=signal.sosfiltfilt(hp,x)
    x=x[:len(x)//H*H]
    f=estimate_pitch(x,hi=hi)
    rms=np.sqrt(1e-12+(x.reshape(-1,H)**2).mean(1))
    db=20*np.log10(rms/max(np.quantile(rms,.98),.005))
    # Anchor recording boundaries to active speech, not the file start.
    v=np.flatnonzero((f>0)&(db>-22))
    main=np.flatnonzero(db>-14)
    if not len(main):raise ValueError('Empty audio')
    a,b=int(main[0]),int(main[-1]+1)
    # Catch preceding bursts and aspiration while ignoring low-frequency rumble.
    hf=np.diff(x,prepend=x[0]).reshape(-1,H)
    d2=10*np.log10((hf*hf).mean(1)+1e-12)-20*np.log10(max(np.quantile(rms,.98),.005))
    sel=((db>-25)&(d2>-43)) | (d2>-28) | ((f>0)&(db>-27))
    sel&=np.arange(len(db))>max(-1,a-27)
    sel&=np.arange(len(db))<min(len(db),b+12)
    if sel.any():
        a=min(int(np.flatnonzero(sel)[0]),a)
        b=max(int(np.flatnonzero(sel)[-1])+1,b)
    a=max(0,a-4); b=min(len(db),b+6)
    b=min(b,a+FMAX)
    n=b-a
    x=x[a*H:b*H].copy()
    v=v[(v>=a)&(v<b)]-a
    f=f[a:b]
    db=db[a:b]
    anchor=int(v[0]) if len(v) else int(np.argmax(db))
    # Guard against an isolated early pitch estimate in a turbulent onset.
    if len(v)>4 and v[1]-v[0]>5:anchor=int(v[1])
    vstop=int(v[-1]+1) if len(v) else anchor+1
    if len(v)>4 and v[-1]-v[-2]>5:vstop=int(v[-2]+1)
    # Force very quiet recording margins smoothly to zero.
    x[:H*2]*=np.linspace(0,1,H*2)
    x[-H*3:]*=np.linspace(1,0,H*3)
    x*=min(.96/np.max(np.abs(x)), .183/np.sqrt(np.mean(x**2)+1e-10))
    out=dict(frames=n,start=a,anchor=anchor,vstop=vstop,
             voiced=len(v),f0=round(float(np.median(f[v])),1)if len(v) else 0,
             peak_db=round(float(20*np.log10(np.max(abs(x))+1e-9)),2))
    return x.astype(np.float32),f.astype(np.float32),out

def single(r,base):
    x,s=sf.read(base/r['path'])
    assert x.ndim==1 and s==48000 and len(x)>0
    r['sec']=round(len(x)/s,5)
    x=signal.resample_poly(x,1,2,window=('kaiser',8.0))
    r['pcmhash']=hashlib.sha256(np.rint(x*16384).astype('<i2').tobytes()).hexdigest()
    y,p,info=measure(x,r['onset'])
    r.update(info)
    return y,p

def dump(rows,out):
    with (out/'manifest.csv').open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()),lineterminator='\n')
        w.writeheader();w.writerows(rows)
    (out/'metadata.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1)+'\n','utf8')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default='data/jyutnet',type=Path)
    parser.add_argument('--output',default='data/kt',type=Path)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    rows=catalog(args.source)
    print(len(rows),Counter(r['split']for r in rows),Counter(r['nucleus']for r in rows),flush=True)
    start=time.monotonic()
    wave=np.lib.format.open_memmap(args.output/'audio.npy',mode='w+',dtype='float32',shape=(len(rows),FMAX*H))
    f0=np.zeros((len(rows),FMAX),np.float32)
    with ThreadPoolExecutor(max_workers=args.jobs)as pool:
        for i,(y,f)in enumerate(pool.map(lambda r:single(r,args.source),rows)):
            wave[i,:len(y)]=y;f0[i,:len(f)]=f
            if not i%500:print(i,round(time.monotonic()-start,1),flush=True)
    wave.flush();del wave
    np.save(args.output/'pitch.npy',f0)
    for key in ['sha256','pcmhash']:
        print(key,'unique',len(set(r[key]for r in rows)))
        for val,count in Counter(r[key]for r in rows).items():
            if count>1:print([r['id']for r in rows if r[key]==val])
    print('recorded',sum(r['sec']for r in rows),'trimmed',sum(r['frames']for r in rows)*H/SR)
    for key in ['frames','anchor','voiced','f0','vstop']:
        print(key,np.percentile([r[key]for r in rows],[0,.1,1,5,50,95,99,99.9,100]))
    dump(rows,args.output)

if __name__=='__main__':main()
