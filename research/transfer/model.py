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
from min_labels import ONSETS, FINALS
from acoustic import Acoustic, warp, acoustic_loss, norm_stats

DIMS=205
VARIANTS=('scratch','transfer')
HOP=1000.*256/24000
SEEDS=(1301,2407,3509,4621,5743)
CHECKS=tuple(range(10,100,10))+tuple(range(100,801,25))
BATCH=32
LR=.0012
PRIMARY='envelope_db'
NBOOT=10000
BOOT_SEED=178511


def split(label):
    if not isinstance(label,str) or len(label)<2 or label[-1] not in "1234578":
        raise ValueError("Use a single numeric TaiLo syllable with tone 1, 2, 3, 4, 5, 7 or 8")
    pairs=[(o,label[len(o):-1]) for o in ONSETS if label.startswith(o) and label[len(o):-1] in FINALS]
    if len(pairs)!=1:
        raise ValueError("Unsupported or ambiguous syllable")
    onset,rime=pairs[0]
    if rime.endswith(('p','t','k','h'))!=(label[-1] in '48'):
        raise ValueError("Inconsistent checked syllable")
    return onset,rime,label[-1]


def tokens(label):
    onset,rime,tone=split(label)
    # These are spelling features. They are not phonetic transcription.
    tail=next((k for k in ('h','k','t','p','nn','ng','m','n') if rime.endswith(k) and rime!=k),'')
    core=rime[:-len(tail)] if tail else rime
    return ['on='+onset,'rime='+rime,'tone='+tone,'tail='+tail,'core='+core,
            'nasal='+str(int('nn' in rime)),'checked='+str(int(tone in '48')),
            'asp='+str(int(onset in ('ph','th','kh','tsh'))),'first='+core[0],'last='+core[-1],
            *[f'p{i}={v}' for i,v in enumerate(rime)]]


def lexicon(labels):
    return sorted({t for s in labels for t in tokens(s)})


def encode(labels,vocab):
    table={t:i for i,t in enumerate(vocab)}
    x=np.zeros((len(labels),len(table)),np.float32)
    for j,s in enumerate(labels):
        for k in tokens(s):
            if k in table:
                x[j,table[k]]=1.
    return torch.from_numpy(x)


def build(n,source=None):
    # Replace the original language-specific encoder in full.
    model=Acoustic()
    model.encode=nn.Sequential(nn.Linear(n,160),nn.SiLU(),nn.Linear(160,160),nn.LayerNorm(160))
    if source is not None:
        use={k:v for k,v in source.items() if k=='embedding' or k.startswith(('project.','blocks.','head.'))}
        assert set(use)=={k for k in model.state_dict() if k=='embedding' or k.startswith(('project.','blocks.','head.'))}
        model.load_state_dict(use,strict=False)
    return model


def process(wav):
    from prepare import measure
    from analyze import analyze
    x,f,info=measure(wav,'',hi=500)
    n=info['frames']
    assert 10<=n<=168
    no_track=info['voiced']==0
    if no_track:
        # Keep all examples. Use energy anchors when no reliable track is found.
        c=np.cumsum((x.reshape(-1,256)**2).sum(1))
        ini,end=np.searchsorted(c,c[-1]*np.array([.12,.92]))
        if not np.any(f>0):
            # Placeholder only for interpolation in analyze. Clear VUV and LP below.
            f[n//2]=150.
    else:
        ini,end=info['anchor'],info['vstop']
    a=int(np.clip(ini,1,n-6))
    b=int(np.clip(end,a+1,n-3))
    positions=[0,a,b,n]
    y=analyze((x,f))
    if no_track:
        y[:,203:]=0.
    return warp(y,positions).astype('float32'),np.diff(positions).astype('float32'),no_track


def prototype(train,labels):
    # One simple train-only lookup. No source information or exact compound identity.
    elements=np.array([tokens(lab) for lab in train["labels"]],dtype=object)
    answers=[]
    for lab in labels:
        t=tokens(lab)
        def same(index):
            return np.asarray([el[index]==t[index] for el in elements],bool)
        def available(*sets):
            return next((s for s in sets if s.any()),np.ones(len(elements),dtype=bool))
        on=available(same(0))
        rh=available(same(1),same(3)&same(6),same(6))
        tn=available(same(2))
        y=np.concatenate((train['y'][on,:20].mean(0),train['y'][rh,20:].mean(0)))
        y[:,203]=train['y'][tn,:,203].mean(0)
        d=np.r_[train['d'][on,0].mean(),train['d'][rh,1:].mean(0)]
        answers.append((y,d))
    return [np.stack(x) for x in zip(*answers)]


def scores(data,pred,dur):
    # Every score is a per-recording error. Per-seed and per-group aggregation follows.
    ref=data['y'].astype('float64')
    raw=pred.astype('float64')
    db=20/np.log(10)
    env=(raw[:,:,100:200]-ref[:,:,100:200])*db
    centered=env-env.mean(2,keepdims=True)
    vd=ref[:,:,204]>=.5
    pd=raw[:,:,204]>=.52
    diff=(raw[:,:,203]-ref[:,:,203])*12/np.log(2)
    def voiced_mean(x):
        return np.sum(np.where(vd,x,0.),axis=1)/np.where(vd.sum(1)>0,vd.sum(1),np.nan)
    length=np.clip(np.rint(dur),[3,6,3],[60,138,46]).sum(1)
    return {
        'envelope_db':np.abs(env).mean((1,2)),
        'shape_db':np.abs(centered).mean((1,2)),
        'mel_db':np.abs((raw[:,:,:100]-ref[:,:,:100])*db).mean((1,2)),
        'onset_db':np.abs(env[:,:20]).mean((1,2)),
        'middle_db':np.abs(env[:,20:86]).mean((1,2)),
        'offset_db':np.abs(env[:,86:]).mean((1,2)),
        'duration_ms':np.abs(length-data['d'].sum(1))*HOP,
        'pitch_st':voiced_mean(np.abs(diff)),
        'contour_st':voiced_mean(np.abs(diff-voiced_mean(diff)[:,None])),
        'vuv_pct':100*(vd!=pd).mean(1),
    }


def groupmeans(values,groups):
    return np.asarray([avg(values[groups==i]) for i in np.unique(groups)],dtype=np.float64)


def avg(values):
    return float(np.nanmean(values)) if np.isfinite(values).any() else np.nan


def clean(value):
    return round(float(value),7) if np.isfinite(value) else None


def summary(values,groups):
    by_record={k:clean(avg(v)) for k,v in values.items()}
    by_source={k:clean(avg(groupmeans(v,groups))) for k,v in values.items()}
    return dict(record=by_record,source=by_source)


def objective(sc,groups):
    # Primary loss gives identical weight to a recording-uniform and a group-uniform mean.
    a=sc[PRIMARY]
    return .5*(avg(a)+avg(groupmeans(a,groups)))


def cpu_scores(net,data,vocab):
    with torch.inference_mode():
        y,d=net.predict(encode(data['labels'],vocab))
    return scores(data,y.numpy(),d.numpy())

def fit(seed,train,val,source=None,device='cpu'):
    """Each split contains labels, y [N,96,205], d [N,3] and anonymous groups.
    source=None starts from scratch. For transfer, pass an Acoustic state_dict.
    """
    if seed not in SEEDS or len(train['labels'])!=257 or len(val['labels'])!=40:
        raise ValueError('Unexpected seed or split sizes')
    if {s[:-1] for s in train['labels']}&{s[:-1] for s in val['labels']}:
        raise ValueError('Overlapping base spelling')
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    vocab=lexicon(train['labels'])
    x=encode(train['labels'],vocab).to(device)
    xv=encode(val['labels'],vocab).to(device)
    y=torch.as_tensor(train['y'],dtype=torch.float32,device=device)
    d=torch.as_tensor(train['d'],dtype=torch.float32,device=device)
    mu,scale=norm_stats(y)
    y=(y-mu)/scale
    prior=d.median(0,keepdims=True).values
    history=[]
    rng=torch.Generator(device=x.device).manual_seed(seed+731)
    schedule=torch.randint(len(x),(CHECKS[-1],BATCH),device=x.device,generator=rng)
    torch.manual_seed(seed)
    net=build(x.shape[1],source=source).to(x.device)
    torch.manual_seed(seed+2103)
    net.mean.copy_(mu)
    net.scale.copy_(scale)
    net.base_dur.copy_(prior)
    opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.012,fused=x.device.type=='cuda')
    best=float('inf')
    pooled=0.
    prev=0
    for step in range(1,CHECKS[-1]+1):
        i=schedule[step-1]
        lr=LR*(step/60 if step<60 else .05+.95*(1+math.cos(math.pi*(step-60)/(CHECKS[-1]-60)))/2)
        opt.param_groups[0]['lr']=lr
        opt.zero_grad(set_to_none=True)
        pred,logd=net(x[i])
        loss=acoustic_loss(pred,y[i],logd,d[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        pooled=pooled+loss.detach()
        if step not in CHECKS:
            continue
        net.eval()
        pred,dur=net.predict(xv)
        values=scores(val,pred.cpu().numpy(),dur.cpu().numpy())
        metric=objective(values,val['groups'])
        sc=summary(values,val["groups"])
        record=dict(step=step,lr=lr,loss=float(pooled/(step-prev)),objective=metric,val=sc)
        pooled=0.
        prev=step
        history.append(record)
        if metric<best:
            best=metric
            chosen={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        net.train()
    return chosen, vocab, history


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.manual_seed(7)
    # Fabricated test inputs, no corpus entries or learned parameters.
    syllables=['pa1','mi2','tak4']
    vocab=lexicon(syllables)
    batch=encode(syllables,vocab)
    for source in (None,Acoustic().state_dict()):
        outputs,durations=build(len(vocab),source).eval().predict(batch)
        assert outputs.shape==(3,96,205) and durations.shape==(3,3)
        assert outputs.isfinite().all() and durations.min()>0
        print('random' if source is None else 'copied layers',tuple(outputs.shape),tuple(durations.shape))
