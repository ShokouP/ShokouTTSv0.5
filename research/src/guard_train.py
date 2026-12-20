"""Guarded waveform refinement from five locked Wave seeds. No final evaluator here."""
from pathlib import Path
import math,time,json,argparse
import torch
from safetensors.torch import save_file
from acoustic import labels,VOCABS
from next_ear import write,rows_for,digest
from next_model import SEEDS,load_wave
from next_train import Feedback
from guard_model import Guard,Calibrator,counts,K
from guard_protocol import OUT,TRIALS,SETTINGS,check

SIGMA=.33
GROUP=SETTINGS['group']
BATCH=SETTINGS['batch']
STEPS=TRIALS[-1]

def objective(item):
    a,b,c,d=item['head_cost']
    return a+1.2*b+.85*c+.5*d+.004*item['duration']+.3*item['motion']

def eligible(v,b):
    h=SETTINGS['eligibility']
    e=[a-t for a,t in zip(v['errors'],b['errors'])]
    return (b['duration']-v['duration']>=h['duration_improvement_ms'] and
            e[1]<=h['max_nucleus_error_increase'] and e[3]<=h['max_tone_error_increase'] and
            e[2]<=h['max_coda_error_increase'] and b['all']-v['all']<=h['max_joint_loss'] and
            e[0]<=h['max_onset_error_increase'] and v['motion']<=h['max_normalized_mean_spectral_change'])

@torch.no_grad()
def validate(net,fb,x,z,wd,dd,frames):
    stats=[]
    for i in range(0,len(x),88):
        j=slice(i,i+88)
        q,ld=net.cal.residual(net.wave,x[j],z[j],wd[j],dd[j],net.cal.action(x[j]))
        assert torch.equal(q[:,32:],z[j,32:])
        err,wrong=fb(net.wave.model,x[j],q,ld)
        change=(q[:,:,100:200]-z[j,:,100:200]).abs().mean((1,2))
        timing=(counts(ld).sum(1)-frames[j]).abs()*(256/24)
        stats.append(torch.cat([err,wrong,change[:,None],timing[:,None]],1))
    stats=torch.cat(stats)
    item={'head_cost':stats[:,:4].mean(0).tolist(),'errors':stats[:,4:8].sum(0).int().tolist(),
          'all':int((stats[:,4:8].sum(1)==0).sum()),'motion':float(stats[:,8].mean()),
          'duration':float(stats[:,9].mean())}
    item['score']=objective(item)
    return item

def optimize(current,old,actions,adv):
    new=(actions-current[:,None])/SIGMA
    old=(actions-old[:,None])/SIGMA
    ratio=(.5*(old.square()-new.square()).sum(-1)).clamp(-10,10).exp()
    clipped=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
    return -clipped.mean()+.006*.5*(current/SIGMA).square().sum(-1).mean()

def train(seed,fb,meta):
    start=time.monotonic()
    torch.manual_seed(seed+751)
    gen=torch.Generator(device='cuda').manual_seed(3677+seed)
    dest=OUT/str(seed)
    dest.mkdir(exist_ok=True)
    if (dest/'selected.json').exists():raise RuntimeError('Run already complete')
    train=rows_for('train');val=rows_for('val')
    assert len(train)==4290 and len(val)==534
    assert not {r['base']for _,r in train}&{r['base']for _,r in val}
    n=len(train)
    rows=train+val
    x=torch.tensor([labels(t)for _,t in rows],device='cuda')
    frames=torch.tensor([t['frames']for _,t in rows],device='cuda')
    cal=Calibrator().cuda()
    model=Guard(load_wave(seed,'cuda'),cal)
    seed_profile=json.loads((OUT/'diagnostic.json').read_bytes())['0']
    assert [t[0]for t in seed_profile]==[v or '∅'for v in VOCABS[0]]
    error_rate=torch.tensor([t[2]/t[1]for t in seed_profile],device='cuda')
    cal.enabled.copy_((error_rate>=.01).float())
    active=[item[0]for item,a in zip(seed_profile,cal.enabled.tolist())if a]
    with torch.no_grad():
        z,wd,dd=[torch.cat(t)for t in zip(*(model.frozen(v)for v in x.split(128)))]
        cal.fit(x[:n],dd[:n],frames[:n])
        opt_weights=cal.enabled*(.055+error_rate).sqrt()/x[:n,0].bincount()
        weights=opt_weights[x[:n,0]]
        # Calibrate to human frame counts. No waveform or acoustic score enters this choice.
        durations=[]
        for fraction in SETTINGS['duration_candidates']:
            cal.mix.fill_(fraction)
            pred=cal.duration(x,dd,wd,torch.zeros(len(x),K,device='cuda'))
            delta=(counts(pred).sum(1)-frames).abs()*(256/24)
            durations.append(dict(fraction=fraction,train_ms=float(delta[:n].mean()),val_ms=float(delta[n:].mean())))
        mix=min(durations,key=lambda m:m['val_ms'])['fraction']
        cal.mix.fill_(-1.)
    log={'seed':seed,'active':active,'duration_comparison':durations,'mix':mix,
          'n_train':n,'n_val':len(val),'num_parameters':int(cal.beta.numel()+len(active)*K),
          'N':BATCH*GROUP*STEPS,'sigma':SIGMA,'protocol':digest(OUT/'protocol.json')}
    write(dest/'config.json',log)
    print('durations',seed,durations,'mix',mix,flush=True)
    trace=[]
    def measure(step):
        value=validate(model,fb,x[n:],z[n:],wd[n:],dd[n:],frames[n:])
        value.update(step=step,seconds=round(time.monotonic()-start,2),mix=cal.mix.item())
        value['eligible']=step<0 or eligible(value,trace[0])
        assert math.isfinite(value['score'])
        value['saved']=value['eligible']and all(not a['eligible']or value['score']<a['score']for a in trace)
        if value['saved']:save_file(cal.state_dict(),str(dest/'guard.safetensors'))
        trace.append(value)
        write(dest/'curve.json',trace)
        print('validation',seed,step,value,flush=True)
    measure(-1)
    cal.mix.fill_(mix)
    measure(0)
    optimizer=torch.optim.AdamW([cal.on],lr=.041,weight_decay=.012,fused=True)
    with (dest/'updates.jsonl').open('w',encoding='utf8')as stream:
        for step in range(1,STEPS+1):
            ids=torch.multinomial(weights,BATCH,replacement=True,generator=gen)
            optimizer.param_groups[0]['lr']=.041*(.18+.82*math.cos(.5*math.pi*step/STEPS)**2)
            with torch.no_grad():
                old=cal.action(x[ids])
                noise=torch.randn(BATCH,GROUP//2,K,device='cuda',generator=gen)
                actions=old[:,None]+SIGMA*torch.cat((noise,-noise),1)
                j=ids.repeat_interleave(GROUP)
                q,ld=cal.residual(model.wave,x[j],z[j],wd[j],dd[j],actions.flatten(0,1))
                costs,wrong=fb(model.wave.model,x[j],q,ld)
                # Use only TRAIN targets, train-only Ear and the matching unmodified wave.
                envelope=(q[:,:32,100:200]-z[j,:32,100:200]).abs()
                motion=envelope.mean((1,2))+.42*envelope[:,:,0:28].mean((1,2))
                timed=(counts(ld).sum(1)-frames[j]).abs()/frames[j]
                reward=-(costs@q.new_tensor([1.,.52,.18,.22])+.078*motion+.18*timed)
                value=reward.reshape(BATCH,GROUP)
                centered=value-value.mean(1,keepdim=True)
                spread=centered.square().mean(1,keepdim=True).sqrt()
                adv=(centered/spread.clamp_min(.018)).clamp(-2,2)
            for _ in range(2):
                loss=optimize(cal.action(x[ids]),old,actions,adv)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cal.parameters(),.85)
                optimizer.step()
            assert torch.isfinite(loss)
            item=dict(step=step,loss=loss.item(),reward=reward.mean().item(),reward_std=spread.mean().item(),
                      errors=wrong.sum(0).int().tolist(),motion=motion.mean().item())
            stream.write(json.dumps(item)+'\n')
            if step%12==0:
                stream.flush()
                print('update',seed,step,round(item['loss'],4),round(time.monotonic()-start,2),flush=True)
            if step in TRIALS:measure(step)
    chosen=min((v for v in trace if v['eligible']),key=lambda v:v['score'])
    selected=log|{'selected':chosen['step'],'validation':chosen,
                  'seconds':round(time.monotonic()-start,2),'sha256':digest(dest/'guard.safetensors')}
    write(dest/'selected.json',selected)
    print('chosen',seed,selected['selected'],selected['seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS),choices=SEEDS)
    p.add_argument('--threads',type=int,default=3)
    args=p.parse_args()
    if (OUT/'selection.json').exists():raise SystemExit('Selection already locked')
    meta=check()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    fb=Feedback(args.threads)
    try:
        for seed in args.seeds:train(seed,fb,meta)
    finally:fb.close()
