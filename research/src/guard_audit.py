"""Verify frozen artifacts and summarize the single recorded evaluation; no new judge run."""
from pathlib import Path
import wave,json,math
import numpy as np
from next_lock import read,verify
from next_ear import write,digest,rows_for
from next_model import SEEDS
from guard_protocol import check,OUT,PRIOR
from guard_eval import criteria
from next_audit import audio

def audit():
    check()
    lock=read(OUT/'selection.json')
    summary=read(OUT/'summary.json')
    verify(lock)
    assert summary['seal']==digest(OUT/'selection.json')
    assert summary['rules']==criteria(summary)
    assert summary['retain_wave']==(not all(summary['rules'].values()))
    result={'models_verified':True,'audio':{},'candidates':0,'tuning':{}}
    for seed in SEEDS:
        work=OUT/str(seed)
        decision=read(work/'selected.json')
        updates=[json.loads(s)for s in (work/'updates.jsonl').read_text('utf8').splitlines()]
        assert [r['step']for r in updates]==list(range(1,145))
        assert all(np.isfinite([r['loss'],r['reward'],r['reward_std']]).all() for r in updates)
        assert decision['N']==144*20*4
        result['candidates']+=decision['N']
        result['tuning'][str(seed)]={'step':decision['selected'],'mix':decision['mix'],
                 'active':decision['active'],'seconds':decision['seconds'],
                 'trainable':decision['num_parameters'],'reward_std':float(np.mean([r['reward_std']for r in updates]))}
    for split in ('val','test'):
        table=read(OUT/('compare-'+split+'.json'))
        frozen=read(PRIOR/('compare-'+split+'.json'))
        assert list(table)==list(map(str,SEEDS))
        rows=[r for _,r in rows_for(split)]
        groups=np.array([[i for i,r in enumerate(rows) if r['base']==b]for b in sorted({r['base']for r in rows})])
        assert groups.shape==(89,6)
        record={}
        for k,methods in table.items():
            assert methods['wave']==frozen[k]['wave']
            for name in ('wave','guard'):
                v=methods[name]
                assert v['tot']==534 and v['all']==534-len(v['wrong'])
                assert sum(sum(row)for row in v['confusion'])==v['nstop']
                assert v['stop']+v['stop_errors']==v['nstop']
                assert all(c==534-sum(j in item for item in v['wrong'].values())for j,c in enumerate(v['correct']))
        for j,head in enumerate(('onset','nucleus','coda','tone')):
            e=np.asarray([[[int(j in methods[m]['wrong'].get(r['id'],[])) for r in rows]for m in ('wave','guard')]
                           for methods in table.values()])
            delta=e[:,0]-e[:,1]
            centered=delta[:,groups].mean(axis=(0,2))
            boot=np.random.default_rng(30941).choice(centered,(10000,len(centered))).mean(1)
            errors={}
            for token in sorted(set(r[head]for r in rows)):
                mask=np.asarray([r[head]==token for r in rows])
                pair=e[:,:,mask].sum(2).mean(0)
                if pair.sum()>0:errors[str(token)or '∅']=pair.tolist()
            record[head]={'errors':errors,'cluster_ci95_points':(np.quantile(boot,[.025,.975])*100).tolist(),
                          'mean_points':float(delta.mean()*100)}
        result[split]=record
        for m in ('wave','guard'):
            result['audio'][m+'-'+split]=audio(OUT/(m+'-'+split+'.wav'))
    result['audio']['demo']=audio(OUT/'demo.wav')
    assert result['candidates']==57600
    result['checkpoint']={'bytes':(OUT/'guard.safetensors').stat().st_size,
                          'sha256':digest(OUT/'guard.safetensors')}
    write(OUT/'audit.json',result)
    print('Guard audit passed',result['candidates'],result['checkpoint'],summary['rules'],flush=True)

if __name__=='__main__':audit()
