"""Verify the pinned 0.6a measurements, with no corpus, weights, training or network."""
import csv
from pathlib import Path
import itertools
import numpy as np
HERE=Path(__file__).resolve().parent
SEEDS=(2795,4021,8481,1957,6037)
METHODS=('world','sft','best','group','direct','wave','guard')
FIELDS=('all','onset','nucleus','coda','tone')

def data(file):
    with (HERE/'metrics'/file).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def split_result(part):
    pairs=[r for r in data('groups.csv')if r['split']==part]
    scores=[r for r in data('scores.csv')if r['split']==part]
    assert len(pairs)==5*7*89 and len(scores)==5*7
    grouped=np.full((7,5,89,5),-1,dtype=int)
    for r in pairs:
        ix=(METHODS.index(r['method']),SEEDS.index(int(r['seed'])),int(r['group']))
        assert 0<=ix[-1]<89 and np.all(grouped[ix]==-1)
        grouped[ix]=[int(r[c]) for c in FIELDS]
    assert grouped.min()>=0 and grouped.max()<=6
    assert np.all(grouped[...,0]<=grouped[...,1:].min(-1))
    assert np.all(grouped[...,0]>=grouped[...,1:].sum(-1)-18)
    assert {(r['method'],int(r['seed']))for r in scores}==set(itertools.product(METHODS,SEEDS))
    for r in scores:
        ix=(METHODS.index(r['method']),SEEDS.index(int(r['seed'])))
        assert list(grouped[ix].sum(axis=0))==[int(r[k])for k in FIELDS]
        assert 0<=int(r['stop'])<=int(r['nstop'])==(132 if part=='test'else 198)
    return {k:v for k,v in zip(METHODS,grouped)}

def paired(label,after,before):
    diff=after[:,:,0]-before[:,:,0]
    grouped=diff.mean(0)/6
    boot=np.random.default_rng(30941).choice(grouped,(10000,89)).mean(axis=1)*100
    left,right=np.quantile(boot,[.025,.975])
    print(f'{label} | changes {diff.sum(1).tolist()} | {100*grouped.mean():+.2f} pp [{left:+.2f}, {right:+.2f}]')
    return np.array([np.sum(grouped>0),np.sum(grouped==0),np.sum(grouped<0)])

def diagnostics():
    f=HERE/'metrics/factorial.csv'
    with f.open(encoding='utf-8-sig',newline='') as s:
        rows=list(csv.reader(s))[1:]
    assert len(rows)==40
    totals=np.full((5,8,7),np.nan)
    for r in rows:
        mask=sum(int(r[3+k])<<k for k in range(3))
        pos=SEEDS.index(int(r[1])),mask
        assert np.isnan(totals[pos]).all()
        totals[pos]=[float(x)for x in r[6:]]
    assert np.isfinite(totals).all()
    effects=[]
    for j in range(3):
        values=[]
        for order in itertools.permutations((0,1,2)):
            before=sum(1<<i for i in order[:order.index(j)])
            values.append(totals[:,before+(1<<j)]-totals[:,before])
        effects.append(np.mean(values,axis=(0,1)))
    assert np.allclose(np.sum(effects,axis=0), (totals[:,7]-totals[:,0]).mean(0))
    print('Exploratory validation contributions, pre-voicing, transition, duration:',np.round(np.array(effects)[:,0],3).tolist())

def main():
    if not __debug__:raise RuntimeError('Please run without -O')
    loss=data('loss.csv')
    assert len(loss)==27 and all(r['val']==r['val_repeat']for r in loss)
    best=min(loss,key=lambda r:float(r['val']))
    assert int(best['step'])==1400 and float(best['val'])==.313146
    chk=data('selection.csv')
    assert len(chk)==10
    for stage,n,total in (('wave',108,43200),('guard',144,57600)):
        rows=[r for r in chk if r['stage']==stage]
        assert [int(r['seed'])for r in rows]==list(SEEDS)
        assert all(int(r['updates'])==n and int(r['candidates'])==80*n for r in rows)
        assert sum(int(r['candidates'])for r in rows)==total
    print('Acoustic validation loss minimum',best['step'],best['val'])
    for name in ('val','test'):
        x=split_result(name)
        print(name,{k:float(a[:,:,0].sum(1).mean())for k,a in x.items()})
        paired('direct - group',x['direct'],x['group'])
        changes=paired('wave - direct',x['wave'],x['direct'])
        paired('guard - wave',x['guard'],x['wave'])
        if name=='test':
            assert changes.tolist()==[27,55,7]
            diff=(x['guard']-x['wave']).sum(1).mean(0)
            assert np.allclose(diff,[36.,40.,-2.4,-1.4,-.4])
            assert (diff[[2,4]]<0).all() and diff[3]<-1
    diagnostics()
    print('All recorded counts agree. Guard did not meet the safety criteria. Wave retained.')
if __name__=='__main__':main()
