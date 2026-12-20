import numpy as np,json
from pathlib import Path
from collections import Counter
def compute():
    rows=json.loads(Path('data/kt/metadata.json').read_bytes())
    root=Path('results')
    seeds=[2795,4021,8481,1957,6037]
    obj={}
    for name in ('val','test'):
        data=[json.loads(((root if seed==2795 else root/('post'+str(seed)))/('compare-'+name+'.json')).read_bytes()) for seed in seeds]
        a=data[0]
        all_scores={k:[v[k]['all']for v in data]for k in ('sft','best','group','direct')}
        result={'seeds':seeds,'all':{k:{'values':t,'mean':float(np.mean(t)),'sd':float(np.std(t,ddof=1))} for k,t in all_scores.items()},'delta':{}}
        keys=[r['id']for r in rows if r['split']==name]
        assert all(len({k[:-1]for k in keys[i:i+6]})==1 for i in range(0,534,6))
        for i,j in [('group','world'),('direct','world'),('direct','group'),('best','world'),('sft','world')]:
            delta=np.array([int(k not in a[i]['wrong'])-int(k not in a[j]['wrong'])for k in keys])
            dif=delta.reshape(-1,6).mean(1)
            conf=np.quantile(np.random.default_rng(253).choice(dif,(10000,len(dif))).mean(1),[.025,.975])*100
            result['delta'][i+'_'+j]=dict(gain=float(delta.mean()*100),low=float(conf[0]),high=float(conf[1]),fixed=int((delta>0).sum()),lost=int((delta<0).sum()))
        obj[name]=result
    directory=root/'extra'
    directory.mkdir(exist_ok=True)
    (directory/'overview.json').write_text(json.dumps(obj,indent=2)+'\n','utf8')
if __name__=='__main__':compute()
