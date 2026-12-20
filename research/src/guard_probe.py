"""Train-only characterization before defining the correction experiment."""
import numpy as np
import torch
from torch.nn import functional as F
from collections import Counter
from pathlib import Path
from acoustic import VOCABS,labels
from next_ear import rows_for,write
from next_model import load_wave
from next_train import Feedback

@torch.inference_mode()
def inspect():
    rows=[r for _,r in rows_for('train')]
    assert len(rows)==4290
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    x=torch.tensor([labels(r)for r in rows],device='cuda')
    duration=torch.tensor([r['frames']for r in rows],device='cuda')
    model=load_wave(2795,'cuda')
    fb=Feedback(3)
    q=[];e=[];deltas=[];raw=[]
    for i in range(0,len(x),90):
        sl=slice(i,i+90)
        s,d=model.model(x[sl])
        z,ds=model.edges.apply_action(model.model.bank,x[sl],s,d,model.edges(x[sl]))
        val,wrong=fb(model.model,x[sl],z,ds)
        q.append(val);e.append(wrong)
        deltas.append(ds.exp().round().sum(1)-duration[sl])
        raw.append(d.exp().round().sum(1)-duration[sl])
    fb.close()
    q=torch.cat(q)
    e=torch.cat(e)
    dt,dd=torch.cat(deltas),torch.cat(raw)
    report={}
    for j in (0,1,2,3):
        output=[]
        for idx,token in enumerate(VOCABS[j]):
            t=x[:,j]==idx
            row=[str(token)or '∅',int(t.sum()),int(e[t,j].sum()),round(float(q[t,j].mean()),4),
                 round(float(dt[t].mean()),3),round(float(dt[t].abs().mean()),3),round(float(dd[t].abs().mean()),3)]
            output.append(row)
            print(j,*row)
        report[str(j)]=output
    report['all_err']=e.sum(0).tolist()
    report['mae']={'direct':float(dd.abs().mean()*256/24),'wave':float(dt.abs().mean()*256/24)}
    print('train',report['all_err'],report['mae'])
    write(Path('results/guard/diagnostic.json'),report)
if __name__=='__main__':inspect()
