from pathlib import Path as P
import sys,os
import json
import numpy as np
import torch
from collections import defaultdict, Counter
sys.path.insert(0,'src')
from acoustic import labels,read_jyutping
from group_opt import aggregate,group_loss,draw,best_loss
from next_train import subtract_loss
from next_speak import load_checkpoint,speak
def read(path):
 return json.loads(P(path).read_bytes())
def gradient(obj,var):
 return torch.autograd.grad(obj,var)[0]
torch.set_num_threads(2)
torch.manual_seed(5864)
data=read('data/kt/metadata.json')
assert all(labels(r)==labels(read_jyutping(r['id']))for r in data)
for word in ['*stujʔ','*s.turʔ','viṃñanaṃcayadana','水','ngau','gaa8','ngau4 maan6','']:
 try: read_jyutping(word)
 except ValueError:pass
 else:raise AssertionError(word)
raw=torch.tensor([[[2.,1.],[2.,1.]],[[0.,4.],[3.,4.]]])
adv=aggregate(raw,[1.,1.]);assert torch.equal(adv,torch.tensor([[0.,0.],[-1.,1.]]))
assert torch.allclose(adv,aggregate(raw*11+4,[1.,1.]))
m=torch.zeros(2,1,requires_grad=True)
pair=torch.tensor([[[-.1],[.1]],[[-.1],[.1]]])
for value in (group_loss(m,m.detach(),pair,adv,.39),best_loss(m,pair,adv)):
 grad=gradient(value,m);assert grad[0,0].item()==0 and grad[1,0].item()<0
v=torch.ones(2,1,requires_grad=True)*.135
grad=gradient(group_loss(v,v.detach(),pair,adv*0,.39,weight=.01),v)
assert (grad>0).all()
wave_m=torch.zeros(2,2,9,requires_grad=True)
a=pair[:,:,None].expand(2,2,2,9)
val=subtract_loss(wave_m,wave_m.detach(),a,adv.unsqueeze(-1).expand(-1,-1,2))
g=gradient(val,wave_m)
assert g[0].abs().max().item()==0 and g[1].max().item()<0
assert torch.equal(draw(m,6,.39,generator=torch.Generator().manual_seed(9)),draw(m,6,.39,generator=torch.Generator().manual_seed(9)))
print('RL checks OK. Label round-trip:',len(data),'Unsupported forms rejected, flat groups, affine invariance, signed derivative, KL and seed replay.')
for section in ('val','test'):
 groups=defaultdict(list)
 for r in data:
  if r['split']==section:groups[r['base']].append(r['id'])
 assert len(groups)==89 and set(map(len,groups.values()))=={6}
 d=read('results/next/compare-'+section+'.json')
 diff=[]; corrected=Counter();lost=Counter()
 for seed,x in d.items():
  before,after=x['direct'],x['wave']
  for obj in [before,after]:
   assert len(obj['wrong'])+obj['all']==534
   assert obj['correct']==[534-sum(j in z for z in obj['wrong'].values())for j in range(4)]
  g=[sum(int(k in before['wrong'])-int(k in after['wrong'])for k in items)for items in groups.values()]
  assert sum(g)==after['all']-before['all'];diff.append(g)
  corrected.update(set(before['wrong'])-set(after['wrong']));lost.update(set(after['wrong'])-set(before['wrong']))
 array=np.array(diff)
 print(section,'deltas',array.sum(1).tolist(),'mean delta',array.sum(1).mean().round(2),'consistent fixes and losses',sum(x==5 for x in corrected.values()),sum(x==5 for x in lost.values()))
 print('held base count improved same deteriorated:',sum(array.sum(0)>0),sum(array.sum(0)==0),sum(array.sum(0)<0))
net=load_checkpoint()
texts=['gaa1','kaa1','ngaa1','sam1','san1','sang1','sap1','sat1','sak1']
samples=speak(net,texts)
assert len(samples)==9 and all(np.isfinite(w).all() and .01 < np.max(abs(w)) < 1 for w in samples)
print('CPU locked wave inference OK',list(map(len,samples)))
