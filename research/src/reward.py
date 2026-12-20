"""Proxy for phonetic content in aligned parameter space. Never used as the final judge."""
import torch,json,math
from pathlib import Path
from torch import nn
import torch.nn.functional as F
from safetensors.torch import save_file,load_file
from acoustic import load_features,load_model,VOCABS

SIZES=[len(v)for v in VOCABS[:4]]
class ParamReader(nn.Module):
    def __init__(self):
        super().__init__()
        # Local patches with a bidirectional context layer. The test model,
        # instead, receives the synthesized waveform and re-extracts spectra.
        self.inp=nn.Sequential(nn.Linear(205,192),nn.LayerNorm(192),nn.SiLU(),nn.Dropout(.12),
                               nn.Linear(192,144),nn.SiLU())
        self.context=nn.GRU(144,96,num_layers=1,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Linear(6*192,256),nn.LayerNorm(256),nn.SiLU(),nn.Dropout(.16),nn.Linear(256,sum(SIZES)))
    def forward(self,z):
        h=self.inp(z)
        h=self.context(h)[0]
        h=h.reshape(len(z),6,16,192).mean(2).flatten(1)
        return self.head(h).split(SIZES,-1)

def reader(path,device):
    net=ParamReader()
    net.load_state_dict(load_file(str(path)))
    net.requires_grad_(False)
    return net.eval().to(device)

def fit(args):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(args.seed)
    root=Path(args.root);dev=args.device
    model=load_model(args.model,dev)
    rows,groups,x,y,d=load_features(root,dev)
    y=(y-model.mean)/model.scale
    tr=torch.as_tensor(groups['train'],device=dev)
    val=torch.as_tensor(groups['val'],device=dev)
    net=ParamReader().to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.02,fused=dev=='cuda')
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0018,total_steps=args.steps,pct_start=.05)
    best=0
    for step in range(1,args.steps+1):
        ids=tr[torch.randint(len(tr),(64,),device=dev)]
        source=y[ids]
        source=source+.035*torch.randn_like(source)+.04*torch.randn(len(ids),1,205,device=dev)
        # Drop one of the redundant spectral views on a subset.
        mod=torch.rand(len(ids),1,1,device=dev)
        source[:,:,:100]*=(mod>.16)
        source[:,:,100:200]*=(mod<.84)
        opt.zero_grad(set_to_none=True)
        logits=net(source)
        loss=sum(F.cross_entropy(l,x[ids,i],label_smoothing=.025)for i,l in enumerate(logits))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
        opt.step();sched.step()
        if step%160==0 or step==args.steps:
            with torch.no_grad():
                net.eval()
                outputs=net(y[val])
                correct=torch.stack([l.argmax(-1)==x[val,i]for i,l in enumerate(outputs)],1)
                score=int(correct.sum())
                if score>best:
                    save_file(net.state_dict(),args.out);best=score
                print(step,correct.sum(0).tolist(),int(correct.all(1).sum()),score==best,flush=True)
                net.train()
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=1600)
    ap.add_argument('--root',default='data/kt')
    ap.add_argument('--model',default='results/acoustic/acoustic.safetensors')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--out',default='results/reader.safetensors')
    ap.add_argument('--seed',type=int,default=2557)
    fit(ap.parse_args())
