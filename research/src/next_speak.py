"""Synthesize new, isolated Jyutping syllables with a self-contained frozen checkpoint."""
from pathlib import Path
import argparse
import torch
from safetensors.torch import load_file
from adapter import Adapted, Controls, Policy
from acoustic import Acoustic,read_jyutping
from next_model import Edges,Wave,OUT
from speak import world,synth,save_sequence

def load_checkpoint(path=OUT/'wave.safetensors',device='cpu'):
    state=load_file(str(path),device='cpu')
    width=state['model.base.embedding'].shape[2]
    net=Wave(Adapted(Acoustic(width),Controls(),Policy()),Edges())
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False).to(device)

@torch.inference_mode()
def speak(model,items,device='cpu',rate=1.):
    if not .7<=rate<=1.5:raise ValueError('rate must be in [0.7, 1.5]')
    for x in items:read_jyutping(x)
    waveforms=[]
    for i in range(0,len(items),64):
        features=synth(model,items[i:i+64],device,rate)
        waveforms.extend(world(z)for z in features)
    return waveforms

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('items',nargs='+')
    parser.add_argument('--model',type=Path,default=OUT/'wave.safetensors')
    parser.add_argument('--output',type=Path,default=OUT/'demo.wav')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--rate',type=float,default=1.)
    args=parser.parse_args()
    torch.set_num_threads(2)
    net=load_checkpoint(args.model,args.device)
    clips=speak(net,args.items,args.device,args.rate)
    save_sequence(args.output,clips)
    print('24 kHz PCM16',str(args.output),args.items,'speech seconds',sum(map(len,clips))/24000)
