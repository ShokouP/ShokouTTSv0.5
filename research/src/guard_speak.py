"""CPU Jyutping inference using the complete, validation-selected Guard checkpoint."""
from pathlib import Path
import argparse,torch
from next_speak import speak
from speak import save_sequence
from guard_model import load_checkpoint,OUT

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('items',nargs='+')
    p.add_argument('--model',type=Path,default=OUT/'guard.safetensors')
    p.add_argument('--output',type=Path,default=OUT/'demo.wav')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--rate',type=float,default=1.)
    cfg=p.parse_args()
    torch.set_num_threads(2)
    model=load_checkpoint(cfg.model,cfg.device)
    clips=speak(model,cfg.items,cfg.device,cfg.rate)
    save_sequence(cfg.output,clips)
    print(cfg.output,cfg.items,'24 kHz, speech seconds',sum(map(len,clips))/24000)
