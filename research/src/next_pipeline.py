"""One-command reproduction in a fresh training workspace. Writes results/next only."""
from pathlib import Path
import os,sys,argparse,subprocess

def local_environment():
    dst=Path('results/next')
    dst.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
         HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    for k in ('TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','PYTORCH_KERNEL_CACHE_PATH',
              'MPLCONFIGDIR','TMP','TEMP','CUDA_CACHE_PATH','NUMBA_CACHE_DIR','XDG_CACHE_HOME',
              'HOME','USERPROFILE','LOCALAPPDATA','APPDATA'):
        folder=(dst/'runtime'/k).resolve()
        folder.mkdir(exist_ok=True,parents=True)
        env[k]=str(folder)
    return dst,env

def launch(pilot,threads):
    assert Path('src/next_train.py').is_file() and Path('data/kt/audio.npy').is_file()
    dst,env=local_environment()
    if any(p.name!='runtime'for p in dst.iterdir()):
        raise SystemExit('Use a fresh workspace. This command will not overwrite prior training or evaluation.')
    def call(name,stage,*args):
        print('start',stage,flush=True)
        with (dst/(name+'.log')).open('x',encoding='utf8')as stream:
            subprocess.run([sys.executable,'-B','-u',f'src/next_{stage}.py',*args],env=env,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
        print('finished',stage,flush=True)
    call('ear','ear')
    if pilot:call('train','train','--pilot','--threads',str(threads))
    call('projected','train','--threads',str(threads))
    call('lock','lock')
    call('eval','eval','--threads',str(threads))
    call('audit','audit')
    call('demo','speak','ngau4','maan6','sek6')
    call('brief','brief')
    print('See results/next/summary.json')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true',help='Also reproduce the unprojected pilot')
    p.add_argument('--threads',type=int,default=3,choices=(1,2,3,4))
    launch(**vars(p.parse_args()))
