"""Run once in the training tree with an empty guard result directory."""
from pathlib import Path
import argparse,sys,os,subprocess

def main(cpu):
    dst=Path('results/guard')
    dst.mkdir(exist_ok=True,parents=True)
    if any(p.name!='runtime'for p in dst.iterdir()):
        raise RuntimeError('Existing experiment preserved. Start with an empty results/guard in a separate tree.')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
             PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1')
    for k in ('TORCH_HOME','TORCHINDUCTOR_CACHE_DIR','PYTORCH_KERNEL_CACHE_PATH','MPLCONFIGDIR','TMP','TEMP',
              'CUDA_CACHE_PATH','NUMBA_CACHE_DIR','XDG_CACHE_HOME','HOME','USERPROFILE','LOCALAPPDATA','APPDATA'):
        tmp=(dst/'runtime'/k).resolve()
        tmp.mkdir(parents=True,exist_ok=True)
        env[k]=str(tmp)
    def call(name,*args):
        print(name,flush=True)
        with (dst/(name+'.log')).open('x',encoding='utf8')as stream:
            subprocess.run([sys.executable,'-B','-u',f'src/guard_{name}.py',*args],env=env,
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    call('probe')
    call('protocol')
    call('train','--threads',str(cpu))
    call('lock')
    call('eval','--threads',str(cpu))
    call('speak','ngau4','maan6','sek6')
    call('audit')
    call('brief')
    print('See results/guard/README.md')
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--threads',type=int,choices=(1,2,3),default=3)
    main(arg.parse_args().threads)
