"""Download the four official *training* tar shards; never use test audio."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests,json,hashlib,tarfile,io,sys
REPO='adi-gov-tw/Taiwan-Tongues-ASR-CE-dataset-hokkien-sample'
REV='bd6f66281acd082d26cd5e40f8d6289e2adf40d1'
root=Path('data/hokkien')
def download(rec):
    name=rec['path'].split('/')[-1]
    path=root/name; n=rec['size']; digest=rec['lfs']['oid']
    tmp=path.with_suffix('.part')
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
        return
    for attempt in range(3):
        try:
            with requests.get(f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/'+rec['path']+('', '?download=true', '?download=1')[attempt],
                              timeout=(20,90),stream=True)as r:
                if r.status_code!=200: print(name,r.status_code,flush=True);continue
                h=hashlib.sha256()
                with tmp.open('wb')as f:
                    for b in r.iter_content(512*1024):
                        f.write(b); h.update(b)
            if tmp.stat().st_size!=n or h.hexdigest()!=digest:
                print(name,'incomplete',tmp.stat().st_size,n,flush=True);continue
            tmp.replace(path)
            print('verified',name,n,flush=True)
            return
        except requests.RequestException as e:
            print(name,type(e).__name__,flush=True)
    raise IOError(name)
def main():
    root.mkdir(exist_ok=True,parents=True)
    uri=f'https://huggingface.co/api/datasets/{REPO}/tree/{REV}/train'
    info=requests.get(uri,timeout=20).json()
    records=[x for x in info if x['path'].endswith('.tar')]
    assert sum(x['size']for x in records)<2_000_000_000
    print(len(records),sum(x['size']for x in records),flush=True)
    (root/'train-files.json').write_text(json.dumps(records,indent=2),'utf8')
    with ThreadPoolExecutor(max_workers=3)as pool:list(pool.map(download,records))
if __name__=='__main__':main()
