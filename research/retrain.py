"""Reproduce the acoustic model and 5 post-training runs in a fresh directory."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import sys

import hashlib
ROOT=Path(__file__).resolve().parent
CODE=tuple(sorted(f.stem for f in (ROOT/'src').glob("*.py")))
SEEDS=(2795,4021,8481,1957,6037)
FINGERPRINT="1795e3207cfd99a6af5b98b4b8e788ea5a6ecde5d7c8a058912ea4be951d9faf"

def fingerprint(source):
    items=sorted((p.relative_to(source).as_posix(),hashlib.sha256(p.read_bytes()).hexdigest())
                 for p in (source / 'sound' / 'kt').rglob('*.opus'))
    raw="".join(f"{p} {h}\n" for p,h in items).encode()
    return len(items),hashlib.sha256(raw).hexdigest()



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Local checkout of jyutnet-cantonese-syllables")
    p.add_argument("--work", type=Path, required=True, help="A new directory, outside this package")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--wave", action="store_true", help="Also retrain pilot + projected policies, CUDA only")
    p.add_argument("--plan", action="store_true", help="Print commands without running or creating files")
    p.add_argument("--guard", action="store_true", help="Include Wave and the guarded experiment (CUDA)")
    p.add_argument("--check-source", action="store_true", help="Verify all 5,358 recordings and return without writing")
    opt = p.parse_args()
    if opt.guard: opt.wave=True
    if not __debug__: p.error("Do not disable validation assertions")
    source, dst = opt.source.resolve(), opt.work.resolve()
    if opt.wave and opt.device != "cuda":
        p.error("The separate wave pipeline currently expects CUDA. CPU inference is available.")
    if not opt.plan or opt.check_source:
        actual=fingerprint(source)
        if actual!=(5358,FINGERPRINT):p.error("Audio bytes differ from the fixed jyutnet snapshot")
        if opt.check_source:
            print("Verified",*actual)
            return
    if not opt.plan:
        if not (source / "sound").is_dir():
            p.error("Missing sound directory in the local corpus checkout")
        if dst.exists() or ROOT == dst or ROOT in dst.parents or source in dst.parents:
            p.error("Choose a new directory outside the corpus and source checkout")
        (dst / "src").mkdir(parents=True)
        for name in CODE:
            shutil.copyfile(ROOT / "src" / (name + ".py"), dst / "src" / (name + ".py"))
        shutil.copytree(ROOT / "probe", dst / "probe",ignore=shutil.ignore_patterns("__pycache__"))
        for filename in ("summarize.py","check_rl_contract.py"):
            shutil.copyfile(ROOT/filename,dst/filename)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", HF_HUB_OFFLINE="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    if opt.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"

    def call(name, *args):
        cli = [f"src/{name}.py", *args]
        print("python", *cli, flush=True)
        if not opt.plan:
            subprocess.run([sys.executable, "-B", *cli], cwd=dst, env=env, check=True)

    dev = ("--device", opt.device)
    call("prepare", "--source", str(source))
    call("analyze")
    call("train", *dev)
    call("train", *dev, "--out", "results/repeat", "--trace-train")
    call("judge", *dev)
    call("reward", *dev)
    call("report", *dev, "--split", "val")
    for seed in SEEDS:
        folder = "results/post" + ("" if seed == 2795 else str(seed))
        call("post", *dev, "--seed", str(seed), "--out", folder)
    for split in ("val", "test"):
        for seed in SEEDS:
            folder = "results/post" + ("" if seed == 2795 else str(seed))
            result = "results" if seed == 2795 else folder
            call("compare", *dev, "--split", split, "--post", folder, "--folder", result)
    call("stats")
    if opt.wave:
        call("next_pipeline", "--pilot", "--threads", "3")
    if opt.guard:
        call("guard_pipeline", "--threads", "3")
        print("python -B summarize.py",flush=True)
        if not opt.plan:
            subprocess.run([sys.executable,"-B","summarize.py"],cwd=dst,env=env,check=True)


if __name__ == "__main__":
    main()
