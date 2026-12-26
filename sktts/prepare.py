# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Prepare the separately licensed Kokoro v1.0 assets for OFFLINE local experiment only."""

from pathlib import Path
import json, zipfile, hashlib, argparse, os, tempfile, shutil
from urllib.request import urlopen
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
WHEEL = "kokoro-0.9.4-py3-none-any.whl"
DIGEST = "a129dc6364a286bd6a92c396e9862459d3d3e45f2c15596ed5a94dcee5789efd"
CODE = ["kokoro/" + k + ".py" for k in ("model", "modules", "istftnet", "custom_stft")]


def verify(p, expected):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != expected:
        raise ValueError("digest mismatch: " + p.name)


def obtain(url, path, checksum, verify_only=False):
    if path.exists() or verify_only:
        verify(path, checksum)
        return
    if not url.startswith("https://"):
        raise ValueError("only https")
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d) / path.name
        with urlopen(url, timeout=120) as resp, tmp.open("wb") as f:
            shutil.copyfileobj(resp, f)
        verify(tmp, checksum)
        if path.exists():
            verify(path, checksum)
        else:
            tmp.replace(path)


def prep(root, verify_only):
    m = json.loads((HERE / "data/backbone.json").read_bytes())
    if (m["repo"], m["rev"]) != ("hexgrad/Kokoro-82M", "f3ff3571791e39611d31c381e3a41a3af07b4987"):
        raise ValueError("backbone revision")
    for k in m["files"]:
        p = (root / "v1" / k).resolve()
        if (root / "v1") not in p.parents:
            raise ValueError("bad path")
        obtain(
            "https://huggingface.co/" + m["repo"] + "/resolve/" + m["rev"] + "/" + k,
            p,
            m["sha256"][k],
            verify_only,
        )
    src = root / "v1/source.json"
    if src.is_file():
        proof = json.loads(src.read_bytes())
        if proof["rev"] != m["rev"] or any(proof["files"][k] != v for k, v in m["files"].items()):
            raise ValueError("mismatched metadata")
    elif verify_only:
        raise FileNotFoundError(src)
    else:
        src.write_text(json.dumps(m, indent=2), encoding="utf8")
    wheel = root / "dist" / WHEEL
    url = None
    if not wheel.exists() and not verify_only:
        with urlopen("https://pypi.org/pypi/kokoro/0.9.4/json", timeout=40) as f:
            q = json.load(f)
        u = next(k for k in q["urls"] if k["filename"] == WHEEL)
        url = u["url"]
        if u["digests"]["sha256"] != DIGEST or urlsplit(url).hostname != "files.pythonhosted.org":
            raise ValueError("pypi source")
    obtain(url, wheel, DIGEST, verify_only)
    with zipfile.ZipFile(wheel) as z:
        for k in CODE:
            path = root / "pkg" / k
            if not path.exists() and not verify_only:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as f:
                    f.write(z.read(k))
            verify(path, hashlib.sha256(z.read(k)).hexdigest())
        if not verify_only:
            lic = root / "pkg" / "kokoro-0.9.4.dist-info/licenses/LICENSE"
            lic.parent.mkdir(exist_ok=True, parents=True)
            if not lic.exists():
                lic.write_bytes(z.read("kokoro-0.9.4.dist-info/licenses/LICENSE"))
    print(len(m["files"]), "pinned files, 4 acoustic modules and upstream wheel verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--backbone", type=Path, default=Path(os.environ.get("SKTTS_BACKBONE", HERE / "vendor"))
    )
    ap.add_argument("--verify-only", action="store_true")
    z = ap.parse_args()
    prep(z.backbone.resolve(), z.verify_only)
