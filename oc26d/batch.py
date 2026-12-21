"""Offline audio export of verified front-end plans, in 140-item blocks.
The output directory must be new. Build once on the producer's machine.
"""

import hashlib
import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .hybrid import Renderer
from .synthesis import REFERENCE, wav


def store(path, content):
    with path.open("xb") as f:
        f.write(content)
    return hashlib.sha256(content).hexdigest()


def export(plans, folder, workers=3):
    if not 1 <= workers <= 8 or not 1 <= len(plans) <= 100000:
        raise ValueError("Invalid size or worker count")
    if not all(
        isinstance(p, dict)
        and p.get("plan", {}).get("ok")
        and isinstance(p.get("tone"), str)
        for p in plans
    ):
        raise ValueError("Invalid plans")
    folder = Path(folder)
    folder.mkdir(exist_ok=False, parents=True)
    clock = time.monotonic()
    speaker = Renderer()
    # Compute each fixed reference once. Ensures the same exact PCM on both data paths.
    refs = {}
    direct = folder / "reference"
    direct.mkdir()
    for i, (word, fields) in enumerate(sorted(REFERENCE["forms"].items())):
        y = speaker.reference(tuple(fields))
        digest = store(direct / f"{i:03}.wav", wav(y))
        if digest != REFERENCE["sha256"]["".join(fields)]:
            raise ValueError("reference checksum " + word)
        refs[word] = i
    print("101 verified readings", flush=True)

    def part(start):
        q = plans[start : start + 140]
        block = bytearray()
        methods = []
        for how, data in speaker.batch(q):
            methods.append(how)
            block.extend(struct.pack("<I", len(data)))
            block.extend(data)
        if len(methods) != len(q):
            raise ValueError("length")
        f = folder / f"{start // 140:04}.pcm"
        return start, dict(sha256=store(f, block), methods=methods)

    results = {}
    starts = range(0, len(plans), 140)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(part, i) for i in starts]
        for done in as_completed(pending):
            i, row = done.result()
            results[i] = row
            if (
                len(results) % 5 == 0
                or len(results) == 1
                or len(results) == len(starts)
            ):
                n = sum(len(q["methods"]) for q in results.values())
                secs = time.monotonic() - clock
                print(
                    n,
                    "/",
                    len(plans),
                    "in",
                    round(secs, 1),
                    "s",
                    round(n / secs, 2),
                    "items/s",
                    flush=True,
                )
    summary = dict(
        version="0.7.0",
        model="OC26D",
        size=len(plans),
        batch=140,
        reference=refs,
        blocks=[results[k] for k in starts],
    )
    store(
        folder / "manifest.json",
        (json.dumps(summary, ensure_ascii=False, indent=1) + "\n").encode(),
    )
    return summary
