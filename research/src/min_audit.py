"""CPU-only audit of four official Hokkien training archives, no extracted audio.

Run from the research root with python -B src/min_audit.py. No network, no test data.
Only anonymous aggregate counts and offsets are serialized.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import av
import numpy as np

REV = 'bd6f66281acd082d26cd5e40f8d6289e2adf40d1'
HAK = 'dc02f48233f7067951557f2ac4e192f8b176f247'
TSV = '658d8c8bf25f420efd64197a1939e67a6dca9fdb78f3aede32fce4e502d08620'
HAK_TSV = '0013297e2e1b3267812842f1dab2718c553555e3af94552d82a249fe0e9564ac'
ARCHIVES = (
    '7e0d5d0113321bebb1db017ef47f34b91521b13f3da3b95ac4f7960798e89ec4',
    '757b83201c6384419899fbbc0d690ba1c0a99249d873346517ed5a186fe6e78a',
    '8fdd7f15dbf0ea4fbd8a92caa2ab87baf2c9480545359f7c15bc4c0a591d7b47',
    'da8670d19c169a353ab21c8a029ffac02fc06f5f8d8ee14ec376808d2dbe2cb7',
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_tsv(path, checksum):
    check(digest(path) == checksum, "TSV checksum did not match pinned version")
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def read_archives(root):
    items = json.loads((root / "train-files.json").read_bytes())
    check(len(items) == 4, "Four training shards expected")
    items = {r["path"]: r for r in items}
    for i, expected in enumerate(ARCHIVES):
        name = f"train-{i:06}.tar"
        path = root / name
        info = items["train/" + name]
        check(info["size"] == path.stat().st_size, "Shard size mismatch")
        check(expected == info["lfs"]["oid"] == digest(path), "Shard hash mismatch")
        yield i, path


def triplets(path):
    with tarfile.open(path, "r:") as tar:
        it = iter(tar)
        for mp in it:
            txt, meta = next(it, None), next(it, None)
            check(meta and mp.isfile() and txt.isfile() and meta.isfile(), "Incomplete triplet")
            check(re.fullmatch(r"train-[0-9]{9}\.mp3", mp.name), "Unexpected MP3 key")
            check(txt.name == mp.name[:-3] + "txt" and meta.name == mp.name[:-3] + "json",
                  "WebDataset triplet keys disagree")
            yield (mp.name, mp.offset_data, tar.extractfile(mp).read(),
                   tar.extractfile(txt).read().decode("utf-8"), json.loads(tar.extractfile(meta).read()))


def decode(b):
    with av.open(io.BytesIO(b), format="mp3", mode="r") as src:
        check(len(src.streams.audio) == 1, "Unexpected stream count")
        stream = src.streams.audio[0]
        stream.thread_count = 1
        sr = stream.rate
        chunks = []
        for frame in src.decode(stream):
            check(frame.sample_rate == sr and len(frame.layout.channels) == 1, "Inconsistent format")
            check(not frame.is_corrupt and frame.format.name in ("fltp", "flt"), "Bad MP3 frame")
            chunks.append(frame.to_ndarray().reshape(-1))
        check(chunks, "Empty MP3")
    x = np.concatenate(chunks)
    check(len(x) > sr // 20 and np.isfinite(x).all(), "Nonfinite or short signal")
    return x, sr


def metrics(x, sr):
    # Energy gate, not an ASR/voicing detector. No phoneme boundaries inferred.
    step = sr // 50
    z = x[:len(x) // step * step].reshape(-1, step)
    db = 10 * np.log10((z * z).mean(1) + 1e-12)
    top = float(np.max(db))
    indices = np.flatnonzero(db >= max(-45.0, top - 30.0))
    begin = end = gap = 0
    if len(indices):
        begin, end = int(indices[0]), int(indices[-1] + 1)
        if len(indices) > 1:
            gap = int(np.max(np.diff(indices)) - 1)
    clipped = int(np.count_nonzero(np.abs(x) >= 1))
    return dict(sr=sr, samples=len(x), onset=begin * step, stop=end * step,
                active_ms=int(len(indices)) * 20, gap_ms=gap * 20,
                top_db=round(top, 2), clip_ppm=round(1e6 * clipped / len(x)))


def percentiles(nums):
    return [round(float(t), 3) for t in np.percentile(nums, [0, 5, 50, 95, 100])]


def aggregate_aux(data):
    out = {}
    if (data / "hakka/train.tsv").is_file():
        rows = read_tsv(data / "hakka/train.tsv", HAK_TSV)
        out["hakka_metadata"] = dict(
            revision=HAK, rows=len(rows), sha256=HAK_TSV,
            synthetic_true=sum(r["synthetic"] == "true" for r in rows),
            both_cc0=sum(r["text_license"] == r["audio_license"] == "CC0-1.0" for r in rows),
            seconds=round(sum(float(r["duration_seconds"]) for r in rows), 5))
    if (data / "kt/manifest.csv").is_file():
        with (data / "kt/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        readings = Counter(r["base"] for r in rows)
        out["jyutnet_manifest"] = dict(
            rows=len(rows), bases=len(readings), six_readings=sum(n == 6 for n in readings.values()),
            split=Counter(r["split"] for r in rows), unique_pcm=len({r["pcmhash"] for r in rows}),
            seconds=round(sum(float(r["sec"]) for r in rows), 4),
            split_disjoint=all(len({r["split"] for r in rows if r["base"] == b}) == 1 for b in readings))
    return out


def scan(data):
    root = data / "hokkien"
    rows = read_tsv(root / "train.tsv", TSV)
    lookup = {r["path"]: r for r in rows}
    check(len(lookup) == len(rows) == 28310, "Expected unique TSV source paths")
    check(all(r['audio_license'] == r['text_license'] == "CC0-1.0" for r in rows), "License")
    keys, compressed, pcm = set(), set(), {}
    recs, counts, diffs, failed = [], [], Counter(), Counter()
    for shard, path in read_archives(root):
        n = 0
        for key, offset, raw, txt, m in triplets(path):
            n += 1
            check(key not in keys, "Duplicate tar key")
            keys.add(key)
            check(m["path"] in lookup, "Missing or duplicate TSV lookup")
            row = lookup.pop(m["path"])
            check(m["split"] == "train" and m["audio_ext"] == ".mp3", "Non-training audio")
            check(m["sentence"] == txt == row["sentence"], "Transcript mismatch")
            for k in row:
                if m.get(k) != row[k]:
                    diffs[k] += 1
            compressed.add(hashlib.sha256(raw).digest())
            try:
                x, sr = decode(raw)
            except (av.error.FFmpegError, ValueError):
                failed["decode"] += 1
                continue
            k = (sr, hashlib.sha256(np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()).digest())
            # Internal group integer prevents PCM collisions across splits. Never export the hash.
            group = pcm.setdefault(k, len(pcm))
            recs.append(dict(shard=shard, offset=offset, nbytes=len(raw),
                             group=group, meta=row, **metrics(x, sr)))
        counts.append(n)
        print(f"Shard {shard}: {n} triplets, {len(recs)} decoded so far", flush=True)
    check(not lookup and not diffs, "TSV and WebDataset metadata do not agree")
    stat = dict(revision=REV, tsv_sha256=TSV, tar_sha256=list(ARCHIVES), triplets=counts,
                tar_keys=len(keys), tsv_rows=len(rows), metadata_diff=dict(diffs),
                both_cc0=len(rows), unique_paths=len(rows), transcript_matches=len(keys),
                client_codes=len({r["client_id"] for r in rows if r["client_id"]}),
                blank_client_rows=sum(not r["client_id"] for r in rows),
                locale=Counter(r["locale"] or "blank" for r in rows),
                unique_prompt_codes=len({r["sentence_id"] for r in rows}),
                unique_transcripts=len({r["sentence"] for r in rows}),
                mp3_unique=len(compressed), decoded=len(recs), failed=dict(failed),
                pcm16_unique=len(pcm), rates=Counter(r["sr"] for r in recs),
                mono=len(recs), total_seconds=round(sum(r["samples"]/r["sr"] for r in recs), 3),
                duration_s_min_p05_p50_p95_max=percentiles([r["samples"]/r["sr"] for r in recs]),
                empty_energy=sum(r["stop"] == 0 for r in recs),
                clip_gt_1000ppm=sum(r["clip_ppm"] > 1000 for r in recs),
                versions=dict(pyav=av.__version__, numpy=np.__version__))
    stat.update(aggregate_aux(data))
    return recs, stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/min/balanced"))
    args = parser.parse_args()
    outputs = ("audit.json", "single.csv", "phrase.csv")
    check(not any((args.out / n).exists() for n in outputs), "Choose a new --out directory")
    records, summary = scan(args.data)
    from min_labels import select, save
    selected, detail = select(records)
    summary["selection"] = detail
    args.out.mkdir(parents=True, exist_ok=True)
    for name in outputs[1:]:
        save(args.out / name, [r for r in selected if r["kind"] == name[:-4]])
    summary["index_sha256"] = {name: digest(args.out / name) for name in outputs[1:]}
    with (args.out / outputs[0]).open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Saved", len(selected), "candidate offsets. No original audio or source IDs exported.")


if __name__ == "__main__":
    main()
