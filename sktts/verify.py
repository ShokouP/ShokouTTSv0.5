# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Offline integrity check. Uses only the Python standard library."""

from pathlib import Path
import json
import hashlib
import struct
import wave

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(name):
    return json.loads((HERE / name).read_bytes())


def check():
    manifest = read("manifest.json")
    for name, info in manifest["files"].items():
        path = (HERE / name).resolve()
        if (
            HERE not in path.parents
            or path.stat().st_size != info["bytes"]
            or digest(path) != info["sha256"]
        ):
            raise ValueError("changed file " + name)
    panel = read("data/panel.json")
    if [q["number"] for q in panel] != list(range(1, 301)) or len(
        {(r["ipa"], r["tone"]) for r in panel}
    ) != 300:
        raise ValueError("reading identity or order changed")
    for name in ("R110", "R116", "R110-cpu", "R116-cpu", "R124-cpu"):
        record = read("checks/" + name + ".json")
        if (
            record["panel"] != digest(HERE / "data/panel.json")
            or record["version"] != name.split("-")[0]
        ):
            raise ValueError("reference metadata " + name)
        if len(record["sha256"]) != 300 or len(record["span"]) != 300:
            raise ValueError("reference length " + name)
    models = [HERE / f for f in manifest["files"] if f.endswith(".safetensors")]
    if len(models) != 12:
        raise ValueError("missing model")
    for model in models:
        meta = json.loads(model.with_name("done.json").read_bytes())
        if digest(model) != meta.get("checksum", meta.get("sha256")):
            raise ValueError("weight digest " + model.name)
        with model.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            if length > model.stat().st_size - 8:
                raise ValueError("weight header")
            tensors = json.loads(stream.read(length))
        if (
            not tensors
            or max(row["data_offsets"][1] for k, row in tensors.items() if k != "__metadata__")
            != model.stat().st_size - 8 - length
        ):
            raise ValueError("weight size")
    scores = read("data/poems.json")
    for key in ("tower", "spring", "snow"):
        item = scores[key]
        if len(item["rows"]) != 20 or "".join(r["char"] for r in item["rows"]) != "".join(
            item["info"]["lines"]
        ):
            raise ValueError("score mismatch " + key)
        for voice in ("male", "female"):
            with wave.open(str(HERE / "samples" / f"{key}-{voice}.wav"), "rb") as sample:
                if sample.getparams()[:3] != (1, 2, 24000) or sample.getnframes() <= 120000:
                    raise ValueError("invalid recording")
    print(
        manifest["version"],
        len(manifest["files"]),
        "files OK | 12 checkpoints | 300 readings | 3 poems | 6 WAV samples",
    )


if __name__ == "__main__":
    check()
