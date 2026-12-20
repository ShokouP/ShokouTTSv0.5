"""Conservative seven-tone orthographic filter and group-disjoint split.

No conversion to surface tones, no forced alignment, no models.
"""
from collections import Counter, defaultdict
import csv
import re
import unicodedata as ud

# Deliberately incomplete whitelist for this pilot. A rejected form is not a linguistic error.
ONSETS = "tsh ts ph th kh ng p b m t n l k g h s j".split() + [""]
FINALS = set("""
a ah ai aih ainn ak am an ang ann annh ap at au auh
e eh enn ennh i ia iah iak iam ian iang iann iap iat iau iauh
ih ik im in ing inn innh io ioh iok iong ip it iu iuh iunn
m mh ng ngh o oh ok ong onn oo ooh
u ua uah uai uainn uan uann uat ue ueh uh ui uih uinn un ut
""".split())
MARKS = {"\u0301": "2", "\u0300": "3", "\u0302": "5", "\u0304": "7", "\u030d": "8"}
FIELDS = ["split", "lang", "n_syllables", "tailo", "shard", "offset", "nbytes", "sr", "samples",
          "onset", "stop", "active_ms", "gap_ms", "top_db", "clip_ppm"]
SPLITS = ("train", "val", "holdout")


def han(c):
    return ud.name(c, "").startswith(("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-"))


def parse_syllable(token):
    x = ud.normalize("NFD", token.lower())
    if not re.fullmatch("[a-z\u0300\u0301\u0302\u0304\u030d]+", x):
        return None
    marks = [i for i, c in enumerate(x) if c in MARKS]
    if len(marks) > 1 or (marks and (not marks[0] or x[marks[0]-1] not in "aeioumn")):
        return None
    base = "".join(c for c in x if "a" <= c <= "z")
    if not any(base.startswith(o) and base[len(o):] in FINALS for o in ONSETS):
        return None
    checked = base.endswith(("p", "t", "k", "h"))
    tone = MARKS[x[marks[0]]] if marks else ("4" if checked else "1")
    if checked != (tone in ("4", "8")):
        return None
    return base + tone


def parse_text(txt):
    m = re.fullmatch(r"\s*(.+?)\s*（([^（）]+)）\s*", txt)
    if not m or not all(map(han, m[1])):
        return "text_shape"
    if "|" in m[2] or "／" in m[2]:
        return "alternatives"
    if "--" in m[2]:
        return "light_tone"
    if not 1 <= len(m[1]) <= 8:
        return "length"
    toks = re.split(r"([- ])", m[2])
    if len(toks) != 2*len(m[1])-1:
        return "count_mismatch"
    seq = [parse_syllable(t) for t in toks[::2]]
    if None in seq:
        return "unsupported_spelling"
    toks[::2] = seq
    return m[1], "".join(toks), tuple(t[:-1] for t in seq)


def gate(r):
    n = r["n_syllables"]
    span = (r["stop"]-r["onset"])/r["sr"]
    if r["top_db"] < -35 or r["active_ms"] < max(100, 55*n):
        return "weak"
    if r["clip_ppm"] > 1000:
        return "clipping"
    if not max(.14, .08*n) <= span <= (1.44 if n == 1 else .65+.65*n):
        return "span"
    if r["gap_ms"] > (160 if n == 1 else 420):
        return "gap"
    if r["active_ms"] < span*(600 if n == 1 else 420):
        return "sparse"
    return "pass"


def keys(r):
    # Neither raw text, source IDs nor their hashes leave this in-memory join.
    m = r["meta"]
    return (m["client_id"], m["sentence_id"], r["han"], r["base_seq"], r["group"])


def split(rows):
    # Greedy balanced group assignment. Order depends only on first occurrence and counts.
    groups = defaultdict(list)
    for r in rows:
        groups[r["meta"]["client_id"]].append(r)
    group_rows = [(g, sum(r["kind"] == "single" for r in g)) for g in groups.values()]
    group_rows.sort(key=lambda pair: -len(pair[0]))
    ns = sum(s for _, s in group_rows)
    goals = {k: (len(rows)*p, ns*p) for k, p in zip(SPLITS, (.8, .1, .1))}
    grouped = {k: [] for k in SPLITS}
    singles = Counter()
    # Balance whole buckets on example, singleton, contributor and tone counts.
    totals = Counter()
    tones = {k: Counter() for k in SPLITS}
    alltones = Counter(r["tailo"][-1] for r in rows if r["kind"] == "single")
    for g, s in group_rows:
        tk = Counter(r["tailo"][-1] for r in g if r["kind"] == "single")
        def delta(k):
            n, m = goals[k]
            c = len(group_rows)*n/len(rows)
            extra = sum((2*tones[k][x]+tk[x])*tk[x]/(alltones[x]*n/len(rows)) for x in tk)/ns
            return (.75*extra + ((2*len(grouped[k])+len(g))/n)*len(g)/len(rows)
                    + ((2*singles[k]+s)/m)*s/ns
                    + ((2*totals[k]+1)/c)/len(group_rows))
        bucket = min(SPLITS, key=delta)
        tones[bucket].update(tk)
        totals[bucket] += 1
        grouped[bucket].extend(g)
        singles[bucket] += s
    # Protect scarce held-out classes first. Exclude full prompts and complete untoned
    # homophone sequences already accepted in another partition. Keep internal repeats.
    output = []
    exclusions = {}
    seen = [set() for _ in range(5)]
    for k in reversed(SPLITS):
        accepted = []
        for r in grouped[k]:
            if any(t in used for t, used in zip(keys(r), seen)):
                continue
            r["split"] = k
            accepted.append(r)
        exclusions[k] = len(grouped[k])-len(accepted)
        for r in accepted:
            for t, used in zip(keys(r), seen):
                used.add(t)
        output.extend(accepted)
    output.sort(key=lambda r: (r["shard"], r["offset"]))
    overlap = {}
    for i, field in enumerate(("client", "prompt", "written_form", "toneless_sequence", "pcm16")):
        sets = [{keys(r)[i] for r in output if r["split"] == k} for k in SPLITS]
        overlap[field] = sum(len(s) for s in sets)-len(set.union(*sets))
        if overlap[field]:
            raise ValueError("Split leakage detected")
    return output, exclusions, overlap


def stats(rows):
    counts = Counter(t[-1] for r in rows for t in re.split(r"[- ]", r["tailo"]))
    return dict(rows=len(rows), clients=len({r["meta"]["client_id"] for r in rows}),
                written_forms=len({r["han"] for r in rows}),
                distinct_labels=len({r["tailo"] for r in rows}),
                toneless_sequences=len({r["base_seq"] for r in rows}),
                tone_counts={k: counts[k] for k in "1234578"},
                seconds=round(sum(r["samples"]/r["sr"] for r in rows), 3),
                span_seconds=round(sum((r["stop"]-r["onset"])/r["sr"] for r in rows), 3),
                activity_seconds=round(sum(r["active_ms"] for r in rows)/1000, 3))


def select(records):
    seen, accepted, prelim = set(), [], []
    dropped = Counter()
    audio = {"single": Counter(), "phrase": Counter()}
    one = Counter()
    for r in records:
        meta = r["meta"]
        txt = meta["sentence"]
        if sum(map(han, txt)) == 1:
            one["one_han_anywhere"] += 1
        m = re.fullmatch(r"\s*(.+?)\s*（([^（）]+)）\s*", txt)
        if m and len(m[1]) == 1 and han(m[1]):
            one["one_han_bracket"] += 1
            if not re.search(r"[\s\-|]", m[2]):
                one["one_han_one_string"] += 1
        parsed = parse_text(txt)
        if isinstance(parsed, str):
            dropped[parsed] += 1
            continue
        han_text, roman, units = parsed
        kind = "single" if len(units) == 1 else "phrase"
        r.update(kind=kind, han=han_text, tailo=roman, lang="nan-tw",
                 n_syllables=len(units), base_seq=units)
        if not meta["client_id"] or not meta["sentence_id"]:
            dropped["missing_group"] += 1
            continue
        if meta["locale"] not in ("nan-tw", "") or "nan-tw" not in meta["path"]:
            dropped["unexpected_locale"] += 1
            continue
        if r["group"] in seen:
            dropped["duplicate_pcm"] += 1
            continue
        seen.add(r["group"])
        prelim.append(r)
        reason = gate(r)
        audio[kind][reason] += 1
        if reason == "pass":
            accepted.append(r)
    output, exclusions, overlap = split(accepted)
    detail = dict(single_shape=one, text_excluded=dropped, audio_gate=audio,
                  cross_partition_removed=exclusions, overlap=overlap,
                  eligible=len(accepted), indexed=len(output))
    for kind in ("single", "phrase"):
        collect = lambda rs: [r for r in rs if r["kind"] == kind]
        data = collect(output)
        detail[kind] = dict(before_gate=stats(collect(prelim)), after_gate=stats(collect(accepted)),
                            indexed=stats(data),
                            **{k: stats([r for r in data if r["split"] == k]) for k in SPLITS})
    if any(not all(detail["single"][k]["tone_counts"].values()) for k in SPLITS):
        raise ValueError("An entire tone category is missing")
    if sum(dropped.values()) + len(prelim) != len(records):
        raise ValueError("Invalid count")
    return output, detail


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow({key: r[key] for key in FIELDS})
