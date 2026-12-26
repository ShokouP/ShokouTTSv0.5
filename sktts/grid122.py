# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Token-independent articulatory features shared by contemporary labels and historical inputs."""

import numpy as np


def descriptor122(ph, v, end, tone, female):
    begin = ph.replace("ʰ", "").replace("ʷ", "")
    fric = begin.startswith(
        ("ts", "tɕ", "tʂ", "s", "ɕ", "ʂ", "h", "ʃ", "f", "x", "ɦ", "ʐ", "ʑ", "dʑ", "dz")
    )
    stop = begin[:1] in {"p", "b", "t", "d", "k", "ɡ", "q", "ʔ", "ʈ"} and not fric
    nose = begin[:1] in {"m", "n", "ɲ", "ŋ"}
    front = v in ("i", "ɪ", "y", "e", "ɛ", "œ", "ɵ")
    high = v in ("i", "y", "ɨ", "u", "ʊ", "ɪ", "ɯ")
    low = v in ("ɑ", "a", "ɐ", "æ", "ɒ")
    rounded = v in ("y", "u", "ʊ", "ɔ", "o", "œ", "ɵ")
    return np.asarray(
        [
            float(bool(ph)),
            fric,
            stop,
            nose,
            "ʰ" in ph,
            begin[:1] in {"m", "p", "b", "f"},
            begin[:1] in {"k", "ɡ", "ŋ", "h", "x", "q"},
            front,
            high,
            low,
            rounded,
            end in ("m", "ŋ", "n"),
            end in ("p", "t", "k", "ʔ"),
            end in ("p", "m"),
            end in ("t", "n"),
            end in ("k", "ŋ"),
            (int(tone[0]) - 3) / 2.0,
            (int(tone[-1]) - 3) / 2.0,
            female,
        ],
        dtype="f",
    )


def line122(feat, breaks):
    n = len(feat)
    p = np.arange(n)
    bounds = np.stack(
        [
            p * 2.0 / max(1, n - 1) - 1.0,
            np.minimum(p, 4) / 4.0,
            np.minimum(n - p - 1, 4) / 4.0,
            p == 0,
            p == n - 1,
            breaks,
            np.r_[0.0, breaks[:-1]],
        ],
        1,
    )
    return np.column_stack([np.stack(feat), bounds]).astype("f")
