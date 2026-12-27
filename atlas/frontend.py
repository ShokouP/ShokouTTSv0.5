# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Portable parts of the production frontend for the version 1.3.0 reading bank.

Inputs contain the plan and the final per-voice gesture. We do not rerun the
candidate search. Original IPA is retained even for approximate acoustic tokens.
"""
from copy import deepcopy
import contextlib
import numpy as np


def closecoda(parts):
    p = parts[-1]
    return p['c'] if not p['v'] and p['c'] in ('m', 'n', 'ŋ', 'k', 't', 'p', 'h', 's', 'ʔ') else '∅'

def restore(task, gender):
    parts = [dict(c=c, mods=m, v=bool(v), weak=bool(w), sep=False) for c, m, v, w in task['parts']]
    first = next((i for i, f in enumerate(parts) if f['v']))
    return dict(voice=gender, ipa=task['ipa'], coda=closecoda(parts), tone=task['tone'], id=task['id'], plan=dict(ipa=task['ipa'], first=first, parts=parts, ok=True, uncertain=False, partial=False, notes=[]))

def install_front(m):
    m.SUB.update({'ɢ': 'ɡ', 'ɬ': 'sl', 'ɮ': 'zl'})
    m.VS.update({'ɪ': (0.255, 0.875, 0), 'ʌ': (0.64, 0.315, 0)})
    token = m.tokenize

    def marked(row):
        rel = row['plan']['parts']
        if all(('ʲ' not in a['mods'] for a in rel)):
            return token(row)
        work = deepcopy(row)
        parts = work['plan']['parts']
        for j in reversed(range(work['plan']['first'])):
            if 'ʲ' in parts[j]['mods']:
                parts[j]['mods'] = parts[j]['mods'].replace('ʲ', '')
                parts.insert(j + 1, dict(c='j', mods='', v=False, weak=False, sep=False))
                work['plan']['first'] += 1
        return token(work)
    m.tokenize = marked
    return m

def pronouncer(task, gender):
    r = restore(task, gender)
    q = r['plan']['parts']
    if not any((c['v'] and (not c['weak']) for c in q)):
        q[r['plan']['first']]['weak'] = False
    return r

def install_lengths(m):
    original = m.timing

    def timing(r, tok, bounds, f, n):
        x, (v, i, j) = original(r, tok, bounds, f, n)
        if 'ː' not in r['ipa']:
            return (x, (v, i, j))
        n_extra = 6 if r['coda'] in ('k', 't', 'p') else 8
        lo = i + max(2, round((j - i) * 0.21))
        hi = i + max(4, round((j - i) * 0.66))
        if hi <= lo or hi > j:
            raise ValueError(('duration', r['id']))
        y = np.r_[x[:lo], np.interp(np.linspace(lo, hi, hi - lo + 1 + n_extra), np.arange(len(x)), x), x[hi + 1:]]
        assert len(y) - len(x) == n_extra and np.all(np.diff(y) >= 0)
        return (y, (v, i, j + n_extra))
    m.timing = timing
    old_type = m.type92

    def readable(r):
        q = old_type(r)
        if q or not r['ipa'].startswith(('kʷʰ', 'qʷʰ')):
            return q
        if r['plan']['first'] == 1:
            return (r['ipa'][0], True)
        return q
    m.type92 = readable
    original_change = m.change67

    def compatible_context(bank, r, st, last, depth=0.79):
        if r['coda'] == 'k' and r['plan']['parts'][-1].get('mods') in ('ʰ', 'ʷ'):
            return original_change(bank, r, st, '.', depth)
        return original_change(bank, r, st, last, depth)
    m.change67 = compatible_context
    return m

@contextlib.contextmanager
def gesture(m, controls):
    origin = m.tune41
    try:
        if controls:

            def shape(r, tok, src, f, n):
                f0, z, (a, b) = origin(r, tok, src, f, n)
                if not r['tone']:
                    return (f0, z, (a, b))
                u = np.arange(len(f0))
                left = controls.get('shift', 0.0)
                right = controls.get('end', left * 0.34)
                aa, bb = (a + left, b + right)
                if bb - aa < 7.5 or bb > len(u) - 0.01:
                    raise ValueError('narrow span')
                p = (u - aa) / (bb - aa)
                curve = r['tone']
                f0 *= m.track(curve, p) / m.track(curve, (u - a) / (b - a))
                dev = controls.get('level', 0.0)
                if curve in ('215', '324'):
                    mid = 0.38 if curve == '215' else 0.5
                    dev = dev + controls.get('bend', 0.0) * (0.81 * np.exp(-0.5 * ((p - 0.105) / 0.118) ** 2) - 0.55 * np.exp(-0.5 * ((p - mid) / 0.111) ** 2))
                dev = dev + controls.get('slope', 0.0) * np.clip((p - 0.5) * 2.0, -1.0, 1.0)
                f0 *= np.exp2(dev / 12.0)
                return (f0, z, (aa, bb))
            m.tune41 = shape
        yield
    finally:
        m.tune41 = origin


@contextlib.contextmanager
def observed(m, controls):
    """Restore the measured onset used by the two unaspirated female samples."""
    if controls.get("locator") != "observed-periodicity":
        yield
        return
    getpos, merge = m.position106, m.merge107

    def locate(row, y, span):
        raw = getpos(row, y, span)
        if raw is not None:
            return raw
        summary = m.analyze92(y)
        if not summary:
            return None
        v = summary["voice"] / 1000
        if not (span[0] < v < span[1] - .125 and v < span[0] + .089):
            return None
        return getpos(row, y, (v, span[1]))

    def emit(bank, row):
        return merge(bank, row, controls["blend"], controls["loud"])

    try:
        m.position106 = locate
        m.merge107 = emit
        yield
    finally:
        m.position106, m.merge107 = getpos, merge
