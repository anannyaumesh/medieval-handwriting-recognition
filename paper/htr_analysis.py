"""
Shared utilities for the CMMHWR complementarity analysis.

Everything the notebooks in this directory need lives here, so that the
notebooks stay readable and the definitions used by each are identical.

Two conventions matter throughout and are easy to get wrong:

1. The shared task metric is the MACRO-AVERAGE of per-language CER, not a
   character-weighted micro-average. `macro_cer` implements this. Using a
   micro-average silently produces different numbers that still look plausible.

2. Error rates are computed on NFD-normalised text, matching the official
   evaluation script. Training-corpus character frequencies are computed on
   NFC-normalised lowercased text, because there the unit of interest is the
   composed grapheme. Mixing the two changes the counts for accented
   characters.
"""

from __future__ import annotations

import glob
import json
import os
import random
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple
from xml.etree import ElementTree as ET

import numpy as np
from Levenshtein import distance as edit_distance
from Levenshtein import editops

# --------------------------------------------------------------------------
# normalisation
# --------------------------------------------------------------------------


def nfd(s: str) -> str:
    return unicodedata.normalize("NFD", s)


def nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", s).lower()


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def word_edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance over token sequences."""
    m, n = len(a), len(b)
    if m == 0:
        return n
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                         prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[n]


def per_language_cer(refs, hyps, langs) -> Dict[str, float]:
    out = {}
    for lang in sorted(set(langs)):
        idx = [i for i, l in enumerate(langs) if l == lang]
        num = sum(edit_distance(nfd(refs[i]), nfd(hyps[i])) for i in idx)
        den = sum(len(nfd(refs[i])) for i in idx)
        out[lang] = num / den
    return out


def macro_cer(refs, hyps, langs) -> float:
    """The official metric: mean of per-language CER, equally weighted."""
    per = per_language_cer(refs, hyps, langs)
    return sum(per.values()) / len(per)


def per_language_wer(refs, hyps, langs) -> Dict[str, float]:
    out = {}
    for lang in sorted(set(langs)):
        idx = [i for i, l in enumerate(langs) if l == lang]
        num = sum(word_edit_distance(nfd(refs[i]).split(), nfd(hyps[i]).split())
                  for i in idx)
        den = sum(len(nfd(refs[i]).split()) for i in idx)
        out[lang] = num / den
    return out


def macro_wer(refs, hyps, langs) -> float:
    per = per_language_wer(refs, hyps, langs)
    return sum(per.values()) / len(per)


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def load_gt(path: str) -> Tuple[List[str], List[str], List[str]]:
    """Return (line_keys, references, languages) from a recovered gt_task_N.json."""
    g = json.load(open(path, encoding="utf-8"))
    langs = g.get("language") or ["all"] * len(g["reference"])
    return g["line_keys"], g["reference"], langs


def load_predictions(path: str, keys: Sequence[str]) -> List[str]:
    """Align a predictions.json to the ground-truth key order."""
    d = json.load(open(path, encoding="utf-8"))
    return [d.get(k, "") for k in keys]


# --------------------------------------------------------------------------
# alignment and combination
# --------------------------------------------------------------------------


def align(a: str, b: str) -> Tuple[List[str], List[str]]:
    """Levenshtein alignment, returning two equal-length symbol lists with ''
    marking a gap."""
    m, n = len(a), len(b)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)
    for i in range(1, m + 1):
        ai = a[i - 1]
        for j in range(1, n + 1):
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1,
                           dp[i - 1, j - 1] + (ai != b[j - 1]))
    i, j, ra, rb = m, n, [], []
    while i > 0 or j > 0:
        if i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            ra.append(a[i - 1]); rb.append(""); i -= 1
        elif j > 0 and dp[i, j] == dp[i, j - 1] + 1:
            ra.append(""); rb.append(b[j - 1]); j -= 1
        else:
            ra.append(a[i - 1]); rb.append(b[j - 1]); i -= 1; j -= 1
    return ra[::-1], rb[::-1]


def merge_two(s1: str, s2: str) -> str:
    """The submitted system's merge. Note it is INSERTION-ONLY: a disagreeing
    column always resolves to s1, so this can repair a deletion but never a
    substitution."""
    if s1 == s2:
        return s1
    ra, rb = align(s1, s2)
    return "".join(a if a == b else (b if a == "" else a)
                   for a, b in zip(ra, rb)).strip()


def closest_pair_rover(hyps: Sequence[str], guards: bool = True,
                       majority: bool = True, dist_thresh: float = 0.25) -> str:
    """Reimplementation of the submitted combiner (ensemble/07-rover-ensemble.py).

    Whole-string majority first, then an insertion-only merge of the two
    closest hypotheses, under three rejection rules. hyps[0] is the primary.
    """
    if len(set(hyps)) == 1:
        return hyps[0]
    primary = hyps[0]
    if majority and len(hyps) >= 3:
        winner, count = Counter(hyps).most_common(1)[0]
        if count >= 2:
            return winner
    best, bd = (0, 1), float("inf")
    for i in range(len(hyps)):
        for j in range(i + 1, len(hyps)):
            d = edit_distance(hyps[i], hyps[j])
            if d < bd:
                bd, best = d, (i, j)
    a, b = hyps[best[0]], hyps[best[1]]
    longest = max(len(a), len(b))
    if longest == 0:
        return primary
    if guards and bd / longest > dist_thresh:
        return primary
    merged = merge_two(a, b)
    if guards and len(merged) > longest + 2:
        return primary
    if guards and abs(len(merged.split()) - len(primary.split())) > 1:
        return primary
    return merged


def _columns(s0: str, s1: str, s2: str):
    """Progressive multiple alignment on pivot s0."""
    r1, h1 = align(s0, s1)
    r2, h2 = align(s0, s2)
    cols, i, j = [], 0, 0
    while i < len(r1) or j < len(r2):
        if i < len(r1) and r1[i] == "":
            cols.append(("", h1[i], "")); i += 1; continue
        if j < len(r2) and r2[j] == "":
            cols.append(("", "", h2[j])); j += 1; continue
        if i < len(r1) and j < len(r2):
            cols.append((r1[i], h1[i], h2[j])); i += 1; j += 1
        elif i < len(r1):
            cols.append((r1[i], h1[i], "")); i += 1
        else:
            cols.append((r2[j], "", h2[j])); j += 1
    return cols


def column_rover(hyps: Sequence[str]) -> str:
    """Conventional character-level ROVER: align all three, per-column majority,
    ties to the pivot. Unlike merge_two this can fix substitutions."""
    if len(set(hyps)) == 1:
        return hyps[0]
    out = []
    for col in _columns(*hyps):
        top, n = Counter(col).most_common(1)[0]
        out.append(top if n >= 2 else col[0])
    return "".join(out).strip()


def medoid_index(hyps: Sequence[str]) -> int:
    """Index of the hypothesis closest to the other two."""
    d = [sum(edit_distance(hyps[i], hyps[j]) for j in range(len(hyps)) if j != i)
         for i in range(len(hyps))]
    lo = min(d)
    cand = [i for i, x in enumerate(d) if x == lo]
    return 0 if 0 in cand else cand[0]


def medoid_column_rover(hyps: Sequence[str]) -> str:
    m = medoid_index(hyps)
    order = [m] + [i for i in range(len(hyps)) if i != m]
    return column_rover([hyps[i] for i in order])


# --------------------------------------------------------------------------
# complementarity
# --------------------------------------------------------------------------


def oracle(refs, components: Dict[str, List[str]]) -> Tuple[List[str], Counter]:
    """Per-line selection oracle. Requires the reference, so it bounds
    SELECTION rather than combination and is not a system."""
    names = list(components)
    out, picks = [], Counter()
    for i, r in enumerate(refs):
        best = min(names, key=lambda n: edit_distance(nfd(r), nfd(components[n][i])))
        out.append(components[best][i])
        picks[best] += 1
    return out, picks


def joint_error_rate(refs, components: Dict[str, List[str]], langs=None):
    """Proportion of lines on which every component errs, overall and per language."""
    names = list(components)
    langs = langs or ["all"] * len(refs)
    per = {}
    for lang in sorted(set(langs)):
        idx = [i for i, l in enumerate(langs) if l == lang]
        bad = sum(1 for i in idx
                  if all(nfd(components[n][i]) != nfd(refs[i]) for n in names))
        per[lang] = bad / len(idx)
    return per


def exact_match_counts(refs, components: Dict[str, List[str]]):
    names = list(components)
    per = {n: sum(1 for i, r in enumerate(refs)
                  if nfd(components[n][i]) == nfd(r)) for n in names}
    any_exact = sum(1 for i, r in enumerate(refs)
                    if any(nfd(components[n][i]) == nfd(r) for n in names))
    return per, any_exact


# --------------------------------------------------------------------------
# training-distribution analysis
# --------------------------------------------------------------------------


def should_filter_line(text: str, width: float, height: float) -> bool:
    """Verbatim from data/01-data-pipeline.ipynb. Do not 'improve' this: the
    corpus must match the one the models were trained on."""
    t = text.strip()
    if len(t) == 0:
        return True
    if len(t) < 3:
        return True
    if width < 10 or height < 5:
        return True
    if width > 7000:
        return True
    if height > 800:
        return True
    ar = width / height if height > 0 else 0
    if ar < 0.5 and len(t) < 5:
        return True
    return False


def read_training_corpus(data_root: str, require_image: bool = False):
    """Rebuild the training corpus from raw ALTO XML.

    require_image=False matches the original pipeline. Setting it True drops
    pages whose XML has no matching image file, which silently removes ~6,700
    lines, most of them Latin.
    """
    img_ext = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    rows, raw, per_lang_raw = [], 0, Counter()
    for folder in sorted(d for d in glob.glob(os.path.join(data_root, "*"))
                         if os.path.isdir(d)):
        lang = "Unknown"
        for name in ("metadata.json", "meta.json"):
            p = os.path.join(folder, name)
            if os.path.exists(p):
                try:
                    lang = json.load(open(p, encoding="utf-8")).get("language", "Unknown")
                except Exception:
                    pass
                break
        for x in sorted(glob.glob(os.path.join(folder, "**", "*.xml"), recursive=True)):
            stem = os.path.splitext(os.path.basename(x))[0]
            d = os.path.dirname(x)
            if require_image and not any(os.path.exists(os.path.join(d, stem + e))
                                         for e in img_ext):
                continue
            try:
                root = ET.parse(x).getroot()
            except Exception:
                continue
            for tl in root.findall(".//{*}TextLine"):
                if not tl.get("ID"):
                    continue
                s = tl.find(".//{*}String")
                text = s.get("CONTENT", "") if s is not None else ""
                w = float(tl.get("WIDTH", 0)); h = float(tl.get("HEIGHT", 0))
                raw += 1
                per_lang_raw[lang] += 1
                if not should_filter_line(text, w, h):
                    rows.append((text, lang))
    return rows, raw, per_lang_raw


def char_counts(texts: Iterable[str]) -> Counter:
    c = Counter()
    for t in texts:
        c.update(nfc_lower(t))
    return c


def floor_mass(target: Counter, train: Counter, train_total: int,
               floor_pct: float) -> float:
    """Share of target character mass on symbols below a training-frequency floor."""
    tt = sum(target.values())
    below = sum(v for ch, v in target.items()
                if 100.0 * train.get(ch, 0) / train_total < floor_pct)
    return 100.0 * below / tt


def tv_distance(target: Counter, train: Counter, train_total: int) -> float:
    tt = sum(target.values())
    keys = set(target) | set(train)
    return 0.5 * sum(abs(target.get(k, 0) / tt - train.get(k, 0) / train_total)
                     for k in keys)


def per_character_error(refs, hyps):
    """Per-reference-character error rate. A reference position counts as wrong
    if it is substituted or deleted; insertions are attributed separately."""
    occ, err = Counter(), Counter()
    for r, h in zip(refs, hyps):
        R, H = nfd(r), nfd(h)
        occ.update(R.lower())
        bad = set()
        for op, i, j in editops(R, H):
            if op in ("replace", "delete"):
                bad.add(i)
        for i in bad:
            err[R[i].lower()] += 1
    return occ, err


# --------------------------------------------------------------------------
# tokenizer analysis
# --------------------------------------------------------------------------

ABBREV_GLYPHS = {
    "\u0303": "combining tilde",
    "\u0304": "combining macron",
    "\uF1AC": "PUA U+F1AC",
    "\uF186": "PUA U+F186",
    "\u204A": "Tironian et",
    "\uA751": "p-with-stroke",
    "\uA759": "q-with-stroke",
}


def fertility(tokenizer, texts: Iterable[str]) -> float:
    """Mean tokens per character on NFD text."""
    ntok = nchar = 0
    for t in texts:
        s = nfd(t)
        ntok += len(tokenizer.encode(s).ids)
        nchar += len(s)
    return ntok / nchar


def abbreviation_penalty(tokenizer, refs, langs, language: str) -> Tuple[float, float, float]:
    """Fertility on abbreviation-bearing lines vs plain lines, and their ratio."""
    ab = [0, 0]
    pl = [0, 0]
    for r, l in zip(refs, langs):
        if l != language:
            continue
        s = nfd(r)
        tgt = ab if any(c in ABBREV_GLYPHS for c in s) else pl
        tgt[0] += len(tokenizer.encode(s).ids)
        tgt[1] += len(s)
    f_ab, f_pl = ab[0] / ab[1], pl[0] / pl[1]
    return f_ab, f_pl, f_ab / f_pl


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------


def bootstrap_ci(refs, hyps_a, hyps_b, langs, n_boot: int = 1000, seed: int = 7):
    """Percentile CI on the macro-CER difference (a minus b), resampling lines
    within language so the macro structure is preserved."""
    rng = random.Random(seed)
    idx_by_lang = defaultdict(list)
    for i, l in enumerate(langs):
        idx_by_lang[l].append(i)

    def macro(hyps, sample):
        tot = 0.0
        for lang, idx in sample.items():
            num = sum(edit_distance(nfd(refs[i]), nfd(hyps[i])) for i in idx)
            den = sum(len(nfd(refs[i])) for i in idx)
            tot += num / den
        return tot / len(sample)

    diffs = []
    for _ in range(n_boot):
        sample = {l: [rng.choice(idx) for _ in idx] for l, idx in idx_by_lang.items()}
        diffs.append(macro(hyps_a, sample) - macro(hyps_b, sample))
    diffs.sort()
    point = macro(hyps_a, idx_by_lang) - macro(hyps_b, idx_by_lang)
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return point, lo, hi


def check(label: str, got, expected, tol=5e-4):
    """Assertion helper used by the verification notebook."""
    ok = abs(got - expected) <= tol
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {label:<52s} got {got:.5f}  paper {expected:.5f}")
    return ok

def atomic_coverage(tokenizer_a, tokenizer_b, texts, norm="NFD", fold=False,
                    drop_whitespace=True):
    """Share of reference characters each vocabulary encodes as a single token.

    Returns (a_pct, b_pct, both, a_only, b_only, neither), weighted by how often
    each character occurs in `texts`.

    This is the most robust of the representation measures: the direction of the
    a_only/b_only gap survives every combination of normalisation, case folding,
    whitespace handling and type-vs-token weighting we tested, with one
    explicable exception (Czech under NFC, where the target uses characters
    absent from the corpus the smaller vocabulary was fitted to).

    Unlike fertility, this does not depend on the normalisation convention for
    its direction, only for its magnitude.
    """
    cnt = Counter()
    for t in texts:
        s = unicodedata.normalize(norm, t)
        cnt.update(s.lower() if fold else s)
    if drop_whitespace:
        cnt = Counter({c: n for c, n in cnt.items() if not c.isspace()})
    total = sum(cnt.values())
    a = b = both = a_only = b_only = neither = 0
    for ch, n in cnt.items():
        aa = len(tokenizer_a.encode(ch).ids) == 1
        bb = len(tokenizer_b.encode(ch).ids) == 1
        a += n * aa
        b += n * bb
        if aa and bb:      both += n
        elif aa:           a_only += n
        elif bb:           b_only += n
        else:              neither += n
    p = lambda x: 100.0 * x / total
    return p(a), p(b), p(both), p(a_only), p(b_only), p(neither)
