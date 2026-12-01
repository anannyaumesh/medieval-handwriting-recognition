"""
Corpus statistics that need the raw training data (run on Kaggle, CPU only).

The analysis repository ships character counts but not the 6 GB training
corpus. A few numbers in the paper (manuscripts, pages, raw per-language line
counts) can only be checked against the corpus itself. This script recomputes
them with exactly the reader and filter used everywhere else, and writes
corpus_stats.json. Copy that file to analysis/data/ and rerun notebook 10.

Kaggle: attach the competition data (the folder of 300 manuscript folders),
no GPU needed, Internet not needed. Runtime: a few minutes.
"""
import glob
import json
import os
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter

# Set this if auto-discovery picks the wrong folder.
TRAIN_ROOT = None


def find_train_root():
    """The folder whose subfolders carry metadata.json (one per manuscript)."""
    best, best_n = None, 0
    for d, subdirs, files in os.walk("/kaggle/input"):
        n = sum(os.path.exists(os.path.join(d, s, "metadata.json")) or
                os.path.exists(os.path.join(d, s, "meta.json")) for s in subdirs)
        if n > best_n:
            best, best_n = d, n
    return best


def should_filter_line(text, width, height):
    """Verbatim from data/01-data-pipeline.ipynb and htr_analysis.py."""
    t = text.strip()
    if len(t) == 0 or len(t) < 3:
        return True
    if width < 10 or height < 5 or width > 7000 or height > 800:
        return True
    ar = width / height if height > 0 else 0
    if ar < 0.5 and len(t) < 5:
        return True
    return False


root = TRAIN_ROOT or find_train_root()
print("training root:", root)
img_ext = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
raw = kept = 0
per_raw, per_kept = Counter(), Counter()
manuscripts = 0
xml_files = xml_with_lines = images = 0
chars = Counter()
for folder in sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d)):
    lang = "Unknown"
    for name in ("metadata.json", "meta.json"):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            try:
                lang = json.load(open(p, encoding="utf-8")).get("language", "Unknown")
            except Exception:
                pass
            break
    xs = sorted(glob.glob(os.path.join(folder, "**", "*.xml"), recursive=True))
    if xs:
        manuscripts += 1
    images += sum(1 for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                  if f.lower().endswith(img_ext))
    for x in xs:
        xml_files += 1
        try:
            r = ET.parse(x).getroot()
        except Exception:
            continue
        n_here = 0
        for tl in r.findall(".//{*}TextLine"):
            if not tl.get("ID"):
                continue
            s = tl.find(".//{*}String")
            text = s.get("CONTENT", "") if s is not None else ""
            w, h = float(tl.get("WIDTH", 0)), float(tl.get("HEIGHT", 0))
            raw += 1
            n_here += 1
            per_raw[lang] += 1
            if not should_filter_line(text, w, h):
                kept += 1
                per_kept[lang] += 1
                chars.update(unicodedata.normalize("NFC", text).lower())
        xml_with_lines += n_here > 0

out = {
    "manuscripts": manuscripts,
    "pages": xml_with_lines,
    "pages_definition": "XML page files containing at least one TextLine",
    "xml_files": xml_files,
    "image_files": images,
    "raw_lines": raw,
    "kept_lines": kept,
    "per_language_raw": dict(per_raw),
    "per_language_kept": dict(per_kept),
    "kept_characters_nfc_casefolded": sum(chars.values()),
    "distinct_symbols_nfc_casefolded": len(chars),
}
json.dump(out, open("/kaggle/working/corpus_stats.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
print("\nexpected: raw 151,225 | kept 146,518 | 300 manuscripts | 2,236 pages | "
      "5,338,630 characters | 242 symbols")
