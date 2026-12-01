"""
Controlled output-vocabulary ablation  (camera-ready experiment)

Three decoders, identical in everything except the output vocabulary:
    corpus_bpe   1,000-token corpus-fitted byte-level BPE
    general      50,265-token general-purpose RoBERTa vocabulary
    character    character-level, built from the training split

The visual encoder is frozen and run ONCE. Its outputs are cached to disk and
all three decoders train from the same cache, so the upstream representation
is bit-identical across variants. That is both the speed trick and the reason
this counts as controlled.

PIPELINE
    1  sample training and validation lines from the HF dataset (already
       preprocessed exactly as the paper's systems saw them)
    2  read test lines from the re-released .mufichecker.xml (refs included),
       cropping and preprocessing them the same way
    3  encode every line image once -> fp16 memmap on /kaggle/temp
    4  train the three decoders, keeping each one's best validation epoch
    5  greedy-decode the test cache with each decoder
    6  score: standalone CER, oracle headroom and joint error per regime

THE ONE CONFOUND THIS CANNOT REMOVE
    Changing the vocabulary changes output-layer size. At D_MODEL=512 with tied
    embeddings that is ~0.5M parameters (corpus_bpe), ~25.7M (general) and
    ~0.1M (character). Report it. Everything upstream of the output layer is
    held fixed, and the paper should say exactly that and no more.

RUN SMOKE_TEST = True FIRST. It uses 300 training lines and a few test lines,
finishes in minutes, and exercises every stage end to end.

READ THE HEADROOM BEFORE USING THE RESULT. If oracle headroom among the three
variants is under ~10% in-family, the models are too weak to separate and the
run is uninformative. The script prints a warning; report that, not a number.
"""

import glob, json, os, random, sys, time, unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter

import numpy as np
import torch
from PIL import Image as _PILImage
_PILImage.MAX_IMAGE_PIXELS = None     # high-res manuscript scans are legitimate
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ==========================================================================
# CONFIG  -- adjust the four input paths to match your Kaggle dataset names
# ==========================================================================

SMOKE_TEST = False

HF_DATASET  = None   # path to your hf_dataset folder; None = find dataset_dict.json automatically
TRAIN_ROOT  = "/kaggle/input/competitions/dtsc-411-spring-2026/train"
                     # excluded from the test-image lookup. Any folder named
                     # "train" or "train_*" is ALSO skipped automatically, so a
                     # wrong path here cannot let a training page be scored.
TEST_IMAGES = "/kaggle/input"   # searched recursively; no need to know the exact path
INPUT_ROOT  = "/kaggle/input"
ASSETS      = "/kaggle/input/cmmhwr-ablation-assets"  # the bundle from this chat
ENCODER_ID  = "magistermilitum/tridis_HTR"            # needs internet ON

CACHE = "/kaggle/temp/ablation_cache"   # scratch: large, NOT persistent
OUT   = "/kaggle/working"               # persistent: results land here

SEED     = 13
N_TRAIN  = None        # None = the ENTIRE HF train split (120,871 lines)
N_VAL    = 2_000       # from the HF validation split (held-out manuscripts)
BAND_ROWS = (6, 18)    # central text band, 12 of 24 patch rows + CLS = 289 tokens.
                       # (0, 24) keeps all 577 tokens as AR-CORPUS did, but doubles
                       # the cache to ~154 GB; that run exceeded Kaggle's 12 h limit.
                       # The band covers the text of ~97% of lines and the 77 GB
                       # cache it gives is the size that previously ran in 4.8 h.
EPOCHS   = 5           # AR-CORPUS phase 1: 5 epochs, encoder frozen
BLOCK    = 1024        # training reads in shuffled blocks of consecutive rows
WORKERS  = 4           # Kaggle T4 sessions have 4 CPUs
CAP_PCTL = 99.9        # decoding cap from this percentile of training lengths
TIME_LIMIT_H = 11.0    # Kaggle stops at 12 h; finish and write results before then
BATCH    = 16          # AR-CORPUS phase 1
LR       = 1e-4          # AR-CORPUS phase 1
WARMUP   = 0.10          # AR-CORPUS phase 1, cosine schedule
LABEL_SMOOTHING = 0.0    # AR-CORPUS phase 1
# Decoder size: identical to AR-CORPUS (03-train-custom-bpe.py), a fresh BERT
# decoder with 6 layers, width 768, 12 heads, feed-forward 3072. With the
# settings below this run reproduces AR-CORPUS's PHASE 1 (encoder frozen), so
# the gap to the paper's 10.18% measures what phase 2's fine-tuning added.
# Deviations that caching forces: no rotation augmentation, and the best epoch
# is chosen by validation loss rather than validation CER.
D_MODEL  = 768
N_LAYERS = 6
N_HEADS  = 12

# Which variants to train. The full ablation is split across two sessions so no
# variant is cut short by the time limit; the predictions are merged afterwards.
#   Run 1: VARIANTS = ("corpus_bpe", "general")   the paper's Section 5 pair
#   Run 2: VARIANTS = ("character",)
# corpus_bpe is AR-CORPUS's own vocabulary, so its CER compares with the paper's 10.18%.
VARIANTS = ("corpus_bpe", "general")   # run 1; run 2 used ("character",)
MAX_TOK  = 192         # max target length in tokens (the char variant needs most)
ENC_BATCH = 48

if SMOKE_TEST:
    N_TRAIN, N_VAL, EPOCHS = 300, 100, 1

DEV = "cuda" if torch.cuda.is_available() else "cpu"
T0 = time.time()
DEADLINE = T0 + TIME_LIMIT_H * 3600
DECODE_RESERVE_S = 60 * 60      # time held back for decoding after training
HARD_DEADLINE = T0 + 11.6 * 3600 # absolute last moment to stop and write results
ENCODE_BUDGET_H = 3.0            # abort early if one cache would take longer than this


def elapsed_h():
    return (time.time() - T0) / 3600


def progress(stage, **kw):
    """Durable breadcrumb in /kaggle/working, rewritten at every milestone, so a
    stopped run still shows where it got to and how fast each stage was going."""
    try:
        json.dump({"stage": stage, "elapsed_h": round(elapsed_h(), 3), **kw},
                  open(os.path.join(OUT, "progress.json"), "w"), indent=1)
    except Exception:
        pass
PAD, BOS, EOS, OFFSET = 0, 1, 2, 3     # own specials; every tokenizer id shifts by 3
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
# Find the assets bundle even if ASSETS above is wrong: Kaggle nests mounted
# datasets differently over time, and a wrong path here stops the run at import.
if not os.path.exists(os.path.join(ASSETS, "htr_analysis.py")):
    _hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "htr_analysis.py"), recursive=True))
    _hits = [h for h in _hits if os.path.isdir(os.path.join(os.path.dirname(h), "test_xml"))]
    if not _hits:
        raise SystemExit("\nAssets bundle not found: no folder under /kaggle/input contains both "
                         "htr_analysis.py and test_xml/. Attach cmmhwr-ablation-assets.")
    ASSETS = os.path.dirname(_hits[0])
print(f"assets bundle: {ASSETS}", flush=True)
sys.path.insert(0, ASSETS)
import htr_analysis as H


def nfd(s):
    return unicodedata.normalize("NFD", s)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)



# ==========================================================================
# PREPROCESSING  -- ported verbatim from 00-data-pipeline.ipynb so that test
# lines are prepared exactly as the HF training images (and the paper's
# AR-ADAPT / AR-CORPUS systems) were: 5% margin, aspect-preserving resize,
# white padding to 384x384, and a 384x128 canvas for very wide lines.
# ==========================================================================

def crop_line_from_page(page_image, hpos, vpos, width, height, margin_ratio=0.05):
    margin_h, margin_v = width * margin_ratio, height * margin_ratio
    hpos_e, vpos_e = max(0, hpos - margin_h), max(0, vpos - margin_v)
    w_e, h_e = width + 2 * margin_h, height + 2 * margin_v
    pw, ph = page_image.size
    right, bottom = min(hpos_e + w_e, pw), min(vpos_e + h_e, ph)
    return page_image.crop((int(hpos_e), int(vpos_e), int(right), int(bottom)))


def preprocess_line_image(image, target_size=384, min_height=48):
    from PIL import Image
    ow, oh = image.size
    ar = ow / oh
    if ar > 1:
        nw, nh = target_size, int(target_size / ar)
    else:
        nh, nw = target_size, int(target_size * ar)
    if nh < min_height:
        nh = min_height
        nw = int(min_height * ar)
        if nw > target_size:
            nw = target_size
            nh = max(int(target_size / ar), min_height)
    r = image.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_size, target_size), (255, 255, 255))
    canvas.paste(r, ((target_size - nw) // 2, (target_size - nh) // 2))
    return canvas


def preprocess_very_wide_line(image, min_height=48):
    from PIL import Image
    tw, th = 384, 128
    ow, oh = image.size
    ar = ow / oh
    if ar > (tw / th):
        nw, nh = tw, int(tw / ar)
    else:
        nh, nw = th, int(th * ar)
    if nh < min_height:
        nh = min_height
        nw = int(min_height * ar)
        if nw > tw:
            nw = tw
    r = image.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), (255, 255, 255))
    canvas.paste(r, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def process_line_image(page_image, hpos, vpos, width, height):
    line = crop_line_from_page(page_image, hpos, vpos, width, height)
    ar = width / height if height > 0 else 0
    return preprocess_very_wide_line(line) if ar > 15 else preprocess_line_image(line)


# ==========================================================================
# 1-2  DATA
# ==========================================================================

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


_IMAGE_INDEX = None


def image_index():
    """Walk /kaggle/input once and index every image by filename and by stem.

    This makes the script independent of how Kaggle names or nests the mounted
    datasets, which is exactly what broke the first smoke test.
    """
    global _IMAGE_INDEX
    if _IMAGE_INDEX is None:
        by_name, by_stem = {}, {}
        train_root = os.path.realpath(TRAIN_ROOT)
        def is_train_dir(path):
            segs = os.path.realpath(path).split(os.sep)
            return (os.path.realpath(path).startswith(train_root)
                    or any(g == "train" or g.startswith(("train_", "train-")) for g in segs))
        for root, dirs, files in os.walk(INPUT_ROOT):
            # Never index training images. Only test pages are looked up here,
            # and a filename shared with a training page must not resolve to it.
            if is_train_dir(root):
                dirs[:] = []          # prune: do not descend into training data
                continue
            for f in files:
                if f.lower().endswith(IMG_EXT):
                    p = os.path.join(root, f)
                    by_name.setdefault(f, p)
                    by_stem.setdefault(os.path.splitext(f)[0], p)
        _IMAGE_INDEX = (by_name, by_stem)
        log(f"image index: {len(by_name):,} test-side images under {INPUT_ROOT} "
            f"(training folder {TRAIN_ROOT} excluded)")
    return _IMAGE_INDEX


def find_image(xml_path, root_for_search=None):
    """Locate a page image. Try the XML's own folder first, then the index."""
    try:
        fn = ET.parse(xml_path).getroot().find(".//{*}fileName")
        name = fn.text.strip() if fn is not None and fn.text else None
    except Exception:
        name = None
    d = os.path.dirname(xml_path)
    stem = os.path.basename(xml_path).split(".")[0]
    for c in ([os.path.join(d, name)] if name else []) + [os.path.join(d, stem + e) for e in IMG_EXT]:
        if os.path.exists(c):
            return c
    if root_for_search is None:
        return None
    by_name, by_stem = image_index()
    if name and name in by_name:
        return by_name[name]
    if name and os.path.splitext(name)[0] in by_stem:
        return by_stem[os.path.splitext(name)[0]]
    return by_stem.get(stem)


def text_lines(xml_path):
    out = []
    for tl in ET.parse(xml_path).getroot().findall(".//{*}TextLine"):
        s = tl.find(".//{*}String")
        if not tl.get("ID") or s is None:
            continue
        try:
            x, y = int(float(tl.get("HPOS", 0))), int(float(tl.get("VPOS", 0)))
            w, h = int(float(tl.get("WIDTH", 0))), int(float(tl.get("HEIGHT", 0)))
        except ValueError:
            continue
        out.append(((x, y, x + w, y + h), s.get("CONTENT", ""), w, h))
    return out


def find_hf_dataset():
    """Locate the HF dataset. If several dataset_dict.json files exist (for
    example a small test_output dataset left by RUN_FULL_DATASET = False),
    pick the one with the LARGEST train split and show every candidate, so a
    tiny test dataset can never be silently chosen."""
    if HF_DATASET:
        return HF_DATASET
    hits = sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "dataset_dict.json"), recursive=True))
    if not hits:
        raise SystemExit("\nNo HF dataset found (no dataset_dict.json under /kaggle/input). "
                         "Attach your processed dataset or set HF_DATASET.")
    from datasets import load_from_disk
    sizes = []
    for h in hits:
        p = os.path.dirname(h)
        try:
            n = len(load_from_disk(p)["train"])
        except Exception as e:
            n = -1
            log(f"  could not read {p}: {e}")
        sizes.append((n, p))
        log(f"  candidate dataset: {p}  (train {n:,} lines)")
    n, best = max(sizes)
    if len(hits) > 1:
        log(f"  -> using the largest: {best}")
    return best


_HF = {}


def hf_split(split):
    if split not in _HF:
        from datasets import load_from_disk
        path = find_hf_dataset()
        _HF[split] = load_from_disk(path)[split]
        log(f"HF dataset: {path} | {split} split {len(_HF[split]):,} lines")
    return _HF[split]


def stratified(split, n):
    """Stratified-by-language subsample of one HF split."""
    ds = hf_split(split)
    langs, texts = ds["language"], ds["text"]
    # One generator per split, so the validation sample does not depend on how
    # many training lines were drawn first (it stays fixed across runs).
    rng = random.Random(f"{SEED}-{split}")
    by = defaultdict(list)
    for i, lg in enumerate(langs):
        by[lg].append(i)
    total = len(langs)
    keep = []
    for lg in sorted(by):
        idx = by[lg]
        rng.shuffle(idx)
        keep += idx if (n is None or n >= total) else idx[: max(1, round(n * len(idx) / total))]
    rng.shuffle(keep)
    return [{"hf": i, "split": split, "text": texts[i], "lang": langs[i]} for i in keep]


def load_train():
    """Stratified subsample of the HF train split, preprocessed exactly as the
    paper's systems saw it."""
    recs = stratified("train", N_TRAIN)
    log(f"train: kept {len(recs):,} ({dict(Counter(r['lang'] for r in recs))})")
    return recs


def load_val():
    """Stratified subsample of the HF validation split. The notebook split by
    whole manuscripts, so this measures generalisation to unseen hands. Used
    only to pick each variant's best epoch, never for training or scoring."""
    recs = stratified("validation", N_VAL)
    log(f"val:   kept {len(recs):,} ({dict(Counter(r['lang'] for r in recs))})")
    return recs


def load_test():
    recs = []
    for task in ("task_1", "task_2", "task_3"):
        for x in sorted(glob.glob(os.path.join(ASSETS, "test_xml", task, "*", "*.mufichecker.xml"))):
            lang = os.path.basename(os.path.dirname(x))
            img = find_image(x, TEST_IMAGES)
            if img is None:
                log(f"  WARNING no image for {x}")
                continue
            for box, text, w, h in text_lines(x):
                recs.append({"img": img, "geom": (box[0], box[1], w, h),
                             "text": text, "lang": lang, "task": task})
    log(f"test: {len(recs):,} lines {dict(Counter(r['task'] for r in recs))}")
    if not recs:
        by_name, _ = image_index()
        sample = list(by_name)[:5]
        raise SystemExit(
            "\nNO TEST IMAGES FOUND.\n"
            f"  Indexed {len(by_name):,} images under {INPUT_ROOT}; first few: {sample}\n"
            "  The test XML expects page images such as 'KNM-II-F-8-Pinvicka-11r.jpg'.\n"
            "  Check that the TEST image dataset is actually attached to this notebook.")
    if SMOKE_TEST:
        recs = [r for t in ("task_1", "task_2", "task_3")
                for r in [q for q in recs if q["task"] == t][:40]]
    return recs


# ==========================================================================
# 3  ENCODE ONCE
# ==========================================================================

def preflight(processor, encoder, sets):
    """Check disk for ALL caches before encoding anything, so a shortfall is
    caught in seconds rather than after the ~12 GB training cache is built."""
    import shutil
    from PIL import Image
    with torch.no_grad():
        dummy = processor(images=Image.new("RGB", (64, 64), "white"),
                          return_tensors="pt").pixel_values.to(DEV)
        T, Hd = pool(encoder(pixel_values=dummy).last_hidden_state).shape[1:]
    os.makedirs(CACHE, exist_ok=True)
    need = 0.0
    for name, recs in sets:
        meta = os.path.join(CACHE, f"{name}.f16.json")
        reusable = False
        if os.path.exists(meta):
            m = json.load(open(meta))
            reusable = bool(m.get("done")) and m.get("shape") == [len(recs), T, Hd]
        gb = len(recs) * T * Hd * 2 / 1e9
        log(f"preflight: {name:5s} {len(recs):>7,} lines -> {gb:5.1f} GB"
            f"{'  (reusing existing cache)' if reusable else ''}")
        need += 0 if reusable else gb
    free = shutil.disk_usage(CACHE).free / 1e9
    log(f"preflight: need {need:.1f} GB, {free:.1f} GB free on {CACHE}")
    if need > 0.9 * free:
        raise SystemExit(f"\nNot enough disk: need {need:.1f} GB of {free:.1f} GB free. "
                         "Lower N_TRAIN and rerun. Nothing has been encoded yet.")


def encode_all(name, recs, processor, encoder):
    """Encode every line image once into an fp16 memmap. Resumable."""
    from PIL import Image
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}.f16")
    meta_path = path + ".json"

    with torch.no_grad():
        dummy = processor(images=Image.new("RGB", (64, 64), "white"),
                          return_tensors="pt").pixel_values.to(DEV)
        T, Hd = pool(encoder(pixel_values=dummy).last_hidden_state).shape[1:]
    shape = (len(recs), T, Hd)
    gb = np.prod(shape) * 2 / 1e9
    log(f"{name}: cache {shape} = {gb:.1f} GB")
    import shutil
    os.makedirs(CACHE, exist_ok=True)
    free = shutil.disk_usage(CACHE).free / 1e9

    # Fingerprint the exact records (HF row index for training, page and line
    # geometry for test) plus the encoding settings. A cache is reused ONLY if
    # it was built from this same list; otherwise a smoke-test cache could be
    # read as the full run's, or features silently paired with the wrong lines.
    import hashlib
    fp = hashlib.sha1(json.dumps(
        [["hf", r["split"], r["hf"]] if "hf" in r else [r["img"], list(r["geom"])] for r in recs]
        + [list(BAND_ROWS), ENCODER_ID, list(shape)]
    ).encode()).hexdigest()
    if os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta.get("done") and meta.get("fingerprint") == fp:
            log(f"{name}: cache matches this run exactly, reusing")
            return np.memmap(path, dtype=np.float16, mode="r", shape=shape)
        log(f"{name}: existing cache was built from different data, rebuilding")
        for p in (path, meta_path):
            if os.path.exists(p):
                os.remove(p)

    if gb > 0.9 * free:
        raise SystemExit(f"\n{name}: cache needs {gb:.1f} GB but only {free:.1f} GB is free "
                         f"on {CACHE}. Lower N_TRAIN and rerun.")
    mm = np.memmap(path, dtype=np.float16, mode="w+", shape=shape)
    # HF records read sequentially from Arrow; test records sorted by page so
    # each page scan is opened once.
    # HF records are written in cache order, so the large cache file is filled
    # sequentially rather than at scattered offsets. Test records stay sorted by
    # page so each page scan is opened only once.
    if "hf" in recs[0]:
        order = list(range(len(recs)))
    else:
        order = sorted(range(len(recs)), key=lambda i: recs[i]["img"])
    enc_t0 = last_t = time.time()
    last_done = 0
    page_path, page = None, None
    for s in range(0, len(order), ENC_BATCH):
        idx = order[s : s + ENC_BATCH]
        crops = []
        for i in idx:
            r = recs[i]
            if "hf" in r:
                crops.append(hf_split(r["split"])[r["hf"]]["image"].convert("RGB"))
            else:
                if r["img"] != page_path:
                    page_path, page = r["img"], Image.open(r["img"]).convert("RGB")
                crops.append(process_line_image(page, *r["geom"]))
        pix = processor(images=crops, return_tensors="pt").pixel_values.to(DEV)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            feats = pool(encoder(pixel_values=pix).last_hidden_state)
        mm[idx] = feats.float().cpu().numpy().astype(np.float16)
        b = s // ENC_BATCH
        if b % 50 == 0 or b == 30:
            done, now = s + len(idx), time.time()
            # Judge by the RECENT rate, not the average: a cache that outgrows RAM
            # can slow down sharply partway through, and an average hides that.
            recent = (done - last_done) / max(now - last_t, 1e-6) if b else done / max(now - enc_t0, 1e-6)
            last_done, last_t = done, now
            proj_h = (now - enc_t0) / 3600 + (len(recs) - done) / max(recent, 1e-6) / 3600
            log(f"  {name}: encoded {done:,}/{len(recs):,}  "
                f"[{recent:.1f} lines/s now, this cache ~{proj_h:.1f} h total, elapsed {elapsed_h():.2f} h]")
            progress(f"encode:{name}", done=done, total=len(recs),
                     lines_per_s=round(recent, 2), projected_h=round(proj_h, 2))
            if b >= 30 and proj_h > ENCODE_BUDGET_H:
                raise SystemExit(
                    f"\n{name}: encoding has slowed to {recent:.1f} lines/s, so this cache would "
                    f"take ~{proj_h:.1f} h, over the {ENCODE_BUDGET_H} h budget. Stopping now "
                    "rather than running into Kaggle's 12 h limit. Send the log.")
    mm.flush()
    json.dump({"done": True, "shape": list(shape), "fingerprint": fp}, open(meta_path, "w"))
    return np.memmap(path, dtype=np.float16, mode="r", shape=shape)


def pool(h):
    """Keep CLS plus patch rows BAND_ROWS. Identical for every variant.

    The HF preprocessing centres each line on a white 384x384 canvas, so the
    text occupies the central patch rows (rows 10-13 for a typical line, and
    within rows 6-17 for any line with aspect ratio of 2 or more) while the
    outer rows are padding. Keeping the central band preserves the text at
    full horizontal AND vertical resolution, unlike pooling, which would
    average a 4-row text band down to 2 rows.
    """
    cls, p = h[:, :1], h[:, 1:]
    g = int(round(p.shape[1] ** 0.5))
    if g * g != p.shape[1]:
        return h
    r0, r1 = BAND_ROWS
    p = p.reshape(h.shape[0], g, g, -1)[:, r0:r1].reshape(h.shape[0], -1, h.shape[-1])
    return torch.cat([cls, p], 1)


# ==========================================================================
# 4  VOCABULARIES
# ==========================================================================

def build_vocabs(train_texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    corpus = Tokenizer.from_file(os.path.join(ASSETS, "corpus_bpe", "tokenizer.json"))
    V = json.load(open(os.path.join(ASSETS, "tridis_HTR", "vocab.json")))
    merges = [tuple(l.split()) for l in
              open(os.path.join(ASSETS, "tridis_HTR", "merges.txt"), encoding="utf-8").read().splitlines()
              if l and not l.startswith("#version")]
    general = Tokenizer(models.BPE(vocab=V, merges=merges))
    general.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    general.decoder = decoders.ByteLevel()

    chars = sorted({c for t in train_texts for c in nfd(t)})
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}

    def hf(tok):
        return (lambda s: [t + OFFSET for t in tok.encode(nfd(s), add_special_tokens=False).ids],
                lambda ids: tok.decode([i - OFFSET for i in ids if i >= OFFSET]),
                tok.get_vocab_size() + OFFSET)

    return {
        "corpus_bpe": hf(corpus),
        "general":    hf(general),
        "character": (lambda s: [stoi[c] + OFFSET for c in nfd(s) if c in stoi],
                      lambda ids: "".join(itos.get(i - OFFSET, "") for i in ids if i >= OFFSET),
                      len(stoi) + OFFSET),
    }


# ==========================================================================
# 5  DECODER
# ==========================================================================

class Decoder(nn.Module):
    def __init__(self, vocab, enc_dim):
        super().__init__()
        torch.manual_seed(SEED)                       # same init for shared parts
        self.mem = nn.Linear(enc_dim, D_MODEL)
        self.pos = nn.Parameter(torch.randn(1, MAX_TOK + 2, D_MODEL) * 0.02)
        layer = nn.TransformerDecoderLayer(D_MODEL, N_HEADS, D_MODEL * 4, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, N_LAYERS)
        self.norm = nn.LayerNorm(D_MODEL)
        self.emb = nn.Embedding(vocab, D_MODEL, padding_idx=PAD)
        # Tied input/output matrix. Default N(0,1) init makes output logits
        # ~sqrt(D) = 22 wide, which overflowed fp16 and collapsed the smoke
        # test. D^-0.5 gives unit-scale logits; sqrt(D) restores the input side.
        nn.init.normal_(self.emb.weight, mean=0.0, std=D_MODEL ** -0.5)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()
        self.scale = D_MODEL ** 0.5
        self.out = nn.Linear(D_MODEL, vocab, bias=False)
        self.out.weight = self.emb.weight             # tied: halves the capacity gap

    @staticmethod
    def causal(n, device):
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), 1)

    def forward(self, mem, ids):
        m = self.mem(mem)
        x = self.emb(ids) * self.scale + self.pos[:, : ids.size(1)]
        mask = self.causal(ids.size(1), ids.device)
        return self.out(self.norm(self.dec(x, m, tgt_mask=mask,
                                           tgt_key_padding_mask=ids.eq(PAD))))

    @torch.no_grad()
    def greedy(self, mem, max_len):
        m = self.mem(mem)
        ids = torch.full((mem.size(0), 1), BOS, dtype=torch.long, device=mem.device)
        done = torch.zeros(mem.size(0), dtype=torch.bool, device=mem.device)
        for _ in range(max_len):
            x = self.emb(ids) * self.scale + self.pos[:, : ids.size(1)]
            mask = self.causal(ids.size(1), ids.device)
            nxt = self.out(self.norm(self.dec(x, m, tgt_mask=mask)))[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ids = torch.cat([ids, nxt[:, None]], 1)
            done |= nxt.eq(EOS)
            if done.all():
                break
        return ids[:, 1:].tolist()


class Cached(Dataset):
    def __init__(self, mm, targets):
        self.mm, self.t = mm, targets

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return torch.from_numpy(np.asarray(self.mm[i], dtype=np.float32)), torch.tensor(self.t[i])


class BlockShuffle:
    """Each epoch: shuffle the order of blocks of BLOCK consecutive rows, and the
    rows within each block. The rows were already randomly ordered when sampled,
    so this is statistically equivalent to a full shuffle, but it reads the
    on-disk cache in large contiguous runs instead of single scattered rows.
    That matters once the cache (71.5 GB) no longer fits in RAM."""

    def __init__(self, n, block, seed):
        self.n, self.block, self.rng = n, block, random.Random(seed)

    def __len__(self):
        return self.n

    def __iter__(self):
        blocks = [list(range(i, min(i + self.block, self.n))) for i in range(0, self.n, self.block)]
        self.rng.shuffle(blocks)
        for b in blocks:
            self.rng.shuffle(b)
            yield from b


def collate(b):
    feats = torch.stack([x[0] for x in b])
    L = max(len(x[1]) for x in b)
    ids = torch.full((len(b), L), PAD, dtype=torch.long)
    for i, (_, t) in enumerate(b):
        ids[i, : len(t)] = t
    return feats, ids


@torch.no_grad()
def val_loss(model, mm, targets, vsize):
    """Teacher-forced cross-entropy on held-out manuscripts, no label smoothing.
    Comparable across epochs of ONE variant only: tokens differ in size across
    vocabularies, so per-token loss is not comparable between variants."""
    model.eval()
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    dl = DataLoader(Cached(mm, targets), batch_size=BATCH, shuffle=False,
                    collate_fn=collate, num_workers=WORKERS)
    tot = n = 0
    for feats, ids in dl:
        feats, ids = feats.to(DEV), ids.to(DEV)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            logits = model(feats, ids[:, :-1])
        tgt = ids[:, 1:]
        tot += lossf(logits.float().reshape(-1, vsize), tgt.reshape(-1)).item()
        n += tgt.ne(PAD).sum().item()
    model.train()
    return tot / max(n, 1)


def train_variant(name, enc, vsize, train_mm, train_texts, val_mm, val_texts, enc_dim):
    targets = [[BOS] + enc(t)[:MAX_TOK] + [EOS] for t in train_texts]
    vtargets = [[BOS] + enc(t)[:MAX_TOK] + [EOS] for t in val_texts]
    trunc = sum(1 for t in train_texts if len(enc(t)) > MAX_TOK)
    model = Decoder(vsize, enc_dim).to(DEV)
    n_out = vsize * D_MODEL
    n_all = sum(p.numel() for p in model.parameters())
    log(f"\n=== {name}: vocab {vsize:,} | params {n_all/1e6:.1f}M "
        f"(output layer {n_out/1e6:.1f}M) | {trunc} targets truncated ===")

    dl = DataLoader(Cached(train_mm, targets), batch_size=BATCH,
                    sampler=BlockShuffle(len(targets), BLOCK, SEED),
                    collate_fn=collate, num_workers=WORKERS, drop_last=True,
                    persistent_workers=WORKERS > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    from transformers import get_cosine_schedule_with_warmup
    total_steps = max(1, EPOCHS * len(dl))
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP * total_steps), total_steps)
    lossf = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=LABEL_SMOOTHING)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")

    best, best_ep, best_state, curve = float("inf"), 0, None, []
    stopped_early, ep_secs = False, None
    model.train()
    for ep in range(EPOCHS):
        # Emergency stop: if another epoch plus the remaining decoding would run
        # past TIME_LIMIT_H, stop here and keep the best epoch so far. Normally
        # never fires; if it does, results say so.
        if ep_secs and time.time() + ep_secs + DECODE_RESERVE_S > DEADLINE:
            log(f"  !! {name}: stopping after epoch {ep} of {EPOCHS} to stay within "
                f"the {TIME_LIMIT_H} h limit")
            stopped_early = True
            break
        ep_t0 = time.time()
        tot = n = 0
        cut = False
        for step, (feats, ids) in enumerate(dl):
            if step % 50 == 0 and time.time() + DECODE_RESERVE_S > DEADLINE:
                log(f"  !! {name}: out of time mid-epoch {ep+1} at step {step}; "
                    "stopping training and keeping the best state so far")
                stopped_early = cut = True
                break
            if ep == 0 and step == 200:
                per = (time.time() - ep_t0) / 200
                proj = per * len(dl) * EPOCHS / 3600
                log(f"  {name}: {per:.3f} s/step -> ~{per*len(dl)/60:.0f} min per epoch, "
                    f"~{proj:.1f} h for {EPOCHS} epochs (elapsed {elapsed_h():.2f} h)")
                progress(f"train:{name}", s_per_step=round(per, 4), projected_train_h=round(proj, 2))
            feats, ids = feats.to(DEV), ids.to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                logits = model(feats, ids[:, :-1])
                loss = lossf(logits.reshape(-1, vsize), ids[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
        if cut and n < 50:
            break                          # too little of this epoch to evaluate
        avg = tot / max(n, 1)
        vl = val_loss(model, val_mm, vtargets, vsize)
        ep_secs = time.time() - ep_t0
        curve.append({"epoch": ep + 1, "train": avg, "val": vl})
        mark = ""
        if vl < best:
            best, best_ep, mark = vl, ep + 1, "  <- best so far"
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log(f"  {name} epoch {ep+1}/{EPOCHS}  train {avg:.4f}  val {vl:.4f}"
            f"  (random-guess {np.log(vsize):.2f})  [{ep_secs/60:.1f} min]{mark}")
        progress(f"train:{name}", epoch=ep + 1, train=round(avg, 4), val=round(vl, 4))
        if cut:
            break
        if ep == 0 and avg > 3 * np.log(vsize):
            raise SystemExit(f"\n{name}: epoch-1 loss {avg:.1f} is far above ln(V)={np.log(vsize):.2f}. "
                             "Training is unstable; stopping before wasting the session.")
    if best_state is None:                 # stopped before any full epoch finished
        log(f"  !! {name}: no completed epoch; using the current weights")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log(f"  {name}: using epoch {best_ep} (lowest validation loss {best:.4f})")
    if best_ep == EPOCHS and EPOCHS > 1:
        log(f"  {name}: NOTE best epoch is the last one, so this variant may still be"
            " improving. Consider more EPOCHS.")
    torch.save(model.state_dict(), os.path.join(OUT, f"decoder_{name}.pt"))
    return model, best_ep, curve, stopped_early


def predict(model, dec, test_mm, max_len, name=""):
    """Greedy decoding with progress, and a hard stop near the 12 h limit. If it
    has to stop, the remaining lines are left blank and the run is flagged as
    incomplete, so results are still written instead of lost."""
    model.eval()
    preds, t0, N = [], time.time(), test_mm.shape[0]
    for s in range(0, N, 64):
        if time.time() > HARD_DEADLINE:
            log(f"  !! {name}: decoding stopped at {s:,}/{N:,} lines to beat the time limit")
            preds += [""] * (N - len(preds))
            return preds, False
        f = torch.from_numpy(np.asarray(test_mm[s : s + 64], dtype=np.float32)).to(DEV)
        for ids in model.greedy(f, max_len):
            ids = ids[: ids.index(EOS)] if EOS in ids else ids
            preds.append(dec(ids))
        if (s // 64) % 20 == 0:
            rate = len(preds) / max(time.time() - t0, 1e-6)
            log(f"  {name}: decoded {len(preds):,}/{N:,} [{rate:.1f} lines/s, "
                f"~{(N-len(preds))/rate/60:.0f} min left, elapsed {elapsed_h():.2f} h]")
            progress(f"decode:{name}", done=len(preds), total=N)
    return preds, True


# ==========================================================================
# 6  SCORE
# ==========================================================================

def score(test, preds):
    out = {}
    for task, label in [("task_1", "in-family"), ("task_2", "zero-shot"), ("task_3", "cross-family")]:
        idx = [i for i, r in enumerate(test) if r["task"] == task]
        if not idx:
            continue
        refs = [test[i]["text"] for i in idx]
        langs = [test[i]["lang"] for i in idx]
        comp = {n: [p[i] for i in idx] for n, p in preds.items()}
        single = {n: H.macro_cer(refs, h, langs) for n, h in comp.items()}
        best = min(single.values())
        orc, picks = H.oracle(refs, comp)
        o = H.macro_cer(refs, orc, langs)
        joint = sum(1 for k in range(len(refs))
                    if all(nfd(comp[n][k]) != nfd(refs[k]) for n in comp)) / len(refs)
        # Output health. An empty prediction scores exactly 100% CER, which beats
        # a looping one, so a variant that has collapsed to emitting nothing can
        # win oracle selections without reading anything. These make that visible.
        ref_len = sum(len(nfd(r)) for r in refs)
        health = {n: {"empty_rate": sum(1 for h in comp[n] if not h.strip()) / len(refs),
                      "len_ratio": sum(len(nfd(h)) for h in comp[n]) / max(ref_len, 1)}
                  for n in comp}
        out[label] = {"n": len(refs), "standalone_cer": single, "oracle_cer": o,
                      "headroom": (best - o) / best if best else 0.0,
                      "joint_error": joint,
                      "oracle_picks": {n: picks[n] / len(refs) for n in comp},
                      "output_health": health}
    return out


# ==========================================================================
# MAIN
# ==========================================================================

def main():
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    os.makedirs(OUT, exist_ok=True)
    log(f"device {DEV}, smoke_test={SMOKE_TEST}")

    train, val, test = load_train(), load_val(), load_test()

    log("loading frozen encoder ...")
    processor = TrOCRProcessor.from_pretrained(ENCODER_ID)
    encoder = VisionEncoderDecoderModel.from_pretrained(ENCODER_ID).encoder.to(DEV).eval()
    for p in encoder.parameters():
        p.requires_grad = False

    preflight(processor, encoder, [("train", train), ("val", val), ("test", test)])
    train_mm = encode_all("train", train, processor, encoder)
    val_mm = encode_all("val", val, processor, encoder)
    test_mm = encode_all("test", test, processor, encoder)
    enc_dim = train_mm.shape[-1]
    del encoder; torch.cuda.empty_cache()

    vocabs = build_vocabs([r["text"] for r in train])
    # The character vocabulary is closed (built from training text), so test
    # characters it never saw are unrepresentable. The two byte-level BPE
    # vocabularies can represent any character. Measure the gap per regime.
    enc_c = vocabs["character"][0]
    unrep = {}
    for task, label in [("task_1", "in-family"), ("task_2", "zero-shot"), ("task_3", "cross-family")]:
        tt = [r["text"] for r in test if r["task"] == task]
        if tt:
            tot = sum(len(nfd(t)) for t in tt)
            unrep[label] = 1 - sum(len(enc_c(t)) for t in tt) / max(tot, 1)
            log(f"character vocab cannot represent {unrep[label]*100:.2f}% of {label} test characters")
    preds, selection = {}, {}
    if VARIANTS:
        vocabs = {n: v for n, v in vocabs.items() if n in VARIANTS}
        log(f"training only {list(vocabs)} (VARIANTS is set)")
    for name, (enc, dec, vsize) in vocabs.items():
        model, best_ep, curve, stopped = train_variant(
            name, enc, vsize, train_mm, [r["text"] for r in train],
            val_mm, [r["text"] for r in val], enc_dim)
        selection[name] = {"best_epoch": best_ep, "curve": curve, "stopped_early": stopped}
        # Cap generation relative to the longest training line IN THIS VOCABULARY.
        # A flat token cap is unfair: 192 general-BPE tokens is ~9x more text
        # than 192 characters, so a looping model would accrue far more errors.
        # Percentile, not max: across 120k lines one extreme outlier would push
        # every variant to the 192-token ceiling, which is the unfair flat cap.
        lens = np.array([len(enc(r["text"])) for r in train])
        cap = min(MAX_TOK, int(1.3 * np.percentile(lens, CAP_PCTL)) + 2)
        log(f"  {name}: decoding cap {cap} tokens")
        preds[name], complete = predict(model, dec, test_mm, cap, name)
        selection[name]["decoding_complete"] = complete
        json.dump({f"{r['task']}|{i}": p for i, (r, p) in enumerate(zip(test, preds[name]))},
                  open(os.path.join(OUT, f"preds_{name}.json"), "w"), ensure_ascii=False)
        del model; torch.cuda.empty_cache()

    res = score(test, preds)
    res["_selection"] = selection
    res["_char_unrepresentable"] = unrep
    res["_runtime_h"] = round((time.time() - T0) / 3600, 2)
    res["_config"] = {"n_train": len(train), "n_val": len(val), "epochs": EPOCHS,
                      "block": BLOCK, "cap_percentile": CAP_PCTL, "d_model": D_MODEL,
                      "layers": N_LAYERS, "heads": N_HEADS, "batch": BATCH, "lr": LR, "warmup": WARMUP, "label_smoothing": LABEL_SMOOTHING, "variants": list(vocabs), "band_rows": list(BAND_ROWS), "seed": SEED, "smoke": SMOKE_TEST,
                      "vocab_sizes": {n: v[2] for n, v in vocabs.items()}}
    json.dump(res, open(os.path.join(OUT, "ablation_results.json"), "w"), indent=2)

    log("\n================ RESULTS ================")
    for label, r in res.items():
        if label.startswith("_"):
            continue
        cer = "  ".join(f"{n} {v*100:.2f}%" for n, v in r["standalone_cer"].items())
        log(f"{label:13s} {cer}")
        log(f"{'':13s} oracle {r['oracle_cer']*100:.2f}%  headroom {r['headroom']*100:.1f}%  "
            f"joint error {r['joint_error']*100:.1f}%")
        hl = "  ".join(f"{n}: {v['empty_rate']*100:.0f}% empty, length x{v['len_ratio']:.2f}"
                       for n, v in r["output_health"].items())
        log(f"{'':13s} {hl}")
    if any(v["stopped_early"] for v in selection.values()):
        log("\n!! At least one variant stopped early to fit the time limit, so the")
        log("!! variants did not all train for the same number of epochs. Say so.")
    if any(not v.get("decoding_complete", True) for v in selection.values()):
        log("!! Decoding did not finish for every variant; scores cover blank lines. Do not report.")
    progress("done", runtime_h=res["_runtime_h"])
    log(f"total runtime {res['_runtime_h']} h")
    h = res.get("in-family", {}).get("headroom", 0)
    if len(vocabs) == 1:
        log("\nSingle-variant diagnostic: headroom is not meaningful. Compare this")
        log("variant's in-family CER with the paper's AR-CORPUS at 10.18%.")
    elif h < 0.10:
        log("\n!! In-family headroom below 10%. The variants are too similar or too")
        log("!! weak to separate. Treat this run as uninformative; do not report it.")
    log(f"\nwrote {OUT}/ablation_results.json and preds_*.json")


if __name__ == "__main__":
    main()
