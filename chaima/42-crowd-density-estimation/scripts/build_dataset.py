"""Build the dataset v6 + exploration figures and tables (exported as is from the Kaggle notebook).

Runs on KAGGLE only (paths /kaggle/...), with GPU not needed and Internet ON.
It builds /kaggle/working/dataset_final (images/, labels/ for train, val, test) and the
report figures/tables. Source code = cells 1.1 to 1.10 of FULL_PIPELINE_person_detection.ipynb,
unchanged. Next step to clean it: move the paths and settings (TRAIN_MAX, scene cap, ...) to a YAML file.
"""

# ====================================================================================================
# notebook cell 2
# ====================================================================================================
"""
VERSION 7 - ONE notebook: explore the raw data -> clean -> build ONE final dataset -> explore the final dataset.
val and test are FROZEN (same images as person-detection-final). Train is bigger, crowded images are never cut,
more empty images (train only). Figures for the report go to /kaggle/working/report/figs, tables to report/tables.
Run it with Save Version -> Save & Run All (Commit). Then Output -> New Dataset (name: person-detection-v6).
"""
import os, glob, shutil, re, hashlib, yaml
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps
from tqdm import tqdm
from sklearn.cluster import KMeans, AgglomerativeClustering

# ----------------------------------------------------------------- settings
W = os.environ.get("WORK", "/kaggle/working")
SRC_A = os.environ.get("SRC_A", "/kaggle/input/datasets/shaimajebali/dataset-people-people-camera-detection/train")  # CCTV dataset
SRC_B = os.environ.get("SRC_B", "/kaggle/input/datasets/luiscrmartins/surveillance-images-for-person-detection/person-3/train")  # base dataset
VT_TARGET = int(os.environ.get("VT_TARGET", 800))      # wanted size of validation and of test
BG_TARGET = int(os.environ.get("BG_TARGET", 800))      # wanted number of background images
BG_LOOSE_T = int(os.environ.get("BG_LOOSE_T", 0))      # dedupe distance for the EXTRA train-only empty images (0 = only exact copies removed)
N_CLUSTERS = int(os.environ.get("N_CLUSTERS", 150))    # visual scenes
N_GROUPS = int(os.environ.get("N_GROUPS", 60))         # scene groups used for the split
MIN_GROUPS = int(os.environ.get("MIN_GROUPS", 8))      # val and test must each contain at least this many scene groups
BG_VT = int(os.environ.get("BG_VT", 40))               # empty images wanted in val and in test (each)
TRAIN_MIN = int(os.environ.get("TRAIN_MIN", 4000))
TRAIN_MAX = int(os.environ.get("TRAIN_MAX", 7500))      # train is cut down to this size (tilted images first); empty images are never cut
# extra sources: the Kaggle dataset names (folder name under /kaggle/input). EDIT THIS LIST.
EXTRA_SLUGS = [x for x in os.environ.get("EXTRA_SLUGS", "cctv-person-2,cameras-t4cww").split(",") if x]
EXTRA_ROOTS = dict(kv.split("=", 1) for kv in os.environ.get("EXTRA_ROOTS", "").split(";") if kv)   # optional: slug=path overrides
CAP = int(os.environ.get("CAP", 120))                  # max images per scene
LEAK = 3.5                                             # train images closer than this to a val/test image are removed from train
STAGE_A = int(VT_TARGET * 1.25)                        # candidates taken before the random trim to VT_TARGET
assert os.path.exists(SRC_A) and os.path.exists(SRC_B), "attach both datasets first"
CROWD_N = 6                                            # an image with >= 6 people is "crowded"
CAP_CROWD = int(os.environ.get("CAP_CROWD", 400))      # crowded images: practically no cap per scene
# ---- v6: val and test are FROZEN. They come from the previous dataset (person-detection-final), so every new result stays comparable with the baseline.
_csv = glob.glob("/kaggle/input/**/dataset_split.csv", recursive=True)
assert _csv, "attach the dataset 'person-detection-final' (it contains dataset_split.csv): val and test must stay identical"
_old = pd.read_csv(sorted(_csv, key=len)[0])
_old = _old[_old.split.isin(["val", "test"])]
FROZEN_SPLIT = dict(zip(_old.name, _old.split)); FROZEN_GRP = dict(zip(_old.name, _old.grp))
print("frozen from", sorted(_csv, key=len)[0], "->", _old.split.value_counts().to_dict())
def crowd_hist(d, title):                              # how many images per crowd size
    d = d[~d.src.str.contains("background")]
    b = pd.cut(d.n, [0, 2, 5, 10, 10**6], labels=["1-2", "3-5", "6-10", "11+"])
    print(f"{title}: {len(d)} images with people | " + " | ".join(f"{k}: {v}" for k, v in b.value_counts().sort_index().items()))

def find_root(slug):
    if slug in EXTRA_ROOTS: return EXTRA_ROOTS[slug]
    ys = glob.glob(f"/kaggle/input/**/{slug}/**/data.yaml", recursive=True)
    assert ys, f"no data.yaml found for '{slug}' under /kaggle/input - attach it / check the name in EXTRA_SLUGS"
    return os.path.dirname(sorted(ys, key=len)[0])
def person_ids(root, slug):                      # which class id means "person" in this dataset?
    y = yaml.safe_load(open(f"{root}/data.yaml")); names = y.get("names")
    items = names.items() if isinstance(names, dict) else enumerate(names or [])
    ids = {int(i) for i, n in items if str(n).strip().lower() in ("person", "people", "pedestrian", "human")}
    if not ids and y.get("nc") == 1: ids = {0}
    assert ids, f"'{slug}': cannot tell which class is person. names = {names}. Skip this dataset or set its id by hand."
    return ids
EXTRA_INFO = {}
for slug in EXTRA_SLUGS:
    r_ = find_root(slug); EXTRA_INFO[slug] = (r_, person_ids(r_, slug))
    print(f"extra source {slug}: root={r_} | person class ids={EXTRA_INFO[slug][1]}")

# ================= 0. copy inputs to local disk (32 threads: network reads are slow one by one) =================
def copy_one(job):
    s, d = job
    if os.path.exists(d): return
    os.makedirs(os.path.dirname(d), exist_ok=True)
    shutil.copyfile(s, d)

for key, src in (("A", SRC_A), ("B", SRC_B)):
    dst = f"{W}/src_{key}"
    files = glob.glob(f"{src}/images/*") + glob.glob(f"{src}/labels/*")
    with ThreadPoolExecutor(32) as ex:
        list(tqdm(ex.map(copy_one, [(f, f.replace(src, dst)) for f in files]),
                  total=len(files), desc=f"copy {key}"))
A, B = f"{W}/src_A", f"{W}/src_B"

# ================= helpers =================
def lab(ip): return ip.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
def boxes_of(ip):
    lp = lab(ip)
    if not os.path.exists(lp): return []
    return [l.split() for l in open(lp).read().splitlines() if l.strip()]
def dhash(im):
    a = np.asarray(im.convert("L").resize((9, 8)), dtype=np.int16)
    return int(np.packbits((a[:, 1:] > a[:, :-1]).flatten()).view(">u8")[0])
def dist(a, arr):
    return np.unpackbits((arr ^ a).view(np.uint8)).reshape(-1, 64).sum(1)
def fingerprints(paths, desc):
    h, hf = [], []
    for p in tqdm(paths, desc=desc):
        im = Image.open(p); im.draft("L", (128, 128))
        h.append(dhash(im)); hf.append(dhash(ImageOps.mirror(im)))
    return np.array(h, dtype=np.uint64), np.array(hf, dtype=np.uint64)
def dedupe(order, h, hf, T=2):
    oh, ohf = h[order], hf[order]
    gone = np.zeros(len(order), bool); kept = []
    for k in range(len(order)):
        if gone[k]: continue
        kept.append(order[k])
        d = np.minimum(dist(oh[k], oh[k+1:]), dist(oh[k], ohf[k+1:]))
        gone[k+1:][d <= T] = True
    return kept
def tilt(ip):
    g = cv2.resize(cv2.imread(ip, cv2.IMREAD_GRAYSCALE), (128, 128))
    dark = g < 10; legs = []
    for row in (dark[0], dark[-1]):
        for r in (row, row[::-1]):
            n = 0
            while n < 128 and r[n]: n += 1
            legs.append(n)
    return max(legs) / 128
def feat(p):
    im = Image.open(p); im.draft("RGB", (64, 64))
    return np.asarray(im.convert("RGB").resize((16, 16)), dtype=np.float32).ravel() / 255
def not_rotated(p):
    im = Image.open(p); im.draft("L", (128, 128))
    a = np.asarray(im.convert("L").resize((64, 64)))
    return sum(pt.mean() < 8 for pt in (a[:8, :8], a[:8, -8:], a[-8:, :8], a[-8:, -8:])) == 0
def blank(p):                                   # an almost black / uniform frame is not a useful background
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return g.std() < 8


import matplotlib
import matplotlib.pyplot as plt
FIGS = f"{W}/report/figs"; TABS = f"{W}/report/tables"
os.makedirs(FIGS, exist_ok=True); os.makedirs(TABS, exist_ok=True)
BLUE, ORANGE, GREEN, PURPLE, GREY = "#2B6CB0", "#DD6B20", "#38A169", "#805AD5", "#A0AEC0"
SPLITS = ["train", "val", "test"]
KEYLET = {re.sub(r"\W", "", s): chr(67 + i) for i, s in enumerate(EXTRA_SLUGS)}      # extra sources are called C, D, ... in the report
SRC_COL = {"A": BLUE, "B": ORANGE, "C": GREEN, "D": PURPLE}
SRC_NAME = {"A": "A (base)", "B": "B (CCTV)", "C": "C (CCTV 2)", "D": "D (Cameras)"}
def letter(s):                                                # internal source name -> report letter
    if s.startswith("base"): return "A"
    if s.startswith("asher"): return "B"
    m = re.match(r"x_(.+)_(clean|background)$", s)
    return KEYLET.get(m.group(1), "?") if m else "?"
FUNNEL = []                                                   # (source letter, step, images left) -> cleaning table of the report
def fn(L, step, n): FUNNEL.append((L, step, int(n)))
def save(name, dpi=200):
    plt.tight_layout(); plt.savefig(f"{FIGS}/{name}.png", dpi=dpi, bbox_inches="tight"); plt.show(); plt.close("all")
def draw(p, color=(0, 220, 0)):                               # image with its boxes (RGB array)
    im = cv2.imread(p); H_, W_ = im.shape[:2]
    for r in boxes_of(p):
        x, y, w, h = map(float, r[1:5])
        cv2.rectangle(im, (int((x-w/2)*W_), int((y-h/2)*H_)), (int((x+w/2)*W_), int((y+h/2)*H_)), color, max(2, W_ // 320))
    return im[..., ::-1]
def grid(paths, titles, name, ncols=4, cell=(5, 3.4)):
    nr = (len(paths) + ncols - 1) // ncols
    fig, ax = plt.subplots(nr, ncols, figsize=(cell[0]*ncols, cell[1]*nr)); ax = np.atleast_1d(ax).ravel()
    for a in ax: a.axis("off")
    for a, p, t in zip(ax, paths, titles):
        a.imshow(draw(p)); a.set_title(t, fontsize=10)
    save(name, dpi=130)


# ====================================================================================================
# notebook cell 4
# ====================================================================================================
# ================= 2b. extra sources (Roboflow exports): pool all their splits, keep only the person class =================
def short(stem): return stem[:60] + "_" + hashlib.md5(stem.encode()).hexdigest()[:6]   # names stay under the 255-byte limit
def import_extra(slug):
    root, pids = EXTRA_INFO[slug]; key = re.sub(r"\W", "", slug)
    dst = f"{W}/src_{key}"; os.makedirs(f"{dst}/images", exist_ok=True); os.makedirs(f"{dst}/labels", exist_ok=True)
    def one(ip):
        split = ip.split("/")[-3]; stem, ext = os.path.splitext(os.path.basename(ip))
        new = f"{split[:2]}_{short(stem)}"; lp = lab(ip); rows, other = [], 0
        if os.path.exists(lp):
            for l in open(lp).read().splitlines():
                t = l.split()
                if not t: continue
                if len(t) == 5 and int(float(t[0])) in pids: rows.append("0 " + " ".join(t[1:5]))
                else: other += 1                      # another class, or a polygon line
        if other and not rows: return 0                # image has only non-person objects: NOT a background image, skip it
        shutil.copyfile(ip, f"{dst}/images/{new}{ext.lower()}")
        open(f"{dst}/labels/{new}.txt", "w").write("\n".join(rows) + ("\n" if rows else ""))
        return 1
    files = glob.glob(f"{root}/*/images/*.*")
    with ThreadPoolExecutor(32) as ex: ok = sum(tqdm(ex.map(one, files), total=len(files), desc=f"copy {key}"))
    fn(KEYLET[key], "Raw images in the export", len(files)); fn(KEYLET[key], "Skipped (only non-person objects)", len(files) - ok)
    print(f"{slug}: {len(files)} images in the export, {ok} copied, {len(files) - ok} skipped (only non-person objects)")
    return key, dst


EXTRA_DST = {}                                       # import every extra source now, so the raw exploration can see it
for slug in EXTRA_SLUGS:
    EXTRA_DST[slug] = import_extra(slug)


# ====================================================================================================
# notebook cell 6
# ====================================================================================================
try:
    # ================= RAW DATA EXPLORATION (before any cleaning): what we received, and why cleaning is needed =================
    raw_sets = {"A": sorted(glob.glob(f"{B}/images/*.*")), "B": sorted(glob.glob(f"{A}/images/*.*"))}
    for slug_, (key_, dst_) in EXTRA_DST.items(): raw_sets[KEYLET[key_]] = sorted(glob.glob(f"{dst_}/images/*.*"))
    srcs = list(raw_sets)
    def raw_info(p):
        bx = [tuple(map(float, r[1:5])) for r in boxes_of(p) if len(r) >= 5]
        try: w_, h_ = Image.open(p).size
        except Exception: w_, h_ = 0, 0
        return bx, w_, h_
    _rows, _brows = [], []
    for L, paths in raw_sets.items():
        with ThreadPoolExecutor(16) as ex: infos = list(tqdm(ex.map(raw_info, paths), total=len(paths), desc=f"raw {L}"))
        for p, (bx, w_, h_) in zip(paths, infos):
            k_ = len(_rows); _rows.append((L, p, len(bx), w_, h_))
            for (x, y, w, h) in bx: _brows.append((k_, L, x, y, w, h))
    RAW = pd.DataFrame(_rows, columns=["src", "path", "n", "W", "H"]); RB = pd.DataFrame(_brows, columns=["i", "src", "x", "y", "w", "h"])
    RAW["has"] = RAW.n > 0; RAW["res"] = RAW.W.astype(str) + "x" + RAW.H.astype(str); RB["area"] = RB.w * RB.h
    RB["faulty"] = (RB.area > 0.5) | (RB.w < 0.01) | (RB.h < 0.01)
    RAW["faulty"] = RAW.index.map(RB.groupby("i").faulty.any()).fillna(False).astype(bool)
    RAW["closeup"] = RAW.index.map(RB.groupby("i").area.max() > 0.25).fillna(False).astype(bool)

    # ---- table 1: one line per source
    T = []
    for L in srcs:
        g = RAW[RAW.src == L]; b = RB[RB.src == L]; hp = g[g.has]; top = g.res.value_counts()
        T.append(dict(source=SRC_NAME.get(L, L), images=len(g), with_people=int(g.has.sum()), empty=int((~g.has).sum()), annotations=len(b),
                      mean_people=round(hp.n.mean(), 2), median_people=float(hp.n.median()), max_people=int(hp.n.max()),
                      pct_images_6plus=round((hp.n >= 6).mean() * 100, 1), median_box_height_pct=round(b.h.median() * 100, 1),
                      pct_small_boxes=round((b.h < 0.10).mean() * 100, 1), top_resolution=top.index[0], top_res_pct=round(top.iloc[0] / len(g) * 100, 1),
                      pct_images_faulty_box=round(g.faulty.mean() * 100, 1), pct_images_closeup=round(g.closeup.mean() * 100, 1)))
    raw_table = pd.DataFrame(T); raw_table.to_csv(f"{TABS}/raw_sources_table.csv", index=False)
    print(raw_table.T.to_string())

    # ---- figure: images per source
    g = RAW.groupby("src").has.agg(["sum", "size"]); g.columns = ["people", "total"]; g["empty"] = g.total - g.people
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(g)), g.people, color=BLUE, label="with at least one person"); ax.bar(range(len(g)), g.empty, bottom=g.people, color=GREY, label="empty")
    for k, (L, r) in enumerate(g.iterrows()): ax.text(k, r.total * 1.01, f"{int(r.total):,}", ha="center", fontsize=9)
    ax.set_xticks(range(len(g))); ax.set_xticklabels([SRC_NAME.get(L, L) for L in g.index]); ax.set_ylabel("Images")
    ax.set_title("Raw images per source (before cleaning)"); ax.legend(fontsize=8); save("raw_overview")

    # ---- figure: people per image, per source
    cap = 15; fig, ax = plt.subplots(figsize=(9.5, 4.2)); wd = 0.8 / len(srcs)
    for k, L in enumerate(srcs):
        c_, _ = np.histogram(RAW[RAW.src == L].n.clip(upper=cap), bins=np.arange(0, cap + 2) - 0.5)
        ax.bar(np.arange(cap + 1) + (k - (len(srcs) - 1) / 2) * wd, c_ / c_.sum() * 100, wd, color=SRC_COL.get(L, GREY), label=SRC_NAME.get(L, L))
    ax.set_xticks(range(cap + 1)); ax.set_xticklabels([str(i) for i in range(cap)] + [f"{cap}+"])
    ax.set_xlabel("People in the image"); ax.set_ylabel("Share of images (%)"); ax.set_title("Raw data: people per image"); ax.legend(fontsize=8); save("raw_density")

    # ---- figure: box sizes and annotation problems
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].boxplot([RB[RB.src == L].h * 100 for L in srcs], showfliers=False)
    ax[0].set_xticks(range(1, len(srcs) + 1)); ax[0].set_xticklabels([SRC_NAME.get(L, L) for L in srcs], fontsize=8)
    ax[0].set_yscale("log"); ax[0].set_ylabel("Box height (% of image height, log)"); ax[0].set_title("Raw box heights")
    w2 = 0.38
    ax[1].bar(np.arange(len(srcs)) - w2 / 2, [RAW[RAW.src == L].faulty.mean() * 100 for L in srcs], w2, color=ORANGE, label="faulty box (>50% of image, or thinner than 1%)")
    ax[1].bar(np.arange(len(srcs)) + w2 / 2, [RAW[RAW.src == L].closeup.mean() * 100 for L in srcs], w2, color=PURPLE, label="close-up (a box > 25% of the image)")
    ax[1].set_xticks(range(len(srcs))); ax[1].set_xticklabels([SRC_NAME.get(L, L) for L in srcs], fontsize=8)
    ax[1].set_ylabel("Images affected (%)"); ax[1].set_title("Images removed by the box filters"); ax[1].legend(fontsize=7); save("raw_box_problems")

    # ---- figure: resolutions
    ct = pd.crosstab(RAW.res, RAW.src); ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index].head(7).iloc[::-1]
    ct.plot.barh(stacked=True, figsize=(8, 4), color=[SRC_COL.get(L, GREY) for L in ct.columns]); plt.xlabel("Images"); plt.ylabel("")
    plt.title("Raw data: most frequent resolutions"); plt.legend([SRC_NAME.get(L, L) for L in ct.columns], fontsize=8); save("raw_resolutions")

    # ---- figure: image quality (blur, brightness) on a sample of 300 images per source
    rng = np.random.default_rng(0); q = []
    for L in srcs:
        gg = RAW[RAW.src == L]
        for p in rng.choice(gg.path.values, min(300, len(gg)), replace=False):
            im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if im is not None: q.append((L, cv2.Laplacian(im, cv2.CV_64F).var(), im.mean()))
    Q = pd.DataFrame(q, columns=["src", "blur", "bright"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].boxplot([Q[Q.src == L].blur for L in srcs], showfliers=False); ax[0].axhline(100, color="red", ls="--", lw=1, label="blur threshold used (100)")
    ax[0].set_yscale("log"); ax[0].set_xticks(range(1, len(srcs) + 1)); ax[0].set_xticklabels([SRC_NAME.get(L, L) for L in srcs], fontsize=8)
    ax[0].set_ylabel("Sharpness (variance of the Laplacian, log)"); ax[0].set_title("Image sharpness (sample of 300 / source)"); ax[0].legend(fontsize=8)
    ax[1].boxplot([Q[Q.src == L].bright for L in srcs], showfliers=False); ax[1].set_xticks(range(1, len(srcs) + 1)); ax[1].set_xticklabels([SRC_NAME.get(L, L) for L in srcs], fontsize=8)
    ax[1].set_ylabel("Mean grey level (0 = black, 255 = white)"); ax[1].set_title("Image brightness"); save("raw_quality")
    print("share of sampled images below the blur threshold (100):", {SRC_NAME.get(L, L): f"{(Q[Q.src == L].blur < 100).mean():.0%}" for L in srcs})

    # ---- figure: 4 random raw images with people per source
    paths, titles = [], []
    for L in srcs:
        s_ = RAW[(RAW.src == L) & RAW.has].sample(4, random_state=0)
        paths += list(s_.path); titles += [f"{SRC_NAME.get(L, L)} | {n} people" for n in s_.n]
    grid(paths, titles, "raw_examples", ncols=4)

except Exception:
    import traceback; traceback.print_exc()


# ====================================================================================================
# notebook cell 8
# ====================================================================================================
# ================= 1. CCTV dataset (A): images with people, and empty images =================
_Aall = sorted(glob.glob(f"{A}/images/*.jpg")); fn("B", "Raw images", len(_Aall)); fn("B", "Raw images with people", sum(1 for p in _Aall if boxes_of(p)))
cand, cand_empty = [], []
for p in tqdm(sorted(glob.glob(f"{A}/images/*.jpg")), desc="CCTV: rotation filter"):
    if not not_rotated(p): continue
    (cand if boxes_of(p) else cand_empty).append(p)
hA, hfA = fingerprints(cand, "CCTV: fingerprints")
uniqA = dedupe(list(range(len(cand))), hA, hfA)
print("CCTV with people, not rotated:", len(cand), "| unique:", len(uniqA), "   (v5 had 9345 | 6131)")
fn("B", "With people, not rotated", len(cand)); fn("B", "After near-duplicates", len(uniqA))

keepA, reserveA = [], []
for i in tqdm(uniqA, desc="CCTV: box / blur / tilt filters"):
    p = cand[i]
    bx = [tuple(map(float, r[1:5])) for r in boxes_of(p)]
    if any(w*h > 0.5 for _, _, w, h in bx): continue
    if any(w < 0.01 or h < 0.01 for _, _, w, h in bx): continue
    if cv2.Laplacian(cv2.imread(p, cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var() < 100: continue
    if max(w*h for _, _, w, h in bx) > 0.25: continue
    (keepA if tilt(p) < 0.20 else reserveA).append(p)
print("CCTV clean:", len(keepA), "| slightly tilted:", len(reserveA), "   (v5 had 2523 | 2597)")
fn("B", "After box, blur and close-up filters", len(keepA) + len(reserveA)); fn("B", "of which not tilted (clean)", len(keepA))

# empty CCTV images = real background examples (streets, lobbies, plazas with nobody in them)
hE, hfE = fingerprints(cand_empty, "CCTV empty: fingerprints")
uniqE = dedupe(list(range(len(cand_empty))), hE, hfE)
bgA = [cand_empty[i] for i in uniqE
       if tilt(cand_empty[i]) < 0.20 and not blank(cand_empty[i])
       and "cctv-loo" not in os.path.basename(cand_empty[i])]
print("CCTV empty images, not rotated:", len(cand_empty), "| unique:", len(uniqE), "| usable as background:", len(bgA))
fn("B", "Unique empty images kept as background", len(bgA))

# ================= 2. base dataset (B) =================
imgsB = sorted(glob.glob(f"{B}/images/*.jpg"))
nB, maB, slB = [], [], []
for p in tqdm(imgsB, desc="base: boxes"):
    bx = [tuple(map(float, r[1:5])) for r in boxes_of(p)]
    nB.append(len(bx)); maB.append(max([w*h for _, _, w, h in bx], default=0))
    slB.append(any(w < 0.01 or h < 0.01 for _, _, w, h in bx))
hB, hfB = fingerprints(imgsB, "base: fingerprints")
good = [i for i in range(len(imgsB)) if nB[i] > 0 and maB[i] <= 0.5 and not slB[i]]
good.sort(key=lambda i: -nB[i])
base_people = dedupe(good, hB, hfB)
base_empty = dedupe([i for i in range(len(imgsB)) if nB[i] == 0], hB, hfB)
print("base with people:", len(base_people), "| empty (unique):", len(base_empty), "   (v5 had 2766 | 141)")
fn("A", "Raw images", len(imgsB)); fn("A", "Raw images without any person", sum(1 for x in nB if x == 0)); fn("A", "Raw images with people", sum(1 for x in nB if x > 0))
fn("A", "With people, after duplicates and faulty boxes", len(base_people)); fn("A", "Unique empty images kept as background", len(base_empty))



# ====================================================================================================
# notebook cell 10
# ====================================================================================================
EXTRA = {}                                           # key -> (people images, empty images)
for slug in EXTRA_SLUGS:
    key, dst = EXTRA_DST[slug]
    imgs = sorted(glob.glob(f"{dst}/images/*.*")); bxs = {p: boxes_of(p) for p in imgs}
    people = sorted([p for p in imgs if bxs[p]], key=lambda p: -len(bxs[p]))      # crowded frames are kept first
    empt = [p for p in imgs if not bxs[p]]
    h_, hf_ = fingerprints(people, f"{key}: fingerprints")
    uniq = [people[i] for i in dedupe(list(range(len(people))), h_, hf_)]
    keep = []
    for p in tqdm(uniq, desc=f"{key}: box / blur filters"):
        bx = [tuple(map(float, r[1:5])) for r in bxs[p]]
        if any(w*h > 0.5 for _, _, w, h in bx): continue
        if any(w < 0.01 or h < 0.01 for _, _, w, h in bx): continue
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None or cv2.Laplacian(g, cv2.CV_64F).var() < 100: continue
        if max(w*h for _, _, w, h in bx) > 0.25: continue
        keep.append(p)
    he_, hfe_ = fingerprints(empt, f"{key}: empty fingerprints")
    ue = [empt[i] for i in dedupe(list(range(len(empt))), he_, hfe_)]
    ue = [p for p in ue if not blank(p)]
    EXTRA[key] = (keep, ue)
    fn(KEYLET[key], "With people (person class only)", len(people)); fn(KEYLET[key], "After near-duplicates", len(uniq))
    fn(KEYLET[key], "After box, blur and close-up filters", len(keep)); fn(KEYLET[key], "Unique empty images kept as background", len(ue))
    print(f"{key}: with people {len(people)} -> unique {len(uniq)} -> after box/blur/close-up filters {len(keep)} | empty {len(empt)} -> unique, not blank {len(ue)}")



# ====================================================================================================
# notebook cell 12
# ====================================================================================================
# ================= 3. scenes, cap per scene, background selection =================
rec = [("base_clean", imgsB[i]) for i in sorted(base_people)]
rec += [("asher_keep", p) for p in sorted(keepA)]
rec += [("asher_reserve", p) for p in sorted(reserveA)]
rec += [("base_background", imgsB[i]) for i in sorted(base_empty)]
rec += [("asher_background", p) for p in sorted(bgA)]
for key, (keep, ue) in EXTRA.items():
    rec += [(f"x_{key}_clean", p) for p in sorted(keep)]
    rec += [(f"x_{key}_background", p) for p in sorted(ue)]
# extra EMPTY images from the base dataset: near-copies of frames already kept (same fixed camera). They add count, not variety -> TRAIN ONLY
base_empty_all = [i for i in range(len(imgsB)) if nB[i] == 0]
extra_bg = sorted(set(dedupe(base_empty_all, hB, hfB, T=BG_LOOSE_T)) - set(base_empty))
rec += [("base_background_extra", imgsB[i]) for i in extra_bg]
print("extra train-only empty images from the base dataset:", len(extra_bg))
df2 = pd.DataFrame(rec, columns=["src", "path"])
df2["name"] = [f"{s}__{os.path.basename(p)}" for s, p in zip(df2.src, df2.path)]
df2["n"] = [len(boxes_of(p)) for p in df2.path]          # number of people in each image
crowd_hist(df2, "POOL REPORT - all cleaned candidates")
print("empty candidates in the pool:", int(df2.src.str.contains("background").sum()))
X = np.stack([feat(p) for p in tqdm(df2.path, desc="thumbnails")])
is_bg = df2.src.str.contains("background").values
km = KMeans(n_clusters=N_CLUSTERS, n_init=3, random_state=0).fit(X[~is_bg])
df2["cl"] = km.predict(X)

rng = np.random.default_rng(0)
df2["r"] = rng.random(len(df2))
df2["p"] = df2.src.map({"base_clean": 0, "asher_keep": 0, "asher_reserve": 1}).fillna(0)

parts = []
for c, g in df2[~is_bg].groupby("cl"):                       # people images: at most CAP per scene
    crowd = g[g.n >= CROWD_N].sort_values(["p", "r"]).head(CAP_CROWD)     # crowded images: practically never cut
    rest = g[g.n < CROWD_N].sort_values(["p", "r"]).head(CAP)             # the others: at most CAP per scene
    parts.append(pd.concat([crowd, rest]))
bgm = df2[is_bg & (df2.src != "base_background_extra")].copy()   # distinct empty images: spread over scenes (round robin)
bgm["rk"] = bgm.groupby("cl").r.rank(method="first")
real_bg = bgm.sort_values(["rk", "r"]).head(BG_TARGET)
parts.append(real_bg)
xb = df2[df2.src == "base_background_extra"]
parts.append(xb.sample(min(max(0, BG_TARGET - len(real_bg)), len(xb)), random_state=0))   # fill up with train-only copies
fp = pd.concat(parts); fp["xi"] = fp.index; fp = fp.reset_index(drop=True)
fp["name"] = [f"{s}__{os.path.basename(p)}" for s, p in zip(fp.src, fp.path)]
_have = set(fp.name)
_miss = [k for k in FROZEN_SPLIT if k not in _have]
if _miss:                                             # a frozen val/test image the new selection did not pick: put it back
    _add = df2[df2.name.isin(_miss)].copy(); _add["xi"] = _add.index
    fp = pd.concat([fp, _add]).reset_index(drop=True)
print("frozen val/test images missing from the pool:", len(_miss), "-> put back:", len(_miss) and len(_add))
assert set(FROZEN_SPLIT) <= set(fp.name), "some frozen val/test images cannot be found in the attached sources: check that all 4 sources are attached"
crowd_hist(fp, "selected pool")
print("selected:", len(fp), fp.src.value_counts().to_dict())

# ================= 4. (v6) val / test are FROZEN, everything else is train =================
cl_ids = sorted(fp.cl.unique())
centers = np.stack([X[fp.xi[fp.cl == c].values].mean(0) for c in cl_ids])
merge = AgglomerativeClustering(n_clusters=min(N_GROUPS, len(cl_ids)), linkage="ward").fit_predict(centers)
fp["grp"] = fp.cl.map(dict(zip(cl_ids, merge)))
fz = fp.name.isin(FROZEN_SPLIT)
fp["split"] = "train"
fp.loc[fz, "split"] = fp.loc[fz, "name"].map(FROZEN_SPLIT)
fp.loc[fz, "grp"] = fp.loc[fz, "name"].map(FROZEN_GRP)    # val/test keep their old scene-group ids
print("frozen:", fp.split.value_counts().to_dict(), "(val and test must be 800 / 800)")

# ================= 5. trim to the target, then remove from TRAIN whatever is too close to val / test =================
# train has far more images than needed, so the leakage control works on train: val and test keep their scenes
rng2 = np.random.default_rng(1)
for sname in ("val", "test"):
    idx = fp.index[fp.split == sname]
    is_e = fp.loc[idx].src.str.contains("background").values
    pos = idx[~is_e]; want = max(VT_TARGET - int(is_e.sum()), 0)
    if len(pos) > want:                                      # random trim keeps the scene mix; trimmed images are not used at all
        fp.loc[rng2.choice(pos, len(pos) - want, replace=False), "split"] = "drop"
Xf = X[fp.xi.values]
is_e = fp.src.str.contains("background").values              # empty images
ev = np.where(fp.split.isin(["val", "test"]))[0]
def dists(rows_a, rows_b):                                   # nearest distance from each row in a to the rows in b
    d2 = (Xf[rows_a]**2).sum(1)[:, None] + (Xf[rows_b]**2).sum(1)[None, :] - 2 * Xf[rows_a] @ Xf[rows_b].T
    return np.sqrt(np.maximum(d2.min(1), 0))
tr_pos = np.where((fp.split == "train").values & ~is_e)[0]   # train empty images are never removed (we want as many as possible)
near = dists(tr_pos, ev) < LEAK
fp.loc[fp.index[tr_pos[near]], "split"] = "drop"             # train images with people that are too similar to a val/test image are removed
n_near = int(near.sum())

# cut train down to TRAIN_MAX: the slightly tilted images go first (they do not look like a real camera), then random images; never empty ones
over = int((fp.split == "train").sum()) - TRAIN_MAX
if over > 0:                                               # cut order: tilted first, then images with 1-2 people, then 3-5. Crowded images (>= 6) are never cut.
    n_ = fp.n.values
    tier = np.where(fp.src.values == "asher_reserve", 0, np.where(n_ <= 2, 1, np.where(n_ < CROWD_N, 2, 3)))
    cut = np.array(fp.index[(fp.split == "train") & ~is_e & (tier < 3)])
    cut = rng2.permutation(cut)
    cut = cut[np.argsort(tier[cut], kind="stable")]
    fp.loc[cut[:over], "split"] = "drop"
    if len(cut) < over: print("WARNING: train is still above TRAIN_MAX, only crowded images are left")
print(f"train images removed because they were too close to val/test: {n_near} | removed to reach TRAIN_MAX={TRAIN_MAX}: {max(over, 0)}")

tr_all = np.where(fp.split == "train")[0]; tr_pos = tr_all[~is_e[tr_all]]
fp["nn_dist"] = np.nan
fp.loc[fp.index[ev], "nn_dist"] = dists(ev, tr_all)          # nearest train image (any kind), for the CSV
bad_pos = int(((dists(ev, tr_pos) < LEAK) & ~is_e[ev]).sum()) # val/test images WITH people vs train images with people
bad_empty = int(((fp.nn_dist.values[ev] < LEAK) & is_e[ev]).sum())
print("removed per source:", fp[fp.split == "drop"].src.value_counts().to_dict())
print("val/test images with people that have a close train image with people (must be 0):", bad_pos)
print("val/test EMPTY images that have a close train image (allowed: same fixed cameras, report it):", bad_empty)
print(fp.groupby(["src", "split"]).size().unstack(fill_value=0))
fp = fp[fp.split != "drop"].reset_index(drop=True)
for _s in ("train", "val", "test"):
    crowd_hist(fp[fp.split == _s], f"FINAL {_s}")
    print(f"   empty images in {_s}:", int(fp[(fp.split == _s) & fp.src.str.contains("background")].shape[0]))

# ================= 6. report the result =================
print("FINAL split:", fp.split.value_counts().to_dict(), f"   (target: val {VT_TARGET}, test {VT_TARGET}, train >= {TRAIN_MIN})")
for sname in ("val", "test"):
    n = int((fp.split == sname).sum())
    if n < VT_TARGET * 0.95:
        print(f"WARNING: {sname} has {n} images (< {VT_TARGET}): not enough distinct scenes. Add more sources or report the smaller number.")
if int((fp.split == "train").sum()) < TRAIN_MIN:
    print(f"WARNING: train has fewer than {TRAIN_MIN} images.")



# ====================================================================================================
# notebook cell 14
# ====================================================================================================
# ================= 7. write the dataset with strict label validation =================
out = f"{W}/dataset_final"
shutil.rmtree(out, ignore_errors=True)                       # NEVER mix with an earlier run
for s in ("train", "val", "test"):
    os.makedirs(f"{out}/images/{s}", exist_ok=True); os.makedirs(f"{out}/labels/{s}", exist_ok=True)

clipped, dropped = [], []
def clean_boxes(ip):
    lines = []
    for b in boxes_of(ip):
        x, y, w, h = map(float, b[1:5])
        x1, y1, x2, y2 = x - w/2, y - h/2, x + w/2, y + h/2
        if min(x1, y1) < 0 or max(x2, y2) > 1 or w <= 0 or h <= 0:
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
            if x2 - x1 <= 0.002 or y2 - y1 <= 0.002:
                dropped.append((ip, b)); continue
            clipped.append((ip, b))
            lines.append(f"0 {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {x2-x1:.6f} {y2-y1:.6f}")
        else:
            lines.append("0 " + " ".join(b[1:5]))
    return lines

dup_removed = [0]
def drop_dups(lines):                                        # train only: remove a box that is a copy of another box of the same image (IoU > 0.9)
    keep, kb = [], []
    for l in lines:
        _, x, y, w, h = l.split(); x, y, w, h = map(float, (x, y, w, h)); b = (x-w/2, y-h/2, x+w/2, y+h/2); dup = False
        for k in kb:
            iw = min(b[2], k[2]) - max(b[0], k[0]); ih = min(b[3], k[3]) - max(b[1], k[1])
            if iw > 0 and ih > 0 and iw*ih / ((b[2]-b[0])*(b[3]-b[1]) + (k[2]-k[0])*(k[3]-k[1]) - iw*ih) > 0.9: dup = True; break
        if dup: dup_removed[0] += 1
        else: keep.append(l); kb.append(b)
    return keep
for r in tqdm(fp.itertuples(), total=len(fp), desc="writing dataset"):
    stem = r.name.rsplit(".", 1)[0]
    shutil.copy(r.path, f"{out}/images/{r.split}/{r.name}")
    lines = clean_boxes(r.path)
    if r.split == "train": lines = drop_dups(lines)
    with open(f"{out}/labels/{r.split}/{stem}.txt", "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))      # empty file = background image
open(f"{out}/data.yaml", "w").write(
    "train: images/train\nval: images/val\ntest: images/test\n\nnc: 1\nnames: ['person']\n")
fp.drop(columns=["xi"]).to_csv(f"{out}/dataset_split.csv", index=False)

# ================= 8. summary =================
tot_ann = tot_img = tot_bg = 0
for s in ("train", "val", "test"):
    n_img = len(os.listdir(f"{out}/images/{s}")); n_lab = len(os.listdir(f"{out}/labels/{s}"))
    ann = [sum(1 for l in open(lp) if l.strip()) for lp in glob.glob(f"{out}/labels/{s}/*.txt")]
    n_bg = sum(1 for a in ann if a == 0)
    tot_ann += sum(ann); tot_img += n_img; tot_bg += n_bg
    print(f"{s}: images {n_img} | label files {n_lab} | background {n_bg} | annotations {sum(ann)}")
print(f"TOTAL: images {tot_img} | background {tot_bg} ({tot_bg / max(tot_img, 1) * 100:.1f}%) | annotations {tot_ann}")
for s in ("val", "test"):
    g = fp[fp.split == s]
    print(f"{s}: scene groups {g.grp.nunique()} | biggest group share {g.grp.value_counts().iloc[0] / len(g) * 100:.0f}% "
          f"| sources {g.src.value_counts().to_dict()}")
for sname in ("train", "val", "test"):                       # the folders on disk must match the plan exactly
    on_disk = len(os.listdir(f"{out}/images/{sname}")); plan = int((fp.split == sname).sum())
    print(f"CHECK {sname}: disk {on_disk} vs plan {plan}", "OK" if on_disk == plan else "<<< ERROR: do not use this dataset")
print("boxes CLIPPED to the image border:", len(clipped), "| boxes REMOVED:", len(dropped), "| duplicate boxes removed (train only):", dup_removed[0])

print("DATASET WRITTEN. Now the exploration of the final dataset, then Output tab -> New Dataset.")


# ====================================================================================================
# notebook cell 16
# ====================================================================================================
try:
    # ================= FINAL DATASET EXPLORATION: figures and tables for the report =================
    out = f"{W}/dataset_final"
    F = fp.copy(); F["L"] = F.src.map(letter)
    F["path_out"] = [f"{out}/images/{s}/{n}" for s, n in zip(F.split, F.name)]
    def finfo(p):
        bx = [tuple(map(float, r[1:5])) for r in boxes_of(p)]
        try: w_, h_ = Image.open(p).size
        except Exception: w_, h_ = 0, 0
        return bx, w_, h_
    with ThreadPoolExecutor(16) as ex: infos = list(tqdm(ex.map(finfo, F.path_out), total=len(F), desc="final dataset"))
    F["n"] = [len(i[0]) for i in infos]; F["W"] = [i[1] for i in infos]; F["H"] = [i[2] for i in infos]
    F["has"] = F.n > 0; F["res"] = F.W.astype(str) + "x" + F.H.astype(str)
    FB = pd.DataFrame([(k, F.split.iat[k], F.L.iat[k], *b) for k, i in enumerate(infos) for b in i[0]], columns=["k", "split", "L", "x", "y", "w", "h"])
    FB["area"] = FB.w * FB.h
    F["n_small"] = F.index.map(FB[FB.h < 0.10].groupby("k").size()).fillna(0)
    n_ann = len(FB)

    # 1 class distribution
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(["person (class 0)"], [n_ann], color=BLUE); ax.text(n_ann, 0, f"  {n_ann:,} annotations (100%)", va="center")
    ax.set_xlim(0, n_ann * 1.45); ax.set_xlabel("Number of annotations"); ax.set_title("Class distribution"); save("class_distribution")

    # 2 images with / without people
    g = F.groupby("split").has.agg(["sum", "count"]).reindex(SPLITS); g["without"] = g["count"] - g["sum"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(SPLITS, g["sum"], color=BLUE, label="With at least one person"); ax.bar(SPLITS, g["without"], bottom=g["sum"], color=GREY, label="Without person (background)")
    for i, s in enumerate(SPLITS): ax.text(i, g.loc[s, "count"] + g["count"].max() * 0.01, f"{int(g.loc[s, 'without'])} empty", ha="center", fontsize=9)
    ax.set_ylabel("Number of images"); ax.set_title("Images with and without a person"); ax.legend(fontsize=8); save("with_without")

    # 3 annotations per split
    ann = FB.groupby("split").size().reindex(SPLITS)
    fig, ax = plt.subplots(figsize=(7, 4.2)); ax.bar(SPLITS, ann.values, color=BLUE)
    for i, v in enumerate(ann.values): ax.text(i, v + ann.max() * 0.01, f"{int(v):,}", ha="center", fontweight="bold")
    ax.set_ylabel("Number of annotations (class person)"); ax.set_title("Annotations per split"); save("annotations_split")

    # 4 people per image
    cap = 15; bins = np.arange(0, cap + 2) - 0.5
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, s in enumerate(SPLITS):
        c_, _ = np.histogram(F.loc[F.split == s, "n"].clip(upper=cap), bins=bins)
        ax.bar(np.arange(cap + 1) + (k - 1) * 0.27, c_ / c_.sum() * 100, 0.27, label=s)
    ax.set_xticks(range(cap + 1)); ax.set_xticklabels([str(i) for i in range(cap)] + [f"{cap}+"])
    ax.set_xlabel("People in the image"); ax.set_ylabel("Share of images (%)"); ax.set_title("Crowd density: people per image"); ax.legend(); save("density")

    # 5 position heatmap
    heat, _, _ = np.histogram2d(FB.y, FB.x, bins=40, range=[[0, 1], [0, 1]])
    fig, ax = plt.subplots(figsize=(6, 4.6)); im = ax.imshow(heat, origin="upper", extent=[0, 1, 1, 0], cmap="magma", aspect="auto")
    plt.colorbar(im, label="Number of annotations"); ax.set_xlabel("Horizontal position (0 = left, 1 = right)"); ax.set_ylabel("Vertical position (0 = top, 1 = bottom)")
    ax.set_title("Spatial density of bounding-box centers"); save("position_heatmap")

    # 6 box dimensions
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    ax[0].hist(FB.w * 100, bins=50, color=BLUE); ax[0].set_yscale("log"); ax[0].set_xlabel("Box width (% of image width)"); ax[0].set_ylabel("Annotations (log scale)"); ax[0].set_title("Bounding-box width")
    ax[1].hist(FB.area * 100, bins=50, color=ORANGE); ax[1].set_yscale("log"); ax[1].set_xlabel("Box area (% of image area)"); ax[1].set_title("Bounding-box area"); save("box_dimensions")

    # 7 resolutions
    top = F.res.value_counts().head(8).sort_values(); fig, ax = plt.subplots(figsize=(7, 3.6)); top.plot.barh(ax=ax, color="#4a5568")
    ax.set_xlabel("Number of images"); ax.set_title("Most frequent image resolutions"); save("resolutions")

    # 8 visual scenes (k-means clusters of thumbnails: the same id means the same kind of scene in every split)
    sc = pd.crosstab(F.cl, F.split).reindex(columns=SPLITS, fill_value=0); sc = sc.loc[sc.sum(axis=1).sort_values(ascending=False).index].head(40)
    sc.plot.bar(stacked=True, figsize=(10, 4), color=[BLUE, ORANGE, GREEN], width=0.85); plt.xlabel("Visual scene (cluster id)"); plt.ylabel("Number of images")
    plt.title("Images per visual scene, coloured by split (40 biggest scenes)"); plt.legend(title="Split"); save("scenes")

    # 9 sources per split
    cs = pd.crosstab(F.split, F.L).reindex(SPLITS)
    cs.plot.bar(stacked=True, figsize=(7.5, 4.2), color=[SRC_COL.get(L, GREY) for L in cs.columns]); plt.xticks(rotation=0)
    plt.ylabel("Number of images"); plt.title("Image sources in each split"); plt.legend([SRC_NAME.get(L, L) for L in cs.columns], fontsize=8); save("sources_by_split")

    # 10 crowd buckets per split
    lab_c = ["empty", "1-2", "3-5", "6-10", "11+"]
    F["crowd"] = pd.cut(F.n, [-1, 0, 2, 5, 10, 10**6], labels=lab_c)
    cb = pd.crosstab(F.split, F.crowd).reindex(SPLITS)[lab_c]; cbp = cb.div(cb.sum(axis=1), axis=0) * 100
    cbp.plot.bar(stacked=True, figsize=(7.5, 4.2), color=[GREY, "#90cdf4", "#4299e1", "#2b6cb0", "#1a365d"]); plt.xticks(rotation=0)
    plt.ylabel("Share of images (%)"); plt.title("Crowd size per split (people in the image)"); plt.legend(title="People", fontsize=8, bbox_to_anchor=(1.01, 1)); save("crowd_buckets")

    # 11 box size buckets per split
    FB["size"] = pd.cut(FB.h, [0, 0.10, 0.25, 10], labels=["small (<10% height)", "medium (10-25%)", "large (>25%)"])
    sb = pd.crosstab(FB.split, FB["size"]).reindex(SPLITS); sbp = sb.div(sb.sum(axis=1), axis=0) * 100
    sbp.plot.bar(figsize=(7.5, 4.2), color=[ORANGE, BLUE, GREEN]); plt.xticks(rotation=0); plt.ylabel("Share of boxes (%)"); plt.title("Box size per split"); plt.legend(fontsize=8); save("box_buckets")

    # 12 leakage control: distance of every val/test image (with people) to its nearest train image
    d_ = F[F.split.isin(["val", "test"]) & F.has & F.nn_dist.notna()]
    fig, ax = plt.subplots(figsize=(7, 3.8)); ax.hist(d_.nn_dist, bins=40, color=BLUE); ax.axvline(LEAK, color="red", ls="--", label=f"minimum allowed ({LEAK})")
    ax.set_xlabel("Distance to the nearest train image (thumbnail features)"); ax.set_ylabel("val/test images"); ax.set_title("Leakage control"); ax.legend(); save("leakage_control")

    # tables
    F["crowd"].astype(str); cb.to_csv(f"{TABS}/crowd_buckets_by_split.csv"); cs.to_csv(f"{TABS}/sources_by_split.csv")
    print(cb.to_string()); print(cs.to_string())

except Exception:
    import traceback; traceback.print_exc()


# ====================================================================================================
# notebook cell 18
# ====================================================================================================
try:
    # ================= IMAGE EXAMPLES (final dataset, boxes drawn in green) =================
    def ttl(df, pre=""): return [f"{pre}{s} | {SRC_NAME.get(l, l)} | {n} people" for s, l, n in zip(df.split, df.L, df.n)]
    def pick(df, k): return df.sample(min(k, len(df)), random_state=0)
    s_ = pick(F[(F.split == "train") & F.has], 12);           grid(list(s_.path_out), ttl(s_), "examples_train")
    s_ = pd.concat([F[F.split == "train"].nlargest(4, "n"), F[F.split == "test"].nlargest(4, "n")]);  grid(list(s_.path_out), ttl(s_), "examples_crowded")
    s_ = pd.concat([pick(F[(F.split == "train") & ~F.has], 4), pick(F[(F.split == "test") & ~F.has], 4)]); grid(list(s_.path_out), ttl(s_), "examples_empty")
    s_ = F[F.split == "train"].nlargest(8, "n_small");         grid(list(s_.path_out), ttl(s_), "examples_small_people")
    s_ = pd.concat([pick(F[F.has & (F.L == L)], 3) for L in sorted(F.L.unique())]); grid(list(s_.path_out), ttl(s_), "examples_by_source")
    s_ = pick(F[F.split == "test"], 8);                        grid(list(s_.path_out), ttl(s_), "examples_test")

except Exception:
    import traceback; traceback.print_exc()


# ====================================================================================================
# notebook cell 20
# ====================================================================================================
try:
    # ================= CLEANING FUNNEL, REPORT NUMBERS, ZIP =================
    FN = pd.DataFrame(FUNNEL, columns=["source", "step", "images"])
    fin = F.groupby(["L", "split"]).size().unstack(fill_value=0).reindex(columns=SPLITS, fill_value=0)
    for L, r in fin.iterrows(): FN.loc[len(FN)] = [L, "Final dataset (after scene cap, split and leakage control)", int(r.sum())]
    FN.to_csv(f"{TABS}/cleaning_funnel.csv", index=False); print(FN.to_string())
    letters = [L for L in sorted(FN.source.unique()) if L in SRC_NAME]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8)); axs = axs.ravel()
    for a, L in zip(axs, letters):
        g = FN[FN.source == L]; a.barh(range(len(g))[::-1], g.images, color=SRC_COL.get(L, GREY))
        a.set_yticks(range(len(g))[::-1]); a.set_yticklabels(g.step, fontsize=7); a.set_title(SRC_NAME[L], fontsize=10)
        for y, v in zip(range(len(g))[::-1], g.images): a.text(v, y, f" {v:,}", va="center", fontsize=7)
        a.set_xlim(0, g.images.max() * 1.18)
    for a in axs[len(letters):]: a.axis("off")
    fig.suptitle("Cleaning funnel: images left after each step", fontsize=12); save("cleaning_funnel")

    L_ = []
    tot = len(F); n_bg = int((~F.has).sum())
    L_ += [f"# Final dataset v6 - numbers for the report", "",
           f"- Images: {tot:,} | with people: {tot - n_bg:,} | empty (background): {n_bg:,} ({n_bg / tot:.1%}) | annotations: {n_ann:,}",
           f"- People per image (images with people): mean {F[F.has].n.mean():.2f}, median {F[F.has].n.median():.0f}, max {F.n.max()}"]
    for s in SPLITS:
        g = F[F.split == s]; L_.append(f"- {s}: {len(g):,} images | empty {int((~g.has).sum())} | annotations {int(g.n.sum()):,} | mean people/image {g.n.mean():.2f} | images with 6+ people {(g.n >= 6).mean():.1%} | 11+ people {(g.n >= 11).mean():.1%}")
    L_ += ["", "Box size (share of boxes): " + "; ".join(f"{s}: " + ", ".join(f"{k} {v:.0f}%" for k, v in sbp.loc[s].items()) for s in SPLITS), "",
           f"- Boxes clipped to the image border: {len(clipped)} | boxes removed: {len(dropped)} | duplicate boxes removed (train only): {dup_removed[0]}",
           f"- Leakage check: val/test images with people having a close train image with people = {bad_pos} (must be 0) | val/test empty images with a close train image = {bad_empty} (same fixed cameras)",
           f"- Train images removed as too close to val/test: {n_near} | removed to reach TRAIN_MAX={TRAIN_MAX}: {max(over, 0)}",
           "- val and test are FROZEN: identical to person-detection-final (scene-group ids of val/test come from that dataset).",
           "", "Top resolutions: " + ", ".join(f"{k} ({v / tot:.1%})" for k, v in F.res.value_counts().head(5).items()), "",
           "## Images per source and split", cs.to_string(), "", "## Crowd size per split (images)", cb.to_string()]
    open(f"{TABS}/report_numbers.md", "w").write("\n".join(L_)); print("\n".join(L_))
    shutil.make_archive(f"{W}/report_figs", "zip", f"{W}/report"); print("figures and tables:", sorted(os.listdir(FIGS)))

except Exception:
    import traceback; traceback.print_exc()

