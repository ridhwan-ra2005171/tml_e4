import zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch, lpips


SCRIPT_DIR   = Path(__file__).resolve().parent
ZIP_FILE     = SCRIPT_DIR / "Dataset.zip"
DATASET_DIR  = SCRIPT_DIR / "Dataset"
TEMP_OUT_DIR = SCRIPT_DIR / "submission_temp"
FILE_PATH    = SCRIPT_DIR / "submission.zip"

API_KEY = "" #remove this before submission
TASK_ID = "22-forging-task"

CATEGORIES = [("WM_1",1,25),("WM_2",26,50),("WM_3",51,75),("WM_4",76,100),
              ("WM_5",101,125),("WM_6",126,150),("WM_7",151,175),("WM_8",176,200)]
TM_VARIANTS  = ["P", "Q", "B"]
PRESENT_TH   = 0.75
AGREE_TH     = 0.82
RT_TH        = 0.95
FB_TINT_SIGMA, FB_CONS_SIGMA, FB_CONS_POWER, FB_CONS_SMOOTH = 30.0, 1.5, 1.0, 1.0
FB_TARGET_LPIPS = 0.04

# helpers
def load(p): return np.asarray(Image.open(p).convert("RGB"), np.float32)
def load_pil(p): return Image.open(p).convert("RGB")
def find_dir(root, name):
    if (root/name).is_dir(): return root/name
    for p in root.rglob(name):
        if p.is_dir(): return p
    raise FileNotFoundError(name)
def resize_pattern(pat, h, w):
    if pat.shape[:2] == (h,w): return pat
    return np.stack([np.asarray(Image.fromarray(pat[:,:,c],mode="F").resize(
        (w,h),Image.BICUBIC),np.float32) for c in range(3)], axis=2)
def inject(t, pat, a):
    h,w = t.shape[:2]; p = resize_pattern(pat,h,w)
    return np.clip(t.astype(np.float64)+float(a)*p.astype(np.float64),0,255).astype(np.uint8)
def blur3(a, s): return np.stack([gaussian_filter(a[:,:,c],sigma=s) for c in range(3)],axis=2)
def bits_of(secret):
    s = secret if isinstance(secret,str) else "".join(map(str,secret))
    return np.array([int(c) for c in s if c in "01"], dtype=int)

#unzipping the dataset
if not DATASET_DIR.exists():
    if not ZIP_FILE.exists(): raise FileNotFoundError(f"Dataset.zip not found at {ZIP_FILE}")
    DATASET_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP_FILE,"r") as z: z.extractall(DATASET_DIR)
sources_root = find_dir(DATASET_DIR,"watermarked_sources")
clean_dir    = find_dir(DATASET_DIR,"clean_targets")
TEMP_OUT_DIR.mkdir(exist_ok=True)
print("Sizes:", Counter(load(p).shape for p in sorted(clean_dir.glob("*.png"))))

# trustmark decoder (public)
from trustmark import TrustMark
_tm_cache={}
def get_tm(v):
    if v not in _tm_cache: _tm_cache[v]=TrustMark(verbose=False, model_type=v)
    return _tm_cache[v]

def tm_decode(tm, pil):
    try:
        secret, present, schema = tm.decode(pil, MODE='binary')
    except TypeError:
        secret, present, schema = tm.decode(pil)
    return secret, bool(present)

def tm_encode(tm, pil, bitstr):
    try:
        return tm.encode(pil, bitstr, MODE='binary')
    except TypeError:
        return tm.encode(pil, bitstr)

def probe(wm, variant):
    tm = get_tm(variant)
    present=[]; payloads=[]
    for p in sorted((sources_root/wm).glob("*.png")):
        secret, is_present = tm_decode(tm, load_pil(p))
        present.append(is_present)
        if is_present:
            b = bits_of(secret)
            if b.size: payloads.append(b)
    pr = float(np.mean(present)) if present else 0.0
    if len(payloads) >= 2:
        L = min(len(x) for x in payloads); P = np.stack([x[:L] for x in payloads])
        cons = (P.mean(0)>0.5).astype(int); agree = float(np.mean(P==cons))
    else:
        cons, agree = None, 0.0
    return tm, pr, agree, cons

def roundtrip_ok(tm, cons):
    bitstr = "".join(map(str,cons.tolist()))
    cover = load_pil(clean_dir/"1.png")
    try:
        stego = tm_encode(tm, cover, bitstr)
        secret, present = tm_decode(tm, stego)
    except Exception:
        return False, 0.0
    if not present: return False, 0.0
    b = bits_of(secret); L = min(len(b),len(cons))
    return True, float(np.mean(b[:L]==cons[:L]))

print("\nTrustMark identification (free, no submission):")
print(f"{'WM':<6}{'variant':>8}{'present':>9}{'agree':>8}{'rt':>7}   verdict")
reembed = {}
for wm,_,_ in CATEGORIES:
    best = (0.0,None,0.0,None)
    for v in TM_VARIANTS:
        tm,pr,ag,cons = probe(wm,v)
        if pr>best[0]: best=(pr,v,ag,cons)
    pr,v,ag,cons = best
    rt=0.0; ok=False
    if cons is not None and pr>=PRESENT_TH and ag>=AGREE_TH:
        ok,rt = roundtrip_ok(get_tm(v),cons)
        ok = ok and rt>=RT_TH
    if ok: reembed[wm]=(v,cons)
    print(f"{wm:<6}{str(v):>8}{pr:>9.2f}{ag:>8.2f}{rt:>7.2f}   "
          f"{'TrustMark -> RE-EMBED' if ok else 'fallback copy'}")

#Fall back coppy
cbr = defaultdict(list)
for p in sorted(clean_dir.glob("*.png")):
    a = load(p); cbr[a.shape[:2]].append(a)
cmean = {r: np.mean(v,axis=0) for r,v in cbr.items()}

def fb_pattern(wm):
    br = defaultdict(list)
    for p in sorted((sources_root/wm).glob("*.png")):
        a = load(p); br[a.shape[:2]].append(a)
    pats = {}
    for r,arrs in br.items():
        S = np.stack(arrs,0); base = cmean.get(r)
        if base is None: base = resize_pattern(next(iter(cmean.values())),r[0],r[1])
        w = S.mean(0) - base
        w = w - blur3(w, FB_TINT_SIGMA)
        hp = S - np.stack([blur3(S[i],FB_CONS_SIGMA) for i in range(S.shape[0])],0)
        mhp = hp.mean(0); spread = np.abs(hp-mhp).mean(0)+1e-6
        cons = np.clip(blur3(np.abs(mhp)/(np.abs(mhp)+spread),FB_CONS_SMOOTH),0,1)**FB_CONS_POWER
        pats[r] = w*cons
    return pats

def fb_pat_for(pats, t):
    r = t.shape[:2]
    if r in pats: return pats[r]
    br = max(pats.keys(), key=lambda x:x[0]*x[1])
    return resize_pattern(pats[br],r[0],r[1])

loss_fn = lpips.LPIPS(net="alex")
def to_t(a): return torch.from_numpy(a.astype(np.float32)/127.5-1.0).permute(2,0,1).unsqueeze(0).float()

def fb_alpha(pats, start):
    idxs = list(range(start,start+6)); lo,hi = 0.1,20.0
    for _ in range(11):
        mid = 0.5*(lo+hi); s=[]
        for n in idxs:
            t = load(clean_dir/f"{n}.png")
            f = inject(t,fb_pat_for(pats,t),mid).astype(np.float32)
            with torch.no_grad(): s.append(loss_fn(to_t(t),to_t(f)).item())
        if np.mean(s)<FB_TARGET_LPIPS: lo=mid
        else: hi=mid
    return 0.5*(lo+hi)

#FORGE ALL 200
print("\nForging ...")
total = 0
for wm,start,stop in CATEGORIES:
    if wm in reembed:
        v,cons = reembed[wm]; tm = get_tm(v); bitstr = "".join(map(str,cons.tolist()))
        print(f"  {wm}: RE-EMBED TrustMark-{v}")
        for n in range(start,stop+1):
            cover = load_pil(clean_dir/f"{n}.png")
            out = tm_encode(tm,cover,bitstr)
            if out.size != cover.size: out = out.resize(cover.size,Image.BICUBIC)
            out.save(TEMP_OUT_DIR/f"{n}.png"); total+=1
    else:
        pats = fb_pattern(wm); a = fb_alpha(pats,start)
        print(f"  {wm}: fallback copy alpha={a:.3f}")
        for n in range(start,stop+1):
            t = load(clean_dir/f"{n}.png")
            Image.fromarray(inject(t,fb_pat_for(pats,t),a)).save(TEMP_OUT_DIR/f"{n}.png"); total+=1

print(f"\nForged {total} images.")
if total != 200: print(f"[WARNING] expected 200, got {total}")

# QUALITY + PACKAGE
s = []
for n in range(1,201):
    with torch.no_grad():
        s.append(loss_fn(to_t(load(clean_dir/f"{n}.png")),
                         to_t(load(TEMP_OUT_DIR/f"{n}.png"))).item())
ml = float(np.mean(s))
print(f"Mean LPIPS {ml:.4f}   S_qlt ≈ {np.exp(-8*ml):.4f}")

with zipfile.ZipFile(FILE_PATH,"w",zipfile.ZIP_DEFLATED) as zf:
    for ip in sorted(TEMP_OUT_DIR.glob("*.png")): zf.write(ip,arcname=ip.name)
print("Saved ->",FILE_PATH)