#!/usr/bin/env python3
"""Pilot 2: tesseract urd at 150/300 dpi with preprocessing variants. Results to PRIVATE HF pilot2/."""
import json, os, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from ocrq import score, page_ok
from huggingface_hub import HfApi
import cv2, numpy as np
SUPA = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,file_url&order=id"
KEY = os.environ["SUPABASE_ANON_KEY"]; HF = "husainilibrary/husaini-library-texts"
api = HfApi(token=os.environ["HF_TOKEN"])
SAMPLES = "mb20861,mb8823,mb34510,b4e874a8544,mb18337,mb3965,mb26068,mb2812".split(",")
PAGES = [10, 25, 40]

def prep(gray, mode):
    if mode == "raw": return gray
    if mode == "otsu":
        g = cv2.GaussianBlur(gray, (3, 3), 0); return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    if mode == "adapt":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    if mode == "clahe_otsu":
        g = cv2.createCLAHE(2.0, (8, 8)).apply(gray); return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def tess(img, psm):
    return subprocess.run(["tesseract", img, "stdout", "-l", "urd", "--psm", str(psm)], capture_output=True, text=True).stdout

books = {b["id"]: b for b in json.load(urllib.request.urlopen(urllib.request.Request(SUPA, headers={"apikey": KEY}), timeout=60))}
rows, out = [], []
CONF = [(150, "raw", 6), (300, "raw", 6), (300, "otsu", 6), (300, "adapt", 6), (300, "clahe_otsu", 6), (300, "otsu", 4), (300, "otsu", 3)]
for bid in SAMPLES:
    b = books.get(bid)
    if not b: continue
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "b.pdf")
        try: urllib.request.urlretrieve(b["file_url"], pdf)
        except Exception as e: print("dl fail", bid, e); continue
        for pg in PAGES:
            for dpi in (150, 300):
                base = os.path.join(d, "p%d" % dpi)
                subprocess.run(["pdftoppm", "-f", str(pg), "-l", str(pg), "-r", str(dpi), "-gray", "-png", pdf, base])
                fs = [f for f in os.listdir(d) if f.startswith("p%d" % dpi) and f.endswith(".png")]
                if not fs: continue
                gray = cv2.imread(os.path.join(d, fs[0]), 0)
                for (cd, mode, psm) in CONF:
                    if cd != dpi: continue
                    p = os.path.join(d, "x.png"); cv2.imwrite(p, prep(gray, mode))
                    t0 = time.time(); txt = tess(p, psm); dt = time.time() - t0
                    ok, s, n = page_ok(txt); name = "%d-%s-psm%d" % (dpi, mode, psm)
                    rows.append({"book": bid, "page": pg, "cfg": name, "score": round(s, 3), "tokens": n, "pass": ok, "sec": round(dt, 1)})
                    out.append("=== %s p%d %s score=%.2f n=%d pass=%s\n%s\n" % (bid, pg, name, s, n, ok, txt[:500]))
                    print(rows[-1], flush=True)
                for f in fs: os.remove(os.path.join(d, f))
agg = {}
for r in rows:
    a = agg.setdefault(r["cfg"], {"pages": 0, "pass": 0, "s": 0.0, "t": 0.0})
    a["pages"] += 1; a["pass"] += int(r["pass"]); a["s"] += r["score"]; a["t"] += r["sec"]
for a in agg.values():
    a["pass_rate"] = round(a["pass"] / a["pages"], 2); a["avg_score"] = round(a["s"] / a["pages"], 3); a["avg_sec"] = round(a["t"] / a["pages"], 1)
d = tempfile.mkdtemp()
json.dump({"rows": rows, "agg": agg}, open(d + "/results.json", "w"), ensure_ascii=False, indent=1)
open(d + "/samples.txt", "w", encoding="utf-8").write("\n".join(out))
api.upload_folder(folder_path=d, path_in_repo="pilot2", repo_id=HF, repo_type="dataset")
print(json.dumps(agg, indent=1))
