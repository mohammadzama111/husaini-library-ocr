#!/usr/bin/env python3
"""Pilot: compare tesseract (urd, ara) vs EasyOCR (ur) on sample pages of scanned live books.
Writes results to the PRIVATE HF dataset under pilot/ (never public)."""
import json, os, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from ocrq import score, page_ok
from huggingface_hub import HfApi

SUPA = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,file_url&order=id"
KEY = os.environ["SUPABASE_ANON_KEY"]
HF = "husainilibrary/husaini-library-texts"
api = HfApi(token=os.environ["HF_TOKEN"])
# sample book ids: lithograph 1867, typeset 1974, Persian 1882, Tanzeem reader, 1904 Tareekh, 1936 tafsir
SAMPLES = os.environ.get("SAMPLES", "mb20861,mb8823,mb34510,b4e874a8544,mb18337,mb3965,mb26068,mb2812").split(",")
PAGES = [int(x) for x in os.environ.get("PAGES", "10,25,40").split(",")]

import easyocr
reader = easyocr.Reader(["ur"], gpu=False, verbose=False)

def easy_text(img):
    res = reader.readtext(img, detail=1, paragraph=False)
    # group into lines by y, right-to-left by x
    res.sort(key=lambda r: (round(r[0][0][1] / 30), -r[0][0][0]))
    lines, cur, cy = [], [], None
    for r in res:
        y = round(r[0][0][1] / 30)
        if cy is not None and y != cy:
            lines.append(" ".join(cur)); cur = []
        cy = y; cur.append(r[1])
    if cur: lines.append(" ".join(cur))
    return "\n".join(lines)

def tess_text(img, lang):
    return subprocess.run(["tesseract", img, "stdout", "-l", lang, "--psm", "6"],
                          capture_output=True, text=True).stdout

books = json.load(urllib.request.urlopen(urllib.request.Request(SUPA, headers={"apikey": KEY}), timeout=60))
by = {b["id"]: b for b in books}
out, rows = [], []
for bid in SAMPLES:
    b = by.get(bid)
    if not b:
        print("skip", bid); continue
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "b.pdf")
        try:
            urllib.request.urlretrieve(b["file_url"], pdf)
        except Exception as e:
            print("dl fail", bid, e); continue
        for pg in PAGES:
            subprocess.run(["pdftoppm", "-f", str(pg), "-l", str(pg), "-r", "150", "-gray", "-png", pdf, os.path.join(d, "p")])
            imgs = [f for f in os.listdir(d) if f.startswith("p") and f.endswith(".png")]
            if not imgs: continue
            img = os.path.join(d, imgs[0])
            for eng in ("tess-urd", "tess-ara", "easyocr-ur"):
                t0 = time.time()
                try:
                    txt = easy_text(img) if eng == "easyocr-ur" else tess_text(img, eng.split("-")[1])
                except Exception as e:
                    txt = ""; print("ERR", eng, e)
                dt = time.time() - t0
                ok, s, n = page_ok(txt)
                rows.append({"book": bid, "title": b["title"], "page": pg, "engine": eng,
                             "score": round(s, 3), "tokens": n, "pass": ok, "sec": round(dt, 1)})
                out.append("=== %s p%d %s score=%.2f n=%d pass=%s sec=%.1f\n%s\n" % (bid, pg, eng, s, n, ok, dt, txt[:700]))
                print(rows[-1], flush=True)
            for f in imgs: os.remove(os.path.join(d, f))
agg = {}
for r in rows:
    a = agg.setdefault(r["engine"], {"pages": 0, "pass": 0, "score_sum": 0.0, "sec_sum": 0.0})
    a["pages"] += 1; a["pass"] += int(r["pass"]); a["score_sum"] += r["score"]; a["sec_sum"] += r["sec"]
for e, a in agg.items():
    a["pass_rate"] = round(a["pass"] / max(1, a["pages"]), 2); a["avg_score"] = round(a["score_sum"] / max(1, a["pages"]), 2)
    a["avg_sec"] = round(a["sec_sum"] / max(1, a["pages"]), 1)
d = tempfile.mkdtemp()
json.dump({"rows": rows, "agg": agg}, open(os.path.join(d, "results.json"), "w"), ensure_ascii=False, indent=1)
open(os.path.join(d, "samples.txt"), "w", encoding="utf-8").write("\n".join(out))
api.upload_folder(folder_path=d, path_in_repo="pilot", repo_id=HF, repo_type="dataset")
print(json.dumps(agg, indent=1))
