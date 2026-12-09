#!/usr/bin/env python3
"""Pilot 3: Kraken printed-Urdu model (CC0, Zenodo) and PP-OCRv6 medium (HF mirror) vs tesseract urd. Results to PRIVATE HF pilot3/."""
import json, os, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from ocrq import page_ok
from huggingface_hub import HfApi, hf_hub_download
SUPA = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,file_url&order=id"
KEY = os.environ["SUPABASE_ANON_KEY"]; HF = "husainilibrary/husaini-library-texts"
api = HfApi(token=os.environ["HF_TOKEN"])
W = tempfile.mkdtemp()
urllib.request.urlretrieve("https://zenodo.org/records/14585602/files/urdu_best.mlmodel?download=1", W + "/urdu_best.mlmodel")
pp = hf_hub_download("small-models-for-glam/kraken-ppocrv6-medium", "medium.safetensors", local_dir=W)
MODELS = {"kraken-urdu": W + "/urdu_best.mlmodel", "kraken-ppocr6m": pp}
SAMPLES = "mb20861,mb8823,mb34510,b4e874a8544,mb18337,mb3965,mb26068,mb2812".split(",")
PAGES = [10, 25, 40]
books = {b["id"]: b for b in json.load(urllib.request.urlopen(urllib.request.Request(SUPA, headers={"apikey": KEY}), timeout=60))}
rows, out = [], []
def run(cmd, tmo=300):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)
for bid in SAMPLES:
    b = books.get(bid)
    if not b: continue
    with tempfile.TemporaryDirectory() as d:
        pdf = d + "/b.pdf"
        try: urllib.request.urlretrieve(b["file_url"], pdf)
        except Exception as e: print("dl fail", bid, e); continue
        for pg in PAGES:
            run(["pdftoppm", "-f", str(pg), "-l", str(pg), "-r", "200", "-gray", "-png", pdf, d + "/p"])
            fs = [f for f in os.listdir(d) if f.startswith("p") and f.endswith(".png")]
            if not fs: continue
            img = d + "/" + fs[0]
            for name, m in MODELS.items():
                o = d + "/o.txt"
                t0 = time.time()
                try:
                    r = run(["kraken", "-i", img, o, "segment", "-bl", "ocr", "-m", m, "--no-subline-segmentation"] if False else ["kraken", "-i", img, o, "segment", "-bl", "ocr", "-m", m])
                    txt = open(o, encoding="utf-8").read() if os.path.exists(o) else ""
                    if not txt: print("EMPTY", name, (r.stderr or "")[-300:])
                except Exception as e:
                    txt = ""; print("ERR", name, e)
                dt = time.time() - t0
                ok, s, n = page_ok(txt)
                rows.append({"book": bid, "page": pg, "engine": name, "score": round(s, 3), "tokens": n, "pass": ok, "sec": round(dt, 1)})
                out.append("=== %s p%d %s score=%.2f n=%d pass=%s sec=%.1f\n%s\n" % (bid, pg, name, s, n, ok, dt, txt[:600]))
                print(rows[-1], flush=True)
                if os.path.exists(o): os.remove(o)
            for f in fs: os.remove(d + "/" + f)
agg = {}
for r in rows:
    a = agg.setdefault(r["engine"], {"pages": 0, "pass": 0, "s": 0.0, "t": 0.0})
    a["pages"] += 1; a["pass"] += int(r["pass"]); a["s"] += r["score"]; a["t"] += r["sec"]
for a in agg.values():
    a["pass_rate"] = round(a["pass"] / a["pages"], 2); a["avg_score"] = round(a["s"] / a["pages"], 3); a["avg_sec"] = round(a["t"] / a["pages"], 1)
d = tempfile.mkdtemp()
json.dump({"rows": rows, "agg": agg}, open(d + "/results.json", "w"), ensure_ascii=False, indent=1)
open(d + "/samples.txt", "w", encoding="utf-8").write("\n".join(out))
api.upload_folder(folder_path=d, path_in_repo="pilot3", repo_id=HF, repo_type="dataset")
print(json.dumps(agg, indent=1))
