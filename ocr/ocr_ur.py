#!/usr/bin/env python3
"""Production OCR for scanned Urdu books (best effort, gated). Kraken printed-Urdu model (CC0).
For each book id in the shard: sample pages, gate, and only if >= BOOK_MIN of sampled pages pass,
OCR the pages and keep only pages that pass the page gate. Failed books/pages write NO text.
Output (PRIVATE HF dataset): ocr/<id>.json = {id, engine, sample_pass, pages: {n: text}, n_pages, kept, quality}."""
import json, os, subprocess, sys, tempfile, time, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from ocrq import page_ok, BOOK_MIN
from huggingface_hub import HfApi

SUPA = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,file_url&id=in.(%s)"
KEY = os.environ["SUPABASE_ANON_KEY"]; HF = "husainilibrary/husaini-library-texts"
api = HfApi(token=os.environ["HF_TOKEN"])
SHARD, NSH = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARDS", "1"))
MAX_PAGES = int(os.environ.get("MAX_PAGES", "60"))     # cap per book for the first run
BUDGET = float(os.environ.get("BUDGET_H", "5.0")) * 3600
T0 = time.time()
W = tempfile.mkdtemp()
urllib.request.urlretrieve("https://zenodo.org/records/14585602/files/urdu_best.mlmodel?download=1", W + "/m.mlmodel")

def run(cmd, tmo=300): return subprocess.run(cmd, capture_output=True, text=True, timeout=tmo)

def ocr_page(pdf, pg, d):
    base = d + "/p"
    run(["pdftoppm", "-f", str(pg), "-l", str(pg), "-r", "200", "-gray", "-png", pdf, base])
    fs = [f for f in os.listdir(d) if f.startswith("p") and f.endswith(".png")]
    if not fs: return None
    img, o = d + "/" + fs[0], d + "/o.txt"
    try: run(["kraken", "-i", img, o, "segment", "-bl", "ocr", "-m", W + "/m.mlmodel"])
    except Exception: return None
    txt = open(o, encoding="utf-8").read() if os.path.exists(o) else ""
    for f in fs + ["o.txt"]:
        try: os.remove(d + "/" + f)
        except OSError: pass
    # Kraken emits visual order; reverse each line to logical order
    return "\n".join(l[::-1] for l in txt.split("\n"))

ids = [l.strip() for l in open(os.path.join(os.path.dirname(__file__), "queue.txt")) if l.strip()][SHARD::NSH]
books = json.load(urllib.request.urlopen(urllib.request.Request(SUPA % ",".join(ids), headers={"apikey": KEY}), timeout=60))
report = []
for b in books:
    if time.time() - T0 > BUDGET: print("budget reached"); break
    bid = b["id"]
    with tempfile.TemporaryDirectory() as d:
        pdf = d + "/b.pdf"
        try: urllib.request.urlretrieve(b["file_url"], pdf)
        except Exception as e: print("dl fail", bid, e); continue
        info = run(["pdfinfo", pdf]).stdout
        n = int([l for l in info.split("\n") if l.startswith("Pages:")][0].split()[1])
        lo, hi = min(3, n), max(min(3, n), n - 2)
        sample = sorted({lo + (hi - lo) * k // 7 for k in range(8)})
        res = {}
        ok_s = 0
        for pg in sample:
            t = ocr_page(pdf, pg, d)
            if t is None: continue
            ok, s, c = page_ok(t); ok_s += int(ok)
            if ok: res[pg] = t
        frac = ok_s / max(1, len(sample))
        print(bid, "sample", ok_s, "/", len(sample), flush=True)
        entry = {"id": bid, "engine": "kraken-urdu-printed (CC0) + line reversal", "n_pages": n, "sample_pass": round(frac, 2)}
        if frac >= BOOK_MIN:
            todo = [p for p in range(1, min(n, MAX_PAGES) + 1) if p not in res]
            for i, pg in enumerate(todo):
                if time.time() - T0 > BUDGET: break
                t = ocr_page(pdf, pg, d)
                if t is None: continue
                ok, s, c = page_ok(t)
                if ok: res[pg] = t
            entry["pages"] = {str(k): res[k] for k in sorted(res)}
            entry["kept"] = len(res); entry["ocr_range"] = [1, min(n, MAX_PAGES)]
            entry["quality"] = "gated-ocr-best-effort"
            p = d + "/%s.json" % bid
            json.dump(entry, open(p, "w"), ensure_ascii=False)
            api.upload_file(path_or_fileobj=p, path_in_repo="ocr/%s.json" % bid, repo_id=HF, repo_type="dataset")
        else:
            entry["rejected"] = True
        report.append({k: v for k, v in entry.items() if k != "pages"})
        print(report[-1], flush=True)
d = tempfile.mkdtemp()
json.dump(report, open(d + "/shard%d.json" % SHARD, "w"), indent=1)
api.upload_file(path_or_fileobj=d + "/shard%d.json" % SHARD, path_in_repo="ocr_reports/shard%d.json" % SHARD, repo_id=HF, repo_type="dataset")
