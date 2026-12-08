#!/usr/bin/env python3
"""Husaini Library text extraction + OCR worker (free tier, resumable).

Per run:
  1. Fetch the public book list (id, title, file_url, category) from Supabase REST (anon key, read-only).
  2. List existing texts/ files in the HF dataset -> already-done set + per-book OCR progress.
  3. Pass A: extract embedded text (pdftotext) for up to TEXT_BATCH books that have a text layer.
  4. Pass B (remaining time): OCR Arabic scanned books page by page (tesseract ara),
     checkpointing after every CHECKPOINT_EVERY pages, until TIME_BUDGET_S runs out.
Urdu-script scanned books are skipped (tesseract Nastaliq quality is unusable) and marked deferred.

Outputs (HF dataset husainilibrary/husaini-library-books):
  texts/<id>.txt   extracted/OCR text, one form-feed separated page per PDF page
  texts/<id>.json  {"pages": n, "pages_done": n, "method": "text"|"ocr-ara"|"deferred-urdu-ocr"|"failed", "chars": n}
"""
import json, os, subprocess, sys, tempfile, time, urllib.request

SUPA_URL = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,category,file_url&order=id"
SUPA_KEY = os.environ.get("SUPABASE_ANON_KEY", "")
HF_DATASET = "husainilibrary/husaini-library-books"
HF_TOKEN = os.environ["HF_TOKEN"]

TEXT_BATCH = int(os.environ.get("TEXT_BATCH", "60"))        # text-layer books per run
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", "1500"))  # 25 min total
MIN_CHARS_PER_PAGE = 100                                     # below this -> scanned
CHECKPOINT_EVERY = 25                                        # pages between OCR uploads

from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
START = time.time()


def fetch_books():
    req = urllib.request.Request(SUPA_URL, headers={"apikey": SUPA_KEY})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def dataset_texts():
    files = api.list_repo_files(HF_DATASET, repo_type="dataset")
    txts = {f[6:-4] for f in files if f.startswith("texts/") and f.endswith(".txt")}
    metas = {f[6:-5] for f in files if f.startswith("texts/") and f.endswith(".json")}
    return txts, metas


def read_meta(book_id):
    try:
        p = api.hf_hub_download(HF_DATASET, f"texts/{book_id}.json", repo_type="dataset")
        return json.load(open(p))
    except Exception:
        return {}


def upload(book_id, txt_path, meta):
    api.upload_file(path_or_fileobj=txt_path, path_in_repo=f"texts/{book_id}.txt",
                    repo_id=HF_DATASET, repo_type="dataset")
    mp = txt_path + ".meta.json"
    with open(mp, "w") as f:
        json.dump(meta, f, ensure_ascii=False)
    api.upload_file(path_or_fileobj=mp, path_in_repo=f"texts/{book_id}.json",
                    repo_id=HF_DATASET, repo_type="dataset")


def pdf_pages(pdf):
    out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    return int([l for l in out.splitlines() if l.startswith("Pages")][0].split()[-1])


def extract_text_layer(book):
    """Return (text, pages) if the book has a usable text layer, else (None, pages)."""
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "b.pdf")
        urllib.request.urlretrieve(book["file_url"], pdf)
        pages = pdf_pages(pdf)
        probe = subprocess.run(["pdftotext", "-f", "5", "-l", str(min(pages, 8)), pdf, "-"],
                               capture_output=True, text=True).stdout
        if len(probe.strip()) < MIN_CHARS_PER_PAGE * 2:
            return None, pages
        # full extraction
        full = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
        return full, pages


def lang_for(book):
    cat = (book.get("category") or "").lower()
    title = book.get("title") or ""
    if cat == "arabic":
        return "ara"
    # Urdu-script books: deferred (tesseract Nastaliq unusable)
    return "urd"


def ocr_book(book, meta, txt_path):
    """Resume OCR; returns updated meta. Writes text incrementally to txt_path."""
    pages_done = meta.get("pages_done", 0)
    with tempfile.TemporaryDirectory() as d:
        pdf = os.path.join(d, "b.pdf")
        urllib.request.urlretrieve(book["file_url"], pdf)
        pages = pdf_pages(pdf)
        mode = "ab" if pages_done else "wb"
        with open(txt_path, mode) as out:
            p = pages_done + 1
            while p <= pages and time.time() - START < TIME_BUDGET_S:
                ppm = subprocess.run(["pdftoppm", "-f", str(p), "-l", str(p), "-r", "300",
                                      "-gray", pdf, os.path.join(d, "pg")],
                                     capture_output=True)
                imgs = [f for f in os.listdir(d) if f.startswith("pg-")]
                if not imgs:
                    p += 1
                    continue
                img = os.path.join(d, imgs[0])
                r = subprocess.run(["tesseract", img, "stdout", "-l", "ara", "--psm", "3"],
                                   capture_output=True, text=True)
                out.write(("\f" if p > 1 else "") + r.stdout)
                os.remove(img)
                p += 1
                if (p - 1) % CHECKPOINT_EVERY == 0:
                    out.flush()
                    meta.update(pages=pages, pages_done=p - 1, method="ocr-ara",
                                chars=os.path.getsize(txt_path))
                    upload(book["id"], txt_path, meta)
        meta.update(pages=pages, pages_done=p - 1, method="ocr-ara",
                    chars=os.path.getsize(txt_path))
        return meta


def main():
    books = fetch_books()
    txts, metas = dataset_texts()
    done_stats = {"text": 0, "ocr_partial": 0, "ocr_done": 0, "deferred": 0, "failed": 0}

    # Pass A: text-layer extraction
    text_left = TEXT_BATCH
    for b in books:
        if time.time() - START > TIME_BUDGET_S or text_left <= 0:
            break
        if b["id"] in txts or b["id"] in metas:
            continue
        try:
            full, pages = extract_text_layer(b)
            if full is None:
                continue  # scanned -> pass B
            txt = os.path.join(tempfile.gettempdir(), f"{b['id']}.txt")
            with open(txt, "w") as f:
                f.write(full)
            upload(b["id"], txt, {"pages": pages, "pages_done": pages,
                                  "method": "text", "chars": len(full)})
            os.remove(txt)
            text_left -= 1
            done_stats["text"] += 1
            print("TEXT", b["id"], pages, "pages", len(full), "chars")
        except Exception as e:
            print("FAIL", b["id"], str(e)[:80])
            try:
                txt = os.path.join(tempfile.gettempdir(), f"{b['id']}.txt")
                open(txt, "w").close()
                upload(b["id"], txt, {"pages": 0, "pages_done": 0,
                                      "method": "failed", "chars": 0, "error": str(e)[:200]})
                os.remove(txt)
            except Exception:
                pass
            done_stats["failed"] += 1

    # Pass B: OCR (Arabic only) for scanned books
    for b in books:
        if time.time() - START > TIME_BUDGET_S:
            break
        m0 = read_meta(b["id"]) if (b["id"] in txts or b["id"] in metas) else {}
        if m0.get("pages_done", 0) >= m0.get("pages", 1) and m0:
            continue
        if m0.get("method") in ("deferred-urdu-ocr", "failed", "text"):
            continue
        if lang_for(b) != "ara":
            # probe once: only mark deferred if it is actually scanned
            if m0:
                continue
            try:
                full, pages = extract_text_layer(b)
                if full is None:
                    txt = os.path.join(tempfile.gettempdir(), f"{b['id']}.txt")
                    open(txt, "w").close()
                    upload(b["id"], txt, {"pages": pages, "pages_done": 0,
                                          "method": "deferred-urdu-ocr", "chars": 0})
                    os.remove(txt)
                    done_stats["deferred"] += 1
                    print("DEFER-URDU", b["id"])
            except Exception as e:
                print("FAIL", b["id"], str(e)[:80])
            continue
        meta = read_meta(b["id"])
        if meta.get("method") == "text":
            continue
        txt = os.path.join(tempfile.gettempdir(), f"{b['id']}.txt")
        try:
            if not meta.get("pages_done"):
                if os.path.exists(txt):
                    os.remove(txt)
            else:
                # download existing partial text to resume appending
                p = api.hf_hub_download(HF_DATASET, f"texts/{b['id']}.txt", repo_type="dataset")
                with open(p, "rb") as src, open(txt, "wb") as dst:
                    dst.write(src.read())
            before = meta.get("pages_done", 0)
            meta = ocr_book(b, meta, txt)
            upload(b["id"], txt, meta)
            os.remove(txt)
            if meta["pages_done"] >= meta["pages"]:
                done_stats["ocr_done"] += 1
            else:
                done_stats["ocr_partial"] += 1
            print("OCR", b["id"], before, "->", meta["pages_done"], "/", meta["pages"])
        except Exception as e:
            print("FAIL", b["id"], str(e)[:80])
            done_stats["failed"] += 1

    print("SUMMARY " + json.dumps(done_stats))


if __name__ == "__main__":
    main()
