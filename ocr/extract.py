#!/usr/bin/env python3
"""Husaini Library text extraction + OCR worker (free tier, resumable).

Per run:
  1. Fetch the public book list (id, title, file_url, category) from Supabase REST (anon key, read-only).
  2. List existing texts/ files in the PRIVATE HF dataset -> already-done set + per-book OCR progress.
  3. Pass A: extract embedded text (pdftotext) for up to TEXT_BATCH books that have a text layer.
  4. Pass B (remaining time): OCR Arabic scanned books page by page (tesseract ara),
     checkpointing after every CHECKPOINT_EVERY pages, until TIME_BUDGET_S runs out.
Urdu-script scanned books are skipped (tesseract Nastaliq quality is unusable) and marked deferred.

Outputs (PRIVATE HF dataset husainilibrary/husaini-library-texts):
  texts/<id>.txt   extracted/OCR text, one form-feed separated page per PDF page
  texts/<id>.json  {"pages": n, "pages_done": n, "method": "text"|"ocr-ara"|"deferred-urdu-ocr"|"failed", "chars": n}

HF allows ~128 commits/hour: all output is staged locally and flushed as ONE
upload_folder commit (plus one commit per OCR checkpoint for long books).
"""
import json, os, subprocess, sys, tempfile, time, urllib.request

SUPA_URL = "https://ruwtcyjaqwujtlncpure.supabase.co/rest/v1/books?select=id,title,category,file_url&order=id"
SUPA_KEY = os.environ.get("SUPABASE_ANON_KEY", "")
HF_DATASET = "husainilibrary/husaini-library-texts"  # PRIVATE - extracted text never goes anywhere public
HF_TOKEN = os.environ["HF_TOKEN"]

TEXT_BATCH = int(os.environ.get("TEXT_BATCH", "60"))        # text-layer books per run
TIME_BUDGET_S = int(os.environ.get("TIME_BUDGET_S", "1500"))  # 25 min total
MIN_CHARS_PER_PAGE = 100                                     # below this -> scanned
CHECKPOINT_EVERY = 25                                        # pages between OCR checkpoints

from huggingface_hub import HfApi
api = HfApi(token=HF_TOKEN)
START = time.time()

STAGE_DIR = tempfile.mkdtemp(prefix="hfstage_")


def flush():
    """Upload staged files as commits of at most 200 files; retry once after 60s on failure."""
    files = sorted(os.listdir(STAGE_DIR))
    for i in range(0, len(files), 200):
        chunk = files[i:i + 200]
        d = tempfile.mkdtemp(prefix="hfchunk_")
        for f in chunk:
            os.rename(os.path.join(STAGE_DIR, f), os.path.join(d, f))
        for attempt in (1, 2):
            try:
                api.upload_folder(folder_path=d, path_in_repo="texts",
                                  repo_id=HF_DATASET, repo_type="dataset")
                break
            except Exception as e:
                print("FLUSH FAIL", str(e)[:150])
                if attempt == 2:
                    raise
                time.sleep(60)


def upload(book_id, txt_path, meta):
    """Stage texts/<id>.txt and texts/<id>.json for the next flush (no commit here)."""
    with open(txt_path, "rb") as f:
        data = f.read()
    # sanitize to clean UTF-8 text: HF rejects commits whose .txt files look binary
    s = data.decode("utf-8", errors="ignore")
    s = "".join(ch if (ch >= " " or ch in "\n\t\r\f") else " " for ch in s)
    data = s.encode("utf-8")
    with open(os.path.join(STAGE_DIR, book_id + ".txt"), "wb") as f:
        f.write(data)
    with open(os.path.join(STAGE_DIR, book_id + ".json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False)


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
        full = subprocess.run(["pdftotext", pdf, "-"], capture_output=True, text=True).stdout
        return full, pages


def lang_for(book):
    cat = (book.get("category") or "").lower()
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
        mode = "a" if pages_done else "w"
        with open(txt_path, mode, encoding="utf-8") as out:
            p = pages_done + 1
            while p <= pages and time.time() - START < TIME_BUDGET_S:
                subprocess.run(["pdftoppm", "-f", str(p), "-l", str(p), "-r", "300",
                                "-gray", pdf, os.path.join(d, "pg")], capture_output=True)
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
                    flush()  # one commit per checkpoint
        meta.update(pages=pages, pages_done=p - 1, method="ocr-ara",
                    chars=os.path.getsize(txt_path))
        return meta


def main():
    books = fetch_books()
    txts, metas = dataset_texts()
    done_stats = {"text": 0, "ocr_partial": 0, "ocr_done": 0, "deferred": 0, "failed": 0}

    # Pass A: text-layer extraction (staged, single commit at flush)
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
            txt = os.path.join(tempfile.gettempdir(), b["id"] + ".txt")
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
                txt = os.path.join(tempfile.gettempdir(), b["id"] + ".txt")
                open(txt, "w").close()
                upload(b["id"], txt, {"pages": 0, "pages_done": 0,
                                      "method": "failed", "chars": 0, "error": str(e)[:200]})
                os.remove(txt)
            except Exception:
                pass
            done_stats["failed"] += 1
    flush()

    # Pass B: OCR (Arabic only) for scanned books; probe cap bounds runtime
    PROBE_BATCH = int(os.environ.get("PROBE_BATCH", "120"))
    probed = 0
    for b in books:
        if time.time() - START > TIME_BUDGET_S or probed >= PROBE_BATCH:
            break
        m0 = read_meta(b["id"]) if (b["id"] in txts or b["id"] in metas) else {}
        if m0 and m0.get("pages_done", 0) >= m0.get("pages", 1):
            continue
        if m0.get("method") in ("deferred-urdu-ocr", "failed", "text"):
            continue
        if lang_for(b) != "ara":
            # probe once: only mark deferred if it is actually scanned
            if m0:
                continue
            probed += 1
            try:
                full, pages = extract_text_layer(b)
                if full is None:
                    txt = os.path.join(tempfile.gettempdir(), b["id"] + ".txt")
                    open(txt, "w").close()
                    upload(b["id"], txt, {"pages": pages, "pages_done": 0,
                                          "method": "deferred-urdu-ocr", "chars": 0})
                    os.remove(txt)
                    done_stats["deferred"] += 1
                    print("DEFER-URDU", b["id"])
                else:
                    txt = os.path.join(tempfile.gettempdir(), b["id"] + ".txt")
                    with open(txt, "w") as f:
                        f.write(full)
                    upload(b["id"], txt, {"pages": pages, "pages_done": pages,
                                          "method": "text", "chars": len(full)})
                    os.remove(txt)
                    done_stats["text"] += 1
                    print("TEXT", b["id"], pages, "pages", len(full), "chars")
            except Exception as e:
                print("FAIL", b["id"], str(e)[:80])
            continue
        meta = read_meta(b["id"])
        if meta.get("method") == "text":
            continue
        txt = os.path.join(tempfile.gettempdir(), b["id"] + ".txt")
        try:
            if meta.get("pages_done"):
                p = api.hf_hub_download(HF_DATASET, "texts/" + b["id"] + ".txt", repo_type="dataset")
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

    flush()
    print("SUMMARY " + json.dumps(done_stats))


if __name__ == "__main__":
    main()
