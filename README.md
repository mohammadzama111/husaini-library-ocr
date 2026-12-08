# husaini-library-ocr

Free, open-source text extraction and OCR for the Husaini Library book collection.

- Reads the public book list from the library API (read-only).
- Books that already have a text layer: text is extracted with poppler `pdftotext` (fast, accurate).
- Scanned Arabic books: OCR with Tesseract (`ara`), page by page, resumable.
- Output text goes to the PRIVATE Hugging Face dataset `husainilibrary/husaini-library-texts` (additive; PDFs are never modified). Extracted text must never be committed to this public repo or any public place.
- Only books currently live in the public library are processed; held/review titles are never touched.
- Runs on GitHub Actions free tier (public repo), a few books per run.

## Honest limits
- Urdu Nastaliq OCR with Tesseract is too poor to use; Urdu scanned books are skipped for now (`deferred-urdu-ocr`).
- OCR speed on free CPU: roughly 4-8 seconds per page.
- OCR text may contain errors; always check the original PDF page before quoting.

## Secrets
Only `HF_TOKEN` (write access to the dataset), stored as a GitHub Actions secret. No other credentials. The Supabase key used is the public anon key already exposed by the library website, used read-only.
