"""Run everything: parse -> chunk -> save to file -> embed -> store in ChromaDB.

Run:  python -m src.ingestion.ingest            (all companies)
      python -m src.ingestion.ingest AAPL NVDA  (only these)
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import asdict

from src.config import settings
from src.ingestion.chunk import build_splitter, chunk_document
from src.ingestion.index import Embedder, index_chunks
from src.ingestion.parse import find_latest_filings, parse_sec_filing


def main(only: list[str]) -> None:
    t0 = time.time()

    # 1. Find the downloaded reports
    filings = find_latest_filings(settings.raw_dir)
    if only:
        filings = {t: p for t, p in filings.items() if t in only}
    if not filings:
        sys.exit("No filings found. Run `python -m src.ingestion.download` first.")

    # 2. Parse + chunk each report
    splitter = build_splitter()
    all_chunks = []
    for ticker, folder in filings.items():
        doc = parse_sec_filing(folder, ticker)
        chunks = chunk_document(doc, splitter)
        all_chunks.extend(chunks)
        print(f"{doc.doc_id:14s} sections={len(doc.sections):3d} chunks={len(chunks):4d}")

    # 3. Save all chunks to a file (one chunk per line), easy to open and read.
    #    If we only ran some companies, keep the other companies' chunks.
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    new_ids = {c.doc_id for c in all_chunks}
    kept = []
    if only and settings.chunks_path.exists():
        with settings.chunks_path.open(encoding="utf-8") as f:
            kept = [line for line in f if json.loads(line)["doc_id"] not in new_ids]
    with settings.chunks_path.open("w", encoding="utf-8") as f:
        f.writelines(kept)
        for c in all_chunks:
            f.write(json.dumps(asdict(c)) + "\n")

    # 4. Embed + store in ChromaDB
    print(f"\nEmbedding {len(all_chunks)} chunks with {settings.embedding_model} ...")
    index_chunks(all_chunks, Embedder())

    per_ticker = Counter(c.ticker for c in all_chunks)
    print(f"\nDone in {time.time() - t0:.0f}s. {len(all_chunks)} chunks across {len(per_ticker)} filings.")


if __name__ == "__main__":
    main([t.upper() for t in sys.argv[1:]])