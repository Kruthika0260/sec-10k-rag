"""Day 1 final check. Run: python -m scripts.verify_day1"""
from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from src.config import COMPANIES, settings
from src.ingestion.index import Embedder, get_collection
from src.ingestion.parse import find_latest_filings

KEY_SECTIONS = ["Item 1. Business", "Item 1A. Risk Factors", "Item 7. Management's Discussion and Analysis"]

# (question, company that MUST appear in the top 5 results)
TEST_QUESTIONS = [
    ("What are Apple's risks related to supply chain and manufacturing in Asia?", "AAPL"),
    ("How much did NVIDIA's data center revenue grow?", "NVDA"),
    ("How does Snowflake charge customers, consumption-based pricing?", "SNOW"),
]

results: list[bool] = []


def check(ok: bool, msg: str) -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}")


def main() -> None:
    # 1. All reports downloaded?
    filings = find_latest_filings(settings.raw_dir)
    missing = sorted(set(COMPANIES) - set(filings))
    check(not missing, f"Downloaded {len(filings)}/{len(COMPANIES)} reports" + (f" (missing: {missing})" if missing else ""))

    # 2. Load chunks from the file
    with settings.chunks_path.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    check(len(chunks) > 0, f"chunks.jsonl has {len(chunks)} chunks")

    # 3. Enough chunks per company?
    by_ticker = Counter(c["ticker"] for c in chunks)
    low = {t: n for t, n in by_ticker.items() if n < 75}
    check(not low, f"Every report has >=75 chunks (min={min(by_ticker.values())}, max={max(by_ticker.values())})" + (f" LOW: {low}" if low else ""))

    # 4. Key sections found?
    sections = defaultdict(set)
    for c in chunks:
        sections[c["ticker"]].add(c["section"])
    gaps = {t: [s for s in KEY_SECTIONS if s not in secs] for t, secs in sections.items()}
    gaps = {t: g for t, g in gaps.items() if g}
    check(not gaps, "Every report has Item 1, 1A and 7" + (f" GAPS: {gaps}" if gaps else ""))

    # 5. Chunk size within model limit?
    tok = AutoTokenizer.from_pretrained(settings.embedding_model)
    sizes = [len(tok.encode(c["text"])) for c in chunks]
    check(max(sizes) <= 512, f"All chunks fit the 512-token limit (max={max(sizes)}, median={int(statistics.median(sizes))})")

    # 6. No duplicate IDs, no empty chunks
    ids = [c["chunk_id"] for c in chunks]
    check(len(ids) == len(set(ids)), "Chunk IDs are unique")
    check(all(len(c["text"].split("\n", 1)[-1]) > 50 for c in chunks), "No near-empty chunks")

    # 7. Database matches the file?
    col = get_collection()
    check(col.count() == len(chunks), f"ChromaDB count ({col.count()}) matches chunks.jsonl ({len(chunks)})")

    # 8. Test searches
    emb = Embedder()
    print("\n--- Test searches (top 3 of 5 shown) ---")
    for question, expected in TEST_QUESTIONS:
        res = col.query(query_embeddings=[emb.embed_query(question)], n_results=5)
        metas, docs, dists = res["metadatas"][0], res["documents"][0], res["distances"][0]
        tickers = [m["ticker"] for m in metas]
        check(expected in tickers, f"'{question[:50]}...' -> {expected} in top 5 {tickers}")
        for m, d, dist in list(zip(metas, docs, dists))[:3]:
            body = d.split("\n", 1)[-1].replace("\n", " ")
            print(f"    score={1 - dist:.3f}  {m['ticker']} | {m['section'][:40]:40s} | {body[:80]}...")
        print()

    print(f"=== {sum(results)}/{len(results)} checks passed ===")


if __name__ == "__main__":
    main()