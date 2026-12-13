"""Chunk Apple's report and show a summary. Run: python -m scripts.check_chunks"""
from transformers import AutoTokenizer

from src.config import settings
from src.ingestion.chunk import build_splitter, chunk_document
from src.ingestion.parse import find_latest_filings, parse_sec_filing

tokenizer = AutoTokenizer.from_pretrained(settings.embedding_model)
splitter = build_splitter(tokenizer)

doc = parse_sec_filing(find_latest_filings(settings.raw_dir)["AAPL"], "AAPL")
chunks = chunk_document(doc, splitter)

sizes = [len(tokenizer.encode(c.text)) for c in chunks]
print(f"{doc.doc_id}: {len(chunks)} chunks")
print(f"Biggest chunk: {max(sizes)} tokens (must be 512 or less)")
print(f"Average chunk: {sum(sizes) // len(sizes)} tokens\n")

print("---- Example chunk ----")
example = chunks[len(chunks) // 3]
print(f"ID: {example.chunk_id}   Section: {example.section}")
print(example.text[:600], "...")