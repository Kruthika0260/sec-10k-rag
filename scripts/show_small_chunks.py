"""Show chunks that have almost no text. Run: python -m scripts.show_small_chunks"""
import json

from src.config import settings

with settings.chunks_path.open(encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

small = [c for c in chunks if len(c["text"].split("\n", 1)[-1]) <= 50]
print(f"{len(small)} tiny chunks out of {len(chunks)}\n")
for c in small:
    body = c["text"].split("\n", 1)[-1]
    print(f"{c['chunk_id']:20s} {c['section'][:35]:35s} -> {body!r}")