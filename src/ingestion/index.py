"""Turn chunks into numbers (embeddings) and store them in ChromaDB."""
from __future__ import annotations

from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.ingestion.chunk import Chunk

# bge models work best when QUESTIONS start with this sentence.
# Chunks are stored without it.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    """Loads the embedding model once and turns text into numbers."""

    def __init__(self, model_name: str = settings.embedding_model):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)  # downloads ~130 MB the first time

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # normalize=True -> every vector has length 1, so cosine similarity is simple
        vecs = self.model.encode(
            texts,
            batch_size=settings.embed_batch_size,  # 32 chunks at a time
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return vecs.tolist()

    def embed_query(self, query: str) -> list[float]:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.model.encode(prefix + query, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)  # open the database only once
def get_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(          # "Persistent" = saved to disk
        path=str(settings.chroma_dir),            # data/chroma
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=settings.collection_name,            # "sec_10k"
        metadata={"hnsw:space": "cosine"},        # measure closeness with cosine similarity
    )


def index_chunks(chunks: list[Chunk], embedder: Embedder, batch_size: int = 500) -> None:
    collection = get_collection()

    # Delete old chunks of these reports first, so running again never makes duplicates
    for doc_id in {c.doc_id for c in chunks}:
        collection.delete(where={"doc_id": doc_id})

    # Save in batches of 500
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=embedder.embed_documents([c.text for c in batch]),
            metadatas=[c.metadata() for c in batch],
        )