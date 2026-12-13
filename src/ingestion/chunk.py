from __future__ import annotations

from dataclasses import asdict, dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from src.config import settings
from src.ingestion.parse import ParsedDocument


@dataclass
class Chunk:
    chunk_id: str      # unique ID, e.g. "AAPL-FY2026-0042"
    text: str          # label line + the chunk text
    doc_id: str        # which report, e.g. "AAPL-FY2026"
    ticker: str
    company: str
    fiscal_year: int
    section: str       # e.g. "Item 1A. Risk Factors"
    page: int          # 0 for SEC reports (no pages)
    chunk_index: int   # position in the report: 0, 1, 2, ...
    source_url: str    # link to the report on sec.gov

    def metadata(self) -> dict:
        """Everything except the text and ID: stored next to the chunk in ChromaDB."""
        d = asdict(self)
        d.pop("text")
        d.pop("chunk_id")
        return d


def build_splitter(tokenizer=None) -> RecursiveCharacterTextSplitter:
    # Use the SAME tokenizer as the embedding model, so our token count matches its limit
    tokenizer = tokenizer or AutoTokenizer.from_pretrained(settings.embedding_model)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=settings.chunk_size_tokens,        # 450 tokens max
        chunk_overlap=settings.chunk_overlap_tokens,  # 75 tokens shared with the previous chunk
        # Try to cut at a paragraph first, then a line, then a sentence, then a word
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_document(doc: ParsedDocument, splitter: RecursiveCharacterTextSplitter) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        # The label line at the top of every chunk
        header = f"{doc.company} ({doc.ticker}) 10-K FY{doc.fiscal_year} | {section.title}"
        for piece in splitter.split_text(section.text):
            if len(piece.strip()) <= 50:
                continue  # skip tiny leftover bits: no useful information
            i = len(chunks)
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}-{i:04d}",
                text=f"{header}\n{piece}",
                doc_id=doc.doc_id,
                ticker=doc.ticker,
                company=doc.company,
                fiscal_year=doc.fiscal_year,
                section=section.title,
                page=section.page,
                chunk_index=i,
                source_url=doc.source_url,
            ))
    return chunks