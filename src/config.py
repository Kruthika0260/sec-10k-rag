"""All project settings in one place."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads the .env file

# Stop ChromaDB from sending usage data
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# The main project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The 15 companies we use
COMPANIES: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "GOOGL": "Alphabet",
    "META": "Meta Platforms",
    "AMZN": "Amazon",
    "TSLA": "Tesla",
    "PLTR": "Palantir",
    "SNOW": "Snowflake",
    "CRM": "Salesforce",
    "ORCL": "Oracle",
    "ADBE": "Adobe",
    "AMD": "AMD",
    "NFLX": "Netflix",
    "QCOM": "Qualcomm",
}


@dataclass(frozen=True)
class Settings:
    # Where files are saved
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    collection_name: str = "sec_10k"

    # SEC needs your name and email
    sec_user_name: str = os.getenv("SEC_USER_NAME", "")
    sec_user_email: str = os.getenv("SEC_USER_EMAIL", "")

    # Model that turns text into numbers (embeddings)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    chunk_size_tokens: int = int(os.getenv("CHUNK_SIZE_TOKENS", "450"))
    chunk_overlap_tokens: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "75"))
    embed_batch_size: int = 32

    # AI keys (used from Day 3)
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""))

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"


settings = Settings()