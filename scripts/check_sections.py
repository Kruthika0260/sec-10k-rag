"""Check that every company's report was split into the key sections.

Run: python -m scripts.check_sections
"""
from src.config import settings
from src.ingestion.parse import find_latest_filings, parse_sec_filing

# The 3 sections every 10-K must have
KEY_SECTIONS = {
    "Item 1": "Item 1. Business",
    "Item 1A": "Item 1A. Risk Factors",
    "Item 7": "Item 7. Management's Discussion and Analysis",
}

filings = find_latest_filings(settings.raw_dir)
print(f"Found {len(filings)} filings\n")

for ticker, folder in filings.items():
    doc = parse_sec_filing(folder, ticker)
    titles = [s.title for s in doc.sections]
    missing = [short for short, full in KEY_SECTIONS.items() if full not in titles]
    status = "OK" if not missing else f"MISSING {missing}"
    print(f"{doc.doc_id:14s} sections={len(doc.sections):3d}  {status}")