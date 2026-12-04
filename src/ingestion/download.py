"""Download the latest 10-K for each company from SEC.

Run:  python -m src.ingestion.download            (all 15)
      python -m src.ingestion.download AAPL MSFT  (only these)
"""
from __future__ import annotations

import sys

from sec_edgar_downloader import Downloader

from src.config import COMPANIES, settings


def download_10ks(tickers: list[str]) -> None:
    # Stop if name/email are missing: SEC blocks unknown downloaders
    if not settings.sec_user_name or not settings.sec_user_email:
        sys.exit("Set SEC_USER_NAME and SEC_USER_EMAIL in .env first.")

    # Make the data/raw folder if it does not exist
    settings.raw_dir.mkdir(parents=True, exist_ok=True)

    # Create the downloader with your name, email, and save folder
    dl = Downloader(settings.sec_user_name, settings.sec_user_email, settings.raw_dir)

    for ticker in tickers:
        # limit=1               -> only the newest report
        # download_details=True -> also save the readable HTML report
        n = dl.get("10-K", ticker, limit=1, download_details=True)
        status = "ok" if n else "NOTHING FOUND"
        print(f"{ticker:6s} {COMPANIES.get(ticker, ''):16s} {status}")


if __name__ == "__main__":
    # If you type tickers after the command, use them. Otherwise use all 15.
    requested = [t.upper() for t in sys.argv[1:]] or list(COMPANIES)
    download_10ks(requested)