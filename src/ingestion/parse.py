"""Clean the 10-K HTML and split it into sections (Item 1, Item 1A, ...)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import warnings

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning
from pypdf import PdfReader

# SEC reports are XHTML. The HTML parser reads them fine, so hide this warning.
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

from src.config import COMPANIES


# ---------- Simple containers for our data ----------

@dataclass
class Section:
    title: str      # e.g. "Item 1A. Risk Factors"
    text: str       # the clean text of that section
    page: int = 0   # only used for PDFs; 0 = no page number


@dataclass
class ParsedDocument:
    doc_id: str     # e.g. "AAPL-FY2025"
    ticker: str     # e.g. "AAPL"
    company: str    # e.g. "Apple"
    fiscal_year: int
    filed_date: str
    source_url: str # link to the report on sec.gov
    sections: list[Section] = field(default_factory=list)


# ---------- The standard 10-K section names ----------

ITEM_TITLES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity", "2": "Properties", "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures", "5": "Market for Registrant's Common Equity",
    "6": "[Reserved]", "7": "Management's Discussion and Analysis",
    "7A": "Quantitative and Qualitative Disclosures About Market Risk",
    "8": "Financial Statements and Supplementary Data",
    "9": "Changes in and Disagreements with Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information",
    "9C": "Disclosure Regarding Foreign Jurisdictions that Prevent Inspections",
    "10": "Directors, Executive Officers and Corporate Governance",
    "11": "Executive Compensation", "12": "Security Ownership",
    "13": "Certain Relationships and Related Transactions",
    "14": "Principal Accountant Fees and Services",
    "15": "Exhibits and Financial Statement Schedules", "16": "Form 10-K Summary",
}

# Pattern that finds a section title line like "Item 1A. Risk Factors"
ITEM_RE = re.compile(r"^\s*item\s*(\d{1,2}[a-c]?)\s*[.:\-\u2014\u2013|]?\s*(.*)$", re.IGNORECASE)

# HTML tags that start a new line (paragraphs, rows, etc.)
BLOCK_TAGS = ["p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]


# ---------- Cleaning the HTML ----------

def _table_to_text(table: Tag) -> str:
    """Turn a table into lines like 'Revenue | $394,328 | $383,285'."""
    rows = []
    for tr in table.find_all("tr"):
        cells = [td.get_text(" ", strip=True) for td in tr.find_all(["td", "th"])]
        cells = [c for c in cells if c]          # drop empty boxes
        if not cells:
            continue
        row = " | ".join(cells)
        row = re.sub(r"\$ \| ", "$", row)        # "$ | 1,234" -> "$1,234"
        row = re.sub(r" \| ([)%])", r"\1", row)  # "(12 | )"  -> "(12)"
        rows.append(row)
    return "\n".join(rows)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")

    # 1. Remove things that are not real text
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()  # hidden content

    # 2. Turn tables into readable rows
    for table in soup.find_all("table"):
        table.replace_with("\n" + _table_to_text(table) + "\n")

    # 3. Put a line break after each paragraph-like tag
    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after("\n")

    text = soup.get_text().replace("\xa0", " ")

    # 4. Clean each line
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            continue                                     # empty line
        if re.fullmatch(r"\d{1,3}", line):
            continue                                     # page number like "23"
        if line.lower() in {"table of contents", "index"}:
            continue                                     # repeated header link
        lines.append(line)
    return "\n".join(lines)


# ---------- Splitting into sections ----------

# The order sections appear in a real 10-K: "1", "1A", "1B", ... "16"
ITEM_ORDER = list(ITEM_TITLES)


def _split_into_sections(text: str, min_chars: int = 300) -> list[Section]:
    """Cut the text every time we see a line like 'Item 7. ...'.

    The table of contents also lists every item. Two rules handle that:
      1. Sections shorter than min_chars are dropped (TOC lines have no text).
      2. Items in the real report go in order (1, 1A, 2, ...). If we jump
         BACKWARDS (e.g. from Item 16 to Item 1), the text we just collected
         came after the table of contents, so we call it "Introduction".
    """
    sections: list[Section] = []
    title, current_num, buf = "Cover Page", None, []

    def flush(name: str):
        body = "\n".join(buf).strip()
        if len(body) >= min_chars:
            sections.append(Section(title=name, text=body))

    for line in text.splitlines():
        m = ITEM_RE.match(line)
        if m and len(line) < 150 and m.group(1).upper() in ITEM_TITLES:
            num = m.group(1).upper()
            if num == current_num:
                continue  # same item again = repeated page header, not a new section
            went_backwards = (
                current_num is not None
                and ITEM_ORDER.index(num) < ITEM_ORDER.index(current_num)
            )
            flush("Introduction" if went_backwards else title)  # save previous section
            title, current_num, buf = f"Item {num}. {ITEM_TITLES[num]}", num, []
        else:
            buf.append(line)
    flush(title)                                               # save the last section
    return sections


# ---------- Reading report details (year, date, link) ----------

def _read_sec_header(full_submission: Path) -> dict[str, str]:
    head = full_submission.open(encoding="utf-8", errors="ignore").read(20_000)

    def grab(pattern: str) -> str:
        m = re.search(pattern, head)
        return m.group(1).strip() if m else ""

    return {
        "period": grab(r"CONFORMED PERIOD OF REPORT:\s*(\d{8})"),  # end of fiscal year
        "filed": grab(r"FILED AS OF DATE:\s*(\d{8})"),             # date sent to SEC
        "cik": grab(r"CENTRAL INDEX KEY:\s*(\d+)"),                # SEC company ID
        "filename": grab(r"<FILENAME>(.+)"),                       # report file name
    }


def parse_sec_filing(filing_dir: Path, ticker: str) -> ParsedDocument:
    primary = next(filing_dir.glob("primary-document.*"))
    meta = _read_sec_header(filing_dir / "full-submission.txt")

    accession = filing_dir.name
    fiscal_year = int(meta["period"][:4])
    filed = f"{meta['filed'][:4]}-{meta['filed'][4:6]}-{meta['filed'][6:]}"
    url = (
        f"https://www.sec.gov/Archives/edgar/data/{int(meta['cik'])}/"
        f"{accession.replace('-', '')}/{meta['filename']}"
    )

    text = html_to_text(primary.read_text(encoding="utf-8", errors="ignore"))
    return ParsedDocument(
        doc_id=f"{ticker}-FY{fiscal_year}",
        ticker=ticker,
        company=COMPANIES.get(ticker, ticker),
        fiscal_year=fiscal_year,
        filed_date=filed,
        source_url=url,
        sections=_split_into_sections(text),
    )


def find_latest_filings(raw_dir: Path) -> dict[str, Path]:
    """Find the newest downloaded report folder for each company."""
    root = raw_dir / "sec-edgar-filings"
    latest: dict[str, Path] = {}
    for ticker_dir in sorted(root.glob("*")):
        folders = [d for d in (ticker_dir / "10-K").glob("*") if d.is_dir()]
        if folders:
            latest[ticker_dir.name] = max(folders, key=lambda d: d.name.split("-")[1:])
    return latest


# ---------- PDF reader (for user uploads on Day 4) ----------

def parse_pdf(path: Path, ticker: str, company: str, fiscal_year: int) -> ParsedDocument:
    reader = PdfReader(str(path))
    sections = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            sections.append(Section(title=f"Page {i}", text=text, page=i))
    return ParsedDocument(
        doc_id=f"{ticker}-FY{fiscal_year}", ticker=ticker, company=company,
        fiscal_year=fiscal_year, filed_date="", source_url=path.name, sections=sections,
    )