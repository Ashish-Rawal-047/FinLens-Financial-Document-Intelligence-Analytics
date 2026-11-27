"""Reproducible SEC EDGAR 10-K acquisition and verified sample PDF/HTML builder."""

import html as html_lib
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from bs4 import BeautifulSoup, Tag
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config.logging_config import get_logger
from config.settings import get_settings

logger = get_logger(__name__)

SEC_HEADERS = {"User-Agent": "FinLensResearch/1.0 (ashish.rawal@finlens-research.org)"}

TARGET_COMPANIES: Dict[str, Dict[str, str]] = {
    "apple": {"cik": "0000320193", "name": "Apple Inc.", "ticker": "AAPL"},
    "microsoft": {"cik": "0000789019", "name": "Microsoft Corporation", "ticker": "MSFT"},
    "nvidia": {"cik": "0001045810", "name": "NVIDIA Corporation", "ticker": "NVDA"},
}


def fetch_latest_10k_url(cik: str) -> Tuple[str, str]:
    """Fetch filing date and primary HTML document URL for the latest Form 10-K."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=SEC_HEADERS, timeout=20)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]
    for idx, form in enumerate(recent["form"]):
        if form == "10-K":
            acc = recent["accessionNumber"][idx].replace("-", "")
            doc = recent["primaryDocument"][idx]
            filing_date = recent["filingDate"][idx]
            return filing_date, f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}"
    raise RuntimeError(f"No 10-K filing found for CIK {cik}")


def download_sec_10k_html(company_key: str, output_dir: Path) -> Path:
    """Download the latest official SEC EDGAR 10-K HTML filing for a company."""
    info = TARGET_COMPANIES[company_key]
    filing_date, doc_url = fetch_latest_10k_url(info["cik"])
    fy = filing_date[:4]
    out_path = output_dir / f"{info['ticker'].lower()}_10k_{fy}_raw.html"
    if not out_path.exists():
        logger.info("Downloading %s 10-K (%s) from %s", info["name"], filing_date, doc_url)
        resp = requests.get(doc_url, headers=SEC_HEADERS, timeout=60)
        resp.raise_for_status()
        out_path.write_bytes(resp.content)
    return out_path


def _clean_sec_table_grid(tbl: Tag) -> List[List[str]]:
    """
    Parse an SEC EDGAR inline-XBRL <table> preserving column alignment,
    expanding colspan/rowspan, and merging split '$', '%', and '()' cells.
    """
    raw_grid: List[List[str]] = []
    span_grid: Dict[Tuple[int, int], str] = {}

    for r_idx, tr in enumerate(tbl.find_all("tr")):
        row: List[str] = []
        c_idx = 0
        for td in tr.find_all(["th", "td"]):
            while (r_idx, c_idx) in span_grid:
                row.append(span_grid.pop((r_idx, c_idx)))
                c_idx += 1

            txt = re.sub(r"\s+", " ", td.get_text(" ", strip=True)).strip()
            colspan = int(td.get("colspan", 1) or 1)
            rowspan = int(td.get("rowspan", 1) or 1)
            for dc in range(colspan):
                val = txt if dc == 0 else ""
                row.append(val)
                for dr in range(1, rowspan):
                    span_grid[(r_idx + dr, c_idx + dc)] = val
            c_idx += colspan

        while (r_idx, c_idx) in span_grid:
            row.append(span_grid.pop((r_idx, c_idx)))
            c_idx += 1

        if any(row):
            raw_grid.append(row)

    if not raw_grid:
        return []

    max_cols = max(len(r) for r in raw_grid)
    padded = [r + [""] * (max_cols - len(r)) for r in raw_grid]

    # Merge split SEC currency / percent / paren cells per row so numbers stay aligned under headers
    for r in padded:
        for c in range(max_cols - 1):
            tok = r[c].strip()
            nxt = r[c + 1].strip()
            if tok in {"$", "US$", "€", "£", "$(", "$ ("} and nxt:
                r[c] = f"{tok}{nxt}"
                r[c + 1] = ""
        for c in range(1, max_cols):
            tok = r[c].strip()
            prv = r[c - 1].strip()
            if tok in {"%", ")%", ")", "%)"} and prv:
                r[c - 1] = f"{prv}{tok}"
                r[c] = ""

    # Coalesce mutually-exclusive adjacent sub-columns (SEC colspan padding pattern)
    if len(padded) >= 3:
        changed = True
        while changed:
            changed = False
            cur_cols = len(padded[0])
            for c in range(cur_cols - 1):
                body_rows = padded[1:]
                both_filled = any(r[c] and r[c + 1] for r in body_rows)
                if not both_filled and (not padded[0][c + 1] or padded[0][c] == padded[0][c + 1]):
                    for r in padded:
                        if not r[c] and r[c + 1]:
                            r[c] = r[c + 1]
                        r[c + 1] = ""
                    keep = [j for j in range(cur_cols) if any(r[j] for r in padded)]
                    padded = [[r[j] for j in keep] for r in padded]
                    changed = True
                    break

    # Drop columns that are completely empty after merging
    cur_cols = len(padded[0])
    keep_cols = [c for c in range(cur_cols) if any(r[c] for r in padded)]
    cleaned = [[r[c] for c in keep_cols] for r in padded]

    # Clean stray spaces inside parenthesized negatives like "$( 259 )" or "( 259 )"
    for r in cleaned:
        for i, val in enumerate(r):
            val = re.sub(r"\(\s+", "(", val)
            val = re.sub(r"\s+\)", ")", val)
            val = re.sub(r"\$\s+", "$", val)
            r[i] = val.strip()

    return [r for r in cleaned if any(r)]


def extract_clean_10k_financial_html(
    raw_html_path: Path,
    company_name: str,
    ticker: str,
    output_html_path: Path,
    max_tables: int = 16,
) -> Path:
    """
    Extract key financial statement and MD&A tables from an SEC inline-XBRL 10-K
    into a clean, well-aligned HTML report preserving headers, units, and signs.
    """
    html = raw_html_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html, "lxml")

    keywords = (
        "consolidated statements of operations",
        "consolidated statements of income",
        "consolidated balance sheets",
        "consolidated statements of cash flows",
        "net sales",
        "operating income",
        "total revenue",
        "gross margin",
        "research and development",
        "cash and cash equivalents",
        "operating activities",
        "americas",
        "intelligent cloud",
        "data center",
    )

    selected_blocks: List[str] = []
    seen_sigs = set()
    table_count = 0

    for tbl in soup.find_all("table"):
        if tbl.find("table") is not None:
            continue
        txt = re.sub(r"\s+", " ", tbl.get_text(" ", strip=True))
        if len(txt) < 100 or len(txt) > 12000:
            continue
        low = txt.lower()
        if "index to consolidated financial statements" in low or "report of independent registered" in low:
            continue
        if sum(ch.isdigit() for ch in txt) < 15:
            continue
        if not any(kw in low for kw in keywords):
            continue

        grid = _clean_sec_table_grid(tbl)
        if len(grid) < 4 or len(grid[0]) < 3:
            continue

        # Capture preceding heading/paragraph context
        prev_texts: List[str] = []
        curr = tbl.find_previous(["p", "div", "span", "b", "strong"])
        steps = 0
        while curr is not None and steps < 6 and len(prev_texts) < 3:
            ptxt = re.sub(r"\s+", " ", curr.get_text(" ", strip=True))
            if 5 < len(ptxt) < 220 and ptxt not in prev_texts:
                prev_texts.append(ptxt)
            curr = curr.find_previous(["p", "div"])
            steps += 1
        prev_texts.reverse()

        sig = "|".join(grid[0][:3]) + "|" + "|".join(grid[1][:3])
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        rows_html = []
        for r_idx, row in enumerate(grid):
            tag_name = "th" if r_idx == 0 else "td"
            row_tds = "".join(
                f"<{tag_name}>{html_lib.escape(c)}</{tag_name}>" for c in row
            )
            rows_html.append(f"<tr>{row_tds}</tr>")

        heading = prev_texts[0] if prev_texts else f"{company_name} Financial Schedule {table_count + 1}"
        context_paras = "".join(
            f"<p>{html_lib.escape(p)}</p>" for p in prev_texts[1:]
        )
        selected_blocks.append(
            f"<section data-page='{table_count + 1}'>"
            f"<h2>{html_lib.escape(heading)}</h2>"
            f"{context_paras}"
            f"<table border='1'>{''.join(rows_html)}</table>"
            f"</section><hr/>"
        )
        table_count += 1
        if table_count >= max_tables:
            break

    clean_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{html_lib.escape(company_name)} ({ticker}) Form 10-K Financial Extract</title>"
        "</head><body>"
        f"<h1>{html_lib.escape(company_name)} ({ticker}) — Form 10-K Financial Statements &amp; Disclosures</h1>"
        + "\n".join(selected_blocks)
        + "</body></html>"
    )
    output_html_path.write_text(clean_html, encoding="utf-8")
    logger.info(
        "Extracted %d aligned financial tables from %s into %s",
        table_count,
        raw_html_path.name,
        output_html_path.name,
    )
    return output_html_path


def create_sample_pdf_from_html(html_path: Path, pdf_path: Path, title: str) -> Path:
    """Render an extracted financial HTML document into a multi-page PDF with real PDF tables."""
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "lxml")
    styles = getSampleStyleSheet()
    story = [Paragraph(html_lib.escape(title), styles["Title"]), Spacer(1, 12)]

    for sec in soup.find_all("section"):
        h2 = sec.find("h2")
        if h2:
            story.append(Paragraph(html_lib.escape(h2.get_text(" ", strip=True)), styles["Heading2"]))
            story.append(Spacer(1, 6))
        for p in sec.find_all("p"):
            story.append(Paragraph(html_lib.escape(p.get_text(" ", strip=True)), styles["BodyText"]))
            story.append(Spacer(1, 4))
        tbl = sec.find("table")
        if tbl:
            rows = []
            for tr in tbl.find_all("tr"):
                row = [td.get_text(" ", strip=True)[:55] for td in tr.find_all(["th", "td"])]
                if row:
                    rows.append(row)
            if rows:
                max_c = max(len(r) for r in rows)
                norm_rows = [r + [""] * (max_c - len(r)) for r in rows]
                col_w = [180] + [max(50, int(340 / max(1, max_c - 1)))] * (max_c - 1)
                t = Table(norm_rows[:30], colWidths=col_w[:max_c], repeatRows=1)
                t.setStyle(
                    TableStyle(
                        [
                            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ]
                    )
                )
                story.append(t)
        story.append(PageBreak())

    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter)
    doc.build(story)
    return pdf_path


def main() -> None:
    settings = get_settings()
    raw_dir = settings.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for key, info in TARGET_COMPANIES.items():
        try:
            raw_html = download_sec_10k_html(key, raw_dir)
            fy = raw_html.stem.split("_")[-2]
            clean_html = raw_dir / f"{info['ticker'].lower()}_10k_{fy}_clean.html"
            extract_clean_10k_financial_html(
                raw_html, info["name"], info["ticker"], clean_html
            )
            pdf_out = raw_dir / f"{info['ticker'].lower()}_10k_{fy}.pdf"
            create_sample_pdf_from_html(
                clean_html, pdf_out, f"{info['name']} Form 10-K ({fy})"
            )
            manifest[key] = {
                "company_name": info["name"],
                "ticker": info["ticker"],
                "fiscal_year": fy,
                "clean_html": str(clean_html.relative_to(settings.base_dir)),
                "pdf": str(pdf_out.relative_to(settings.base_dir)),
            }
        except Exception as exc:
            logger.error("Failed acquiring %s: %s", key, exc)

    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
