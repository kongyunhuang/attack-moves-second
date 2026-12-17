"""
build_report.py, the technical report as a PDF, the long form of the README with the method and the known issues as appendices
============================
Joins report.md (the report's text) with docs/METHOD.md and KNOWN_ISSUES.md as Appendix A and B (their headings one level down, their
text unchanged), turns it into one self-contained HTML page with pandoc (report.css for the layout, the figures from docs/figures/
embedded), and prints that page as an A4 PDF with headless Chrome (Playwright; the bundled Chromium when Chrome is not installed),
then writes the authors, title and subject into the PDF's document information (set_info). The numbers in report.md are checked by python -m acup.verify numbers, which reads each sentence that quotes one (REPORT_TEXT).

Input   tools/report/report.md, report.css; docs/METHOD.md, KNOWN_ISSUES.md; docs/figures/fig1_pitch.png, fig2_intervals.png
Output  docs/technical_report.pdf (or --out <file>)

Usage
  pip install -e .[figures] && python -m playwright install chromium     (once; pandoc 3 must be installed too)
  python tools/report/build_report.py
  python tools/report/build_report.py --out <file.pdf> --docs <folder with METHOD.md and KNOWN_ISSUES.md>
"""
import argparse
import asyncio
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FOOTER = '<div style="font-size:8px;width:100%;text-align:center;color:#888"><span class="pageNumber"></span> / <span class="totalPages"></span></div>'


def appendix(md, title):
    """An appendix from a document of the repository, its first heading replaced by the appendix title and the rest one level down."""
    lines = md.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    body = "\n".join(("#" + line) if re.match(r"^#{1,5} ", line) else line for line in lines)
    return f'\n\n<div class="appendix-break"></div>\n\n# {title}\n\n{body}\n'


INFO = {"Title": "The attack moves second",
        "Author": "Kongyun Huang and Xudong Yang",
        "Subject": "Technical report. A stress test for defensive positioning advice, and a plan built to pass it.",
        "Creator": "tools/report/build_report.py (pandoc and Chromium)",
        "Producer": "Chromium"}


def _pdf_string(s):
    return "(" + s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ")"


def set_info(pdf, fields=INFO):
    """Replace the document information dictionary of a PDF with a classic cross-reference table (as Chromium writes it) by
    fields, keeping its dates, and shift the cross-reference offsets after it, so the pages and their text are untouched."""
    b = pdf.read_bytes()
    t = re.search(rb"trailer\s*<<(.*?)>>\s*startxref\s*(\d+)\s*%%EOF\s*$", b, re.S)
    n = int(re.search(rb"/Info (\d+) 0 R", t.group(1)).group(1))
    sx = int(t.group(2))
    o = re.search(rb"(?:^|\n)(%d 0 obj\s*<<(.*?)>>\s*endobj)" % n, b, re.S)
    start, end = o.start(1), o.end(1)
    dates = re.findall(rb"/(?:CreationDate|ModDate) \([^)]*\)", o.group(2))
    body = "".join(f"/{k} {_pdf_string(v)}\n" for k, v in fields.items()).encode("latin-1") + b"\n".join(dates)
    new = b"%d 0 obj\n<<" % n + body + b">>\nendobj"
    delta = len(new) - (end - start)
    x = re.match(rb"xref\s*\n0 (\d+)\s*\n", b[sx:])
    entries = re.findall(rb"(\d{10}) (\d{5}) ([nf])", b[sx + x.end():sx + x.end() + 20 * int(x.group(1)) + 20])[:int(x.group(1))]
    rows = [b"%010d %s %s \n" % (int(off) + (delta if kind == b"n" and int(off) > start else 0), gen, kind) for off, gen, kind in entries]
    trailer = b"trailer\n<<" + t.group(1).strip() + b">>\nstartxref\n%d\n%%%%EOF\n" % (sx + delta)
    pdf.write_bytes(b[:start] + new + b[end:sx] + b"xref\n0 %d\n" % len(rows) + b"".join(rows) + trailer)


async def print_pdf(html, out):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        try:
            b = await p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            b = await p.chromium.launch(headless=True)
        pg = await b.new_page()
        await pg.goto(html.as_uri())
        await pg.wait_for_timeout(500)
        await pg.pdf(path=str(out), format="A4", print_background=True, display_header_footer=True, header_template="<span></span>",
                     footer_template=FOOTER, margin={"top": "18mm", "bottom": "18mm", "left": "17mm", "right": "17mm"})
        await b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "docs" / "technical_report.pdf"), help="the PDF (default docs/technical_report.pdf)")
    ap.add_argument("--docs", default=None, help="a folder with METHOD.md and KNOWN_ISSUES.md to use instead of the repository's")
    a = ap.parse_args()
    method = Path(a.docs) / "METHOD.md" if a.docs else REPO / "docs" / "METHOD.md"
    issues = Path(a.docs) / "KNOWN_ISSUES.md" if a.docs else REPO / "KNOWN_ISSUES.md"
    md = (HERE / "report.md").read_text(encoding="utf-8")
    md += appendix(method.read_text(encoding="utf-8"), "Appendix A. Method (docs/METHOD.md)")
    md += appendix(issues.read_text(encoding="utf-8"), "Appendix B. Known issues (KNOWN_ISSUES.md)")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        src, html = Path(tmp) / "report.md", Path(tmp) / "technical_report.html"
        src.write_text(md, encoding="utf-8")
        subprocess.run(["pandoc", str(src), "-o", str(html), "--standalone", "--embed-resources", "--css", str(HERE / "report.css"),
                        "--metadata", "lang=en", "--resource-path", f"{HERE}:{REPO / 'docs'}"], check=True)
        asyncio.run(print_pdf(html, out))
    set_info(out)   # the authors, title and subject, and neutral names for the tools that made it
    print("saved", out)


if __name__ == "__main__":
    main()
