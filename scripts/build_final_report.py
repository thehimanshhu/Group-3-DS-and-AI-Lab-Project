"""Build the final report: docs/final_report/final_report.md -> final_report.html -> final_report.pdf.

    python scripts/build_final_report.py            # HTML and PDF
    python scripts/build_final_report.py --html     # HTML only

The PDF is printed from the HTML by headless Chrome or Chromium. The browser is taken from the CHROME environment
variable if set (a full command, e.g. CHROME="flatpak run com.google.Chrome"), otherwise the first of
google-chrome, chromium, chromium-browser or the Chrome flatpak that is installed. Needs the `markdown` package.
"""
import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "final_report"


def to_html(src, out):
    text = src.read_text()
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists", "toc"], output_format="html5")

    # Title page: everything before the Abstract heading
    i = body.index('<h2 id="abstract">')
    title, rest = body[:i], body[i:]
    title = title.replace("<h1", '<h1 class="title"', 1)
    title = re.sub(r"<p><strong>Final Project Report</strong></p>", '<p class="subtitle">Final Project Report</p>', title)
    title = title.replace("<p>Group 3</p>", '<p class="group">Group 3</p>')
    title = title.replace("<table>", '<table class="team">', 1)
    title = re.sub(r"<p>(Data Science and AI Lab.*?)</p>", r'<p class="course">\1</p>', title)
    title = title.replace("<p>December 2026</p>", '<p class="date">December 2026</p>')
    body = f'<section class="title-page">{title}</section>\n{rest}'

    # Abstract and contents share a page; every other major section starts a new page
    body = body.replace('<h2 id="contents">', '<h2 id="contents" class="no-break">')

    # Table captions
    body = re.sub(r"<p><em>(Table \d+:.*?)</em></p>", r'<p class="caption table-caption">\1</p>', body)

    # Tables with six or more columns: smaller type, numbers kept on one line
    def mark_wide(m):
        t = m.group(0)
        head = t.split("</tr>", 1)[0]
        return t.replace("<table>", '<table class="wide">', 1) if head.count("<th") >= 6 else t
    body = re.sub(r"<table>.*?</table>", mark_wide, body, flags=re.S)

    # Figures
    body = body.replace('<div align="center">', '<div class="figure">')
    body = body.replace('width="420"', 'style="width:52%"').replace('width="380"', 'style="width:44%"')
    body = body.replace('width="800"', "")

    css = """
    @page { size: A4; margin: 20mm 18mm 20mm 18mm;
      @bottom-center { content: counter(page); font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9pt; color: #555; } }
    @page :first { @bottom-center { content: none; } }
    html { font-family: 'Liberation Serif', 'DejaVu Serif', Georgia, serif; font-size: 11pt; line-height: 1.45; color: #111; }
    body { margin: 0; }
    h1, h2, h3, h4 { font-family: 'Liberation Sans', 'Inter', Arial, sans-serif; color: #1a2b4a; line-height: 1.25; break-after: avoid; }
    h2 { font-size: 17pt; border-bottom: 1.5px solid #1a2b4a; padding-bottom: 4px; margin-top: 0; break-before: page; }
    h2.no-break { break-before: auto; margin-top: 28px; }
    h3 { font-size: 13pt; margin-top: 20px; margin-bottom: 6px; }
    h4 { font-size: 11.5pt; margin-top: 14px; margin-bottom: 4px; }
    p { margin: 6px 0 8px; text-align: justify; hyphens: auto; }
    li { margin: 3px 0; }
    a { color: #1d4f91; text-decoration: none; word-break: break-word; }
    code { font-family: 'DejaVu Sans Mono', 'Liberation Mono', monospace; font-size: 8.6pt; background: #f2f2f2; padding: 0 2px; border-radius: 2px; }
    pre { background: #f5f5f5; border: 1px solid #ddd; padding: 8px 10px; white-space: pre-wrap; word-break: break-all; break-inside: avoid; }
    pre code { background: none; padding: 0; font-size: 8.2pt; }
    blockquote { margin: 10px 24px; padding: 4px 12px; border-left: 3px solid #9ab; color: #333; font-style: italic; }
    table { border-collapse: collapse; width: 100%; margin: 4px 0 14px; font-family: 'Liberation Sans', Arial, sans-serif; font-size: 8.8pt; line-height: 1.3; break-inside: auto; }
    tr { break-inside: avoid; }
    th, td { border: 1px solid #999; padding: 3px 5px; vertical-align: top; }
    th { background: #e6ebf2; }
    thead { display: table-header-group; }
    table.wide { font-size: 8pt; }
    table.wide td { white-space: nowrap; }
    table.wide td:first-child, table.wide td:nth-child(2) { white-space: normal; }
    .caption { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9pt; font-style: italic; color: #333; text-align: left; margin: 12px 0 3px; break-after: avoid; }
    .figure { text-align: center; margin: 12px 0 14px; break-inside: avoid; }
    .figure img { max-width: 100%; max-height: 190mm; height: auto; }
    .figure em { display: block; font-family: 'Liberation Sans', Arial, sans-serif; font-size: 9pt; color: #333; text-align: left; margin-top: 4px; }
    .title-page { height: 250mm; display: flex; flex-direction: column; justify-content: center; text-align: center; }
    .title-page h1.title { font-size: 26pt; margin: 0 0 8px; border: none; }
    .title-page .subtitle { font-family: 'Liberation Sans', Arial, sans-serif; font-size: 15pt; text-align: center; color: #333; margin-bottom: 40px; }
    .title-page .group { font-size: 15pt; font-weight: bold; text-align: center; margin-bottom: 10px; }
    .title-page table.team { width: 70%; margin: 0 auto 40px; font-size: 11pt; }
    .title-page .course { font-size: 12pt; text-align: center; margin: 10px auto; max-width: 75%; }
    .title-page .date { font-size: 12pt; text-align: center; }
    ol li p { margin: 2px 0; }
    """

    html = f"""<!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="utf-8">
    <title>Deepfake Voice Detection for Indian Languages: Final Project Report (Group 3)</title>
    <style>{css}</style>
    </head>
    <body>
    {body}
    </body>
    </html>
    """
    out.write_text(html)


def chrome_command():
    if os.environ.get("CHROME"):
        return shlex.split(os.environ["CHROME"])
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if shutil.which(name):
            return [name]
    if shutil.which("flatpak") and subprocess.run(["flatpak", "info", "com.google.Chrome"],
                                                  capture_output=True).returncode == 0:
        return ["flatpak", "run", f"--filesystem={ROOT}", "--filesystem=/tmp", "com.google.Chrome"]
    sys.exit("No Chrome or Chromium found; set CHROME to the command that starts one.")


def to_pdf(html, pdf):
    cmd = chrome_command() + ["--headless=new", "--disable-gpu", "--no-first-run", "--no-pdf-header-footer",
                              "--user-data-dir=/tmp/final-report-chrome", f"--print-to-pdf={pdf}",
                              "--virtual-time-budget=15000", html.resolve().as_uri()]
    subprocess.run(cmd, check=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", action="store_true", help="write the HTML only")
    args = parser.parse_args()
    html, pdf = REPORT / "final_report.html", REPORT / "final_report.pdf"
    to_html(REPORT / "final_report.md", html)
    print("wrote", html.relative_to(ROOT))
    if not args.html:
        to_pdf(html, pdf)
        print("wrote", pdf.relative_to(ROOT))


if __name__ == "__main__":
    main()
