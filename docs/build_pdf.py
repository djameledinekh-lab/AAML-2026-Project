#!/usr/bin/env python3
"""Builds AAML2026_Team3_documentation.pdf from the Markdown files of docs/.

Usage:  python docs/build_pdf.py
Needs:  the Python package markdown-it-py, and Chrome, Chromium or Edge (which
        prints the HTML page to PDF). Set CHROME to its path to force one.
The Markdown files are the source: edit them, then run this script again.
"""
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

DOCS = Path(__file__).resolve().parent
OUT = DOCS / "AAML2026_Team3_documentation.pdf"
PARTS = ["DESIGN.md", "gemm-npu-walkthrough.md", "ew-engine-walkthrough.md",
         "software-walkthrough.md", "RESULTS.md"]
BROWSERS = [
    os.environ.get("CHROME", ""),
    shutil.which("google-chrome") or "", shutil.which("chromium") or "",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]

CSS = """
@page { size: A4; margin: 15mm 16mm 16mm 16mm;
        @bottom-center { content: counter(page); font: 9pt sans-serif; color: #555; } }
@page :first { @bottom-center { content: ""; } }
body { font: 9.8pt/1.38 "Segoe UI", "DejaVu Sans", Arial, sans-serif; color: #191919; margin: 0; }
h1 { font-size: 17pt; color: #003399; border-bottom: 1.5pt solid #003399; padding-bottom: 3pt;
     break-before: page; margin: 0 0 10pt; }
h2 { font-size: 12.5pt; color: #003399; margin: 14pt 0 5pt; break-after: avoid; }
h3 { font-size: 10.8pt; color: #003399; margin: 11pt 0 4pt; break-after: avoid; }
p, ul, ol { margin: 5pt 0; }  li { margin: 2pt 0; }  ul, ol { padding-left: 17pt; }
a { color: #003399; text-decoration: none; }
code { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 0.92em;
       background: #eef2f8; padding: 0 2pt; overflow-wrap: anywhere; }
pre { background: #f4f6fa; border: 0.5pt solid #c9d3e6; padding: 6pt 8pt; break-inside: avoid;
      font-size: 7.9pt; line-height: 1.25; }
pre code { background: none; padding: 0; font-size: inherit; overflow-wrap: normal; }
table { border-collapse: collapse; margin: 7pt 0; font-size: 8.6pt; }
th, td { border: 0.5pt solid #b9c4d8; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { background: #e8f0fa; }  tr { break-inside: avoid; }  thead { display: table-header-group; }
table { break-inside: avoid; }  td:first-child code { overflow-wrap: normal; white-space: nowrap; }
table.wide { font-size: 7.2pt; }  table.wide th, table.wide td { padding: 2pt 3pt; }
.title { text-align: center; padding-top: 14mm; }
.title .name { font-size: 22pt; font-weight: bold; color: #003399; line-height: 1.25; }
.title p { font-size: 11pt; }
.toc { margin: 9mm auto 0; width: 125mm; text-align: left; }
.toc > div { margin: 6pt 0 1pt; font-weight: bold; }
.toc .sub { margin: 1pt 0 1pt 12pt; font-weight: normal; font-size: 9pt; }
"""


def slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def render(name):
    """One Markdown file -> (title, [(section, anchor)], HTML)."""
    md = MarkdownIt("commonmark").enable("table")
    part = slug(Path(name).stem)
    tokens = md.parse((DOCS / name).read_text(encoding="utf-8"))
    title, sections = "", []
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open":
            text = tokens[i + 1].content.replace("`", "")
            anchor = part if tok.tag == "h1" else part + "-" + slug(text)
            tok.attrSet("id", anchor)
            if tok.tag == "h1":
                title = text
            elif tok.tag == "h2":
                sections.append((text, anchor))
        elif tok.type == "table_open":
            columns = next(j for j, t in enumerate(tokens[i:]) if t.type == "tr_close")
            n = sum(t.type == "th_open" for t in tokens[i:i + columns])
            if n >= 8:
                tok.attrSet("class", "wide")
        for child in tok.children or []:          # links between the files -> anchors
            if child.type == "link_open":
                target = child.attrGet("href").split("#")[0]
                if target in PARTS:
                    child.attrSet("href", "#" + slug(Path(target).stem))
    return title, sections, md.renderer.render(tokens, md.options, {})


def main():
    browser = next((b for b in BROWSERS if b and Path(b).exists()), None)
    if browser is None:
        sys.exit("No Chrome, Chromium or Edge found: set CHROME to its path.")
    toc, body = [], []
    for name in PARTS:
        title, sections, content = render(name)
        toc.append(f'<div><a href="#{slug(Path(name).stem)}">{html.escape(title)}</a></div>')
        toc += [f'<div class="sub"><a href="#{a}">{html.escape(s)}</a></div>' for s, a in sections]
        body.append(content)
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>An INT8 NPU for BERT-Medium on the TinyRISC-V SoC: documentation</title>
<style>{CSS}</style></head><body>
<div class="title"><div class="name">An INT8 NPU for BERT-Medium<br>on the TinyRISC-V SoC</div>
<p>Documentation of the final project, AAML 2026, Team 3</p>
<p>Tomás Saura Martínez and Djameledine Kacem Hadji</p>
<div class="toc">{''.join(toc)}</div></div>
{''.join(body)}</body></html>"""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        source = Path(tmp) / "documentation.html"
        source.write_text(page, encoding="utf-8")
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-first-run",
                        f"--user-data-dir={Path(tmp) / 'profile'}", "--no-pdf-header-footer",
                        "--generate-pdf-document-outline", f"--print-to-pdf={Path(tmp) / 'out.pdf'}",
                        source.as_uri()],
                       check=True, stderr=subprocess.DEVNULL, timeout=120)
        shutil.copyfile(Path(tmp) / "out.pdf", OUT)
    print(f"{OUT.name}: {OUT.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    main()
