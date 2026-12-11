"""Step 14: report/report.md -> report/report.html (images inlined) -> report/report.pdf (headless Chrome).

Usage: python scripts/14_build_report.py
"""
import base64
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC, HTML, PDF = ROOT / "report" / "report.md", ROOT / "report" / "report.html", ROOT / "report" / "report.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.8in 0.85in; }
body { font: 10.5pt/1.5 Georgia, serif; color: #191919; max-width: 7in; margin: 0 auto; }
h1 { font: 700 20pt/1.2 -apple-system, Helvetica, Arial, sans-serif; letter-spacing: -0.01em; margin: 0 0 4pt; }
h2 { font: 700 13pt/1.3 -apple-system, Helvetica, Arial, sans-serif; margin: 18pt 0 6pt; }
h3 { font: 600 11pt/1.3 -apple-system, Helvetica, Arial, sans-serif; margin: 12pt 0 4pt; }
blockquote { margin: 10pt 0; padding: 8pt 12pt; background: #f5f7fa; border-left: 3px solid #257de0; }
blockquote p { margin: 0; }
table { border-collapse: collapse; width: 100%; font: 8.5pt/1.35 -apple-system, Helvetica, Arial, sans-serif; margin: 8pt 0; }
th, td { border-top: 1px solid #e4e4e4; padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { border-top: 0; color: #5c5c5c; }
img { width: 100%; margin: 6pt 0; }
code { font: 8.5pt Menlo, monospace; background: #f5f7fa; padding: 0 2pt; }
pre { background: #f5f7fa; padding: 6pt 8pt; font-size: 8.5pt; overflow-x: auto; }
pre code { background: none; }
li { margin-bottom: 2pt; }
"""


def inline_images(html: str) -> str:
    def rep(m):
        p = (SRC.parent / m.group(1)).resolve()
        if not p.exists():
            print(f"warning: missing image {p}")
            return m.group(0)
        mime = "image/png" if p.suffix == ".png" else "image/svg+xml"
        return f'src="data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"'
    return re.sub(r'src="([^"]+)"', rep, html)


def main() -> None:
    md = SRC.read_text()
    left = sorted(set(re.findall(r"\[\[[A-Z_0-9]+\]\]", md)))
    if left:
        print(f"warning: unfilled placeholders: {left}")
    body = markdown.markdown(md, extensions=["tables", "fenced_code"])
    html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Report</title><style>{CSS}</style></head><body>{body}</body></html>"
    HTML.write_text(inline_images(html))
    r = subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={PDF}", HTML.as_uri()], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not PDF.exists():
        sys.exit(f"PDF failed: {r.stderr[-500:]}")
    print(f"wrote {HTML.name} and {PDF.name} ({PDF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
