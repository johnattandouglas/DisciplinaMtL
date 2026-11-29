"""Join the deck files (deck.json, deck.css, slides/<id>.html) into one standalone HTML page for viewing and printing.

Usage: python build_deck_html.py DECK_PROJECT_DIR OUT.html
Speaker notes (<aside>) are hidden on the slides and listed after them, one block per slide.
"""
import json
import re
import sys
from pathlib import Path

VIEW_CSS = """
* { margin: 0; box-sizing: border-box; }
html, body { background: #3a2a2d; }
body { font: 32px/1.2 sans-serif; }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important;
  position: relative; isolation: isolate; margin: 0 auto 24px; }
aside { display: none !important; }
h1 { font-size: 96px; font-weight: 600 } h2 { font-size: 64px; font-weight: 600 } h3 { font-size: 44px; font-weight: 600 }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
th { font-weight: 700 }
x-shape, x-icon, x-embed { display: block }
x-shape[kind="arrow-right"] { clip-path: polygon(0 32%, 60% 32%, 60% 0, 100% 50%, 60% 100%, 60% 68%, 0 68%); }
.rise { animation: none !important; }
.notes { width: 1920px; margin: 0 auto 24px; padding: 48px 64px; background: #F7F2EE; color: #2A1B1E;
  font: 26px/1.45 'Public Sans', Arial, sans-serif; }
.notes h2 { font: 600 40px/1.2 'EB Garamond', Georgia, serif; color: #7A1C26; margin-bottom: 24px; }
.notes p { margin-bottom: 18px; }
@page { size: 1920px 1080px; margin: 0; }
@media print {
  html, body { background: none; }
  body > section { margin: 0; break-after: page; }
  .notes { break-before: page; }
}
"""


def main(project, out):
    project = Path(project)
    deck = json.loads((project / "deck.json").read_text(encoding="utf-8"))
    css = (project / "deck.css").read_text(encoding="utf-8")
    links = "\n".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values() if "href" in f)
    slides, notes = [], []
    for i, sid in enumerate(deck["order"], 1):
        html = (project / "slides" / f"{sid}.html").read_text(encoding="utf-8")
        slides.append(html)
        m = re.search(r"<aside>(.*?)</aside>", html, re.S)
        if m:
            notes.append(f"<p><b>{i}.</b> {m.group(1).strip()}</p>")
    page = (f'<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n<title>{deck["title"]}</title>\n{links}\n'
            f"<style>\n{VIEW_CSS}\n{css}\n</style></head><body>\n" + "\n".join(slides)
            + '\n<div class="notes"><h2>Speaker notes</h2>\n' + "\n".join(notes) + "\n</div>\n</body></html>\n")
    Path(out).write_text(page, encoding="utf-8")
    print(f"{len(slides)} slides -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
