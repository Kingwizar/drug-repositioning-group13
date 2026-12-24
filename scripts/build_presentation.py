"""Build presentation/index.html and presentation/speaker-notes.md from presentation/src/.

The slide sources are the deck's own files, so their images are named by the deck's content ids.
IMAGES maps each id to the copy kept in presentation/assets/; add a line when a slide gains a
figure. Nothing here needs the project's dependencies: python scripts/build_presentation.py.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DECK = ROOT / "presentation"
SRC = DECK / "src"

IMAGES = {
    "f8f5cf2627b71214c92e8be1ad47be8d": "dataset_composition.png",
    "23f40677bc79ec6b0468c01f107fbc6b": "benchmark.png",
    "ff666bf24c83868a5f4ed258025261ea": "protocol.png",
    "03c197df932b2c547bf22f7ca7ec38ec": "ablation_single_source.png",
    "3475822069b9c252cf6e34b618e08912": "ablation_leave_one_out.png",
    "fdcf4bd8e64a00f7b898fb6b6a0dabd3": "evidence.png",
    "b8a2b66e637ed8c44b132f7f81c6642b": "new_links.png",
    "b14cf94e581dfa11255e7b53fa599848": "leakage.png",
}

# The editor draws the 1920x1080 slide box; a plain browser does not, so add it here.
VIEWER_CSS = """
/* The editor resets browser margins; a plain browser does not, and without this every
   paragraph gains ~30px and most slides overflow the 1080px box. */
* { margin: 0; }
html, body { margin: 0; background: #11161f; }
body { display: flex; flex-direction: column; align-items: center; gap: 28px; padding: 28px 0; }
.stage { width: 1920px; height: 1080px; transform-origin: top center; }
section { width: 1920px; height: 1080px; box-sizing: border-box; overflow: hidden; }
.plate { position: relative; box-shadow: 0 18px 50px rgba(0, 0, 0, .45); }
.folio { position: absolute; right: 56px; bottom: 44px; font-family: 'Inter', Arial, sans-serif;
  font-size: 22px; color: var(--muted); opacity: .75; }
.dark .folio, .accent .folio { color: #a9bcd4; }
@media print {
  html, body { background: #fff; }
  body { display: block; padding: 0; gap: 0; }
  .stage { transform: none !important; height: 1080px !important; page-break-after: always; break-after: page; }
  .plate { box-shadow: none; }
  @page { size: 1920px 1080px; margin: 0; }
}
"""

VIEWER_JS = """
// Scale every slide to the window; arrow keys, page keys and the space bar step through them.
const stages = [...document.querySelectorAll('.stage')];

function fit() {
  const k = Math.min((window.innerWidth - 56) / 1920, (window.innerHeight - 56) / 1080);
  for (const stage of stages) {
    stage.style.transform = `scale(${k})`;
    stage.style.height = `${1080 * k}px`;
  }
}
addEventListener('resize', fit);
fit();

let at = 0;
const steps = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, ' ': 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
addEventListener('keydown', (event) => {
  if (!(event.key in steps)) return;
  event.preventDefault();
  at = Math.min(stages.length - 1, Math.max(0, at + steps[event.key]));
  stages[at].scrollIntoView({ behavior: 'smooth', block: 'center' });
});

// Keep the position right when the deck is scrolled by hand instead.
const watcher = new IntersectionObserver((entries) => {
  for (const entry of entries) if (entry.isIntersecting) at = stages.indexOf(entry.target);
}, { threshold: 0.5 });
for (const stage of stages) watcher.observe(stage);
"""

ASIDE = re.compile(r"<aside>(.*?)</aside>\s*", re.S)


def to_text(fragment: str) -> str:
    """Speaker notes are prose with a little inline markup; keep the bold and the italics."""
    text = re.sub(r"</?(b|strong)>", "**", fragment)
    text = re.sub(r"</?(i|em)>", "*", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def heading(raw: str, slide_id: str) -> str:
    for tag in ("h1", "h2", "h3"):
        found = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", raw, re.S)
        if found:
            return to_text(found.group(1))
    return slide_id


def main() -> None:
    deck = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))
    order = deck["order"]

    bodies, notes = [], []
    for slide_id in order:
        raw = (SRC / f"slides/{slide_id}.html").read_text(encoding="utf-8")
        body = ASIDE.sub("", raw).strip()
        for content_id, name in IMAGES.items():
            body = body.replace(f"/_blob/{content_id}", f"assets/{name}")
        missing = re.search(r"/_blob/\w+", body)
        if missing:
            raise SystemExit(f"{slide_id}.html uses {missing.group()}, which is not in IMAGES")
        bodies.append(body)

        note = ASIDE.search(raw)
        eyebrow = re.search(r'<p class="eyebrow">(.*?)</p>', raw, re.S)
        notes.append({
            "id": slide_id,
            "title": heading(raw, slide_id),
            "eyebrow": to_text(eyebrow.group(1)) if eyebrow else "",
            "note": to_text(note.group(1)) if note else "",
        })

    plates = "\n".join(
        f'<div class="stage"><div class="plate">{body}\n<p class="folio">{n} / {len(order)}</p></div></div>'
        for n, body in enumerate(bodies, 1)
    )
    (DECK / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(deck["title"])}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="{html.escape(deck["faces"]["space-grotesk"]["href"])}">
<style>
{(SRC / "deck.css").read_text(encoding="utf-8").strip()}
{VIEWER_CSS.strip()}
</style>
</head>
<body>
{plates}
<script>
{VIEWER_JS.strip()}
</script>
</body>
</html>
""", encoding="utf-8")

    starts = {section["start"]: section["description"] for section in deck["sections"].values()}
    lines = [
        f"# {deck['title']} — speaker notes",
        "",
        "One entry per slide, in order. The slides carry the evidence; these are the words that go",
        "with them, written to be spoken rather than read off the screen. The whole script runs about",
        "twenty minutes at an unhurried pace.",
        "",
        "Generated from `presentation/src/slides/` by `scripts/build_presentation.py`: each note is",
        "the `<aside>` at the end of its slide file. Edit the slide, not this file.",
        "",
        "## Running order",
        "",
        "| # | Slide | Section starts here |",
        "|---|---|---|",
    ]
    for n, entry in enumerate(notes, 1):
        lines.append(f"| {n} | {entry['title']} | {starts.get(entry['id'], '')} |")
    lines.append("")
    for n, entry in enumerate(notes, 1):
        lines += [f"## {n}. {entry['title']}", ""]
        if entry["eyebrow"]:
            lines += [f"*{entry['eyebrow']}*", ""]
        lines += [entry["note"] or "_No note._", ""]
    (DECK / "speaker-notes.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"presentation/index.html and presentation/speaker-notes.md: {len(order)} slides")


if __name__ == "__main__":
    main()
