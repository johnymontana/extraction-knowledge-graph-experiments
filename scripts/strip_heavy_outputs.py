"""Strip multi-megabyte HTML outputs (neo4j-viz renders) from notebooks before committing.

Each neo4j-viz ``render()`` inlines an ~8.5 MB JavaScript bundle (README finding). The committed
notebook keeps a short note in place of the bundle, so the repo stays small and the render is one
re-run away.

    uv run python scripts/strip_heavy_outputs.py notebooks/19_conversations_lexical_graph.ipynb [...]
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

LIMIT = 500_000  # bytes of HTML in one output

NOTE = (
    "<p><em>Interactive neo4j-viz render ({mb:.1f} MB) stripped from the committed notebook. "
    "Re-run this cell to view it.</em></p>"
)


REPO = str(Path(__file__).resolve().parents[1]) + "/"
HOME = str(Path.home())


def _scrub(text: str) -> str:
    """Repo-absolute paths become repo-relative; any other home path becomes ``~``."""
    return text.replace(REPO, "").replace(HOME, "~")


def strip(path: Path) -> int:
    nb = nbformat.read(path, as_version=4)
    stripped = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []) if cell.cell_type == "code" else []:
            if "text" in out:
                out["text"] = _scrub("".join(out["text"]) if isinstance(out["text"], list) else out["text"])
            if "traceback" in out:
                out["traceback"] = [_scrub(line) for line in out["traceback"]]
            for mime in ("text/plain", "text/markdown"):
                if mime in out.get("data", {}):
                    v = out["data"][mime]
                    out["data"][mime] = _scrub("".join(v) if isinstance(v, list) else v)
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            html = data.get("text/html")
            if html is None:
                continue
            text = "".join(html) if isinstance(html, list) else html
            if len(text) > LIMIT:
                data["text/html"] = NOTE.format(mb=len(text) / 1e6)
                data.pop("application/javascript", None)
                stripped += 1
    nbformat.write(nb, path)
    return stripped


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        n = strip(Path(arg))
        print(f"{arg}: stripped {n} heavy output(s), now {Path(arg).stat().st_size / 1e6:.2f} MB")
