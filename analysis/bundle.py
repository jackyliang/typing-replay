"""Build the standalone browser edition from the source templates."""

from .build import ROOT, editor

if __name__ == "__main__":
    (ROOT / "index.html").write_text(editor(), encoding="utf-8")
