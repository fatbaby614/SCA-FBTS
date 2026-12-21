"""Render the manuscript figures to 300-DPI PNGs for the Word version.

The Word (.docx) build of the manuscript cannot embed PDF vector artwork:
pandoc silently drops \includegraphics{...pdf}. The conversion script
(tex_to_docx.py) therefore rewrites the includegraphics paths to .png, so
every figure used in the manuscript needs a PNG twin next to it.

Elsevier asks for artwork at 300 dpi (full page width 2244 px) for
bitmapped content and prefers EPS/PDF for vector content; the PDFs are
submitted separately, these PNGs exist only to make the editable Word
file complete. The DPI tag is written explicitly because the source
files were produced by matplotlib without one, and Word scales images
according to the tag rather than the pixel count.

Intermediate-only: writes Figure_N.png into the target figures/ folder.
"""
import os
from pathlib import Path

import fitz
from PIL import Image

DPI = 300
PAPER = Path(os.environ.get(
    "SLEEP_PAPER_DIR",
    r"d:\THWork\Sleep-algorithms\paper\SleepMedicineX"))
FIGDIR = PAPER / "figures"

FIGS = ["Figure_1.pdf", "Figure_2.pdf", "Figure_3.pdf", "Figure_4.pdf"]


def main() -> None:
    for name in FIGS:
        src = FIGDIR / name
        if not src.is_file():
            raise FileNotFoundError(src)
        out = FIGDIR / (src.stem + ".png")

        doc = fitz.open(src)
        page = doc[0]
        # Render at the target DPI so that the pixel count matches the
        # physical size of the vector page.
        zoom = DPI / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        doc.close()

        pix.save(out)
        with Image.open(out) as im:
            im.load()
            # Re-save so the DPI metadata is present; Word otherwise
            # assumes 96 dpi and rescales the figure.
            im.save(out, dpi=(DPI, DPI))
            w, h = im.size

        print(f"{name} -> {out.name}  {w}x{h}px  {DPI} dpi")


if __name__ == "__main__":
    main()