"""Assemble Main Fig. 2 from its six cards.

Layout: two columns by three rows of 1913 x 1076 cards with a 23 px white
gutter, giving 3849 x 3274 pixels.

Run after fig2_anatomy_card.py and fig2_lifecycle_cards.py.
"""
from __future__ import annotations

import pathlib
import os

from PIL import Image

PROJECT = pathlib.Path(__file__).resolve().parents[1]
OUTPUT_ROOT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated"))
CARDS = pathlib.Path(os.environ.get("PAPER_VISUALS_CARD_DIR", OUTPUT_ROOT / "cards"))
OUT = OUTPUT_ROOT / "fig2_lifecycle_cards.png"
GUTTER = 23
# Reading order of the caption: a anatomy, then b to f simple to complex.
ORDER = ["anatomy_card", "linear_corridor_card", "radial_card",
         "grid_like_card", "organic_card", "mixed_chaotic_card"]
COLUMNS = 2


def main() -> None:
    images = [Image.open(CARDS / f"{name}.png").convert("RGB")
              for name in ORDER]
    widths = {im.size for im in images}
    if len(widths) != 1:
        raise SystemExit(f"cards differ in size: {widths}")
    card_w, card_h = images[0].size
    rows = len(images) // COLUMNS

    sheet = Image.new(
        "RGB",
        (COLUMNS * card_w + (COLUMNS - 1) * GUTTER,
         rows * card_h + (rows - 1) * GUTTER),
        "white")
    for index, image in enumerate(images):
        column, row = index % COLUMNS, index // COLUMNS
        sheet.paste(image, (column * (card_w + GUTTER),
                            row * (card_h + GUTTER)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(f"wrote {OUT} {sheet.size}")


if __name__ == "__main__":
    main()
