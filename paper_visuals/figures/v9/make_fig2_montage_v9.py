"""v9 (2026-10-27): assemble from figures/v9/cards (anatomy card copied unchanged from v8)

Copied from v8/make_fig2_montage_v8.py; only the edits listed above differ.

Assemble Fig. 2 from the six cards.

The montage step was previously done by hand, so re-rendering any single card
left no way to rebuild the figure. Layout is read off the published file:
two columns by three rows of 1913 x 1076 cards with a 23 px white gutter,
giving 3849 x 3274.

Run after make_fig1_anatomy_card.py and make_fig1_cards.py.
"""
from __future__ import annotations

import pathlib
import os

from PIL import Image

PROJECT = pathlib.Path(__file__).resolve().parents[2]
OUTPUT_ROOT = pathlib.Path(os.environ.get("PAPER_VISUALS_OUTPUT_DIR", PROJECT / "generated"))
CARDS = pathlib.Path(os.environ.get("PAPER_VISUALS_CARD_DIR", OUTPUT_ROOT / "v9/cards"))
OUT = OUTPUT_ROOT / "v9/fig2_lifecycle_cards.png"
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
