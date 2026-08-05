"""Re-applying the framework to a further, independently processed corpus.

Given another corpus of already-extracted events in the same per-frame
form, these scripts learn its state alphabet from scratch and measure the
process-level quantities: how long states are occupied, and how far
recovery departs from growth. Each corpus is handled on its own, and no
state or absolute value is compared across corpora.
"""
