"""exhibitwalk — read and summarise EW01 exhibit walk tapes.

The library independently reads a synthetic volume delivered as arbitrary
byte shards and reports, for each of two 16-bit light masks, the total lit
steps, the number of off-to-on transitions and the longest consecutive lit
run of the final screening fragment.
"""

from .core import MAX_FRAGMENTS, MAX_LOGIC_LENGTH, MAGIC, stats

__all__ = ["stats", "MAGIC", "MAX_FRAGMENTS", "MAX_LOGIC_LENGTH"]

__version__ = "1.0.0"
