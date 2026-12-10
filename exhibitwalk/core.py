"""exhibitwalk: read EW01 synthetic walk tapes and summarise light runs.

Public entry point: :func:`exhibitwalk.stats`.

The tape grammar (all integers little-endian):

* ``b"EW01"`` magic (4 bytes)
* uint32 fragment count ``N`` in ``[1, 120000]``
* ``N`` fragment definitions, numbered from zero in declaration order:
  * type ``0`` + uint8 light number (``0..15``)
  * type ``1`` + uint32 ref A + uint32 ref B (both earlier fragments)
  * type ``2`` + uint32 ref + uint64 positive repetition count
* uint32 CRC-32 (``zlib.crc32`` over every preceding byte)

For each of the two 16-bit masks the last fragment (the actual screening
sequence) is summarised as ``(lit_steps, off_to_on_count, longest_lit_run)``.

The logical expansion is never materialised: every fragment keeps a small
monoid summary per mask and concatenation/repetition are merged in O(1).
All summaries are stored in a preallocated :class:`array.array` of uint64
values so a full 120000-fragment tape stays well inside the allocation budget.
"""

from __future__ import annotations

import struct
import zlib
from array import array
from typing import Iterable, Sequence, Tuple

__all__ = ["stats", "EW01Error"]

MAGIC: bytes = b"EW01"
MAGIC_LEN: int = 4
COUNT_LEN: int = 4
HEADER_LEN: int = MAGIC_LEN + COUNT_LEN  # 8
MAX_FRAGMENTS: int = 120_000
MAX_LOGIC_LENGTH: int = (1 << 63) - 1
LIGHT_COUNT: int = 16
MASK_FULL: int = 0xFFFF

# Row layout inside the flat uint64 store, stride STRIDE:
#   +0          logical length (shared by both masks)
#   +1..+5      mask 0: lit, transitions, max_run, head_run, tail_run
#   +6..+10     mask 1: lit, transitions, max_run, head_run, tail_run
STRIDE: int = 11
_MASK_BASE: Tuple[int, int] = (1, 6)  # field base for mask 0 / mask 1


class EW01Error(Exception):
    """Internal marker for a short read; carries the first missing offset."""

    __slots__ = ("pos",)

    def __init__(self, pos: int) -> None:
        super().__init__(f"truncated at byte {pos}")
        self.pos = pos


class _ChunkStream:
    """Sequential byte cursor over an arbitrary iterable of byte chunks.

    The buffer only ever holds one incoming chunk plus the small unconsumed
    tail of the previous buffer, so memory use stays bounded by the caller's
    chunk size rather than the whole volume.  Every consumed byte is fed to
    the prefix CRC accumulator and every reported position is an absolute
    offset in the concatenated logical volume (independent of chunk cuts).
    """

    __slots__ = ("_it", "_buf", "_start", "_idx", "_eof", "crc")

    def __init__(self, chunks: object) -> None:
        if isinstance(chunks, (bytes, bytearray, memoryview)):
            self._it: Iterable[object] = iter((bytes(chunks),))
        else:
            self._it = iter(chunks)  # type: ignore[arg-type]
        self._buf: bytes = b""
        # Absolute offset of ``_buf[0]`` in the logical volume.
        self._start: int = 0
        # Index of the next unconsumed byte inside ``_buf``.
        self._idx: int = 0
        self._eof: bool = False
        # CRC-32 of all bytes consumed so far (the definition/header prefix).
        self.crc: int = 0

    def _ensure(self, n: int) -> bool:
        """Make at least ``n`` unconsumed bytes available.

        Returns ``False`` once the chunk iterator is exhausted and fewer than
        ``n`` bytes remain.
        """
        while len(self._buf) - self._idx < n:
            if self._eof:
                return False
            try:
                chunk = next(self._it)
            except StopIteration:
                self._eof = True
                return False
            if chunk is None:
                continue
            if isinstance(chunk, int):
                data = bytes((chunk & 0xFF,))
            elif isinstance(chunk, (bytes, bytearray, memoryview)):
                data = bytes(chunk)
            else:
                # Anything else iterable of ints / buffer-like.
                data = bytes(chunk)  # type: ignore[arg-type]
            if not data:
                continue
            # Carry the unconsumed tail forward and re-base the buffer.
            tail = self._buf[self._idx:]
            self._start += self._idx
            self._buf = tail + data
            self._idx = 0
        return True

    def _missing_pos(self) -> int:
        """Absolute offset of the first byte that is not present."""
        return self._start + len(self._buf)

    def tell(self) -> int:
        """Absolute offset of the next byte to consume."""
        return self._start + self._idx

    def _consume(self, n: int) -> None:
        off = self._idx
        self.crc = zlib.crc32(self._buf[off:off + n], self.crc) & 0xFFFFFFFF
        self._idx = off + n

    def take(self, n: int) -> bytes:
        if not self._ensure(n):
            raise EW01Error(self._missing_pos())
        data = self._buf[self._idx:self._idx + n]
        self._consume(n)
        return data

    def u8(self) -> int:
        if not self._ensure(1):
            raise EW01Error(self._missing_pos())
        value = self._buf[self._idx]
        self._consume(1)
        return value

    def u32(self) -> int:
        if not self._ensure(4):
            raise EW01Error(self._missing_pos())
        value = struct.unpack_from("<I", self._buf, self._idx)[0]
        self._consume(4)
        return value

    def u64(self) -> int:
        if not self._ensure(8):
            raise EW01Error(self._missing_pos())
        value = struct.unpack_from("<Q", self._buf, self._idx)[0]
        self._consume(8)
        return value

    def has_more(self) -> bool:
        """Return whether at least one unconsumed byte remains."""
        if len(self._buf) - self._idx > 0:
            return True
        return self._ensure(1)


def _write_singleton(store: array, d: int, light: int, mask: int, k: int) -> None:
    """Store the summary of a one-light fragment at row ``d`` for mask ``k``."""
    base = d + _MASK_BASE[k]
    if (mask >> light) & 1:
        # Lit singleton: every summary field except length is 1.
        store[base] = 1   # lit steps
        store[base + 1] = 1  # off->on transitions (virtual predecessor is off)
        store[base + 2] = 1  # longest run
        store[base + 3] = 1  # leading run
        store[base + 4] = 1  # trailing run
    # Unlit singleton leaves the pre-zeroed row fields at zero.


def _merge(store: array, d: int, a: int, b: int, k: int) -> None:
    """Merge summaries of adjacent fragments ``a`` then ``b`` into row ``d``.

    ``store[d]`` (logical length) must already be set.  The monoid rules are
    exactly the run-boundary rules of the linear step sequence, including
    merges across the concatenation seam.
    """
    ka = a + _MASK_BASE[k]
    kb = b + _MASK_BASE[k]
    kd = d + _MASK_BASE[k]

    len_a = store[a]
    len_b = store[b]

    lit_a = store[ka]
    lit_b = store[kb]
    trans_a = store[ka + 1]
    trans_b = store[kb + 1]
    max_a = store[ka + 2]
    max_b = store[kb + 2]
    head_a = store[ka + 3]
    head_b = store[kb + 3]
    tail_a = store[ka + 4]
    tail_b = store[kb + 4]

    joined = bool(tail_a and head_b)
    if joined:
        transitions = trans_a + trans_b - 1
        seam_run = tail_a + head_b
        longest = max(max_a, max_b, seam_run)
    else:
        transitions = trans_a + trans_b
        longest = max(max_a, max_b)

    # Leading run: extends through all of A only when A is entirely lit.
    head = len_a + head_b if head_a == len_a else head_a
    # Trailing run: extends back through all of B only when B is entirely lit.
    tail = len_b + tail_a if tail_b == len_b else tail_b

    store[kd] = lit_a + lit_b
    store[kd + 1] = transitions
    store[kd + 2] = longest
    store[kd + 3] = head
    store[kd + 4] = tail


def _repeat(store: array, d: int, s: int, times: int, k: int) -> None:
    """Store the summary of fragment ``s`` repeated ``times`` times at row d.

    ``store[d]`` (length ``len_s * times``, already range-checked) is set by
    the caller.  Closed-form application of the merge monoid.
    """
    ks = s + _MASK_BASE[k]
    kd = d + _MASK_BASE[k]

    len_s = store[s]
    lit_s = store[ks]
    trans_s = store[ks + 1]
    max_s = store[ks + 2]
    head_s = store[ks + 3]
    tail_s = store[ks + 4]

    store[kd] = lit_s * times

    if head_s == len_s:
        # The source fragment is entirely lit under this mask: the whole
        # repetition is one continuous lit run.
        total_len = len_s * times
        store[kd + 1] = 1
        store[kd + 2] = total_len
        store[kd + 3] = total_len
        store[kd + 4] = total_len
        return

    if tail_s and head_s:
        # Every one of the ``times - 1`` seams merges a trailing run with a
        # leading run.  Since the source is not entirely lit, no run can
        # cross more than one seam.
        store[kd + 1] = trans_s * times - (times - 1)
        seam_run = tail_s + head_s
        store[kd + 2] = max(max_s, seam_run)
    else:
        store[kd + 1] = trans_s * times
        store[kd + 2] = max_s

    store[kd + 3] = head_s
    store[kd + 4] = tail_s


def stats(chunks: object, masks: Sequence[int]) -> Tuple[list, object]:
    """Summarise the last fragment of an EW01 tape for two light masks.

    Parameters
    ----------
    chunks:
        The volume as a single ``bytes``/``bytearray``/``memoryview`` or as
        an iterable of non-empty byte chunks in wire order.  Arbitrary chunk
        boundaries (including one byte per chunk) are supported.
    masks:
        Exactly two integer 16-bit masks, e.g. ``(0x5555, 0x7333)``.  Bit
        ``i`` set means light number ``i`` counts as lit.

    Returns
    -------
    (rows, error):
        On success ``rows`` is a list of two
        ``(lit_steps, off_to_on_transitions, longest_lit_run)`` tuples in mask
        order and ``error is None``.
        On any rejection ``rows == []`` and ``error`` is:
        ``0`` for a bad volume header (magic or fragment-count range), or the
        absolute byte offset described by the contract -- the first illegal
        definition's type byte, the expected CRC field's first byte on CRC
        mismatch, the first missing byte on truncation, or the first extra
        byte on trailing data.
    """
    mask0, mask1 = masks
    mask0 &= MASK_FULL
    mask1 &= MASK_FULL

    stream = _ChunkStream(chunks)

    # ---- header -------------------------------------------------------
    try:
        magic = stream.take(MAGIC_LEN)
    except EW01Error as exc:
        return [], exc.pos
    if magic != MAGIC:
        return [], 0

    try:
        count = stream.u32()
    except EW01Error as exc:
        return [], exc.pos
    if count < 1 or count > MAX_FRAGMENTS:
        return [], 0

    # Compact columnar-ish store: one preallocated uint64 row per fragment.
    store = array("Q", [0]) * (count * STRIDE)

    # ---- definitions --------------------------------------------------
    for index in range(count):
        type_pos = stream.tell()
        try:
            tag = stream.u8()
        except EW01Error as exc:
            return [], exc.pos

        row = index * STRIDE

        if tag == 0:
            try:
                light = stream.u8()
            except EW01Error as exc:
                return [], exc.pos
            if light >= LIGHT_COUNT:
                return [], type_pos
            store[row] = 1
            _write_singleton(store, row, light, mask0, 0)
            _write_singleton(store, row, light, mask1, 1)

        elif tag == 1:
            try:
                ref_a = stream.u32()
                ref_b = stream.u32()
            except EW01Error as exc:
                return [], exc.pos
            # Only indices 0..index-1 have been defined so far.
            if ref_a >= index or ref_b >= index:
                return [], type_pos
            row_a = ref_a * STRIDE
            row_b = ref_b * STRIDE
            length = store[row_a] + store[row_b]
            if length > MAX_LOGIC_LENGTH:
                return [], type_pos
            store[row] = length
            _merge(store, row, row_a, row_b, 0)
            _merge(store, row, row_a, row_b, 1)

        elif tag == 2:
            try:
                ref = stream.u32()
                times = stream.u64()
            except EW01Error as exc:
                return [], exc.pos
            if ref >= index or times == 0:
                return [], type_pos
            row_s = ref * STRIDE
            length = store[row_s] * times
            if length > MAX_LOGIC_LENGTH:
                return [], type_pos
            store[row] = length
            _repeat(store, row, row_s, times, 0)
            _repeat(store, row, row_s, times, 1)

        else:
            # Illegal tag: report the position of this type byte.
            return [], type_pos

    # ---- CRC -----------------------------------------------------------
    crc_pos = stream.tell()
    prefix_crc = stream.crc & 0xFFFFFFFF
    try:
        stored_crc = stream.u32()
    except EW01Error as exc:
        return [], exc.pos
    if stored_crc != prefix_crc:
        return [], crc_pos

    # ---- trailing bytes ----------------------------------------------
    if stream.has_more():
        return [], stream.tell()

    last = (count - 1) * STRIDE
    rows = [
        (int(store[last + 1]), int(store[last + 2]), int(store[last + 3])),
        (int(store[last + 6]), int(store[last + 7]), int(store[last + 8])),
    ]
    return rows, None
