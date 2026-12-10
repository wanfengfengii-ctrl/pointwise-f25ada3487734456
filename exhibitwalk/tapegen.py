"""Deterministic EW01 volume builders used by the local verify/demo entries.

The pressure builder follows the task's seed-333 construction recipe:

* 16 single-light fragments for lights ``0..15`` (indices ``0..15``);
* then groups of 32 definitions until ``total`` (default 120000) is reached;
* each group head concatenates the previous group's last fragment (fragment
  15 for the very first group) with a random palette singleton;
* the other first-30 group entries concatenate the previous in-group fragment
  with a random palette singleton;
* the last two group entries repeat the previous fragment twice, except that
  a repetition whose logical length would exceed ``2**63 - 1`` uses count 1;
* a possible final partial group only contains concatenation entries.

The random stream is ``random.Random(seed).randrange(16)`` in definition
order, matching the fixed-seed recipe described in the task.  This module is
only a local helper: the grading harness supplies its own prepared volume.
"""

from __future__ import annotations

import random
import struct
import zlib
from typing import Iterable, Iterator, List, Sequence, Tuple

from .core import MAGIC, MAX_LOGIC_LENGTH

# Definition tuples:
#   (0, light)
#   (1, ref_a, ref_b)
#   (2, ref, times)
Definition = Tuple[int, ...]

PRESSURE_SEED = 333
PRESSURE_TOTAL = 120_000
GROUP_SIZE = 32
CONCAT_SLOTS = 30  # first 30 slots of every full group are concatenations


def encode_volume(definitions: Sequence[Definition]) -> bytes:
    """Encode definition tuples into a complete CRC-protected EW01 volume."""
    out = bytearray()
    out += MAGIC
    out += struct.pack("<I", len(definitions))
    for definition in definitions:
        tag = definition[0]
        if tag == 0:
            light = definition[1]
            if not 0 <= light <= 15:
                raise ValueError(f"light number out of range: {light!r}")
            out += b"\x00"
            out.append(light)
        elif tag == 1:
            ref_a, ref_b = definition[1], definition[2]
            out += b"\x01"
            out += struct.pack("<II", ref_a, ref_b)
        elif tag == 2:
            ref, times = definition[1], definition[2]
            if times == 0:
                raise ValueError("repetition count must be positive")
            out += b"\x02"
            out += struct.pack("<IQ", ref, times)
        else:
            raise ValueError(f"unknown definition tag: {tag!r}")
    crc = zlib.crc32(bytes(out)) & 0xFFFFFFFF
    out += struct.pack("<I", crc)
    return bytes(out)


def pressure_definitions(
    seed: int = PRESSURE_SEED,
    total: int = PRESSURE_TOTAL,
) -> List[Definition]:
    """Build the definition list described by the fixed-seed pressure recipe."""
    rng = random.Random(seed)
    definitions: List[Definition] = []
    lengths: List[int] = []

    # The 16 palette single-light fragments, lights 0..15 in order.
    for light in range(16):
        definitions.append((0, light))
        lengths.append(1)

    group = 0
    while len(definitions) < total:
        group_start = len(definitions)
        for slot in range(GROUP_SIZE):
            if len(definitions) >= total:
                break
            index = len(definitions)

            if slot == 0:
                # Group head: previous group's last fragment, or the last
                # palette singleton (index 15) for the first group.
                previous = 15 if group == 0 else group_start - 1
            elif slot < CONCAT_SLOTS:
                # Slots 1..29: immediately preceding in-group fragment.
                previous = index - 1
            else:
                # Slots 30..31: repeat the immediately preceding fragment.
                source = index - 1
                if lengths[source] * 2 > MAX_LOGIC_LENGTH:
                    times = 1
                else:
                    times = 2
                definitions.append((2, source, times))
                lengths.append(lengths[source] * times)
                continue

            # Concatenation with a random palette singleton (indices 0..15).
            palette = rng.randrange(16)
            definitions.append((1, previous, palette))
            lengths.append(lengths[previous] + 1)

        group += 1

    if len(definitions) != total:
        raise RuntimeError("pressure generator produced wrong definition count")
    return definitions


def build_pressure_volume(
    seed: int = PRESSURE_SEED,
    total: int = PRESSURE_TOTAL,
) -> bytes:
    """Build the complete seed-333 pressure-test volume."""
    return encode_volume(pressure_definitions(seed, total))


def split_chunks(data: bytes, size: int = 64 * 1024) -> List[bytes]:
    """Split a volume into non-empty chunks of at most ``size`` bytes."""
    if size <= 0:
        raise ValueError("chunk size must be positive")
    return [data[start:start + size] for start in range(0, len(data), size)]


def byte_chunks(data: bytes) -> Iterator[bytes]:
    """Yield the volume one byte at a time (for small-volume checks)."""
    for value in data:
        yield bytes((value,))


def build_demo_volume() -> bytes:
    """A small hand-designed tape with independently known expected rows.

    Final sequence (last fragment, index 7)::

        light pattern: 0 1 2 | 0 1 2 | 3
    """
    defs: List[Definition] = [
        (0, 0),  # 0: [0]
        (0, 1),  # 1: [1]
        (0, 2),  # 2: [2]
        (0, 3),  # 3: [3]
        (1, 0, 1),       # 4: [0, 1]
        (1, 4, 2),       # 5: [0, 1, 2]
        (2, 5, 2),       # 6: [0, 1, 2, 0, 1, 2]
        (1, 6, 3),       # 7: [0, 1, 2, 0, 1, 2, 3]  <- screening sequence
    ]
    return encode_volume(defs)
