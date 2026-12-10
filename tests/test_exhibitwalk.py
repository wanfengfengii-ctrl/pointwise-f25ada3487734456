"""Contract and differential tests for exhibitwalk.

Run with:  python3 -B -m unittest discover -s tests -v
or via the registered local verification entry:
           python3 -B -m exhibitwalk.verify
"""

import os
import random
import struct
import sys
import unittest
import zlib
from pathlib import Path

# Allow ``import exhibitwalk`` regardless of the discovery working directory.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exhibitwalk import stats  # noqa: E402
from exhibitwalk.core import MAGIC, MAX_LOGIC_LENGTH  # noqa: E402
from exhibitwalk.tapegen import (  # noqa: E402
    build_demo_volume,
    build_pressure_volume,
    byte_chunks,
    encode_volume,
    pressure_definitions,
    split_chunks,
)


# ---------------------------------------------------------------------------
# Brute-force oracle
# ---------------------------------------------------------------------------

def expand(definitions):
    """Expand definition tuples into the final fragment's light-index list."""
    sequences = []
    for d in definitions:
        tag = d[0]
        if tag == 0:
            sequences.append([d[1]])
        elif tag == 1:
            sequences.append(sequences[d[1]] + sequences[d[2]])
        else:
            sequences.append(sequences[d[1]] * d[2])
    return sequences[-1]


def naive_summary(sequence, mask):
    total = 0
    transitions = 0
    longest = 0
    current = 0
    previous_lit = False
    for light in sequence:
        lit = bool(mask & (1 << light))
        if lit:
            total += 1
            if not previous_lit:
                transitions += 1
            current += 1
            if current > longest:
                longest = current
        else:
            current = 0
        previous_lit = lit
    return total, transitions, longest


def chunk_modes(data):
    """All chunk-delivery shapes the contract promises equivalence for."""
    yield "whole-bytes", data
    yield "one-chunk-list", [data]
    yield "64k-chunks", split_chunks(data, 64 * 1024)
    yield "7-byte-chunks", split_chunks(data, 7)
    yield "1-byte-chunks", list(byte_chunks(data))
    yield "generator-7", (data[i:i + 7] for i in range(0, len(data), 7))
    yield "byte-generator", byte_chunks(data)


def assert_all_modes_equal(testcase, data, masks, expected=None):
    reference = None
    for name, chunks in chunk_modes(data):
        rows, error = stats(chunks, masks)
        testcase.assertIsNone(error, f"mode {name}: unexpected error {error}")
        if reference is None:
            reference = rows
        testcase.assertEqual(
            rows, reference, f"mode {name} rows differ from whole: {rows} vs {reference}"
        )
    if expected is not None:
        testcase.assertEqual(reference, list(expected))
    return reference


# ---------------------------------------------------------------------------
# Hand-built contract cases
# ---------------------------------------------------------------------------

class TestHappyPath(unittest.TestCase):
    def test_demo_tape_known_rows_and_chunk_invariance(self):
        data = build_demo_volume()
        # Sequence [0,1,2,0,1,2,3]; see exhibitwalk/tapegen.py docstring.
        expected = [
            (4, 3, 2),  # 0x5555 lights {0,2}: 1011010 -> runs 1,2,1
            (4, 2, 2),  # 0x7333 lights {0,1} within 0..3: 1101100 -> runs 2,2
        ]
        rows = assert_all_modes_equal(self, data, (0x5555, 0x7333), expected)
        self.assertEqual(rows, expected)

    def test_all_masks_on_single_lights(self):
        # N=16: final fragment is light 15 (last definition).
        defs = [(0, i) for i in range(16)]
        data = encode_volume(defs)
        rows, error = stats(data, (0xFFFF, 0x0000))
        self.assertIsNone(error)
        self.assertEqual(rows[0], (1, 1, 1))   # light 15 lit by full mask
        self.assertEqual(rows[1], (0, 0, 0))   # empty mask

    def test_mask_bits_beyond_15_are_ignored(self):
        data = encode_volume([(0, 7)])
        rows, error = stats(data, (0x1FFFF, 0x0000))  # bit 7 set + high bits
        self.assertIsNone(error)
        self.assertEqual(rows[0], (1, 1, 1))

    def test_exact_max_logic_length_is_accepted(self):
        # One singleton repeated 2**63-1 times is exactly the allowed cap.
        defs = [(0, 0), (2, 0, MAX_LOGIC_LENGTH)]
        data = encode_volume(defs)
        rows, error = stats(data, (0x0001, 0x0002))
        self.assertIsNone(error, msg=f"unexpected error {error}")
        self.assertEqual(rows[0], (MAX_LOGIC_LENGTH, 1, MAX_LOGIC_LENGTH))
        self.assertEqual(rows[1], (0, 0, 0))

    def test_concat_seam_merges_runs(self):
        # A=[0] B=[0]: concatenation must form one run of length 2, and the
        # virtual off before the start gives exactly one transition.
        data = encode_volume([(0, 0), (0, 0), (1, 0, 1)])
        rows, error = stats(data, (0x0001, 0x0000))
        self.assertIsNone(error)
        self.assertEqual(rows[0], (2, 1, 2))

    def test_repetition_seams_merge(self):
        # Fragment [0,1,0] under mask bit0 -> pattern 1 0 1; repeated twice
        # gives 1 0 1 1 0 1: runs 1,2,1 -> T=3 X=2 C=4.
        data = encode_volume([
            (0, 0), (0, 1),
            (1, 0, 1),       # 2: [0,1]
            (1, 2, 0),       # 3: [0,1,0]
            (2, 3, 2),       # 4: [0,1,0,0,1,0]
        ])
        rows, error = stats(data, (0x0001, 0xFFFF))
        self.assertIsNone(error)
        self.assertEqual(rows[0], (4, 3, 2))
        # Full mask: six steps, no off at all -> one run of six.
        self.assertEqual(rows[1], (6, 1, 6))


class TestChunkingEquivalenceOnRandomTapes(unittest.TestCase):
    def test_random_small_tapes_against_brute_force(self):
        rng = random.Random(20241210)
        masks_choices = [
            (0x0000, 0xFFFF),
            (0x5555, 0x7333),
            (0x0001, 0x8000),
            (0xA5A5, 0x3C3C),
            (0xFFFF, 0x000F),
        ]
        for trial in range(120):
            n = rng.randint(1, 70)
            defs = []
            for i in range(n):
                choice = rng.random()
                if i < 4 or choice < 0.30:
                    defs.append((0, rng.randrange(16)))
                elif choice < 0.70:
                    if i == 0:
                        defs.append((0, rng.randrange(16)))
                    else:
                        a = rng.randrange(i)
                        b = rng.randrange(i)
                        defs.append((1, a, b))
                else:
                    if i == 0:
                        defs.append((0, rng.randrange(16)))
                    else:
                        ref = rng.randrange(i)
                        times = rng.choice([1, 2, 2, 3, 4, 5, 8])
                        defs.append((2, ref, times))
            # Keep brute-force expansion bounded: regenerate if too long.
            try:
                sequence = expand(defs)
            except (MemoryError, RecursionError):
                continue
            if len(sequence) > 200_000:
                continue
            masks = rng.choice(masks_choices)
            expected = [naive_summary(sequence, masks[0]),
                        naive_summary(sequence, masks[1])]
            data = encode_volume(defs)
            assert_all_modes_equal(self, data, masks, expected)


class TestRejectionPositions(unittest.TestCase):
    def _raw(self, body: bytes, count: int = 1, crc_over: bytes | None = None,
             crc_value: int | None = None) -> bytes:
        head = MAGIC + struct.pack("<I", count) + body
        if crc_value is None:
            crc_value = zlib.crc32(head) & 0xFFFFFFFF
        return head + struct.pack("<I", crc_value)

    def test_bad_magic_returns_zero(self):
        data = b"XXXX" + struct.pack("<I", 1) + b"\x00\x00" + struct.pack(
            "<I", zlib.crc32(b"XXXX" + struct.pack("<I", 1) + b"\x00\x00") & 0xFFFFFFFF)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 0))

    def test_count_out_of_range_returns_zero(self):
        for bad_count in (0, 120_001, 0xFFFFFFFF, 0x80000000):
            data = MAGIC + struct.pack("<I", bad_count)
            rows, error = stats(data, (0xFFFF, 0xFFFF))
            self.assertEqual(rows, [])
            self.assertEqual(error, 0, msg=f"count={bad_count}")

    def test_illegal_type_byte_reports_its_position(self):
        # Header is 8 bytes; type byte of fragment 0 sits at offset 8.
        data = self._raw(b"\x09")  # tag 9, no body
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 8))

    def test_light_out_of_range_reports_type_position(self):
        data = self._raw(b"\x00\x10")  # type 0, light 16
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 8))

    def test_undefined_ref_reports_type_position(self):
        # Fragment 0: light 1 at offset 8..9. Fragment 1 type at offset 10.
        body = b"\x00\x01" + b"\x01" + struct.pack("<II", 0, 1)
        data = self._raw(body, count=2)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 10))

    def test_huge_ref_reports_type_position(self):
        body = b"\x00\x01" + b"\x01" + struct.pack("<II", 0xFFFFFFF0, 0)
        data = self._raw(body, count=2)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 10))

    def test_zero_repetition_reports_type_position(self):
        body = b"\x00\x00" + b"\x02" + struct.pack("<IQ", 0, 0)
        data = self._raw(body, count=2)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 10))

    def test_overlong_logic_reports_type_position(self):
        # Singleton repeated 2**63 -> length 2**63 > MAX_LOGIC_LENGTH.
        body = b"\x00\x00" + b"\x02" + struct.pack("<IQ", 0, 1 << 63)
        data = self._raw(body, count=2)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 10))

    def test_concat_overlong_reports_type_position(self):
        # Build two MAX-length repetitions of a singleton then concat them.
        defs = [
            (0, 0),
            (2, 0, MAX_LOGIC_LENGTH),   # index 1: length MAX
            (2, 0, MAX_LOGIC_LENGTH),   # index 2: length MAX
            (1, 1, 2),                   # index 3: 2*MAX > MAX
        ]
        data = encode_volume(defs)
        # Type byte of fragment 3: offsets: header 8
        # frag0: 2; frag1: 13; frag2: 13 -> type pos = 8+2+13+13 = 36.
        type_pos = 8 + 2 + 13 + 13
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], type_pos))

    def test_bad_crc_reports_crc_first_byte(self):
        data = bytearray(build_demo_volume())
        data[-1] ^= 0xFF  # corrupt a CRC byte
        crc_pos = len(data) - 4
        rows, error = stats(bytes(data), (0x5555, 0x7333))
        self.assertEqual((rows, error), ([], crc_pos))

    def test_payload_corruption_that_keeps_grammar_reports_crc_pos(self):
        data = bytearray(build_demo_volume())
        # Flip the light byte of fragment 0 (offset 9): grammar stays valid.
        self.assertEqual(data[8], 0x00)  # type 0
        data[9] = (data[9] + 1) & 0x0F
        rows, error = stats(bytes(data), (0x5555, 0x7333))
        self.assertEqual((rows, error), ([], len(data) - 4))

    def test_extra_trailing_byte_reports_first_extra(self):
        good = build_demo_volume()
        for extra in (b"\x00", b"\x00\x01\x02", b"TAIL"):
            data = good + extra
            rows, error = stats(data, (0xFFFF, 0xFFFF))
            self.assertEqual(rows, [])
            self.assertEqual(error, len(good), msg=f"extra={extra!r}")

    def test_truncated_prefixes_report_first_missing_byte(self):
        data = build_demo_volume()
        for cut in range(0, len(data)):
            prefix = data[:cut]
            rows, error = stats(prefix, (0x5555, 0x7333))
            self.assertEqual(rows, [], msg=f"cut={cut}")
            self.assertEqual(error, cut, msg=f"cut={cut}: error={error}")
            # Chunked delivery of the same prefix must report the same point.
            rows2, error2 = stats(list(byte_chunks(prefix)), (0x5555, 0x7333))
            self.assertEqual(rows2, [])
            self.assertEqual(error2, cut, msg=f"bytewise cut={cut}: {error2}")

    def test_error_positions_invariant_under_chunking(self):
        good = build_demo_volume()
        bad_cases = {
            "bad-magic": b"XXXX" + good[4:],
            "bad-crc": good[:-1] + bytes((good[-1] ^ 0xFF,)),
            "trailing": good + b"\x99",
            "truncated": good[: len(good) // 2],
            "illegal-tag": (good[:8] + b"\x07" + good[9:]),
        }
        for name, bad in bad_cases.items():
            expected = stats(bad, (0x5555, 0x7333))[1]
            for mode_name, chunks in chunk_modes(bad):
                rows, error = stats(chunks, (0x5555, 0x7333))
                self.assertEqual(rows, [], msg=f"{name}/{mode_name} rows")
                self.assertEqual(error, expected,
                                 msg=f"{name}/{mode_name}: {error} != {expected}")

    def test_rejection_does_not_poison_later_calls_same_process(self):
        good = build_demo_volume()
        bad = good[:17]
        for _ in range(3):
            rows_bad, err_bad = stats(bad, (0x5555, 0x7333))
            self.assertEqual(rows_bad, [])
            self.assertIsInstance(err_bad, int)
            rows_good, err_good = stats(good, (0x5555, 0x7333))
            self.assertIsNone(err_good)
            self.assertEqual(len(rows_good), 2)

    def test_empty_chunks(self):
        rows, error = stats([], (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 0))
        rows, error = stats(iter(()), (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 0))

    def test_first_fragment_cannot_reference_itself(self):
        # N=1: a type-1 fragment at index 0 referencing index 0 is not yet
        # defined (the fragment is still being declared).
        head = MAGIC + struct.pack("<I", 1) + b"\x01" + struct.pack("<II", 0, 0)
        data = head + struct.pack("<I", zlib.crc32(head) & 0xFFFFFFFF)
        rows, error = stats(data, (0xFFFF, 0xFFFF))
        self.assertEqual((rows, error), ([], 8))

    def test_minimal_valid_volume(self):
        data = encode_volume([(0, 15)])
        rows, error = stats(data, (0x8000, 0x0001))
        self.assertIsNone(error)
        self.assertEqual(rows, [(1, 1, 1), (0, 0, 0)])

    def test_mask_order_is_preserved(self):
        data = build_demo_volume()
        a, b = stats(data, (0x5555, 0x7333))[0]
        swapped, err = stats(data, (0x7333, 0x5555))
        self.assertIsNone(err)
        self.assertEqual(swapped, [b, a])


class TestPressureShape(unittest.TestCase):
    def test_pressure_definition_shape(self):
        defs = pressure_definitions()
        self.assertEqual(len(defs), 120_000)
        self.assertEqual([d[0] for d in defs[:16]], [0] * 16)
        self.assertEqual([d[1] for d in defs[:16]], list(range(16)))
        # Every reference must point at an earlier definition.
        for i, d in enumerate(defs):
            if d[0] == 1:
                self.assertLess(d[1], i)
                self.assertLess(d[2], i)
            elif d[0] == 2:
                self.assertLess(d[1], i)
                self.assertGreaterEqual(d[2], 1)

    def test_pressure_volume_parses_and_chunk_modes_agree(self):
        data = build_pressure_volume()
        self.assertEqual(data[:4], MAGIC)
        self.assertEqual(struct.unpack_from("<I", data, 4)[0], 120_000)
        rows_whole, err_whole = stats(data, (0x5555, 0x7333))
        self.assertIsNone(err_whole)
        rows_64k, err_64k = stats(split_chunks(data, 65536), (0x5555, 0x7333))
        self.assertIsNone(err_64k)
        self.assertEqual(rows_whole, rows_64k)
        # Sanity: both masks light a non-empty subset of the tape.
        for row in rows_whole:
            lit, transitions, longest = row
            self.assertGreater(lit, 0)
            self.assertGreaterEqual(transitions, 1)
            self.assertGreaterEqual(longest, 1)
            self.assertLessEqual(longest, lit)
            self.assertLessEqual(transitions, lit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
