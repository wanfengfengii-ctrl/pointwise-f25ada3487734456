# exhibitwalk

Python library for reading **EW01** synthetic exhibit walk tapes delivered as
arbitrary byte shards and summarising the actual screening fragment (the last
definition) under two 16-bit light masks.

No third-party dependencies: Python 3.11 standard library only.

## Library API

```python
from exhibitwalk import stats

rows, error = stats(chunks, (0x5555, 0x7333))
```

* `chunks` is either one `bytes`/`bytearray`/`memoryview` (the whole volume)
  or an iterable of byte chunks in wire order (any split, including one byte
  per chunk). Chunk boundaries never affect results or error positions.
* `masks` is exactly two integer 16-bit masks; bit `i` set means light number
  `i` is lit.

Return value `(rows, error)`:

* Success: `error is None` and `rows` is `[(lit_steps, off_to_on_count,
  longest_lit_run), ...]` — one tuple per mask in mask order.
* Rejection: `rows == []` and `error` is:
  * `0` for a volume header error (magic != `EW01`, fragment count outside
    `1..120000`);
  * the absolute byte offset of the first illegal definition's **type byte**
    (bad tag, light > 15, reference to a not-yet-defined fragment, zero
    repetition count, logical length > `2**63 - 1`);
  * the absolute offset of the expected CRC field's first byte on CRC-32
    mismatch;
  * the absolute offset of the first missing byte on truncation;
  * the absolute offset of the first extra byte when trailing bytes exist.

The sequence before the first step is treated as off, and runs merge across
concatenation and repetition seams, exactly as required.

## Wire format

```
"EW01"                 4 ASCII bytes
uint32 LE  N           fragment count, 1 <= N <= 120000
N × fragment:
  uint8 tag
  tag 0: uint8 light (0..15)
  tag 1: uint32 LE ref A, uint32 LE ref B     (both earlier indices)
  tag 2: uint32 LE ref, uint64 LE count (> 0)
uint32 LE CRC-32       zlib.crc32 over all bytes before this field
```

## How it works

Logical expansions can be astronomically long (up to `2**63-1` steps), so the
sequence is never materialised. Each fragment stores a compact per-mask
monoid summary `(length, lit, runs, longest_run, leading_run, trailing_run)`
in a preallocated `array('Q')` (11 uint64 per fragment: shared length plus
five fields × two masks ≈ 10.1 MiB for 120000 fragments). Concatenation is
a six-field merge and repetition is a closed-form application of the same
merge; both are O(1) per fragment and mask. A bounded streaming cursor feeds
chunks through a small buffer, tracks the prefix CRC incrementally and reports
absolute offsets independent of shard boundaries.

## Registered run entries (`.pointwise-runtime.json`)

From the repository root:

```bash
python3 -B -m exhibitwalk.verify   # full tests + seed-333 pressure gates
python3 -B -m exhibitwalk.demo    # business scenarios + controlled rejections
```

`verify` exits non-zero on any failure. It runs the `tests/` unittest
contract/differential suite (brute-force oracle over 120 random small tapes
across seven chunk-delivery modes, every rejection/position case, and the
120000-definition seed-333 tape), then enforces the load limits measured
around a single `stats` call with prepared input excluded:

* single-process CPU < 12 s (measured ~0.3 s);
* Python allocation peak < 16 MiB via `tracemalloc` (measured ~10.2 MiB).

The standalone test suite can also be run directly:

```bash
python3 -B -m unittest discover -s tests -v
```

`exhibitwalk/tapegen.py` contains the deterministic seed-333 pressure volume
builder and small demo tape builder used by the entries above; it is a local
helper, not part of the parsing contract.
