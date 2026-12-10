"""Directly runnable local verification entry.

Usage (from the repository root)::

    python3 -B -m exhibitwalk.verify

It runs:

1. the full ``unittest`` contract/differential suite under ``tests/``;
2. the fixed-seed-333 / 120000-definition pressure scenario with the two load
   masks ``0x5555`` and ``0x7333``, checking whole-volume vs 64 KiB shard
   results, the single-process CPU cap (12 s) and the Python allocation peak
   cap (16 MiB, measured with ``tracemalloc`` around the ``stats`` call only;
   the prepared volume and shard list are built before measurement);
3. byte-at-a-time delivery of a small pressure-shaped tape;
4. rejection-then-compliant-summary recovery inside one process.

Exits non-zero if any covered check fails.
"""

from __future__ import annotations

import gc
import os
import sys
import time
import tracemalloc
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = ROOT / "tests"

from exhibitwalk import stats  # noqa: E402
from exhibitwalk.tapegen import (  # noqa: E402
    build_demo_volume,
    build_pressure_volume,
    byte_chunks,
    split_chunks,
)

LOAD_MASKS = (0x5555, 0x7333)
CPU_LIMIT_SECONDS = 12.0
ALLOC_LIMIT_BYTES = 16 * 1024 * 1024


def run_unit_suite() -> bool:
    print("\n=== [1/4] contract + differential unittest suite ===", flush=True)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    loader = unittest.TestLoader()
    suite = loader.discover(str(TESTS_DIR), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def run_pressure_gate(failures: list[str]) -> None:
    print("\n=== [2/4] seed 333 / 120000 definitions pressure gate ===", flush=True)
    build_started = time.perf_counter()
    volume = build_pressure_volume(seed=333, total=120_000)
    chunks_64k = split_chunks(volume, 64 * 1024)
    build_seconds = time.perf_counter() - build_started
    print(
        f"volume={len(volume)} bytes ({len(volume) / 1024:.1f} KiB), "
        f"shards={len(chunks_64k)} (<=64 KiB), generation={build_seconds:.3f}s",
        flush=True,
    )

    rows_whole, err_whole = stats(volume, LOAD_MASKS)
    rows_shards, err_shards = stats(chunks_64k, LOAD_MASKS)
    if err_whole is not None or err_shards is not None:
        failures.append(f"pressure parse failed: whole={err_whole} shards={err_shards}")
        return
    if rows_whole != rows_shards:
        failures.append("whole-volume and 64 KiB-shard rows differ")
        return
    print(f"rows for masks {[hex(m) for m in LOAD_MASKS]}: {rows_whole}", flush=True)

    # Independent CPU measurement around a single stats call; input already
    # prepared (and warm caches from the two calls above).
    gc.collect()
    cpu_started = time.process_time()
    rows_cpu, err_cpu = stats(chunks_64k, LOAD_MASKS)
    cpu_seconds = time.process_time() - cpu_started
    if err_cpu is not None or rows_cpu != rows_whole:
        failures.append("timed pressure call returned inconsistent results")
    print(f"single-call CPU time: {cpu_seconds:.3f} s (cap {CPU_LIMIT_SECONDS:.0f} s)",
          flush=True)
    if cpu_seconds > CPU_LIMIT_SECONDS:
        failures.append(f"CPU {cpu_seconds:.3f}s exceeds {CPU_LIMIT_SECONDS}s")

    # Python allocation peak around one call only; chunks/volume are prepared
    # before tracemalloc starts.  Frame depth does not change the peak number
    # (only traceback detail / overhead), so use the default depth 1 to keep
    # the registered verification entry quick.
    gc.collect()
    tracemalloc.start(1)
    try:
        rows_mem, _ = stats(chunks_64k, LOAD_MASKS)
        _current, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if rows_mem != rows_whole:
        failures.append("memory-measured pressure call returned inconsistent rows")
    peak_mib = peak_bytes / (1024 * 1024)
    print(
        f"Python allocation peak during stats: {peak_mib:.2f} MiB "
        f"(cap {ALLOC_LIMIT_BYTES / (1024 * 1024):.0f} MiB, "
        f"excludes prepared volume/shards)",
        flush=True,
    )
    if peak_bytes > ALLOC_LIMIT_BYTES:
        failures.append(f"allocation peak {peak_mib:.2f} MiB exceeds 16 MiB")


def run_bytewise_small(failures: list[str]) -> None:
    print("\n=== [3/4] byte-at-a-time small pressure-shaped tape ===", flush=True)
    small = build_pressure_volume(seed=333, total=64)
    masks = (0x5555, 0x7333)
    rows_whole, err_whole = stats(small, masks)
    rows_byte, err_byte = stats(byte_chunks(small), masks)
    print(f"small tape bytes={len(small)} rows={rows_whole}", flush=True)
    if err_whole is not None or err_byte is not None:
        failures.append(f"bytewise small tape errors: {err_whole}/{err_byte}")
    elif rows_whole != rows_byte:
        failures.append("bytewise delivery differs from whole delivery on small tape")
    else:
        print("byte-by-byte delivery matches whole-volume result", flush=True)

    demo = build_demo_volume()
    rows_demo_byte, err_demo = stats(list(byte_chunks(demo)), masks)
    if err_demo is not None or rows_demo_byte != [
        (4, 3, 2), (4, 2, 2)
    ]:
        failures.append(f"bytewise demo tape mismatch: {rows_demo_byte} {err_demo}")


def run_recovery_check(failures: list[str]) -> None:
    print("\n=== [4/4] rejection then compliant summary in one process ===", flush=True)
    good = build_demo_volume()
    bad_cases = [
        (b"XXXX" + good[4:], 0),                 # bad magic -> header error 0
        (good[:13], 13),                        # truncation -> first missing = 13
        (good + b"\x00", len(good)),            # trailing -> first extra
    ]
    for bad, expected_error in bad_cases:
        rows, error = stats(bad, (0x5555, 0x7333))
        if rows != [] or error != expected_error:
            failures.append(
                f"recovery precondition bad case expected ([],{expected_error}), "
                f"got ({rows},{error})"
            )
    rows, error = stats(good, (0x5555, 0x7333))
    expected = [(4, 3, 2), (4, 2, 2)]
    if error is not None or rows != expected:
        failures.append(f"post-rejection compliant summary failed: {rows} {error}")
    else:
        print(f"rejected volumes reported their points; subsequent valid tape "
              f"returned {rows}", flush=True)


def main() -> int:
    failures: list[str] = []
    suite_ok = run_unit_suite()
    if not suite_ok:
        failures.append("unittest suite reported failures")

    try:
        run_pressure_gate(failures)
    except Exception as exc:  # noqa: BLE001 - verification must report any crash
        failures.append(f"pressure gate crashed: {type(exc).__name__}: {exc}")
        raise

    try:
        run_bytewise_small(failures)
        run_recovery_check(failures)
    except Exception as exc:  # noqa: BLE001
        failures.append(f"extra checks crashed: {type(exc).__name__}: {exc}")

    print("\n" + "=" * 72)
    if failures:
        print("VERIFY FAILED:")
        for item in failures:
            print(f"  - {item}")
        print("=" * 72)
        return 1
    print("VERIFY OK: unit contract/differential tests, pressure limits "
          "(<12 s CPU, <16 MiB peak), chunk invariance and same-process "
          "recovery all passed.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
