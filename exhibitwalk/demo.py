"""Directly runnable business demo entry.

Usage (from the repository root)::

    python3 -B -m exhibitwalk.demo

It shows:

* a small hand-designed EW01 tape whose final sequence is
  ``[0,1,2,0,1,2,3]`` and the two mask summaries (with byte-at-a-time
  delivery proving shard invariance);
* the full fixed-seed-333 / 120000-definition load tape under masks
  ``0x5555`` and ``0x7333`` with timing;
* controlled rejection of malformed volumes with the exact reported error
  point (header error 0, illegal definition type offset, bad CRC offset,
  truncation first-missing offset, trailing first-extra offset);
* a compliant volume summarised again in the same process after rejection.

The demo exits non-zero if any displayed invariant fails.
"""

from __future__ import annotations

import struct
import time
import zlib

from . import stats
from .tapegen import (
    build_demo_volume,
    build_pressure_volume,
    byte_chunks,
    encode_volume,
    split_chunks,
)

MASK_A = 0x5555
MASK_B = 0x7333
FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {message}")
    if not condition:
        FAILURES.append(message)


def check_case(name: str, data: bytes, expected_error: int, explanation: str) -> None:
    rows, error = stats(data, (MASK_A, MASK_B))
    ok = rows == [] and error == expected_error
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: error={error} "
          f"(期望 {expected_error}) — {explanation}")
    if not ok:
        FAILURES.append(f"拒绝场景 {name} 的错误点为 {expected_error}，实际 {error}")


def show_small_tape() -> None:
    print("\n--- 场景 1：小型业务卷（末片序列 灯号 0 1 2 0 1 2 3） ---")
    volume = build_demo_volume()
    print(f"  卷大小 {len(volume)} 字节，EW01 头 + 8 个片段 + CRC32")
    rows, error = stats(volume, (MASK_A, MASK_B))
    print(f"  stats(整卷, (0x{MASK_A:04X}, 0x{MASK_B:04X})) -> {rows}, error={error}")
    check(error is None, "合法小卷无错误")
    check(rows == [(4, 3, 2), (4, 2, 2)], f"小卷两行结果正确: {rows}")

    rows_byte, error_byte = stats(list(byte_chunks(volume)), (MASK_A, MASK_B))
    check(error_byte is None and rows_byte == rows,
          "逐字节分片传入结果与整卷一致")

    rows_7, error_7 = stats(split_chunks(volume, 7), (MASK_A, MASK_B))
    check(error_7 is None and rows_7 == rows, "7 字节分片传入结果一致")

    print("  解读（字段顺序：总亮步数, 灭->亮起次数, 最长连续亮段）：")
    print("    掩码 0x5555 点亮灯号 {0,2,4,...}，本序列亮灭 pattern 1011010")
    print(f"      -> {rows[0]}（三段亮区长度 1/2/1，跨拼接缝的 2-0 合并为一段）")
    print("    掩码 0x7333 在灯号 0..3 内点亮 {0,1}，pattern 1101100")
    print(f"      -> {rows[1]}（两段长度均为 2）")


def show_pressure() -> None:
    print("\n--- 场景 2：固定种子 333 压测卷（120000 条定义，满载双掩码） ---")
    started = time.perf_counter()
    volume = build_pressure_volume(seed=333, total=120_000)
    gen_seconds = time.perf_counter() - started
    chunks = split_chunks(volume, 64 * 1024)
    print(f"  生成卷 {len(volume)} 字节（{len(volume) / 1024:.1f} KiB），"
          f"{len(chunks)} 个 <=64 KiB 分片，生成耗时 {gen_seconds:.3f}s")

    cpu_started = time.process_time()
    rows, error = stats(chunks, (MASK_A, MASK_B))
    cpu_seconds = time.process_time() - cpu_started
    print(f"  stats(64KiB 分片, 0x{MASK_A:04X}, 0x{MASK_B:04X}) "
          f"CPU 耗时 {cpu_seconds:.3f}s")
    print(f"    0x{MASK_A:04X} -> (总亮步数={rows[0][0]}, 起亮次数={rows[0][1]}, "
          f"最长亮段={rows[0][2]})")
    print(f"    0x{MASK_B:04X} -> (总亮步数={rows[1][0]}, 起亮次数={rows[1][1]}, "
          f"最长亮段={rows[1][2]})")
    check(error is None, "120000 片段压测卷成功汇总")
    check(cpu_seconds < 12.0, f"CPU {cpu_seconds:.3f}s < 12s 上限")

    rows_whole, err_whole = stats(volume, (MASK_A, MASK_B))
    check(err_whole is None and rows_whole == rows, "整卷与分片结果完全相同")


def show_rejections() -> None:
    print("\n--- 场景 3：约定的受控拒绝（同一进程内逐例展示坏点定位） ---")
    good = build_demo_volume()
    crc_pos = len(good) - 4

    # Header-level defects -> error code 0.
    bad_magic = b"XXXX" + good[4:]
    check_case("卷头魔数错误", bad_magic, 0,
               "卷头错误统一返回 error=0，且 rows=[]")

    count_zero_head = b"EW01" + struct.pack("<I", 0)
    check_case("片数为 0", count_zero_head, 0,
               "片数范围 1..120000，越界返回 0")

    # First illegal definition -> its type byte at absolute offset 8.
    illegal_tag = good[:8] + b"\x09" + good[9:]
    check_case("非法类型标记", illegal_tag, 8,
               "第一条非法定义：报其类型字节绝对位置 8")

    light16_body = b"\x00\x10"
    light16 = b"EW01" + struct.pack("<I", 1) + light16_body
    light16 += struct.pack("<I", zlib.crc32(light16) & 0xFFFFFFFF)
    check_case("灯号越界(16)", light16, 8,
               "类型 0 携带灯号 16：仍报类型字节位置 8")

    future_ref = encode_volume([(0, 1), (1, 0, 1)])
    check_case("引用尚未定义", future_ref, 10,
               "第 2 片（类型字节偏移 10）引用索引 1（自身）：报 10")

    # The local encoder refuses a zero count, so pack this malformed volume
    # by hand exactly as the wire format requires.
    zero_count_body = b"\x00\x00" + b"\x02" + struct.pack("<IQ", 0, 0)
    zero_count = b"EW01" + struct.pack("<I", 2) + zero_count_body
    zero_count += struct.pack("<I", zlib.crc32(zero_count) & 0xFFFFFFFF)
    check_case("重复次数为 0", zero_count, 10,
               "类型 2 次数 0：报其类型字节位置 10")

    overlong = encode_volume([(0, 0), (2, 0, 1 << 63)])
    check_case("逻辑段超长", overlong, 10,
               "重复 2^63 次使逻辑长度超过 2^63-1：报类型字节位置 10")

    # CRC / truncation / trailing positions.
    bad_crc = good[:-1] + bytes((good[-1] ^ 0xFF,))
    check_case("CRC 损坏", bad_crc, crc_pos,
               f"CRC 失败：报预期校验首字节位置 {crc_pos}")

    truncated = good[:-3]
    check_case("截断（缺尾 3 字节）", truncated, len(good) - 3,
               f"截断：报首个缺失字节位置 {len(good) - 3}")

    trailing = good + b"\x00"
    check_case("额外尾字节", trailing, len(good),
               f"尾随：报首个多余字节位置 {len(good)}")

    print("\n--- 场景 4：拒卷后同一进程继续汇总合规卷（无需重建环境） ---")
    rows_after, error_after = stats(good, (MASK_A, MASK_B))
    print(f"  恢复后 stats(合规小卷) -> {rows_after}, error={error_after}")
    check(error_after is None and rows_after == [(4, 3, 2), (4, 2, 2)],
          "拒卷后后续合规卷正常汇总")

    # And another compliant tape after all the bad calls.
    small_pressure = build_pressure_volume(seed=333, total=2000)
    rows_big, err_big = stats(small_pressure, (MASK_A, MASK_B))
    check(err_big is None and len(rows_big) == 2,
          f"同进程后续合规压力形状卷正常: {rows_big}")


def main() -> int:
    print("=" * 72)
    print("exhibitwalk 业务演示：EW01 走带卷的双掩码灯号统计")
    print("=" * 72)
    show_small_tape()
    show_pressure()
    show_rejections()
    print("\n" + "=" * 72)
    if FAILURES:
        print(f"DEMO FAILED: {len(FAILURES)} 项断言未通过")
        for item in FAILURES:
            print(f"  - {item}")
        print("=" * 72)
        return 1
    print("DEMO OK：所有演示场景输出符合约定。")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
