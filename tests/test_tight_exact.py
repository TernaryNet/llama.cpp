#!/usr/bin/env python3
"""Our stored ternary formats packed into the fork's grid block types decode to the stored values exactly.

Random stored rows in the tight layout (T3G128S8 and U9G128S8: codes five to a byte per digit, an 8-bit k per row and
group of 128, an fp16 r per row; the last group of a row short when the width is not a multiple of 128) are packed by
the converter's packing (gguf.tight) at the widths 1,856 and 2,688 (T3_6 / U9_3, 64-weight blocks) and 2,304 and 5,120
(T3_4 / U9_2 and T3_2: the types that carried these formats before), then decoded three ways: the packing's own
inverse, gguf-py's dequantization, and the C library's (ggml's to_float, through ctypes). Each is held, weight by
weight, against one reference decoder written from the format's definition (the tight layout of ptq/FORMATS.md):

    value = fp32(2^(-k / 16)) * fp16(r) * t        (in float64, where it is exact: 24 + 11 + 3 bits)

- the codes of every weight equal the stored ones, and D[k'] * f (the grid scale times the row factor, float64) equals
  fp32(2^(-k/16)) * r, so code * D[k'] * f is the stored value exactly, the short last group's 64 weights included;
- in F32 arithmetic fp32(D[k'] * f) == fp32(fp32(2^(-k/16)) * r) bit for bit, the identity a kernel relies on;
- gguf-py's and C's decoded block values are bit-equal to each other and to fp32(code * D[k']).

A negative control changes one grid code of a short last group and one code in it: each must be found. Prints one JSON
line with the counts; exit 0 when every check holds, 1 otherwise, 77 when numpy or the library is missing (skipped).

    test_tight_exact.py [--lib build/bin/libggml-base.so] [--rows 64] [--seed 1856] [--json OUT]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    print("SKIP: numpy is not installed")
    sys.exit(77)

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

import gguf  # noqa: E402
from gguf import tight  # noqa: E402
from gguf.constants import GGMLQuantizationType as T  # noqa: E402

LEVELS = {"T3G128S8": 1, "U9G128S8": 4}
DIGITS = {"T3G128S8": 1, "U9G128S8": 2}
# width -> the carrier of each stored format
CASES = [
    (1856, {"T3G128S8": T.T3_6, "U9G128S8": T.U9_3}),
    (2688, {"T3G128S8": T.T3_6, "U9G128S8": T.U9_3}),
    (2304, {"T3G128S8": T.T3_4, "U9G128S8": T.U9_2}),
    (5120, {"T3G128S8": T.T3_2, "U9G128S8": T.U9_2}),
]


# --- the reference: the tight layout and the value of a weight, from the format's definition alone ------------------


def ref_encode(t: np.ndarray, digits: int) -> np.ndarray:
    """Codes [R, C] -> tight code bytes: per five codes one byte a digit (most significant digit's byte first), a
    byte = sum_i u_i 3^i over its five codes (u the digit of t + lim, the first code least significant), padded
    with code 0."""
    r, c = t.shape
    lim = (3**digits - 1) // 2
    nf = (c + 4) // 5
    out = np.zeros((r, nf * digits), np.uint8)
    for row in range(r):
        for f in range(nf):
            for p in range(digits):
                b = 0
                for i in range(5):
                    col = 5 * f + i
                    u = (int(t[row, col]) if col < c else 0) + lim
                    b += ((u // 3 ** (digits - 1 - p)) % 3) * 3**i
                out[row, f * digits + p] = b
    return out


def ref_decode(raw: np.ndarray, k: np.ndarray, r: np.ndarray, digits: int, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Tight bytes, k, r -> (codes int [R, C], the value of every weight float64 [R, C])."""
    rows = raw.shape[0]
    lim = (3**digits - 1) // 2
    t = np.zeros((rows, c), np.int64)
    for col in range(c):
        f, i = divmod(col, 5)
        u = np.zeros(rows, np.int64)
        for p in range(digits):
            u = 3 * u + (raw[:, f * digits + p].astype(np.int64) // 3**i) % 3
        t[:, col] = u - lim
    g = np.arange(c) // 128
    s = np.exp2(-k.astype(np.float64) / 16).astype(np.float32).astype(np.float64)[:, g]
    s = s * np.asarray(r, np.float16).astype(np.float64)[:, None]
    return t, s * t


# --- the C library ----------------------------------------------------------------------------------------------------


class _Traits(ctypes.Structure):
    _fields_ = [
        ("type_name", ctypes.c_char_p),
        ("blck_size", ctypes.c_int64),
        ("blck_size_interleave", ctypes.c_int64),
        ("type_size", ctypes.c_size_t),
        ("is_quantized", ctypes.c_bool),
        ("to_float", ctypes.c_void_p),
        ("from_float_ref", ctypes.c_void_p),
    ]


_TO_FLOAT = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64)


def c_to_float(lib: ctypes.CDLL, qt: T, data: np.ndarray, n: int) -> np.ndarray:
    tr = lib.ggml_get_type_traits(int(qt)).contents
    if tr.blck_size != gguf.GGML_QUANT_SIZES[qt][0] or tr.type_size != gguf.GGML_QUANT_SIZES[qt][1]:
        raise RuntimeError(f"{qt.name}: the library's block {tr.blck_size} / {tr.type_size} differs from gguf-py's")
    data = np.ascontiguousarray(data, np.uint8)
    out = np.zeros(n, np.float32)
    _TO_FLOAT(tr.to_float)(data.ctypes.data, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n)
    return out


# --- the checks -----------------------------------------------------------------------------------------------------


def stored_rows(rng: np.random.Generator, rows: int, c: int, stored: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codes, k and r of random stored rows: codes uniform over the levels (the first rows all at the extremes), k
    within a span of 0..111 anywhere in 0..255 (a row at span 111 and the ends of the range among them), r of either
    sign over many octaves."""
    lim = LEVELS[stored]
    g = (c + 127) // 128
    t = rng.integers(-lim, lim + 1, size=(rows, c))
    t[0, :] = lim
    t[1, :] = -lim
    span = rng.integers(0, 112, size=rows)
    span[2:5] = 111
    lo = rng.integers(0, 256 - span)
    lo[2], lo[3], lo[4] = 0, 144, 70
    k = lo[:, None] + (rng.random((rows, g)) * (span[:, None] + 1)).astype(np.int64)
    k[2:5, 0], k[2:5, -1] = lo[2:5], lo[2:5] + 111
    r = (rng.choice([-1.0, 1.0], size=rows) * np.exp2(rng.uniform(-14, 4, size=rows))).astype(np.float16)
    r[r == 0] = np.float16(1.0)
    return t, k.astype(np.uint8), r


def check(lib, rng, rows: int, c: int, stored: str, want: T, corrupt: bool = False) -> dict:
    digits = DIGITS[stored]
    t0, k, r = stored_rows(rng, rows, c, stored)
    raw = ref_encode(t0, digits)
    t_ref, v_ref = ref_decode(raw, k, r, digits, c)
    assert np.array_equal(t_ref, t0), "the reference decoder does not invert its encoder"

    qt, blocks, factor = tight.pack(raw, k, r, stored, c)
    res = {"stored": stored, "columns": c, "rows": rows, "type": qt.name, "expected_type": want.name}
    if qt != want:
        res["fail"] = f"carrier {qt.name}, expected {want.name}"
        return res
    if corrupt:
        # the last block of row 5: in a 64-weight block it lies wholly in the short last group (at 1,856)
        nbytes = gguf.GGML_QUANT_SIZES[qt][1]
        blocks = blocks.copy()
        blocks[5, -nbytes] ^= 0x01  # its grid code (byte 0 of every 64-weight block)
        blocks[6, -1] = (int(blocks[6, -1]) + 81) % 256  # a trit byte of row 6's last block

    codes, kw = tight.unpack_blocks(blocks, qt, c)
    grid = gguf.quants.T3_2._GRID.astype(np.float64)
    d = grid[kw.astype(np.intp)]
    v_packed = d * factor.astype(np.float64)[:, None] * codes.astype(np.float64)
    short = np.zeros(c, bool)
    if c % 128:
        short[c - c % 128:] = True

    bad_codes = codes.astype(np.int64) != t_ref
    bad_value = v_packed.view(np.uint64) != v_ref.view(np.uint64)
    # an F32 scale identity per weight: fp32(D[k'] * f) against fp32(fp32(2^(-k/16)) * r)
    g = np.arange(c) // 128
    s32 = (np.exp2(-k.astype(np.float64) / 16).astype(np.float32)[:, g] * np.asarray(r, np.float16).astype(np.float32)[:, None]).astype(np.float32)
    p32 = (grid[kw.astype(np.intp)].astype(np.float32) * factor[:, None]).astype(np.float32)
    bad_f32 = p32.view(np.uint32) != s32.view(np.uint32)

    # the block values: gguf-py, C, and code * D[k'] rounded once to F32
    blk_py = gguf.quants.dequantize(blocks, qt).reshape(rows, c).astype(np.float32)
    blk_c = c_to_float(lib, qt, blocks, rows * c).reshape(rows, c) if lib is not None else None
    blk_ref = (d * codes.astype(np.float64)).astype(np.float32)
    bad_py = blk_py.view(np.uint32) != blk_ref.view(np.uint32)
    bad_c = (blk_c.view(np.uint32) != blk_ref.view(np.uint32)) if blk_c is not None else np.zeros_like(bad_py)

    res.update({
        "weights": int(rows * c),
        "short_group_weights": int(rows * short.sum()),
        "code_mismatches": int(bad_codes.sum()),
        "value_mismatches": int(bad_value.sum()),
        "value_mismatches_short_group": int(bad_value[:, short].sum()),
        "f32_scale_mismatches": int(bad_f32.sum()),
        "gguf_py_block_mismatches": int(bad_py.sum()),
        "c_block_mismatches": int(bad_c.sum()) if blk_c is not None else None,
        "bpw_with_row_factor": 8 * (blocks.shape[1] + 4) / c,
    })
    res["exact"] = all(res[key] == 0 for key in ("code_mismatches", "value_mismatches", "f32_scale_mismatches",
                                                  "gguf_py_block_mismatches")) and res["c_block_mismatches"] in (0, None)
    return res


def find_lib(arg: str | None) -> Path | None:
    if arg:
        return Path(arg)
    root = Path(__file__).resolve().parent.parent
    for p in (root / "build" / "bin" / "libggml-base.so", root / "build" / "bin" / "libggml-base.dylib"):
        if p.exists():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    ap.add_argument("--lib", help="libggml-base (shared); default build/bin/libggml-base.so")
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1856)
    ap.add_argument("--json", help="also write the summary here")
    ap.add_argument("--no-lib", action="store_true", help="skip the C decoder (gguf-py and the packing only)")
    a = ap.parse_args()

    lib = None
    if not a.no_lib:
        path = find_lib(a.lib)
        if path is None or not path.exists():
            print(f"SKIP: no shared libggml-base ({path})")
            return 77
        lib = ctypes.CDLL(str(path))
        lib.ggml_get_type_traits.restype = ctypes.POINTER(_Traits)
        lib.ggml_get_type_traits.argtypes = (ctypes.c_int,)

    rng = np.random.default_rng(a.seed)
    results = []
    for c, carriers in CASES:
        for stored, want in carriers.items():
            res = check(lib, rng, a.rows, c, stored, want)
            results.append(res)
            print(f"{stored} C={c:5d} -> {res['type']:5s}: {res.get('weights', 0):7d} weights "
                  f"({res.get('short_group_weights', 0)} in short groups), codes {res.get('code_mismatches')} / values "
                  f"{res.get('value_mismatches')} / F32 scales {res.get('f32_scale_mismatches')} / gguf-py "
                  f"{res.get('gguf_py_block_mismatches')} / C {res.get('c_block_mismatches')} mismatches, "
                  f"{res.get('bpw_with_row_factor', 0):.4f} bits a weight with the row factor: "
                  f"{'exact' if res.get('exact') else 'FAIL ' + res.get('fail', '')}")
    # the negative control: a corrupted short group must be found, by the value check and the block checks
    controls = []
    for stored, want in CASES[0][1].items():
        res = check(lib, rng, max(a.rows, 8), CASES[0][0], stored, want, corrupt=True)
        found = res.get("value_mismatches_short_group", 0) > 0 and res.get("code_mismatches", 0) > 0
        controls.append({"stored": stored, "found": found, "value_mismatches_short_group": res.get("value_mismatches_short_group"),
                         "code_mismatches": res.get("code_mismatches")})
        print(f"negative control {stored} C={CASES[0][0]}: {'found, as it must be' if found else 'NOT FOUND'} "
              f"({res.get('value_mismatches_short_group')} short-group values, {res.get('code_mismatches')} codes)")
    ok = all(r.get("exact") for r in results) and all(cn["found"] for cn in controls)
    summary = {"ok": ok, "c_decoder": lib is not None, "cases": results, "negative_controls": controls}
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))
    print(json.dumps({"ok": ok, "cases": len(results), "exact": sum(bool(r.get("exact")) for r in results),
                      "weights": sum(r.get("weights", 0) for r in results),
                      "short_group_weights": sum(r.get("short_group_weights", 0) for r in results),
                      "controls_found": sum(cn["found"] for cn in controls)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
