"""Our stored ternary formats, in the tight layout a build writes, packed into the fork's grid block types exactly.

The stored formats (T3G128S8, U9G128S8): a weight is s[row, g] * t[row, col], g = col // 128, with t an integer code
(T3: -1..1; U9: -4..4, t + 4 = 3a + b) and s[row, g] = r[row] * 2^(-k[row, g] / 16), k uint8 and r fp16 one per row.
A row of C weights has ceil(C / 128) scales: the last group of a row whose width is not a multiple of 128 is short
(64 weights at C = 1,856). The codes of a row are packed on their own, five to a byte per digit, least significant
code first; a U9 row holds per five codes the byte of digit a, then the byte of digit b; a short last byte is padded
with code 0. So one row's code bytes are digits * ceil(C / 5).

The grid block types hold a code for every weight and an 8-bit grid code k' per scale group into T3_2's table D,
D[k'] = fp32(2^((k' - 328) / 32)) (gguf.quants.T3_2._GRID): T3_2 (512 weights a block), T3_4 (256), T3_6 (64) for
the ternary format, U9_2 (256) and U9_3 (64) for the nine-level one; a 64-weight block holds the k' of its 128-weight
group (the two blocks of a group the same). With one integer m per row (a multiple of 32), k' = 328 - m - 2k and the
row factor f = r * 2^(m/32) (an F32 tensor beside the weight, the graph's ".scale") give the same real number:
D[k'] * f = fp32(2^(-k/16)) * r exactly, and in F32 arithmetic fp32(D[k'] * f) = fp32(fp32(2^(-k/16)) * r) bit for
bit. kprime() picks m and fails loud when a row's k span does not fit the grid (k' outside 1..255).

This is the packing of the fork's converter for these types; it reads code bytes and writes block bytes, never
through floats. The trit layouts are gguf-py's own slot tables (gguf.quants), so a layout change there shows here.
"""

from __future__ import annotations

import numpy as np

from .constants import GGMLQuantizationType as T
from .constants import GGML_QUANT_SIZES
from . import quants as Q

GROUP = 128

# stored format -> its digits a code
DIGITS = {"T3G128S8": 1, "U9G128S8": 2}

# grid block type -> (weights a block, digits a code)
GRID_TYPES = {
    T.T3_2: (512, 1),
    T.T3_4: (256, 1),
    T.T3_6: (64, 1),
    T.U9_2: (256, 2),
    T.U9_3: (64, 2),
}

# for each stored format, the grid types that carry it, fewest bits first
CARRIERS = {
    "T3G128S8": (T.T3_2, T.T3_4, T.T3_6),
    "U9G128S8": (T.U9_2, T.U9_3),
}


def carrier(stored: str, columns: int) -> T | None:
    """The grid block type with the fewest bits that carries a stored format at this row width; None if none does."""
    for qt in CARRIERS[stored]:
        if columns % GRID_TYPES[qt][0] == 0:
            return qt
    return None


# --- the tight layout -----------------------------------------------------------------------------------------------

_POW3 = 3 ** np.arange(5, dtype=np.int64)


def code_bytes(digits: int, columns: int) -> int:
    return digits * -(-columns // 5)


def pack_codes(t: np.ndarray, digits: int) -> np.ndarray:
    """Codes int [R, C] -> tight code bytes uint8 [R, digits * ceil(C / 5)]."""
    t = np.asarray(t, np.int64)
    lim = (3**digits - 1) // 2
    if t.min() < -lim or t.max() > lim:
        raise ValueError(f"codes outside -{lim}..{lim}")
    r, c = t.shape
    f = -(-c // 5)
    v = np.zeros((r, f * 5), np.int64)
    v[:, :c] = t + lim  # a short last byte is padded with code 0
    v = v.reshape(r, f, 5)
    per_digit = [((v // 3 ** (digits - 1 - i)) % 3) @ _POW3 for i in range(digits)]
    return np.stack(per_digit, -1).reshape(r, f * digits).astype(np.uint8)


def unpack_codes(raw: np.ndarray, digits: int, columns: int) -> np.ndarray:
    """Tight code bytes uint8 [R, digits * ceil(C / 5)] -> codes int8 [R, C]."""
    raw = np.asarray(raw, np.uint8)
    r = raw.shape[0]
    if raw.shape[1] != code_bytes(digits, columns):
        raise ValueError(f"{raw.shape[1]} code bytes a row, expected {code_bytes(digits, columns)} for {columns} columns")
    p = raw.reshape(r, -1, digits).astype(np.int64)
    if (p > 242).any():
        raise ValueError("a code byte over 242")
    v = sum(3 ** (digits - 1 - i) * ((p[..., i, None] // _POW3) % 3) for i in range(digits))
    return (v - (3**digits - 1) // 2).reshape(r, -1)[:, :columns].astype(np.int8)


# --- scales ---------------------------------------------------------------------------------------------------------


def kprime(k: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k uint8 [R, G] and r fp16 [R] -> (k' uint8 [R, G], row factor F32 [R], m int32 [R]).

    m is the largest multiple of 32 with every k' = 328 - m - 2k >= 1; k' <= 255 is then asserted (a row's k may span
    at most 111). The row factor fp16(r) * 2^(m/32) is exact in F32."""
    k = np.asarray(k, np.int64)
    m = ((327 - 2 * k.max(axis=1)) // 32) * 32
    kp = 328 - m[:, None] - 2 * k
    bad = (kp < 1).any(axis=1) | (kp > 255).any(axis=1)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"{int(bad.sum())} rows with k' outside 1..255; first row {i}: k {int(k[i].min())}..{int(k[i].max())}")
    factor = np.asarray(r, np.float16).astype(np.float32) * np.exp2(m.astype(np.float32) / 32).astype(np.float32)
    return kp.astype(np.uint8), factor.astype(np.float32), m.astype(np.int32)


# --- the block layouts ----------------------------------------------------------------------------------------------


def _layout(qt: T) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """(the byte of each 128-weight group's grid code in a block (for a 64-weight block, its one byte), and for each
    digit (most significant first) the byte and the digit of every weight of a block)."""
    if qt == T.T3_2:
        return np.arange(4), [Q.T3_2._slots()]
    if qt == T.T3_4:
        return np.arange(2), [Q.T3_4._slots()]
    if qt == T.T3_6:
        return np.arange(1), [Q.T3_6._slots()]
    if qt == T.U9_2:
        byte1, digit1 = Q.U9_1._slots()
        pa, pb = Q.U9_2._parts()
        ba = np.concatenate([pa[s][byte1] for s in range(2)])
        bb = np.concatenate([pb[s][byte1] for s in range(2)])
        d = np.concatenate([digit1, digit1])
        return np.arange(2), [(ba, d), (bb, d)]
    if qt == T.U9_3:
        pa, pb = Q.U9_3._parts()
        return np.arange(1), [pa, pb]
    raise ValueError(f"{qt.name} is not a grid block type")


def _check_layout(qt: T) -> None:
    bw, digits = GRID_TYPES[qt]
    kb, parts = _layout(qt)
    nbytes = GGML_QUANT_SIZES[qt][1]
    if GGML_QUANT_SIZES[qt][0] != bw or len(parts) != digits:
        raise RuntimeError(f"{qt.name}: block of {GGML_QUANT_SIZES[qt]}, expected {bw} weights")
    seen = np.zeros((nbytes, 5), bool)
    seen[kb, :] = True
    for byte, digit in parts:
        if len(byte) != bw or seen[byte, digit].any():
            raise RuntimeError(f"{qt.name}: a trit slot is used twice")
        seen[byte, digit] = True
    used = seen.any(axis=1)
    if not used.all():
        raise RuntimeError(f"{qt.name}: bytes {np.flatnonzero(~used).tolist()} unused")


def _pack_trits(t: np.ndarray, byte: np.ndarray, digit: np.ndarray, out: np.ndarray) -> None:
    """Trits t (0..2) [N, bw] into their bytes of out [N, block bytes]: a byte of n trits stores ceil(256 q / 3^n),
    q = sum t_j 3^(n-1-j), digit 0 most significant."""
    grid = np.zeros((t.shape[0], out.shape[1], 5), np.int64)
    grid[:, byte, digit] = t
    for b in np.unique(byte):
        nd = int((byte == b).sum())
        q = grid[:, b, :nd] @ (3 ** np.arange(nd - 1, -1, -1, dtype=np.int64))
        out[:, b] = ((q * 256 + 3**nd - 1) // 3**nd).astype(np.uint8)


def pack_blocks(t: np.ndarray, kp: np.ndarray, qt: T) -> np.ndarray:
    """Codes int [R, C] and grid codes k' uint8 [R, ceil(C / 128)] -> block bytes uint8 [R, C / bw * block bytes]."""
    bw, digits = GRID_TYPES[qt]
    nbytes = GGML_QUANT_SIZES[qt][1]
    t = np.asarray(t, np.int64)
    r, c = t.shape
    if c % bw:
        raise ValueError(f"{qt.name}: a row of {c} is not a whole number of {bw}-weight blocks")
    kp = np.asarray(kp, np.uint8)
    if kp.shape != (r, -(-c // GROUP)):
        raise ValueError(f"grid codes of shape {kp.shape}, expected {(r, -(-c // GROUP))}")
    lim = (3**digits - 1) // 2
    if t.min() < -lim or t.max() > lim:
        raise ValueError(f"codes outside -{lim}..{lim}")
    _check_layout(qt)
    kb, parts = _layout(qt)
    nb = c // bw
    blocks = (t + lim).reshape(r * nb, bw)
    out = np.zeros((r * nb, nbytes), np.uint8)
    if bw >= GROUP:
        out[:, kb] = kp.reshape(r * nb, bw // GROUP)
    else:
        # a 64-weight block holds the code of its 128-weight group
        out[:, kb[0]] = np.repeat(kp, GROUP // bw, axis=1)[:, :nb].reshape(r * nb)
    for i, (byte, digit) in enumerate(parts):
        _pack_trits((blocks // 3 ** (digits - 1 - i)) % 3, byte, digit, out)
    return out.reshape(r, nb * nbytes)


def unpack_blocks(data: np.ndarray, qt: T, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of pack_blocks, from the same tables (digit j of byte b = ((b * 3^j) & 255) * 3 >> 8):
    (codes int8 [R, C], each weight's grid code uint8 [R, C])."""
    bw, digits = GRID_TYPES[qt]
    nbytes = GGML_QUANT_SIZES[qt][1]
    data = np.asarray(data, np.uint8)
    r = data.shape[0]
    blocks = data.reshape(-1, nbytes).astype(np.int64)
    kb, parts = _layout(qt)
    v = np.zeros((blocks.shape[0], bw), np.int64)
    for byte, digit in parts:
        v = 3 * v + ((((blocks[:, byte] * 3**digit) & 0xFF) * 3) >> 8)
    codes = (v - (3**digits - 1) // 2).astype(np.int8).reshape(r, columns)
    kw = np.repeat(blocks[:, kb], GROUP if bw >= GROUP else bw, axis=1)
    return codes, kw.astype(np.uint8).reshape(r, columns)


def pack(raw: np.ndarray, k: np.ndarray, ref: np.ndarray, stored: str, columns: int, qt: T | None = None) -> tuple[T, np.ndarray, np.ndarray]:
    """One stored matrix (tight code bytes [R, digits * ceil(C / 5)], k uint8 [R, ceil(C / 128)], ref fp16 [R]) ->
    (its block type, block bytes uint8 [R, row bytes], row factor F32 [R]). qt: a carrier to use (default: the one
    with the fewest bits)."""
    digits = DIGITS[stored]
    if qt is None:
        qt = carrier(stored, columns)
        if qt is None:
            raise ValueError(f"{stored}: no grid block type carries a row of {columns}")
    if GRID_TYPES[qt][1] != digits:
        raise ValueError(f"{qt.name} does not carry {stored}")
    t = unpack_codes(raw, digits, columns)
    kp, factor, _ = kprime(k, ref)
    return qt, pack_blocks(t, kp, qt), factor
