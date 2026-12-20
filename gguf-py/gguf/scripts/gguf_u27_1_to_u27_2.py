#!/usr/bin/env python3
"""Rewrite the U27_1 tensors of a GGUF file as U27_2.

Both types hold 128 weights of 27 levels and one f16 scale a block; U27_2 stores the codes as 5-bit fields in weight
order (82 bytes a block, U27_1: 80). The rewrite is lossless: every weight dequantizes to the same float. All metadata
and every other tensor are copied as they are; only the type and the offsets of the tensor table change. A file of a
split model is converted on its own.
"""
from __future__ import annotations

import argparse
import logging
import os
import struct
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf

logger = logging.getLogger("gguf-u27-1-to-u27-2")

# blocks converted at a time
CHUNK_BLOCKS = 1 << 17

SCALAR_SIZE = {
    gguf.GGUFValueType.UINT8: 1, gguf.GGUFValueType.INT8: 1, gguf.GGUFValueType.BOOL: 1,
    gguf.GGUFValueType.UINT16: 2, gguf.GGUFValueType.INT16: 2,
    gguf.GGUFValueType.UINT32: 4, gguf.GGUFValueType.INT32: 4, gguf.GGUFValueType.FLOAT32: 4,
    gguf.GGUFValueType.UINT64: 8, gguf.GGUFValueType.INT64: 8, gguf.GGUFValueType.FLOAT64: 8,
}


def read_string(f: BinaryIO) -> bytes:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n)


def skip_value(f: BinaryIO, vtype: int) -> None:
    t = gguf.GGUFValueType(vtype)
    if t in SCALAR_SIZE:
        f.seek(SCALAR_SIZE[t], os.SEEK_CUR)
    elif t == gguf.GGUFValueType.STRING:
        read_string(f)
    elif t == gguf.GGUFValueType.ARRAY:
        etype, count = struct.unpack("<IQ", f.read(12))
        e = gguf.GGUFValueType(etype)
        if e in SCALAR_SIZE:
            f.seek(count * SCALAR_SIZE[e], os.SEEK_CUR)
        else:
            for _ in range(count):
                skip_value(f, etype)
    else:
        raise ValueError(f"unknown value type {vtype}")


def copy_range(src: BinaryIO, dst: BinaryIO, start: int, size: int) -> None:
    src.seek(start)
    while size > 0:
        buf = src.read(min(size, 1 << 24))
        if not buf:
            raise ValueError("unexpected end of file")
        dst.write(buf)
        size -= len(buf)


class Layout:
    """The parts of a GGUF file the rewrite needs: the metadata as a byte range and the tensor table."""

    def __init__(self, f: BinaryIO, path: Path):
        magic, self.version, self.n_tensors, self.n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or self.version != 3:
            raise ValueError(f"{path}: not a GGUF v3 file")

        self.align = gguf.GGUF_DEFAULT_ALIGNMENT
        self.kv_start = f.tell()
        for _ in range(self.n_kv):
            key = read_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            if key == b"general.alignment":
                if vtype != gguf.GGUFValueType.UINT32:
                    raise ValueError(f"{path}: general.alignment is not a uint32")
                (self.align,) = struct.unpack("<I", f.read(4))
            else:
                skip_value(f, vtype)
        self.kv_end = f.tell()

        # name, dims, type, offset
        self.tensors = []
        for _ in range(self.n_tensors):
            name = read_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            self.tensors.append((name, dims, ttype, offset))
        self.data_start = -(-f.tell() // self.align) * self.align
        self.data_size = f.seek(0, os.SEEK_END) - self.data_start

        # the tensors in file order, and the bytes from each to the next (its data and padding)
        self.order = sorted(range(self.n_tensors), key=lambda i: self.tensors[i][3])
        self.span = {}
        for k, i in enumerate(self.order):
            end = self.tensors[self.order[k + 1]][3] if k + 1 < self.n_tensors else self.data_size
            self.span[i] = end - self.tensors[i][3]


def n_blocks_of(name: bytes, dims: tuple[int, ...], block_weights: int) -> int:
    if dims[0] % block_weights != 0:
        raise ValueError(f"{name.decode()}: a row of {dims[0]} weights")
    return int(np.prod(dims, dtype=np.int64)) // block_weights


def convert(src_path: Path, dst_path: Path) -> None:
    u27_1 = gguf.GGMLQuantizationType.U27_1
    u27_2 = gguf.GGMLQuantizationType.U27_2
    block_weights, bs_1 = gguf.GGML_QUANT_SIZES[u27_1]
    _, bs_2 = gguf.GGML_QUANT_SIZES[u27_2]

    part_path = dst_path.with_name(dst_path.name + ".part")
    with open(src_path, "rb") as f:
        src = Layout(f, src_path)

        # the size and the offset of each tensor in the new file
        new_size = {}
        new_offset = {}
        offset = 0
        for i in src.order:
            name, dims, ttype, _ = src.tensors[i]
            if ttype == u27_1:
                n_blocks = n_blocks_of(name, dims, block_weights)
                if n_blocks * bs_1 > src.span[i]:
                    raise ValueError(f"{name.decode()}: tensor data past the next tensor")
                new_size[i] = n_blocks * bs_2
            else:
                new_size[i] = src.span[i]
            new_offset[i] = offset
            offset += -(-new_size[i] // src.align) * src.align

        with open(part_path, "wb") as o:
            o.write(struct.pack("<4sIQQ", b"GGUF", src.version, src.n_tensors, src.n_kv))
            copy_range(f, o, src.kv_start, src.kv_end - src.kv_start)
            for i, (name, dims, ttype, _) in enumerate(src.tensors):
                o.write(struct.pack("<Q", len(name)) + name)
                o.write(struct.pack(f"<I{len(dims)}Q", len(dims), *dims))
                o.write(struct.pack("<IQ", u27_2 if ttype == u27_1 else ttype, new_offset[i]))
            o.write(b"\0" * (-o.tell() % src.align))
            if o.tell() != src.data_start:
                raise ValueError("the tensor table changed size")

            n_conv = 0
            n_blocks_all = 0
            for i in src.order:
                name, dims, ttype, old_offset = src.tensors[i]
                if o.tell() != src.data_start + new_offset[i]:
                    raise ValueError(f"{name.decode()}: wrong offset")
                if ttype != u27_1:
                    copy_range(f, o, src.data_start + old_offset, src.span[i])
                    o.write(b"\0" * (-o.tell() % src.align))
                    continue
                n_blocks = new_size[i] // bs_2
                f.seek(src.data_start + old_offset)
                done = 0
                while done < n_blocks:
                    take = min(CHUNK_BLOCKS, n_blocks - done)
                    blocks = np.frombuffer(f.read(take * bs_1), dtype=np.uint8).reshape(take, bs_1)
                    o.write(gguf.quants.U27_2.from_u27_1(blocks).tobytes())
                    done += take
                o.write(b"\0" * (-o.tell() % src.align))
                n_conv += 1
                n_blocks_all += n_blocks

    os.replace(part_path, dst_path)
    logger.info(f"{dst_path}: {n_conv} tensors rewritten, {n_blocks_all * bs_1} -> {n_blocks_all * bs_2} bytes "
                f"(+{n_blocks_all * (bs_2 - bs_1)})")


def read_exact(f: BinaryIO, start: int, size: int) -> bytes:
    f.seek(start)
    buf = f.read(size)
    if len(buf) != size:
        raise ValueError("unexpected end of file")
    return buf


def verify(src_path: Path, dst_path: Path) -> None:
    """Read both files again: the same metadata bytes, the same bytes in every other tensor, the same codes and scales."""
    u27_1 = gguf.GGMLQuantizationType.U27_1
    u27_2 = gguf.GGMLQuantizationType.U27_2
    block_weights, bs_1 = gguf.GGML_QUANT_SIZES[u27_1]
    _, bs_2 = gguf.GGML_QUANT_SIZES[u27_2]

    with open(src_path, "rb") as f, open(dst_path, "rb") as g:
        src = Layout(f, src_path)
        dst = Layout(g, dst_path)
        if (src.version, src.n_tensors, src.n_kv, src.align) != (dst.version, dst.n_tensors, dst.n_kv, dst.align):
            raise ValueError("verify: the headers differ")
        if read_exact(f, src.kv_start, src.kv_end - src.kv_start) != read_exact(g, dst.kv_start, dst.kv_end - dst.kv_start):
            raise ValueError("verify: the metadata differs")
        n_same = 0
        n_conv = 0
        for i in range(src.n_tensors):
            name, dims, ttype, offset = src.tensors[i]
            name_2, dims_2, ttype_2, offset_2 = dst.tensors[i]
            what = name.decode()
            if name != name_2 or dims != dims_2:
                raise ValueError(f"verify: {what}: name or shape differs")
            if ttype != u27_1:
                if ttype_2 != ttype:
                    raise ValueError(f"verify: {what}: type differs")
                # the data and its padding
                size = src.span[i]
                if dst.span[i] != size:
                    raise ValueError(f"verify: {what}: size differs")
                done = 0
                while done < size:
                    take = min(1 << 24, size - done)
                    if read_exact(f, src.data_start + offset + done, take) != read_exact(g, dst.data_start + offset_2 + done, take):
                        raise ValueError(f"verify: {what}: data differs")
                    done += take
                n_same += 1
                continue
            if ttype_2 != u27_2:
                raise ValueError(f"verify: {what}: not rewritten")
            n_blocks = n_blocks_of(name, dims, block_weights)
            done = 0
            while done < n_blocks:
                take = min(CHUNK_BLOCKS, n_blocks - done)
                a = np.frombuffer(read_exact(f, src.data_start + offset + done * bs_1, take * bs_1), dtype=np.uint8).reshape(take, bs_1)
                b = np.frombuffer(read_exact(g, dst.data_start + offset_2 + done * bs_2, take * bs_2), dtype=np.uint8).reshape(take, bs_2)
                bits = np.unpackbits(b[:, :80], axis=-1, bitorder="little").reshape(take, block_weights, 5)
                codes = (bits << np.arange(5, dtype=np.uint8)).sum(axis=-1, dtype=np.uint8)
                if not np.array_equal(codes, gguf.quants.U27_1.unpack_codes(a)) or not np.array_equal(b[:, 80:], a[:, 0:2]):
                    raise ValueError(f"verify: {what}: codes or scales differ")
                done += take
            n_conv += 1
    logger.info(f"verified: metadata, {n_same} tensors byte for byte, {n_conv} rewritten tensors code for code")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rewrite the U27_1 tensors of a GGUF file as U27_2 (lossless)")
    parser.add_argument("input", type=Path, help="GGUF file to read")
    parser.add_argument("output", type=Path, help="GGUF file to write")
    parser.add_argument("--verify", action="store_true", help="read both files again and compare them")
    parser.add_argument("--verbose", action="store_true", help="increase output verbosity")
    args = parser.parse_args(None if len(sys.argv) > 1 else ["--help"])

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.output.exists():
        raise SystemExit(f"{args.output} exists")

    convert(args.input, args.output)
    if args.verify:
        verify(args.input, args.output)


if __name__ == '__main__':
    main()
