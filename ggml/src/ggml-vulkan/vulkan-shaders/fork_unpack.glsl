// fork: the signed codes of a block type of fork_types.glsl, a byte a weight. c: a chunk of 32 weights of block ib.
#if defined(DATA_A_U27_2)

// weights 32c + 4i .. 32c + 4i + 3
int32_t fork_unpack4(const uint ib, const uint c, const uint i) {
    return U27_2_CODES(data_a[ib], 8u * c + i);
}

// weights 32c .. 32c + 31
void fork_unpack32(const uint ib, const uint c, out int32_t q[8]) {
    const uint hi = data_a[ib].w[5u * c + 4u];
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint lo = data_a[ib].w[5u * c + j];
        q[2u * j]      = t3_signed(u27_2_lanes(lo, hi, 2u * j),      13);
        q[2u * j + 1u] = t3_signed(u27_2_lanes(lo, hi, 2u * j + 1u), 13);
    }
}

#elif defined(FORK_PARTS)

// weights 32c + 4i .. 32c + 4i + 3
int32_t fork_unpack4(const uint ib, const uint c, const uint i) {
    uint sum = 0;
    [[unroll]] for (uint p = 0; p < FORK_PARTS; ++p) {
        const uvec2 x = t3_lanes(FORK_QS(ib, p, c), t3_hi(FORK_QS(ib, p, 4u + c / 2u), c), t3_h(FORK_QH(ib, p), c), c, i);
        sum = 3u * sum + t3_digits(x);
    }
    return t3_signed(sum, FORK_OFFSET);
}

// weights 32c .. 32c + 31
void fork_unpack32(const uint ib, const uint c, out int32_t q[8]) {
    uint sum[8];
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        sum[i] = 0;
    }
    [[unroll]] for (uint p = 0; p < FORK_PARTS; ++p) {
        const uint lo = FORK_QS(ib, p, c);
        const uint hi = t3_hi(FORK_QS(ib, p, 4u + c / 2u), c);
        const uint h  = t3_h(FORK_QH(ib, p), c);

        uvec2 x = uvec2(lo, lo >> 8u) & 0x00FF00FFu;
        [[unroll]] for (uint i = 0; i < 5; ++i) {
            sum[i] = 3u * sum[i] + t3_digits(x);
            x = (x * 3u) & 0x00FF00FFu;
        }
        [[unroll]] for (uint i = 5; i < 8; ++i) {
            sum[i] = 3u * sum[i] + t3_digits(t3_lanes(lo, hi, h, c, i));
        }
    }
    [[unroll]] for (uint i = 0; i < 8; ++i) {
        q[i] = t3_signed(sum[i], FORK_OFFSET);
    }
}
#endif
