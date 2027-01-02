// The coded types (repack-fork-coded-step.h) for NEON: included by repack-fork.cpp, inside its namespace. The digits come from the
// unpacking of the plain types, whose bytes the groups have; then the code step, a row quad at a time, and the tiles of all types.

// the last trit of a byte of five
struct coded_fifth {
    uint8_t of[256];
    constexpr coded_fifth() : of{} {
        for (int b = 0; b < 256; b++) {
            of[b] = (uint8_t) ((((b*81) & 255)*3) >> 8);
        }
    }
};
static constexpr coded_fifth k_coded_fifth;

// the scales of the 16 rows of the sub-block at sb (C3_1: of the first of the two that share them)
template <int T>
static inline void coded_scales(const uint8_t * sb, float d[ROWS]) {
    const float * g = k_coded_grids.of[T];
    for (int r = 0; r < ROWS; r++) {
        int k = 0;
        if (coded_five(T)) {
            k = sb[r];
        } else {
            for (int p = 0; p < (T == CT3 ? 2 : coded_n_part(T)); p++) {
                const uint8_t * h = sb + p*PART_BYTES + 2*r;
                k = 9*k + 3*k_coded_fifth.of[h[0]] + k_coded_fifth.of[h[1]];
            }
        }
        d[r] = g[k];
    }
}

// a sub-block's codes plus the offset
template <int T, typename CODES, typename ASK>
FORK_TILE_FN void decode_sub_coded_neon(const uint8_t * sb, CODES & W, const ASK & ask) {
    quad_codes L, H;  // the lowest (or only) digits in the order of the bytes; the upper ones as a number
    if constexpr (coded_five(T)) {
        decode_sub_p5_neon<SC_GRID>(sb, L, ask_nothing<>());
    } else {
        decode_sub_neon<1, SC_IN>(sb + (coded_n_part(T) - 1)*PART_BYTES, L, ask_nothing<>());
        if constexpr (coded_n_part(T) > 1) {
            decode_sub_neon<coded_n_part(T) - 1, SC_IN>(sb, H, ask_nothing<>());
        }
    }
    const uint8x16_t m9 = vdupq_n_u8(9);
    coded_state st[4];
    for (int k = 0; k < 4; k++) {
        coded_start<T>(st[k]);
    }
    for (int c = 0; c < 4; c++) {
        ask(c);
        chunk_begin(W, c);
        unrolled<4>([&](auto quad) FORK_INLINE {
            constexpr int k = decltype(quad)::value;
            quads_begin<k, 1>(W, c);
            uint8x16_t x[8], u[8];
            for (int v = 0; v < 8; v++) {
                x[v] = L[c][v/2][k][v % 2];
            }
            to_order<coded_five(T)>(x);
            code_step<T>(x, st[k]);
            if constexpr (coded_n_part(T) > 1) {
                for (int v = 0; v < 8; v++) {
                    u[v] = H[c][v/2][k][v % 2];
                }
                to_order<false>(u);
                for (int v = 0; v < 8; v++) {
                    x[v] = vmlaq_u8(x[v], u[v], m9);
                }
            }
            put_levels<0>(W, c, k, x[0], x[1]);
            put_levels<1>(W, c, k, x[2], x[3]);
            put_levels<2>(W, c, k, x[4], x[5]);
            put_levels<3>(W, c, k, x[6], x[7]);
            quads_end<k, 1>(W, c);
        });
        chunk_end(W, c);
    }
}
