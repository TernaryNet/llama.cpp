// The coded types (repack-fork-coded-step.h) for x86: included by repack-fork.cpp, inside its namespace

// ----------------------------------------------------------------------------------------------------------------------
// a chunk's digits from the bytes, and the scales

#if defined(GGML_FORK_REPACK_512)

// one base-3 part of chunks 2k and 2k + 1, times M: the quads' five vectors a chunk, the pair bytes' digits
template <int M, bool FIRST>
static FORK_INLINE void coded_part(const uint8_t * pd, int k, __m512i W[2][8], __m512i D[5], __m512i & DQ) {
    const uint8_t * cd = pd + 32 + 2*96*k;
    trits<M, FIRST>(load64(cd), W[0]);
    trits<M, FIRST>(load64(cd + 96), W[1]);
    trits<M, FIRST>(_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *) (cd + 64))), _mm256_loadu_si256((const __m256i *) (cd + 96 + 64)), 1), D);
    prod t = mul_bytes(_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) pd)), 9);
    if (k == 1) {
        t = mul_next(t, 9);
    }
    put<FIRST>(DQ, _mm512_shuffle_epi8(load64(k_trits<M>.qh), high_bytes(t)));
}
static FORK_INLINE void coded_pairs(const __m512i D[5], __m512i DQ, __m512i W[2][8]) {
    FORK_UNROLL
    for (int c = 0; c < 2; c++) {
        const __m512i ix = load64(k_pair_gather.v[c]);
        W[c][5] = _mm512_permutex2var_epi16(D[0], ix, D[1]);
        W[c][6] = _mm512_permutex2var_epi16(D[2], ix, D[3]);
        W[c][7] = _mm512_permutex2var_epi16(D[4], ix, DQ);
        to_order<false>(W[c]);
    }
}

// the code vectors of chunks 2k and 2k + 1
template <int T>
static FORK_INLINE void coded_decode(const uint8_t * sb, int k, coded_state & st, __m512i W[2][8]) {
    if constexpr (coded_five(T)) {
        FORK_UNROLL
        for (int c = 0; c < 2; c++) {
            decode_p5<SC_GRID, P5_MASKS>(sb, 2*k + c, W[c]);
            to_order<true>(W[c]);
            code_step<T>(W[c], st);
        }
    } else {
        constexpr int NP = coded_n_part(T);
        __m512i D[5], DQ;
        coded_part<1, true>(sb + (NP - 1)*PART_BYTES, k, W, D, DQ);
        coded_pairs(D, DQ, W);
        code_step<T>(W[0], st);
        code_step<T>(W[1], st);
        if constexpr (NP > 1) {
            __m512i H[2][8];
            coded_part<NP == 3 ? 27 : 9, true>(sb, k, H, D, DQ);
            if constexpr (NP == 3) {
                coded_part<9, false>(sb + PART_BYTES, k, H, D, DQ);
            }
            coded_pairs(D, DQ, H);
            FORK_UNROLL
            for (int v = 0; v < 16; v++) {
                W[v/8][v % 8] = cv_add(W[v/8][v % 8], H[v/8][v % 8]);
            }
        }
    }
}

// the two fifth trits of a part's 4-trit bytes as 3^(N + 1) times the first plus 3^N times the second
static FORK_INLINE __m512i fifth_trits(const uint8_t * pd, int m) {
    const __m512i x = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) pd));
    const __m512i f = _mm512_and_si512(_mm512_mullo_epi16(x, _mm512_set1_epi16(81)), _mm512_set1_epi16(255));
    return _mm512_madd_epi16(_mm512_srli_epi16(_mm512_mullo_epi16(f, _mm512_set1_epi16(3)), 8), _mm512_set1_epi32(3*m | m << 16));
}

// grid[k] of 16 rows. The grid halves every OCTAVE steps, exactly
template <int T>
static FORK_INLINE __m512 coded_look(__m512i k) {
    const float * g = k_coded_grids.of[T];
    constexpr int O = coded_n_octave(T);
    __m512i down = _mm512_setzero_si512();
    if constexpr (T == CU9) {
        down = _mm512_srli_epi32(k, 5);
    } else if constexpr (T == CU27) {
        return _mm512_i32gather_ps(k, g, 4);
    } else {
        for (int i = 1; i*O < coded_n_steps(T); i++) {
            const __mmask16 m = _mm512_cmpge_epi32_mask(k, _mm512_set1_epi32(O));
            k    = _mm512_mask_sub_epi32(k, m, k, _mm512_set1_epi32(O));
            down = _mm512_mask_add_epi32(down, m, down, _mm512_set1_epi32(1));
        }
    }
    __m512i v = _mm512_permutex2var_epi32(load64(g), k, load64(g + 16));
    if constexpr (O == 48) {
        v = _mm512_mask_permutexvar_epi32(v, _mm512_test_epi32_mask(k, _mm512_set1_epi32(32)), k, load64(g + 32));
    } else if constexpr (O == 96) {
        v = _mm512_mask_mov_epi32(v, _mm512_test_epi32_mask(k, _mm512_set1_epi32(32)), _mm512_permutex2var_epi32(load64(g + 32), k, load64(g + 48)));
        v = _mm512_mask_mov_epi32(v, _mm512_test_epi32_mask(k, _mm512_set1_epi32(64)), _mm512_permutex2var_epi32(load64(g + 64), k, load64(g + 80)));
    }
    return _mm512_castsi512_ps(_mm512_sub_epi32(v, _mm512_slli_epi32(down, 23)));
}

// the scales of sub-block s at sb. T3: of its pair of sub-blocks, taken at the first and kept in d for the second
template <int T>
static FORK_INLINE void coded_scales(const uint8_t * sb, int64_t s, __m512 & d) {
    if constexpr (coded_five(T)) {
        d = coded_look<T>(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) sb)));
    } else if constexpr (T == CT3) {
        if (s % 2 == 0) {
            d = coded_look<T>(_mm512_add_epi32(fifth_trits(sb, 9), fifth_trits(sb + PART_BYTES, 1)));
        }
    } else if constexpr (T == CU9) {
        d = coded_look<T>(_mm512_add_epi32(fifth_trits(sb, 9), fifth_trits(sb + PART_BYTES, 1)));
    } else {
        d = coded_look<T>(_mm512_add_epi32(_mm512_add_epi32(fifth_trits(sb, 81), fifth_trits(sb + PART_BYTES, 9)), fifth_trits(sb + 2*PART_BYTES, 1)));
    }
}

// one group against one column
template <int T>
static FORK_NOINLINE void coded_dot1(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB = coded_sub_bytes(T);
    __m512 acc = _mm512_setzero_ps(), d = acc;
    for (int64_t s = 0; s < nsub; s++) {
        const uint8_t * sb = grp + s*SB;
        const lines_ahead<SB, true> ahead(order, sb, 0, s);
        coded_scales<T>(sb, s, d);
        __m512 fsum[1][1] = { { _mm512_setzero_ps() } };
        coded_state st;
        coded_start<T>(st);
        ahead.ask();
        FORK_UNROLL
        for (int k = 0; k < 2; k++) {
            const act_chunk * a = act + 4*s + 2*k;
            __m512i W[1][2][8];
            ahead.template ask_part<4>(2*k);
            coded_decode<T>(sb, k, st, W[0]);
            chunk_dot<1, 1, 2>(W, &a, 0, fsum);
            ahead.template ask_part<4>(2*k + 1);
            chunk_dot<1, 1, 2>(W, &a, 1, fsum);
        }
        acc = _mm512_fmadd_ps(fsum[0][0], d, acc);
    }
    _mm512_storeu_ps(out, acc);
}

// ng groups against nc columns, blocked as groups_dot_digits
template <int T>
static void coded_dot(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                      const uint8_t * then, bool ask, const next_rows & next) {
    constexpr size_t SB = coded_sub_bytes(T);
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB, then, next);
        for (int64_t g = 0; g < ng; g++) {
            coded_dot1<T>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
        }
        return;
    }
    alignas(64) __m512i W[TILE_NG][4][8];
    alignas(64) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    __m512 scale[GROUP_BLOCK];
    const int     ntg = tile_groups(nc);
    const int64_t GB  = std::max<int64_t>(ntg, group_block(std::min(nc, COL_BLOCK), nsub));
    const int64_t ngb = (ng + GB - 1)/GB;
    const int     ncb = (nc + COL_BLOCK - 1)/COL_BLOCK;
    for (int64_t ib = 0; ib < ngb; ib++) {
        const int64_t gb = ng*ib/ngb, ge = ng*(ib + 1)/ngb;
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB, then, next);
        for (int kb = 0; kb < ncb; kb++) {
            const int jb = (int) ((int64_t) nc*kb/ncb), je = (int) ((int64_t) nc*(kb + 1)/ncb);
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm512_store_ps(acc[g - gb][j - jb], _mm512_setzero_ps());
                }
            }
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; ) {
                    const int n_g = tile_step((int) (ge - g), ntg);
                    __m512 D[TILE_NG];
                    for (int i = 0; i < n_g; i++) {
                        const uint8_t * sb = grp + (g + i)*gbytes + s*SB;
                        lines_ahead<SB, true> ahead;
                        if (kb == 0 && ask) {
                            ahead = { order, sb, g + i - gb, s };
                        }
                        coded_scales<T>(sb, s, scale[g + i - gb]);
                        D[i] = scale[g + i - gb];
                        coded_state st;
                        coded_start<T>(st);
                        ahead.ask();
                        ahead.template ask_part<2>(0);
                        coded_decode<T>(sb, 0, st, W[i]);
                        ahead.template ask_part<2>(1);
                        coded_decode<T>(sb, 1, st, W[i] + 2);
                    }
                    const digit_tile_fn * fn = k_tiles<false>.of(n_g);
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, tile_cols(n_g));
                        fn[n - 1](W, act + j, s, 0, 4, D, acc[g - gb][j - jb]);
                        if (s == outs_at(nsub)) {
                            fetch_outs(out + j, g, n_g, n);
                        }
                        j += n;
                    }
                    g += n_g;
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    _mm512_storeu_ps(out[j] + g*ROWS, _mm512_load_ps(acc[g - gb][j - jb]));
                }
            }
        }
    }
}

#else  // 256-bit vectors

template <int M, bool FIRST>
static FORK_INLINE void coded_part(const uint8_t * pd, int c, __m256i W[8][2], __m256i D[5], __m256i & DQ) {
    const trit_tables2 T(k_trits2<M>);
    const uint8_t * quad = pd + 32 + 96*c;
    FORK_UNROLL
    for (int h = 0; h < 2; h++) {
        __m256i w[5];
        trits2<true>(load_half(quad, h), T, w);
        FORK_UNROLL
        for (int n = 0; n < 5; n++) {
            W[n][h] = FIRST ? w[n] : _mm256_add_epi8(W[n][h], w[n]);
        }
    }
    trits2<FIRST>(_mm256_loadu_si256((const __m256i *) (quad + 64)), T, D);
    prod2 t = mul_bytes2(_mm256_loadu_si256((const __m256i *) pd), 9);
    if (c >= 2) {
        t = mul_next2(t, 9);
    }
    const __m256i dq = _mm256_shuffle_epi8(c & 1 ? T.e : T.d, high_bytes2(t));
    DQ = FIRST ? dq : _mm256_add_epi8(DQ, dq);
}
struct two_halves { __m256i h[2]; };
template <bool FIVE>
static FORK_INLINE void to_order2(__m256i W[8][2]) {
    two_halves x[8];
    FORK_UNROLL
    for (int i = 0; i < 8; i++) {
        x[i] = { { W[i][0], W[i][1] } };
    }
    to_order<FIVE>(x);
    FORK_UNROLL
    for (int i = 0; i < 8; i++) {
        W[i][0] = x[i].h[0];
        W[i][1] = x[i].h[1];
    }
}
static FORK_INLINE void coded_pairs(const __m256i D[5], __m256i DQ, __m256i W[8][2]) {
    W[5][0] = _mm256_unpacklo_epi16(D[0], D[1]);
    W[5][1] = _mm256_unpackhi_epi16(D[0], D[1]);
    W[6][0] = _mm256_unpacklo_epi16(D[2], D[3]);
    W[6][1] = _mm256_unpackhi_epi16(D[2], D[3]);
    W[7][0] = _mm256_unpacklo_epi16(D[4], DQ);
    W[7][1] = _mm256_unpackhi_epi16(D[4], DQ);
    to_order2<false>(W);
}
template <int T>
static FORK_INLINE void coded_steps2(__m256i W[8][2], coded_state st[2]) {
    FORK_UNROLL
    for (int h = 0; h < 2; h++) {
        __m256i x[8];
        FORK_UNROLL
        for (int v = 0; v < 8; v++) {
            x[v] = W[v][h];
        }
        code_step<T>(x, st[h]);
        FORK_UNROLL
        for (int v = 0; v < 8; v++) {
            W[v][h] = x[v];
        }
    }
}

// the code vectors of chunk c, as two row halves
template <int T>
static FORK_INLINE void coded_decode(const uint8_t * sb, int c, coded_state st[2], __m256i W[8][2]) {
    if constexpr (coded_five(T)) {
        decode_half2_p5<SC_GRID, P5_MASKS>(sb, c, 0, W);
        decode_half2_p5<SC_GRID, P5_MASKS>(sb, c, 1, W);
        to_order2<true>(W);
        coded_steps2<T>(W, st);
    } else {
        constexpr int NP = coded_n_part(T);
        __m256i D[5], DQ;
        coded_part<1, true>(sb + (NP - 1)*PART_BYTES, c, W, D, DQ);
        coded_pairs(D, DQ, W);
        coded_steps2<T>(W, st);
        if constexpr (NP > 1) {
            __m256i H[8][2];
            coded_part<NP == 3 ? 27 : 9, true>(sb, c, H, D, DQ);
            if constexpr (NP == 3) {
                coded_part<9, false>(sb + PART_BYTES, c, H, D, DQ);
            }
            coded_pairs(D, DQ, H);
            FORK_UNROLL
            for (int v = 0; v < 8; v++) {
                W[v][0] = cv_add(W[v][0], H[v][0]);
                W[v][1] = cv_add(W[v][1], H[v][1]);
            }
        }
    }
}

// the two fifth trits of a part's 4-trit bytes of rows 8q .. 8q + 7, as 3 m times the first plus m times the second
static FORK_INLINE __m256i fifth_trits(const uint8_t * pd, int q, int m) {
    const __m256i x = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (pd + 16*q)));
    const __m256i f = _mm256_and_si256(_mm256_mullo_epi16(x, _mm256_set1_epi16(81)), _mm256_set1_epi16(255));
    return _mm256_madd_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(f, _mm256_set1_epi16(3)), 8), _mm256_set1_epi32(3*m | m << 16));
}

// the scales of sub-block s at sb as two row halves (T3: see the AVX-512 one)
template <int T>
static FORK_INLINE void coded_scales(const uint8_t * sb, int64_t s, __m256 d[2]) {
    const float * g = k_coded_grids.of[T];
    if constexpr (coded_five(T)) {
        FORK_UNROLL
        for (int h = 0; h < 2; h++) {
            const uint8_t * k = sb + 4*h;
            d[h] = _mm256_setr_ps(g[k[0]], g[k[1]], g[k[2]], g[k[3]], g[k[8]], g[k[9]], g[k[10]], g[k[11]]);
        }
        return;
    }
    if (T == CT3 && s % 2 != 0) {
        return;
    }
    alignas(32) uint32_t k[16];
    FORK_UNROLL
    for (int q = 0; q < 2; q++) {
        __m256i x = _mm256_add_epi32(fifth_trits(sb, q, T == CU27 ? 81 : 9), fifth_trits(sb + PART_BYTES, q, T == CU27 ? 9 : 1));
        if constexpr (T == CU27) {
            x = _mm256_add_epi32(x, fifth_trits(sb + 2*PART_BYTES, q, 1));
        }
        _mm256_store_si256((__m256i *) (k + 8*q), x);
    }
    FORK_UNROLL
    for (int h = 0; h < 2; h++) {
        const uint32_t * r = k + 4*h;
        d[h] = _mm256_setr_ps(g[r[0]], g[r[1]], g[r[2]], g[r[3]], g[r[8]], g[r[9]], g[r[10]], g[r[11]]);
    }
}

template <int T>
static FORK_NOINLINE void coded_dot1(const uint8_t * grp, int64_t nsub, const act_chunk * act, float * out, const read_order & order) {
    constexpr size_t SB = coded_sub_bytes(T);
    __m256 acc[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() }, d[2] = { acc[0], acc[1] };
    for (int64_t s = 0; s < nsub; s++) {
        const act_chunk * a = act + 4*s;
        const uint8_t * sb = grp + s*SB;
        const lines_ahead<SB, false> ahead(order, sb, 0, s);
        coded_scales<T>(sb, s, d);
        __m256 fsum[1][2] = { { _mm256_setzero_ps(), _mm256_setzero_ps() } };
        coded_state st[2];
        coded_start<T>(st[0]);
        coded_start<T>(st[1]);
        ahead.ask();
        for (int c = 0; c < 4; c++) {
            __m256i W[8][2];
            ahead.template ask_part<4>(c);
            coded_decode<T>(sb, c, st, W);
            chunk_dot2<1, coded_depth16(T)>(W, &a, c, fsum);
        }
        acc[0] = _mm256_fmadd_ps(fsum[0][0], d[0], acc[0]);
        acc[1] = _mm256_fmadd_ps(fsum[0][1], d[1], acc[1]);
    }
    store_rows2(out, acc[0], acc[1]);
}

template <int T>
static void coded_dot(int nc, int64_t ng, const uint8_t * grp, size_t gbytes, int64_t nsub, const act_chunk * const * act, float * const * out,
                      const uint8_t * then, bool ask, const next_rows & next) {
    constexpr size_t SB = coded_sub_bytes(T);
    if (nc == 1) {
        const read_order order(grp, gbytes, ng, 1, nsub, SB, then, next);
        for (int64_t g = 0; g < ng; g++) {
            coded_dot1<T>(grp + g*gbytes, nsub, act[0], out[0] + g*ROWS, order);
        }
        return;
    }
    const digit_tile2_fn * fn = k_tiles2<coded_depth16(T), false>.fn;
    alignas(32) __m256i W[4][8][2];
    alignas(32) float acc[GROUP_BLOCK][COL_BLOCK][ROWS];
    __m256 scale[GROUP_BLOCK][2];
    const int64_t GB = group_block(std::min(nc, COL_BLOCK), nsub);
    const int64_t ngb = (ng + GB - 1)/GB;
    const int     ncb = (nc + COL_BLOCK - 1)/COL_BLOCK;
    for (int64_t ib = 0; ib < ngb; ib++) {
        const int64_t gb = ng*ib/ngb, ge = ng*(ib + 1)/ngb;
        const read_order order(grp, gbytes, ng, ge - gb, nsub, SB, then, next);
        for (int kb = 0; kb < ncb; kb++) {
            const int jb = (int) ((int64_t) nc*kb/ncb), je = (int) ((int64_t) nc*(kb + 1)/ncb);
            memset(acc, 0, sizeof(acc));
            for (int64_t s = 0; s < nsub; s++) {
                for (int64_t g = gb; g < ge; g++) {
                    const uint8_t * sb = grp + g*gbytes + s*SB;
                    lines_ahead<SB, false> ahead;
                    if (kb == 0 && ask) {
                        ahead = { order, sb, g - gb, s };
                    }
                    coded_scales<T>(sb, s, scale[g - gb]);
                    coded_state st[2];
                    coded_start<T>(st[0]);
                    coded_start<T>(st[1]);
                    ahead.ask();
                    for (int c = 0; c < 4; c++) {
                        ahead.template ask_part<4>(c);
                        coded_decode<T>(sb, c, st, W[c]);
                    }
                    for (int j = jb; j < je; ) {
                        const int n = tile_step(je - j, DIGIT_TILE2);
                        fn[n - 1](W, act + j, s, 0, 4, scale[g - gb], acc[g - gb][j - jb]);
                        if (s == outs_at(nsub)) {
                            fetch_outs(out + j, g, 1, n);
                        }
                        j += n;
                    }
                }
            }
            for (int64_t g = gb; g < ge; g++) {
                for (int j = jb; j < je; j++) {
                    store_rows2(out[j] + g*ROWS, _mm256_load_ps(acc[g - gb][j - jb]), _mm256_load_ps(acc[g - gb][j - jb] + 8));
                }
            }
        }
    }
}

#endif
