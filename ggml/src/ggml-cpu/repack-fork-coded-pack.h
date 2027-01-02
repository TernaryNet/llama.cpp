// The coded types (repack-fork-coded-step.h): plain rows into groups, and copies of them. Included by repack-fork.cpp, inside its
// namespace

// ----------------------------------------------------------------------------------------------------------------------
// 16 rows of a block, rsz bytes apart, into the group's form: the same bytes in another order
template <int T>
static void coded_pack_rows(const uint8_t * rows, size_t rsz, uint8_t * grp) {
    constexpr size_t SB = coded_sub_bytes(T);
    for (int r = 0; r < ROWS; r++) {
        const uint8_t * b = rows + r*rsz;
        if constexpr (coded_five(T)) {
            for (int s = 0; s < 4; s++) {
                uint8_t * sb = grp + s*SB;
                sb[r] = b[s];
                for (int c = 0; c < 4; c++) {
                    const int q = 4*s + c, h = (b[132 + 12*q/8] | b[133 + 12*q/8] << 8) >> (12*q % 8);
                    uint8_t * cd = sb + ROWS + P5_CHUNK*c;
                    memcpy(cd + 4*r,      b + 4 + 8*q,     4);
                    memcpy(cd + 64 + 4*r, b + 4 + 8*q + 4, 4);
                    const int lane = p5_lane(r);  // of a multiple of 4: the four bits lie in one byte
                    for (int m = 0; m < 3; m++) {
                        const int bits = (h >> m & 1) | (h >> (3 + m) & 1) << 1 | (h >> (6 + m) & 1) << 2 | (h >> (9 + m) & 1) << 3;
                        uint8_t & at = cd[128 + 8*m + lane/8];
                        at = (uint8_t) ((at & ~(15 << lane % 8)) | bits << lane % 8);
                    }
                }
            }
        } else {
            constexpr int NP = coded_n_part(T);
            for (int s = 0; s < 2; s++) {
                for (int p = 0; p < NP; p++) {
                    uint8_t *       pd = grp + s*SB + p*PART_BYTES;
                    const uint8_t * q  = b + coded_q_at(T, s, p);
                    memcpy(pd + 2*r, b + coded_h_at(T, s, p), 2);
                    for (int c = 0; c < 4; c++) {
                        memcpy(pd + 32 + 96*c + 4*r,      q + 4*c,      4);
                        memcpy(pd + 32 + 96*c + 64 + 2*r, q + 16 + 2*c, 2);
                    }
                }
            }
        }
    }
}
template <ggml_type TYPE, int T, int WEIGHTS, size_t SIZE>
struct coded_plain_rows {
    static constexpr bool   HAS   = true;
    static constexpr int    SUBS  = WEIGHTS/SUB;
    static constexpr size_t BYTES = SIZE;
    static void pack(const uint8_t * p, size_t rsz, uint8_t * grp) { coded_pack_rows<T>(p, rsz, grp); }
};
template <> struct plain_rows<GGML_TYPE_C3_1>  : coded_plain_rows<GGML_TYPE_C3_1,  CT3,  QK_C3_1,  sizeof(block_c3_1)>  {};
template <> struct plain_rows<GGML_TYPE_C5_1>  : coded_plain_rows<GGML_TYPE_C5_1,  CP5,  QK_C5_1,  sizeof(block_c5_1)>  {};
template <> struct plain_rows<GGML_TYPE_C9_1>  : coded_plain_rows<GGML_TYPE_C9_1,  CU9,  QK_C9_1,  sizeof(block_c9_1)>  {};
template <> struct plain_rows<GGML_TYPE_C27_1> : coded_plain_rows<GGML_TYPE_C27_1, CU27, QK_C27_1, sizeof(block_c27_1)> {};
