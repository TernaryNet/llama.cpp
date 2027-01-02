// The coded types C3_1, C5_1, C9_1 and C27_1 (fork): their bytes, their digits and the values that the digits stand for. This
// header is the definition; every kernel is tested against it.
//
// A weight is value * 2^(-k/n). The value is a small integer that depends on the weight's own digit and on a few digits before
// it in its sub-block of 128 weights; only stored digits are looked at, so any place can be read without the ones before.
//
//   type   digits     block        bytes  bits a weight  a scale step k for   n    steps
//   C3_1   -1 .. 1    256 weights   52    1.625          256 weights          48    81
//   C5_1   -2 .. 2    512 weights  156    2.4375         128                  96   256
//   C9_1   -4 .. 4    256 weights  104    3.25           128                  32    81
//   C27_1  -13 .. 13  256 weights  156    4.875          128                 256   729
//
// Places. Chunk c (0 .. 3) of a sub-block holds 32 weights; weight 8j + v of it is lane j (0 .. 3, a byte of a 32-bit word) of
// vector v (0 .. 7). The weight before is the same lane of the vector before; at v = 0 it is vector 7 of lane j - 1, and for
// lane 0 that of lane 3 of the chunk before.
//
// Base 3: a byte of trits t0 .. t4 (each 0 .. 2) is ceil(256 (81 t0 + 27 t1 + 9 t2 + 3 t3 + t4)/243). 128 trits lie in 24 + 2
// bytes: four words W_c, then four pairs V_c, and apart from them H_0, H_1:
//   byte j of W_c: vectors 4, 5, 6, 7, 3 of lane j;   byte i of V_c: vector 0 lane i, vector 0 lane 2 + i, vector 1 lane i,
//   vector 1 lane 2 + i, vector 2 lane i;             H_i: vector 2 lane 2 + i of chunks 0 .. 3, then a trit of k
//   C3_1:  H of sub-block 0, H of 1, the 24 bytes of 0, those of 1
//   C9_1:  a sub-block: H of the upper trits, H of the lowest, 24 bytes upper, 24 bytes lowest
//   C27_1: H of sub-block 0 (three parts, the upper first), H of 1, then 3 x 24 bytes of 0, of 1
// A digit + 1, 4 or 13 is the number of its trits, the upper first; so is k, from the last trits of the H in their order.
//
// C5_1 (u = digit + 2): bytes 0 .. 3 k of the sub-blocks; then for each chunk words A, B; then 12 bits H a chunk, packed.
//   byte j of A: F7(u of vectors 0, 1, 2 of lane j) << 1 | bit 0 of P_j;   B: F7(vectors 5, 6, 7) << 1 | bit 1 of P_j
//   H: bits 3j .. 3j + 2 = bits 2 .. 4 of P_j;   F7(a, b, c) = ceil(128 (25 a + 5 b + c)/125)
//   P_j = F5(vectors 3, 4 of lane j);            F5(a, b) = ceil(32 (5 a + b)/25)
//
// Values. C5_1, with s, s1, s2, s3 the digit and the ones one, two and three before it: F5V[s - s2][s1 + s3], both centred mod 5.
// The others, in fingers of four weights (vectors 0 .. 3 and 4 .. 7 of a lane): t_i the lowest trit of digit s_i, centred, t'_i
// those of the finger before, r = t'_0 + t'_1 + t'_2 + t'_3 centred mod 3; then the value is 3 (s_i - t_i + n_i) + r with
// n_0 = t_0, n_1 = t_1 - t'_1, n_2 = t_2, n_3 = t_3 + r (centred mod 3). Before a sub-block's first weight all digits are 0.
#pragma once

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum coded_kind { CODED_3 = 0, CODED_5 = 1, CODED_9 = 2, CODED_27 = 3, CODED_KINDS = 4 };

// 2^(-k/n) for k < n, rounded to fp32; further steps halve exactly
static const float coded_octave_48[48] = {
    1.0f, 0.985663176f, 0.971531928f, 0.957603276f, 0.9438743f, 0.930342197f, 0.917004049f, 0.903857112f,
    0.890898705f, 0.878126085f, 0.865536571f, 0.853127539f, 0.840896428f, 0.828840673f, 0.816957712f, 0.805245161f,
    0.793700516f, 0.782321393f, 0.771105409f, 0.760050237f, 0.749153554f, 0.738413095f, 0.727826595f, 0.717391908f,
    0.707106769f, 0.696969151f, 0.68697685f, 0.677127779f, 0.66741991f, 0.657851279f, 0.648419797f, 0.639123499f,
    0.629960537f, 0.620928884f, 0.612026751f, 0.603252292f, 0.594603539f, 0.586078823f, 0.577676356f, 0.56939429f,
    0.561231017f, 0.553184748f, 0.545253873f, 0.537436664f, 0.529731572f, 0.522136867f, 0.51465112f, 0.507272661f,
};

static const float coded_octave_96[96] = {
    1.0f, 0.992805719f, 0.985663176f, 0.978572071f, 0.971531928f, 0.964542449f, 0.957603276f, 0.950713992f,
    0.9438743f, 0.93708384f, 0.930342197f, 0.923649013f, 0.917004049f, 0.910406888f, 0.903857112f, 0.897354543f,
    0.890898705f, 0.884489357f, 0.878126085f, 0.871808589f, 0.865536571f, 0.859309673f, 0.853127539f, 0.84698987f,
    0.840896428f, 0.834846795f, 0.828840673f, 0.822877765f, 0.816957712f, 0.811080277f, 0.805245161f, 0.799452007f,
    0.793700516f, 0.787990451f, 0.782321393f, 0.776693165f, 0.771105409f, 0.765557885f, 0.760050237f, 0.754582226f,
    0.749153554f, 0.743763924f, 0.738413095f, 0.733100712f, 0.727826595f, 0.722590387f, 0.717391908f, 0.712230742f,
    0.707106769f, 0.702019632f, 0.696969151f, 0.69195497f, 0.68697685f, 0.682034492f, 0.677127779f, 0.672256351f,
    0.66741991f, 0.662618339f, 0.657851279f, 0.653118491f, 0.648419797f, 0.64375484f, 0.639123499f, 0.634525478f,
    0.629960537f, 0.625428438f, 0.620928884f, 0.616461754f, 0.612026751f, 0.607623696f, 0.603252292f, 0.598912299f,
    0.594603539f, 0.590325832f, 0.586078823f, 0.58186245f, 0.577676356f, 0.573520362f, 0.56939429f, 0.565297961f,
    0.561231017f, 0.557193398f, 0.553184748f, 0.549205005f, 0.545253873f, 0.541331172f, 0.537436664f, 0.53357023f,
    0.529731572f, 0.52592051f, 0.522136867f, 0.518380463f, 0.51465112f, 0.510948598f, 0.507272661f, 0.503623188f,
};

static const float coded_octave_32[32] = {
    1.0f, 0.978572071f, 0.957603276f, 0.93708384f, 0.917004049f, 0.897354543f, 0.878126085f, 0.859309673f,
    0.840896428f, 0.822877765f, 0.805245161f, 0.787990451f, 0.771105409f, 0.754582226f, 0.738413095f, 0.722590387f,
    0.707106769f, 0.69195497f, 0.677127779f, 0.662618339f, 0.648419797f, 0.634525478f, 0.620928884f, 0.607623696f,
    0.594603539f, 0.58186245f, 0.56939429f, 0.557193398f, 0.545253873f, 0.53357023f, 0.522136867f, 0.510948598f,
};

static const float coded_octave_256[256] = {
    1.0f, 0.997296035f, 0.994599402f, 0.9919101f, 0.98922801f, 0.986553192f, 0.983885586f, 0.981225252f,
    0.978572071f, 0.975926042f, 0.973287225f, 0.970655501f, 0.96803087f, 0.965413392f, 0.962802947f, 0.960199594f,
    0.957603276f, 0.95501399f, 0.952431679f, 0.949856341f, 0.947287977f, 0.944726586f, 0.94217211f, 0.939624488f,
    0.93708384f, 0.934549987f, 0.932023048f, 0.929502904f, 0.926989555f, 0.924483061f, 0.921983302f, 0.919490278f,
    0.917004049f, 0.914524496f, 0.912051678f, 0.909585536f, 0.907126069f, 0.904673278f, 0.902227104f, 0.899787486f,
    0.897354543f, 0.894928157f, 0.892508328f, 0.890094995f, 0.88768822f, 0.885288f, 0.882894218f, 0.880506933f,
    0.878126085f, 0.875751674f, 0.873383701f, 0.871022105f, 0.868666947f, 0.866318107f, 0.863975644f, 0.8616395f,
    0.859309673f, 0.856986105f, 0.854668856f, 0.852357924f, 0.850053191f, 0.847754657f, 0.845462382f, 0.843176305f,
    0.840896428f, 0.838622689f, 0.83635509f, 0.83409363f, 0.83183831f, 0.829589069f, 0.827345908f, 0.825108767f,
    0.822877765f, 0.820652723f, 0.818433702f, 0.816220701f, 0.81401372f, 0.811812639f, 0.809617579f, 0.80742842f,
    0.805245161f, 0.803067803f, 0.800896406f, 0.798730791f, 0.796571076f, 0.794417202f, 0.792269111f, 0.79012686f,
    0.787990451f, 0.785859764f, 0.783734798f, 0.781615674f, 0.779502213f, 0.777394474f, 0.775292456f, 0.773196101f,
    0.771105409f, 0.769020379f, 0.766941011f, 0.764867246f, 0.762799084f, 0.760736525f, 0.758679509f, 0.756628096f,
    0.754582226f, 0.75254184f, 0.750507057f, 0.748477697f, 0.746453881f, 0.744435489f, 0.742422581f, 0.740415096f,
    0.738413095f, 0.736416459f, 0.734425187f, 0.732439399f, 0.730458915f, 0.728483796f, 0.726513982f, 0.724549532f,
    0.722590387f, 0.720636547f, 0.718688011f, 0.716744721f, 0.714806676f, 0.712873876f, 0.710946321f, 0.709023952f,
    0.707106769f, 0.705194831f, 0.703288019f, 0.701386333f, 0.699489832f, 0.697598457f, 0.695712209f, 0.693831027f,
    0.69195497f, 0.690083921f, 0.688217998f, 0.686357081f, 0.684501231f, 0.682650387f, 0.680804491f, 0.678963661f,
    0.677127779f, 0.675296843f, 0.673470914f, 0.671649873f, 0.669833779f, 0.668022573f, 0.666216254f, 0.664414883f,
    0.662618339f, 0.660826623f, 0.659039795f, 0.657257795f, 0.655480623f, 0.65370822f, 0.651940644f, 0.650177836f,
    0.648419797f, 0.646666467f, 0.644917965f, 0.643174112f, 0.641435027f, 0.639700592f, 0.637970865f, 0.636245847f,
    0.634525478f, 0.632809758f, 0.631098688f, 0.629392207f, 0.627690375f, 0.625993133f, 0.62430048f, 0.622612417f,
    0.620928884f, 0.61924994f, 0.617575526f, 0.615905643f, 0.614240289f, 0.612579405f, 0.610922992f, 0.609271109f,
    0.607623696f, 0.605980694f, 0.604342163f, 0.602708042f, 0.601078391f, 0.599453092f, 0.597832203f, 0.596215665f,
    0.594603539f, 0.592995763f, 0.591392338f, 0.589793265f, 0.588198483f, 0.586608052f, 0.585021913f, 0.583440006f,
    0.58186245f, 0.580289125f, 0.578720033f, 0.577155232f, 0.575594604f, 0.574038267f, 0.572486043f, 0.57093811f,
    0.56939429f, 0.567854702f, 0.566319287f, 0.564787984f, 0.563260794f, 0.561737776f, 0.560218871f, 0.558704078f,
    0.557193398f, 0.555686772f, 0.554184198f, 0.552685738f, 0.55119127f, 0.549700916f, 0.548214555f, 0.546732187f,
    0.545253873f, 0.543779552f, 0.542309165f, 0.540842831f, 0.539380372f, 0.537921965f, 0.536467433f, 0.535016835f,
    0.53357023f, 0.53212744f, 0.530688584f, 0.529253662f, 0.527822614f, 0.52639538f, 0.524972022f, 0.523552537f,
    0.522136867f, 0.520725071f, 0.519317031f, 0.517912865f, 0.516512454f, 0.515115798f, 0.513722956f, 0.51233387f,
    0.510948598f, 0.509567022f, 0.508189142f, 0.506815016f, 0.505444646f, 0.504077971f, 0.502714932f, 0.501355648f,
};

static inline int coded_block_weights(int kind) { return kind == CODED_5 ? 512 : 256; }
static inline int coded_block_bytes  (int kind) { return kind == CODED_3 ? 52 : kind == CODED_9 ? 104 : 156; }
static inline int coded_levels       (int kind) { return kind == CODED_3 ? 3 : kind == CODED_5 ? 5 : kind == CODED_9 ? 9 : 27; }
static inline int coded_parts        (int kind) { return kind == CODED_27 ? 3 : kind == CODED_9 ? 2 : 1; }
static inline int coded_steps        (int kind) { return kind == CODED_5 ? 256 : kind == CODED_27 ? 729 : 81; }
static inline int coded_octave       (int kind) { return kind == CODED_3 ? 48 : kind == CODED_5 ? 96 : kind == CODED_9 ? 32 : 256; }

static inline float coded_scale(int kind, int k) {
    const float * g = kind == CODED_3 ? coded_octave_48 : kind == CODED_5 ? coded_octave_96 : kind == CODED_9 ? coded_octave_32 : coded_octave_256;
    const int n = coded_octave(kind);
    return ldexpf(g[k % n], -(k/n));
}

static inline int coded_mod(int a, int m) { return ((a % m) + m) % m; }
static inline int coded_centred(int a, int m) { return coded_mod(a + m/2, m) - m/2; }

// ------------------------------------------------------------------------------------------------ base 3
static inline uint8_t coded_trit_byte(const int t[5]) {
    return (uint8_t) ((256*(81*t[0] + 27*t[1] + 9*t[2] + 3*t[3] + t[4]) + 242)/243);
}
static inline void coded_byte_trits(uint8_t b, int t[5]) {
    int x = b;
    for (int n = 0; n < 5; n++) {
        x   *= 3;
        t[n] = x >> 8;
        x   &= 255;
    }
}
static inline bool coded_trit_byte_ok(uint8_t b) {
    int t[5];
    coded_byte_trits(b, t);
    return coded_trit_byte(t) == b;
}
// where part p of sub-block s has its two H bytes and its 24 bytes
static inline int coded_h_at(int kind, int s, int p) { return kind == CODED_3 ? 2*s : kind == CODED_9 ? 52*s + 2*p : 6*s + 2*p; }
static inline int coded_q_at(int kind, int s, int p) { return kind == CODED_3 ? 4 + 24*s : kind == CODED_9 ? 52*s + 4 + 24*p : 12 + 72*s + 24*p; }

// the 128 trits (0 .. 2) of a part, in the order of the weights, and its two trits of k
static inline void coded_get_part(const uint8_t * h, const uint8_t * q, int * t, int kt[2]) {
    int x[5];
    for (int c = 0; c < 4; c++) {
        for (int j = 0; j < 4; j++) {
            coded_byte_trits(q[4*c + j], x);
            int * w = t + 32*c + 8*j;
            w[4] = x[0]; w[5] = x[1]; w[6] = x[2]; w[7] = x[3]; w[3] = x[4];
        }
        for (int i = 0; i < 2; i++) {
            coded_byte_trits(q[16 + 2*c + i], x);
            int * w = t + 32*c;
            w[8*i] = x[0]; w[8*(2 + i)] = x[1]; w[8*i + 1] = x[2]; w[8*(2 + i) + 1] = x[3]; w[8*i + 2] = x[4];
        }
    }
    for (int i = 0; i < 2; i++) {
        coded_byte_trits(h[i], x);
        for (int c = 0; c < 4; c++) {
            t[32*c + 8*(2 + i) + 2] = x[c];
        }
        kt[i] = x[4];
    }
}

// ------------------------------------------------------------------------------------------------ blocks and digits
// the digits of sub-block s of a block, in the order of the weights; returns the step k of its scale
static inline int coded_get_digits(int kind, const uint8_t * b, int s, int8_t * d) {
    if (kind == CODED_5) {
        for (int c = 0; c < 4; c++) {
            const int       q  = 4*s + c;
            const uint8_t * ab = b + 4 + 8*q;
            const int       h  = (b[132 + 12*q/8] | b[133 + 12*q/8] << 8) >> (12*q % 8);
            for (int j = 0; j < 4; j++) {
                int8_t * w = d + 32*c + 8*j;
                int x = ab[j] & 0xFE, y = ab[4 + j] & 0xFE, p = ((ab[j] & 1) | (ab[4 + j] & 1) << 1 | (h >> 3*j & 7) << 2) << 3;
                for (int n = 0; n < 3; n++) {
                    x *= 5; w[n]     = (int8_t) ((x >> 8) - 2); x &= 255;
                    y *= 5; w[5 + n] = (int8_t) ((y >> 8) - 2); y &= 255;
                }
                for (int n = 0; n < 2; n++) {
                    p *= 5; w[3 + n] = (int8_t) ((p >> 8) - 2); p &= 255;
                }
            }
        }
        return b[s];
    }
    const int np = coded_parts(kind);
    int sum[128] = { 0 }, t[128], kt[2], k = 0;
    for (int p = 0; p < np; p++) {
        coded_get_part(b + coded_h_at(kind, s, p), b + coded_q_at(kind, s, p), t, kt);
        for (int i = 0; i < 128; i++) {
            sum[i] = 3*sum[i] + t[i];
        }
        k = 9*k + 3*kt[0] + kt[1];
    }
    for (int i = 0; i < 128; i++) {
        d[i] = (int8_t) (sum[i] - coded_levels(kind)/2);
    }
    if (kind == CODED_3) {  // one step for both sub-blocks
        int x[5];
        k = 0;
        for (int i = 0; i < 4; i++) {
            coded_byte_trits(b[i], x);
            k = 3*k + x[4];
        }
    }
    return k;
}

// only bytes that stand for digits: a damaged byte mostly does not, and would decode all the same
static inline bool coded_block_ok(int kind, const uint8_t * b) {
    if (kind != CODED_5) {
        for (int i = 0; i < coded_block_bytes(kind); i++) {
            if (!coded_trit_byte_ok(b[i])) {
                return false;
            }
        }
        return true;
    }
    for (int s = 0; s < 4; s++) {
        int8_t d[128];
        coded_get_digits(kind, b, s, d);
        for (int c = 0; c < 4; c++) {
            const int q = 4*s + c, h = (b[132 + 12*q/8] | b[133 + 12*q/8] << 8) >> (12*q % 8);
            for (int j = 0; j < 4; j++) {
                const int8_t * w = d + 32*c + 8*j;
                const uint8_t * ab = b + 4 + 8*q;
                const int p = (ab[j] & 1) | (ab[4 + j] & 1) << 1 | (h >> 3*j & 7) << 2;
                if ((128*(25*(w[0] + 2) + 5*(w[1] + 2) + w[2] + 2) + 124)/125 != ab[j] >> 1 || (128*(25*(w[5] + 2) + 5*(w[6] + 2) + w[7] + 2) + 124)/125 != ab[4 + j] >> 1 ||
                    (32*(5*(w[3] + 2) + w[4] + 2) + 24)/25 != p) {
                    return false;
                }
            }
        }
    }
    return true;
}

// ------------------------------------------------------------------------------------------------ values
// the value of digit s at place i of a finger (C5_1: any place), given what is stored before it
static const int8_t coded_f5[5][5] = { { 0, -2, 1, -1, 2 }, { 2, 0, -3, 1, -1 }, { -1, 4, 0, -4, 1 }, { 1, -1, 3, 0, -2 }, { -2, 1, -1, 2, 0 } };
static inline int coded_value5(int s, int s1, int s2, int s3) { return coded_f5[coded_mod(s - s2 + 2, 5)][coded_mod(s1 + s3 + 2, 5)]; }
static inline int coded_low(int s) { return coded_centred(s, 3); }
static inline int coded_value3(int s, int i, int r, int second) {  // second: t'_1
    const int t = coded_low(s), n = i == 1 ? coded_centred(t - second, 3) : i == 3 ? coded_centred(t + r, 3) : t;
    return 3*(s - t + n) + r;
}
// the values of a sub-block's 128 digits
static inline void coded_get_values(int kind, const int8_t * d, int8_t * v) {
    if (kind == CODED_5) {
        for (int i = 0; i < 128; i++) {
            v[i] = (int8_t) coded_value5(d[i], i >= 1 ? d[i - 1] : 0, i >= 2 ? d[i - 2] : 0, i >= 3 ? d[i - 3] : 0);
        }
        return;
    }
    int r = 0, second = 0;
    for (int f = 0; f < 128; f += 4) {
        int sum = 0;
        for (int i = 0; i < 4; i++) {
            v[f + i] = (int8_t) coded_value3(d[f + i], i, r, second);
            sum += coded_low(d[f + i]);
        }
        r      = coded_centred(sum, 3);
        second = coded_low(d[f + 1]);
    }
}
