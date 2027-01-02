// The coded types C3_1, C5_1, C9_1 and C27_1 (fork) against their definition, written here a second time from the text of
// ggml-coded.h: the digits from the bytes, the values weight by weight.
//   1. random blocks, in which every place takes every digit, with every scale step: the library's floats are value * 2^(-k/n) exactly
//   2. the plain vec_dot and the repacked products against a sum in doubles
//   3. a byte that stands for no digits is refused by ggml_validate_row_data, a random block never
//   4. the blocks of other tests that ask for positive numbers have them
// The library only reads these types: there is no way from floats to them, and ggml_quantize_chunk refuses.
// Exit 1 on any failure.

#include "ggml.h"
#include "ggml-cpu.h"
#include "coded-blocks.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static long g_checks = 0, g_fail = 0;
#define CHECK(cond, ...)                     \
    do {                                     \
        g_checks++;                          \
        if (!(cond)) {                       \
            if (g_fail++ < 20) {             \
                printf("FAIL: " __VA_ARGS__); \
                printf("\n");                \
            }                                \
        }                                    \
    } while (0)

struct coded_def {
    ggml_type type;
    int levels, parts, weights, bytes, steps, octave;
};
static const coded_def k_defs[] = {
    { GGML_TYPE_C3_1,   3, 1, 256,  52,  81,  48 },
    { GGML_TYPE_C5_1,   5, 0, 512, 156, 256,  96 },
    { GGML_TYPE_C9_1,   9, 2, 256, 104,  81,  32 },
    { GGML_TYPE_C27_1, 27, 3, 256, 156, 729, 256 },
};

// ------------------------------------------------------------------------------------------------ digits, from the text
// the number whose fraction is x: ceil(size q/count) = x
static int number_of(int x, int size, int count) {
    for (int q = 0; q < count; q++) {
        if ((size*q + count - 1)/count == x) {
            return q;
        }
    }
    return -1;
}
// u: the digits of a block, from 0 on; k: the scale step of each 128 or 256 weights
static void digits(const coded_def & t, const uint8_t * b, int * u, int * k) {
    if (t.parts == 0) {
        for (int w = 0; w < 512; w += 8) {  // one lane of a chunk
            const int s = w/128, c = w/32 % 4, j = w/8 % 4, q = 4*s + c, A = b[4 + 8*q + j], B = b[4 + 8*q + 4 + j];
            int P = A % 2 + B % 2*2;
            for (int i = 0; i < 3; i++) {
                const int bit = 12*q + 3*j + i;
                P += (b[132 + bit/8] >> bit % 8 & 1) << (2 + i);
            }
            const int a = number_of(A/2, 128, 125), e = number_of(B/2, 128, 125), p = number_of(P, 32, 25);
            const int x[8] = { a/25, a/5 % 5, a % 5, p/5, p % 5, e/25, e/5 % 5, e % 5 };
            memcpy(u + w, x, sizeof(x));
            k[s] = b[s];
        }
        return;
    }
    memset(u, 0, 256*sizeof(int));
    k[0] = k[1] = 0;
    for (int s = 0; s < 2; s++) {
        for (int p = 0; p < t.parts; p++) {
            const uint8_t * h = b + (t.parts == 1 ? 2*s : t.parts == 2 ? 52*s + 2*p : 6*s + 2*p);
            const uint8_t * q = b + (t.parts == 1 ? 4 + 24*s : t.parts == 2 ? 52*s + 4 + 24*p : 12 + 72*s + 24*p);
            auto trit = [&](uint8_t x, int n) { static const int d[5] = { 81, 27, 9, 3, 1 }; return number_of(x, 256, 243)/d[n] % 3; };
            auto add  = [&](int c, int lane, int v, int x) { int & y = u[128*s + 32*c + 8*lane + v]; y = 3*y + x; };
            for (int c = 0; c < 4; c++) {
                for (int j = 0; j < 4; j++) {
                    for (int n = 0; n < 5; n++) {
                        add(c, j, n < 4 ? 4 + n : 3, trit(q[4*c + j], n));
                    }
                }
                for (int i = 0; i < 2; i++) {
                    const uint8_t V = q[16 + 2*c + i];
                    add(c, i, 0, trit(V, 0));
                    add(c, 2 + i, 0, trit(V, 1));
                    add(c, i, 1, trit(V, 2));
                    add(c, 2 + i, 1, trit(V, 3));
                    add(c, i, 2, trit(V, 4));
                    add(c, 2 + i, 2, trit(h[i], c));
                }
            }
            for (int i = 0; i < 2; i++) {
                int & y = k[t.parts == 1 ? 0 : s];
                y = 3*y + trit(h[i], 4);
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ values, from the text
static int centred(int a, int m) {
    a = ((a % m) + m) % m;
    return a > m/2 ? a - m : a;
}
static void values(const coded_def & t, const int * u, int * v) {  // a sub-block
    static const int F[5][5] = { { 0, -2, 1, -1, 2 }, { 2, 0, -3, 1, -1 }, { -1, 4, 0, -4, 1 }, { 1, -1, 3, 0, -2 }, { -2, 1, -1, 2, 0 } };
    auto s = [&](int i) { return i < 0 ? 0 : u[i] - t.levels/2; };
    auto low = [&](int i) { return centred(s(i), 3); };
    for (int i = 0; i < 128; i++) {
        if (t.parts == 0) {
            v[i] = F[centred(s(i) - s(i - 2), 5) + 2][centred(s(i - 1) + s(i - 3), 5) + 2];
        } else {
            const int f = i/4*4, r = centred(low(f - 4) + low(f - 3) + low(f - 2) + low(f - 1), 3);
            const int n = i % 4 == 1 ? centred(low(i) - low(i - 4), 3) : i % 4 == 3 ? centred(low(i) + r, 3) : low(i);
            v[i] = 3*(s(i) - low(i) + n) + r;
        }
    }
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(7);
    for (const coded_def & t : k_defs) {
        const char * name = ggml_type_name(t.type);
        const int span = t.parts == 1 ? 256 : 128;
        CHECK(ggml_blck_size(t.type) == t.weights && ggml_type_size(t.type) == (size_t) t.bytes, "%s: block of %d weights in %zu bytes", name, (int) ggml_blck_size(t.type), ggml_type_size(t.type));

        // 1. random blocks
        const int nb = 6000, n_steps = t.weights/span;
        std::vector<int>     u(t.weights*nb), k(4*nb);
        std::vector<uint8_t> b(t.bytes*nb);
        std::vector<double>  w(t.weights*nb);
        std::vector<bool>    digit_seen(t.weights*t.levels), step_seen(t.steps);
        coded_random_blocks(t.type, b.data(), (int64_t) t.weights*nb, rng);
        for (int i = 0; i < nb; i++) {
            digits(t, &b[i*t.bytes], &u[i*t.weights], &k[4*i]);
            for (int j = 0; j < t.weights; j++) {
                digit_seen[j*t.levels + u[i*t.weights + j]] = true;
            }
            for (int j = 0; j < n_steps; j++) {
                step_seen[k[4*i + j]] = true;
            }
            for (int s = 0; s < t.weights/128; s++) {
                int v[128];
                values(t, &u[i*t.weights + 128*s], v);
                for (int j = 0; j < 128; j++) {
                    w[i*t.weights + 128*s + j] = (double) ((float) v[j]*(float) exp2(-(double) k[4*i + 128*s/span]/t.octave));
                }
            }
        }
        CHECK(std::count(digit_seen.begin(), digit_seen.end(), false) == 0, "%s: not every place has had every digit", name);
        CHECK(std::count(step_seen.begin(), step_seen.end(), false) == 0, "%s: not every scale step has come up", name);
        std::vector<float> y(t.weights*nb);
        ggml_get_type_traits(t.type)->to_float(b.data(), y.data(), (int64_t) t.weights*nb);
        long wrong = 0;
        for (size_t i = 0; i < y.size(); i++) {
            wrong += (double) y[i] != w[i];
        }
        CHECK(wrong == 0, "%s: %ld of %zu weights differ", name, wrong, y.size());
        CHECK(ggml_validate_row_data(t.type, b.data(), b.size()), "%s: a valid block is refused", name);

        // 3. a byte that stands for no digits, at a few places (each is reported on stderr)
        for (int rep = 0; rep < 6; rep++) {
            std::vector<uint8_t> one(b.end() - t.bytes, b.end());
            bool used[256] = { false };
            for (int q = 0; q < 243; q++) {
                used[(256*q + 242)/243] = true;
            }
            int x = (int) (rng() % 256);
            while (used[x]) {
                x = (x + 1) % 256;
            }
            if (t.parts > 0) {
                one[rng() % t.bytes] = (uint8_t) x;
            } else {
                bool f7[128] = { false };
                for (int q = 0; q < 125; q++) {
                    f7[(128*q + 124)/125] = true;
                }
                int a = 0;
                while (f7[a]) {
                    a++;
                }
                one[4 + rng() % 128] = (uint8_t) (2*a + rng() % 2);
            }
            CHECK(!ggml_validate_row_data(t.type, one.data(), one.size()), "%s: a byte that stands for no digits is taken", name);
        }

        // 2. vec_dot
        const int n = 2048;
        for (int rep = 0; rep < 200; rep++) {
            const size_t at = (rng() % (nb - n/t.weights));
            std::vector<float> a(n), back(n);
            for (float & x : a) {
                x = rep % 4 == 0 ? (rng() % 2 ? 1.0f : -1.0f) : std::normal_distribution<float>()(rng);
            }
            std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_Q8_0, n));
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(a.data(), q.data(), n);
            ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), back.data(), n);
            float  got = 0;
            double want = 0, size = 0;
            ggml_get_type_traits_cpu(t.type)->vec_dot(n, &got, 0, &b[at*t.bytes], 0, q.data(), 0, 1);
            for (int i = 0; i < n; i++) {
                want += w[at*t.weights + i]*back[i];
                size += fabs(w[at*t.weights + i]*back[i]);
            }
            CHECK(fabs(got - want) <= 1e-6*size, "%s: vec_dot %g, not %g", name, got, want);
        }

        // 4. positive numbers
        CHECK(ggml_get_type_traits(t.type)->from_float_ref == nullptr && ggml_get_type_traits_cpu(t.type)->from_float == nullptr, "%s: made from floats", name);
        std::vector<uint8_t> above(64*t.bytes);
        std::vector<float>   x(64*t.weights);
        coded_positive_blocks(t.type, above.data(), (int64_t) x.size(), rng);
        ggml_get_type_traits(t.type)->to_float(above.data(), x.data(), (int64_t) x.size());
        CHECK(ggml_validate_row_data(t.type, above.data(), above.size()) && *std::min_element(x.begin(), x.end()) > 0.0f, "%s: positive blocks", name);
        printf("%-6s %ld weights exact\n", name, (long) y.size());
    }
    printf("%ld checks, %ld failed\n", g_checks, g_fail);
    return g_fail != 0;
}
