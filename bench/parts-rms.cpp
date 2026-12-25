// RMS_NORM: rows of 2048 values, the mean of the squares in double precision and then the row times 1/sqrt(mean).
//
//   array:    the sums of 16 lanes in an array, the loop over the lanes left to the compiler (the form of the backend)
//   plain:    one sum, value after value (the form before it)
//   written:  the sums in eight registers of two doubles, written out (NEON)
//   four:     the same with four registers
//
// Each form once for the mean alone and once with the row that it scales; one row again and again (first cache) and 512
// rows one after the other. Best time over the rounds, in nanoseconds for a row. The means of "array" and "written" are
// the same bits. A build with -DBENCH_PARTS=rms compiles this file into the CPU backend.

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define RMS_NEON
#endif

void bench_parts(const char * label);

namespace {

double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

float mean_plain(const int64_t ne, const float * x) {
    double sum = 0.0;
    for (int64_t i = 0; i < ne; i++) {
        sum += (double) (x[i]*x[i]);
    }
    return sum/ne;
}

float mean_array(const int64_t ne, const float * x) {
    constexpr int64_t n_lanes = 16;
    double sums[n_lanes] = {};
    int64_t i = 0;
    for (; i + n_lanes <= ne; i += n_lanes) {
        for (int64_t l = 0; l < n_lanes; l++) {
            sums[l] += (double) (x[i + l]*x[i + l]);
        }
    }
    double sum = 0.0;
    for (int64_t l = 0; l < n_lanes; l++) {
        sum += sums[l];
    }
    for (; i < ne; i++) {
        sum += (double) (x[i]*x[i]);
    }
    return sum/ne;
}

#if defined(RMS_NEON)
float mean_written(const int64_t ne, const float * x) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0, s4 = s0, s5 = s0, s6 = s0, s7 = s0;
    int64_t i = 0;
    for (; i + 16 <= ne; i += 16) {
        float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4), c = vld1q_f32(x + i + 8), d = vld1q_f32(x + i + 12);
        a = vmulq_f32(a, a);
        b = vmulq_f32(b, b);
        c = vmulq_f32(c, c);
        d = vmulq_f32(d, d);
        s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(a)));
        s1 = vaddq_f64(s1, vcvt_high_f64_f32(a));
        s2 = vaddq_f64(s2, vcvt_f64_f32(vget_low_f32(b)));
        s3 = vaddq_f64(s3, vcvt_high_f64_f32(b));
        s4 = vaddq_f64(s4, vcvt_f64_f32(vget_low_f32(c)));
        s5 = vaddq_f64(s5, vcvt_high_f64_f32(c));
        s6 = vaddq_f64(s6, vcvt_f64_f32(vget_low_f32(d)));
        s7 = vaddq_f64(s7, vcvt_high_f64_f32(d));
    }
    // lane after lane, as the array is summed
    const float64x2_t s[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    double sum = 0.0;
    for (const float64x2_t & v : s) {
        sum += vgetq_lane_f64(v, 0);
        sum += vgetq_lane_f64(v, 1);
    }
    for (; i < ne; i++) {
        sum += (double) (x[i]*x[i]);
    }
    return sum/ne;
}

float mean_four(const int64_t ne, const float * x) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
    int64_t i = 0;
    for (; i + 8 <= ne; i += 8) {
        float32x4_t a = vld1q_f32(x + i), b = vld1q_f32(x + i + 4);
        a = vmulq_f32(a, a);
        b = vmulq_f32(b, b);
        s0 = vaddq_f64(s0, vcvt_f64_f32(vget_low_f32(a)));
        s1 = vaddq_f64(s1, vcvt_high_f64_f32(a));
        s2 = vaddq_f64(s2, vcvt_f64_f32(vget_low_f32(b)));
        s3 = vaddq_f64(s3, vcvt_high_f64_f32(b));
    }
    double sum = vaddvq_f64(vaddq_f64(vaddq_f64(s0, s1), vaddq_f64(s2, s3)));
    for (; i < ne; i++) {
        sum += (double) (x[i]*x[i]);
    }
    return sum/ne;
}
#endif

typedef float (* mean_fn)(int64_t, const float *);

// the row function of the backend with this mean in it, all rows in one loop
template <mean_fn MEAN>
__attribute__((noinline)) void rows_scaled(int64_t nr, int64_t ne, const float * x0, float * y0, int64_t step) {
    for (int64_t r = 0; r < nr; r++) {
        const float * x = x0 + r*step;
        float       * y = y0 + r*step;
        const float scale = 1.0f/sqrtf(MEAN(ne, x) + 1e-6f);
        for (int64_t i = 0; i < ne; i++) {
            y[i] = x[i]*scale;
        }
    }
}
template <mean_fn MEAN>
__attribute__((noinline)) void rows_mean(int64_t nr, int64_t ne, const float * x0, float * y0, int64_t step) {
    for (int64_t r = 0; r < nr; r++) {
        y0[r] = MEAN(ne, x0 + r*step);
    }
}

typedef void (* rows_fn)(int64_t, int64_t, const float *, float *, int64_t);

constexpr int64_t NE = 2048, NR = 512;

double least(rows_fn f, const float * x, float * y, int64_t nr, int64_t step, int reps) {
    double best = 1e30;
    for (int round = 0; round < 25; round++) {
        const double t0 = now_ns();
        for (int k = 0; k < reps; k++) {
            f(nr, NE, x, y, step);
        }
        const double t = (now_ns() - t0)/reps/nr;
        best = t < best ? t : best;
    }
    return best;
}

} // namespace

void bench_parts(const char * label) {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> x(NE*NR), y(NE*NR);
    for (float & v : x) {
        v = normal(rng);
    }
    struct form { const char * name; rows_fn mean, scaled; mean_fn one; };
    const form forms[] = {
        { "plain",   rows_mean<mean_plain>,   rows_scaled<mean_plain>,   mean_plain },
        { "array",   rows_mean<mean_array>,   rows_scaled<mean_array>,   mean_array },
#if defined(RMS_NEON)
        { "written", rows_mean<mean_written>, rows_scaled<mean_written>, mean_written },
        { "four",    rows_mean<mean_four>,    rows_scaled<mean_four>,    mean_four },
#endif
    };
    for (const form & f : forms) {
        int64_t differ = 0;
        for (int64_t r = 0; r < NR; r++) {
            const float a = mean_array(NE, &x[r*NE]), b = f.one(NE, &x[r*NE]);
            differ += memcmp(&a, &b, sizeof(a)) != 0;
        }
        printf("PARTS %s rms_norm %-8s ns a row of %d: mean, one row %7.1f | mean, 512 rows %7.1f | scaled, one row %7.1f | scaled, 512 rows %7.1f | means that differ from array's %d\n",
            label, f.name, (int) NE, least(f.mean, x.data(), y.data(), 1, 0, 2000), least(f.mean, x.data(), y.data(), NR, NE, 4),
            least(f.scaled, x.data(), y.data(), 1, 0, 2000), least(f.scaled, x.data(), y.data(), NR, NE, 4), (int) differ);
        fflush(stdout);
    }
}
