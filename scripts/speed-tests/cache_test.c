// random pieces of large files, the way a product of eight chosen experts reads them: T threads share one mapping, every piece
// is split between them, and they wait for each other after eight pieces.
// cache_test SECONDS THREADS MODES FILE...   modes: 0 page faults, 1 madvise WILLNEED first, 4 MADV_POPULATE_READ first,
// 2 pread through the file cache into a buffer, 3 the same around the cache (O_DIRECT) into huge pages
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>
#define PIECE (2944 * 1024L)
#define BATCH 8
#define CHUNK (1024 * 1024L)
static int T, mode, nf, quit;
static struct { char * m; int fd, dfd; long n; } F[16];
static struct { int f; long off; } pick[BATCH];
static atomic_long next_chunk, sum_all;
static char * buf;
static atomic_int arrived, passed;
static void barrier(void) {
    int p = atomic_load(&passed);
    if (atomic_fetch_add(&arrived, 1) == T - 1) { atomic_store(&arrived, 0); atomic_fetch_add(&passed, 1); return; }
    while (atomic_load_explicit(&passed, memory_order_relaxed) == p) { _mm_pause(); }
    atomic_thread_fence(memory_order_seq_cst);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }
static long use(const char * p, long n) { long s = 0; for (long i = 0; i < n; i += 64) { s += *(const volatile char *) (p + i); } return s; }
static void work(int i) {
    long s = 0;
    const long lo = PIECE / 4096 * i / T * 4096, hi = PIECE / 4096 * (i + 1) / T * 4096;
    if (mode == 1) {
        long j = 0;
        for (int k = 0; k < BATCH; k++) for (long o = 0; o < PIECE; o += 128 * 1024) if (j++ % T == i) madvise(F[pick[k].f].m + pick[k].off + o, 128 * 1024, MADV_WILLNEED);
    }
    if (mode == 2 || mode == 3) {
        for (long c; (c = atomic_fetch_add(&next_chunk, 1)) < BATCH * 3;) {
            const int k = c / 3; const long o = c % 3 * CHUNK, n = o + CHUNK > PIECE ? PIECE - o : CHUNK;
            if (pread(mode == 3 ? F[pick[k].f].dfd : F[pick[k].f].fd, buf + k * 3 * CHUNK + o, n, pick[k].off + o) != n) { perror("pread"); exit(1); }
        }
        barrier();
    }
    for (int k = 0; k < BATCH; k++) {
        const char * p = mode == 2 || mode == 3 ? buf + k * 3 * CHUNK : F[pick[k].f].m + pick[k].off;
        if (mode == 4) madvise((void *) (p + lo), hi - lo, 22 /* MADV_POPULATE_READ */);
        s += use(p + lo, hi - lo);
    }
    atomic_fetch_add(&sum_all, s);
}
static void * loop(void * a) { const int i = (int) (intptr_t) a; for (;;) { barrier(); if (quit) return 0; work(i); barrier(); } }
static long io_read(void) { char s[512]; long v = -1; FILE * f = fopen("/proc/self/io", "r"); while (fgets(s, sizeof s, f)) sscanf(s, "read_bytes: %ld", &v); fclose(f); return v; }
int main(int c, char ** v) {
    const double secs = atof(v[1]); T = atoi(v[2]); long total = 0;
    for (int i = 4; i < c; i++, nf++) {
        struct stat st; F[nf].fd = open(v[i], O_RDONLY); F[nf].dfd = open(v[i], O_RDONLY | O_DIRECT); fstat(F[nf].fd, &st); F[nf].n = st.st_size / PIECE; total += F[nf].n;
        F[nf].m = mmap(0, st.st_size, PROT_READ, MAP_SHARED, F[nf].fd, 0);
        if (F[nf].fd < 0 || F[nf].dfd < 0 || F[nf].m == MAP_FAILED || !F[nf].n) { perror(v[i]); return 1; }
    }
    buf = mmap(0, BATCH * 4 * CHUNK, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); buf = (char *) (((uintptr_t) buf + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1));
    madvise(buf, BATCH * 3 * CHUNK, MADV_HUGEPAGE); memset(buf, 1, BATCH * 3 * CHUNK);
    for (const char * m = v[3]; *m; m++) {
        if (*m == ',') continue;
        mode = *m - '0'; quit = 0; atomic_store(&arrived, 0);
        pthread_t th[256]; for (int i = 1; i < T; i++) pthread_create(&th[i], 0, loop, (void *) (intptr_t) i);
        uint64_t x = 88172645463325252ull + mode; long batches = 0; struct rusage r0, r1; getrusage(RUSAGE_SELF, &r0);
        const long d0 = io_read(); const double t0 = now(); double t = 0;
        while (t < secs) {
            for (int k = 0; k < BATCH; k++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; long p = x % total; int f = 0; while (p >= F[f].n) p -= F[f++].n; pick[k].f = f; pick[k].off = p * PIECE; }
            atomic_store(&next_chunk, 0); barrier(); work(0); barrier(); batches++; t = now() - t0;
        }
        quit = 1; barrier(); for (int i = 1; i < T; i++) pthread_join(th[i], 0);
        getrusage(RUSAGE_SELF, &r1); const double used = 1e-9 * batches * BATCH * PIECE, drive = 1e-9 * (io_read() - d0);
        const double sys = r1.ru_stime.tv_sec - r0.ru_stime.tv_sec + 1e-6 * (r1.ru_stime.tv_usec - r0.ru_stime.tv_usec);
        printf("mode %d, %d threads: %.1f s, used %.2f GB/s, from the drive %.2f GB/s (%.0f %%), Linux's time %.1f cores, %.2f us for each 4 KB page read\n", mode, T, t, used / t, drive / t, 100 * drive / used, sys / t, drive > 0 ? 1e6 * sys / (drive * 1e9 / 4096) : 0.0);
        fflush(stdout);
    }
    return 0;
}
