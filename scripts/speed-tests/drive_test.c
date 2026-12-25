// How fast do random pieces of large files arrive, the way a token asks for its experts?
//
//   drive_test [-t SECONDS] [-p PIECE_KIB] [-c CHUNK_KIB] [-r READERS,...] [-m MODES] FILE...
//
// modes  m  the mapped file, page by page (what llama.cpp does with experts on the drive today)
//        a  the same, but the system is asked for the pieces first (madvise, fcntl F_RDADVISE, PrefetchVirtualMemory)
//        c  read through the file cache
//        d  read around the file cache (O_DIRECT, F_NOCACHE, FILE_FLAG_NO_BUFFERING), a file handle for each reader
//        s  the same with one handle for all readers (tells on Windows whether they wait for each other)
//        o  one handle for all readers, on Windows an overlapped one where each read has an event of its own; elsewhere like s
//        q  like d, but nobody waits for the others after eight pieces: what the drive gives a long prompt
// Give it files that are larger than the RAM together, or the file cache answers. It only reads.
//
// Linux, macOS:  cc -O2 -pthread drive_test.c -o drive_test        Windows:  clang -O2 drive_test.c -o drive_test.exe
#if !defined(_WIN32) && !defined(__APPLE__)
#define _GNU_SOURCE
#endif
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <libproc.h>
#endif

#define ROUND 8          // pieces that a round waits for: one layer's missing experts
#define MOST_READERS 64
#define MOST_FILES 16
#define PAGES (64 * 1024L)  // of every offset and every buffer: a multiple of all page and sector sizes

typedef struct { char * map; int64_t size; int64_t pieces; } file_t;
static file_t files[MOST_FILES];
static int n_files, readers;
static long piece = 2944 * 1024L, chunk = 1024 * 1024L;
static char mode;
static double seconds = 6, t_start;
static struct { int file; int64_t off; } pick[ROUND];
static atomic_long next_chunk, done_pieces, checksum;
static atomic_int arrived, passed, quit;
static char * buffers;  // ROUND pieces, or one piece for each reader

static void fail(const char * what) {
#if defined(_WIN32)
    fprintf(stderr, "%s: error %lu\n", what, (unsigned long) GetLastError());
#else
    perror(what);
#endif
    exit(1);
}

// ------------------------------------------------------------------------------------------------------ the systems
#if defined(_WIN32)
static HANDLE handles[MOST_FILES][MOST_READERS][2], overlapped[MOST_FILES], events[MOST_READERS];
static double now(void) { LARGE_INTEGER t, f; QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f); return (double) t.QuadPart / (double) f.QuadPart; }
static void rest(void) { SwitchToThread(); }
static double system_seconds(void) {
    FILETIME a, b, k, u;
    GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
    return 1e-7 * (double) (((uint64_t) k.dwHighDateTime << 32) | k.dwLowDateTime);
}
static int64_t from_drive(void) { return -1; }
static void open_file(int f, const char * path) {
    for (int r = 0; r < MOST_READERS; r++) {
        for (int direct = 0; direct < 2; direct++) {
            handles[f][r][direct] = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, direct ? FILE_FLAG_NO_BUFFERING : FILE_FLAG_RANDOM_ACCESS, NULL);
            if (handles[f][r][direct] == INVALID_HANDLE_VALUE) { fail(path); }
        }
    }
    overlapped[f] = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (overlapped[f] == INVALID_HANDLE_VALUE) { fail(path); }
    LARGE_INTEGER size;
    if (!GetFileSizeEx(handles[f][0][0], &size)) { fail(path); }
    files[f].size = size.QuadPart;
    HANDLE m = CreateFileMappingA(handles[f][0][0], NULL, PAGE_READONLY, 0, 0, NULL);
    files[f].map = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : NULL;
    if (!files[f].map) { fail(path); }
}
static void read_at(int f, int reader, int direct, char * to, long n, int64_t off) {
    OVERLAPPED at = {0};
    DWORD got = 0;
    at.Offset = (DWORD) off;
    at.OffsetHigh = (DWORD) (off >> 32);
    if (!ReadFile(handles[f][reader][direct], to, (DWORD) n, &got, &at) || got != (DWORD) n) { fail("ReadFile"); }
}
static void read_overlapped(int f, int reader, char * to, long n, int64_t off) {
    OVERLAPPED at = {0};
    DWORD got = 0;
    if (!events[reader]) { events[reader] = CreateEventA(NULL, TRUE, FALSE, NULL); }
    at.Offset = (DWORD) off;
    at.OffsetHigh = (DWORD) (off >> 32);
    at.hEvent = events[reader];
    if (!ReadFile(overlapped[f], to, (DWORD) n, NULL, &at) && GetLastError() != ERROR_IO_PENDING) { fail("ReadFile"); }
    if (!GetOverlappedResult(overlapped[f], &at, &got, TRUE) || got != (DWORD) n) { fail("GetOverlappedResult"); }
}
static void ask(int f, int64_t off, long n) {
    WIN32_MEMORY_RANGE_ENTRY range = { files[f].map + off, (SIZE_T) n };
    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
}
static char * memory(size_t n) { return VirtualAlloc(NULL, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE); }
typedef HANDLE thread_t;
static void work(int reader);
static DWORD WINAPI start(LPVOID reader) { work((int) (intptr_t) reader); return 0; }
static void thread_start(thread_t * t, int reader) { *t = CreateThread(NULL, 0, start, (LPVOID) (intptr_t) reader, 0, NULL); if (!*t) { fail("CreateThread"); } }
static void thread_end(thread_t t) { WaitForSingleObject(t, INFINITE); CloseHandle(t); }
#else
static int handles[MOST_FILES][MOST_READERS][2];
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec; }
static void rest(void) { sched_yield(); }
static double system_seconds(void) { struct rusage r; getrusage(RUSAGE_SELF, &r); return (double) r.ru_stime.tv_sec + 1e-6 * (double) r.ru_stime.tv_usec; }
static int64_t from_drive(void) {
#if defined(__APPLE__)
    struct rusage_info_v4 r;
    return proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &r) == 0 ? (int64_t) r.ri_diskio_bytesread : -1;
#else
    char line[256];
    long long v = -1;
    FILE * f = fopen("/proc/self/io", "r");
    while (f && fgets(line, sizeof line, f)) { sscanf(line, "read_bytes: %lld", &v); }
    if (f) { fclose(f); }
    return v;
#endif
}
static void open_file(int f, const char * path) {
    struct stat st;
    for (int r = 0; r < MOST_READERS; r++) {
        handles[f][r][0] = open(path, O_RDONLY);
#if defined(__APPLE__)
        handles[f][r][1] = open(path, O_RDONLY);
        if (handles[f][r][1] >= 0 && fcntl(handles[f][r][1], F_NOCACHE, 1) == -1) { fail("F_NOCACHE"); }
        if (handles[f][r][1] >= 0 && fcntl(handles[f][r][1], F_RDAHEAD, 0) == -1) { fail("F_RDAHEAD"); }
#else
        handles[f][r][1] = open(path, O_RDONLY | O_DIRECT);
#endif
        if (handles[f][r][0] < 0 || handles[f][r][1] < 0) { fail(path); }
    }
    if (fstat(handles[f][0][0], &st)) { fail(path); }
    files[f].size = st.st_size;
    files[f].map = mmap(NULL, (size_t) st.st_size, PROT_READ, MAP_SHARED, handles[f][0][0], 0);
    if (files[f].map == MAP_FAILED) { fail(path); }
}
static void read_at(int f, int reader, int direct, char * to, long n, int64_t off) {
    for (long got = 0; got < n;) {
        const ssize_t k = pread(handles[f][reader][direct], to + got, (size_t) (n - got), off + got);
        if (k <= 0) { fail("pread"); }
        got += k;
    }
}
static void read_overlapped(int f, int reader, char * to, long n, int64_t off) { (void) reader; read_at(f, 0, 1, to, n, off); }
static void ask(int f, int64_t off, long n) {
#if defined(__APPLE__)
    struct radvisory r = { off, (int) n };
    fcntl(handles[f][0][0], F_RDADVISE, &r);
#endif
    madvise(files[f].map + off, (size_t) n, MADV_WILLNEED);
}
static char * memory(size_t n) {
    char * p = mmap(NULL, n + (2 << 20), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) { return NULL; }
    p = (char *) (((uintptr_t) p + (2 << 20) - 1) & ~(uintptr_t) ((2 << 20) - 1));
#if defined(MADV_HUGEPAGE)
    madvise(p, n, MADV_HUGEPAGE);
#endif
    return p;
}
typedef pthread_t thread_t;
static void work(int reader);
static void * start(void * reader) { work((int) (intptr_t) reader); return NULL; }
static void thread_start(thread_t * t, int reader) { if (pthread_create(t, NULL, start, (void *) (intptr_t) reader)) { fail("pthread_create"); } }
static void thread_end(thread_t t) { pthread_join(t, NULL); }
#endif

// ------------------------------------------------------------------------------------------------------ the readers
static void barrier(void) {
    const int p = atomic_load(&passed);
    if (atomic_fetch_add(&arrived, 1) == readers - 1) {
        atomic_store(&arrived, 0);
        atomic_fetch_add(&passed, 1);
        return;
    }
    for (long i = 0; atomic_load(&passed) == p; i++) {
        if (i > 200) { rest(); }
    }
}

// what a product does with the bytes: every cache line once
static long use(const char * p, long n) {
    long s = 0;
    for (long i = 0; i < n; i += 64) { s += *(const volatile char *) (p + i); }
    return s;
}

static uint64_t draw(uint64_t * x) { *x ^= *x << 13; *x ^= *x >> 7; *x ^= *x << 17; return *x; }

static void choose(uint64_t * x, int * file, int64_t * off) {
    int64_t all = 0;
    for (int f = 0; f < n_files; f++) { all += files[f].pieces; }
    int64_t p = (int64_t) (draw(x) % (uint64_t) all);
    int f = 0;
    while (p >= files[f].pieces) { p -= files[f++].pieces; }
    *file = f;
    *off = p * piece;
}

static void work(int reader) {
    uint64_t x = 88172645463325252ull + 7919 * (uint64_t) (reader + 1) + (uint64_t) mode;
    draw(&x);
    if (mode == 'q') {
        char * to = buffers + reader * piece;
        while (now() - t_start < seconds) {
            int f;
            int64_t off;
            choose(&x, &f, &off);
            for (long o = 0; o < piece; o += chunk) { read_at(f, reader, 1, to + o, o + chunk > piece ? piece - o : chunk, off + o); }
            atomic_fetch_add(&done_pieces, 1);
        }
        return;
    }
    const long chunks = (piece + chunk - 1) / chunk;
    for (;;) {
        if (reader == 0) {
            for (int k = 0; k < ROUND; k++) { choose(&x, &pick[k].file, &pick[k].off); }
            atomic_store(&next_chunk, 0);
            atomic_store(&quit, now() - t_start >= seconds);
        }
        barrier();
        if (atomic_load(&quit)) { return; }
        if (mode != 'm') {
            for (long c; (c = atomic_fetch_add(&next_chunk, 1)) < ROUND * chunks;) {
                const int k = (int) (c / chunks), f = pick[k].file;
                const long o = c % chunks * chunk, n = o + chunk > piece ? piece - o : chunk;
                if (mode == 'a') {
                    ask(f, pick[k].off + o, n);
                } else if (mode == 'o') {
                    read_overlapped(f, reader, buffers + k * piece + o, n, pick[k].off + o);
                } else {
                    read_at(f, mode == 's' ? 0 : reader, mode != 'c', buffers + k * piece + o, n, pick[k].off + o);
                }
            }
            barrier();
        }
        long s = 0;
        const long lo = piece / PAGES * reader / readers * PAGES, hi = piece / PAGES * (reader + 1) / readers * PAGES;
        for (int k = 0; k < ROUND; k++) { s += use((mode == 'm' || mode == 'a' ? files[pick[k].file].map + pick[k].off : buffers + k * piece) + lo, hi - lo); }
        atomic_fetch_add(&checksum, s);
        barrier();
        if (reader == 0) { atomic_fetch_add(&done_pieces, ROUND); }
    }
}

int main(int argc, char ** argv) {
    const char * modes = "mad", * counts = "1,2,4,8,16";
    int i = 1;
    for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
        switch (argv[i][1]) {
            case 't': seconds = atof(argv[i + 1]); break;
            case 'p': piece = atol(argv[i + 1]) * 1024; break;
            case 'c': chunk = atol(argv[i + 1]) * 1024; break;
            case 'r': counts = argv[i + 1]; break;
            case 'm': modes = argv[i + 1]; break;
            default: fprintf(stderr, "unknown option %s\n", argv[i]); return 2;
        }
    }
    if (i >= argc || piece < PAGES || piece % PAGES || chunk < PAGES || chunk % PAGES || seconds <= 0) {
        fprintf(stderr, "usage: %s [-t seconds] [-p piece KiB] [-c chunk KiB] [-r readers,...] [-m modes of m a c d s o q] FILE...\n(piece and chunk: multiples of 64)\n", argv[0]);
        return 2;
    }
    int64_t bytes = 0;
    for (; i < argc && n_files < MOST_FILES; i++) {
        open_file(n_files, argv[i]);
        files[n_files].pieces = files[n_files].size / piece;
        bytes += files[n_files].size;
        if (!files[n_files].pieces) { fprintf(stderr, "%s is smaller than a piece\n", argv[i]); return 2; }
        n_files++;
    }
    const size_t room = (size_t) piece * (MOST_READERS > ROUND ? MOST_READERS : ROUND);
    buffers = memory(room);
    if (!buffers) { fail("memory"); }
    memset(buffers, 1, room);
    printf("%d files, %.1f GB; pieces of %ld KiB in chunks of %ld KiB, rounds of %d pieces\n", n_files, 1e-9 * (double) bytes, piece / 1024, chunk / 1024, ROUND);
    for (const char * c = counts; *c;) {
        readers = atoi(c);
        while (*c && *c != ',') { c++; }
        if (*c) { c++; }
        if (readers < 1 || readers > MOST_READERS) { fprintf(stderr, "1 to %d readers\n", MOST_READERS); return 2; }
        for (const char * m = modes; *m; m++) {
            if (!strchr("macdsoq", *m)) { fprintf(stderr, "no mode %c\n", *m); return 2; }
            mode = *m;
            atomic_store(&done_pieces, 0);
            atomic_store(&arrived, 0);
            atomic_store(&quit, 0);
            const int64_t d0 = from_drive();
            const double s0 = system_seconds();
            t_start = now();
            thread_t threads[MOST_READERS];
            for (int r = 1; r < readers; r++) { thread_start(&threads[r], r); }
            work(0);
            for (int r = 1; r < readers; r++) { thread_end(threads[r]); }
            const double t = now() - t_start, got = 1e-9 * (double) atomic_load(&done_pieces) * (double) piece;
            const int64_t d1 = from_drive();
            printf("mode %c, %2d readers: %6.2f GB/s", mode, readers, got / t);
            if (d0 >= 0 && d1 >= d0) { printf(", from the drive %6.2f GB/s", 1e-9 * (double) (d1 - d0) / t); }
            printf(", the system's own work %.1f cores\n", (system_seconds() - s0) / t);
            fflush(stdout);
        }
    }
    return 0;
}
