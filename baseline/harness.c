#define _GNU_SOURCE
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#include <time.h>

#define MS __attribute__((ms_abi))
extern MS int32_t dot_product_quant_avx2(const int16_t *a, const int16_t *b, uint64_t count);
extern MS void matvec_rows_avx2(int16_t *out, const int16_t *w, const int16_t *x, uint64_t r_start, uint64_t r_end);
extern MS void vec_copy_256_avx2(int16_t *dst, const int16_t *src);

static inline uint64_t read_cpu_cycles(void) {
    uint32_t lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((uint64_t)hi << 32) | lo;
}

#include "engine.inc"

static int g_cpus[8];
static volatile int g_started = 0;
static volatile int g_wcpu[8];

static void die(const char *m) { fprintf(stderr, "FATAL: %s\n", m); fflush(stderr); _exit(2); }

static int pin_to(int cpu) {
    cpu_set_t s;
    CPU_ZERO(&s);
    CPU_SET(cpu, &s);
    return pthread_setaffinity_np(pthread_self(), sizeof s, &s);
}
static int parse_cpus(const char *s) {
    int n = 0;
    while (*s && n < 8) {
        g_cpus[n++] = atoi(s);
        while (*s && *s != ',') s++;
        if (*s == ',') s++;
    }
    return n;
}
static void *worker_thread(void *p) {
    int id = (int)(uintptr_t)p;
    if (pin_to(g_cpus[id]) != 0) g_wcpu[id] = -1;
    else g_wcpu[id] = sched_getcpu();
    __sync_fetch_and_add(&g_started, 1);
    ap_worker_entry((uint64_t)id);
    return 0;
}
static void start_cores(int n) {
    if (pin_to(g_cpus[0]) != 0) die("pin main failed");
    for (int id = 1; id < n; id++) {
        pthread_t t;
        if (pthread_create(&t, 0, worker_thread, (void *)(uintptr_t)id) != 0) die("pthread_create failed");
    }
    while (g_started < n - 1) sched_yield();
    g_online_cores = (uint32_t)n;
    printf("# main wants cpu %d got %d\n", g_cpus[0], sched_getcpu());
    for (int id = 1; id < n; id++) {
        printf("# worker %d wants cpu %d got %d\n", id, g_cpus[id], g_wcpu[id]);
        if (g_wcpu[id] < 0) die("pin worker failed");
    }
}
static const uint8_t *load_file(const char *path, uint64_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open model file");
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    rewind(f);
    size_t cap = (((size_t)sz + 4095) / 4096) * 4096 + 4096;
    void *buf = aligned_alloc(4096, cap);
    if (!buf) die("alloc failed");
    memset(buf, 0, cap);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) die("short read");
    fclose(f);
    *n = (uint64_t)sz;
    return (const uint8_t *)buf;
}
static uint64_t fnv(uint64_t h, const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    while (n--) { h ^= *b++; h *= 1099511628211ULL; }
    return h;
}
static void do_check(void) {
    const char *prompt = "Every token";
    uint32_t tok = tokenize_prompt_gguf(prompt);
    printf("start_tok %u\n", tok);
    for (uint32_t pos = 0; pos < GEN_TOKENS; pos++) {
        uint32_t nt = transformer_step(tok, pos);
        uint64_t h = 14695981039346656037ULL;
        h = fnv(h, g_logits, sizeof g_logits);
        h = fnv(h, g_x, sizeof g_x);
        printf("step %u in %u out %u hash %016llx\n", pos, tok, nt, (unsigned long long)h);
        tok = nt;
    }
    char out[256];
    run_inference(prompt, out, sizeof out);
    printf("TEXT|%s\n", out);
}
static int g_gap_spin = 0;
static void gap_wait(int ms) {
    if (ms <= 0) return;
    if (!g_gap_spin) { usleep((useconds_t)ms * 1000); return; }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    do {
        __asm__ volatile("pause");
        clock_gettime(CLOCK_MONOTONIC, &b);
    } while ((long long)(b.tv_sec - a.tv_sec) * 1000000000LL + (b.tv_nsec - a.tv_nsec) < (long long)ms * 1000000LL);
}
static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : (x > y);
}
static uint64_t median_sorted(const uint64_t *s, size_t n) {
    if (n & 1) return s[n / 2];
    return (s[n / 2 - 1] + s[n / 2]) / 2;
}
static void do_bench(int ncores, int calls, int runs, int gap_ms, const char *csv) {
    const char *prompt = "Every token";
    char out[256];
    for (int i = 0; i < 3; i++) run_inference(prompt, out, sizeof out);
    size_t nall = (size_t)calls * (size_t)runs;
    uint64_t *all = malloc(nall * 8), *fl = malloc((size_t)calls * 8);
    uint64_t *sa = malloc(nall * 8), *sf = malloc((size_t)calls * 8);
    if (!all || !fl || !sa || !sf) die("alloc");
    for (int c = 0; c < calls; c++) {
        uint64_t f = ~0ULL;
        for (int r = 0; r < runs; r++) {
            run_inference(prompt, out, sizeof out);
            uint64_t v = g_last_cycles_per_token;
            all[(size_t)c * runs + r] = v;
            if (v < f) f = v;
        }
        fl[c] = f;
        gap_wait(gap_ms);
    }
    memcpy(sa, all, nall * 8); memcpy(sf, fl, (size_t)calls * 8);
    qsort(sa, nall, 8, cmp_u64); qsort(sf, (size_t)calls, 8, cmp_u64);
    uint64_t over = 0, lt60 = 0;
    for (size_t i = 0; i < nall; i++) if (all[i] > 200000) over++;
    for (int c = 0; c < calls; c++) if (fl[c] < 60000) lt60++;
    printf("per-call floor (K):");
    for (int c = 0; c < calls; c++) printf(" %llu", (unsigned long long)(fl[c] / 1000));
    printf("\n");
    printf("calls %d err 0 | floor min %llu med %llu | calls floor<60K: %llu | all-run med %llu p90 %llu | runs>200K: %llu/%zu\n",
           calls, (unsigned long long)sf[0], (unsigned long long)median_sorted(sf, (size_t)calls),
           (unsigned long long)lt60, (unsigned long long)median_sorted(sa, nall),
           (unsigned long long)sa[(size_t)(nall * 0.9)], (unsigned long long)over, nall);
    uint64_t total = 4ULL * g_job_seq, wsum = 0;
    for (int k = 1; k < ncores; k++) wsum += g_pc[k].chunks;
    printf("chunk share %% (core0 est, then workers):");
    printf(" %llu", (unsigned long long)(100 * (total - wsum) / (total ? total : 1)));
    for (int k = 1; k < ncores; k++) printf(" %llu", (unsigned long long)(100 * g_pc[k].chunks / (total ? total : 1)));
    printf("\n");
    if (csv) {
        FILE *f = fopen(csv, "w");
        if (f) { for (size_t i = 0; i < nall; i++) fprintf(f, "%llu\n", (unsigned long long)all[i]); fclose(f); }
    }
}
int main(int argc, char **argv) {
    if (argc < 5) die("usage: baseline MODE MODEL NCORES CPULIST [CALLS RUNS GAP_MS CSV]");
    const char *mode = argv[1];
    { const char *gm = getenv("BASELINE_GAP"); if (gm && strcmp(gm, "spin") == 0) g_gap_spin = 1;
      printf("# gap mode %s\n", g_gap_spin ? "spin" : "sleep"); }
    int ncores = atoi(argv[3]);
    int ncpu = parse_cpus(argv[4]);
    if (ncores < 1 || ncores > 8 || ncpu < ncores) die("bad NCORES / CPULIST");
    uint64_t nbytes = 0;
    const uint8_t *base = load_file(argv[2], &nbytes);
    g_model_bytes = nbytes;
    if (!parse_gguf(base)) die("parse_gguf failed");
    printf("# model bytes %llu, tok_emb align %llu\n", (unsigned long long)nbytes,
           (unsigned long long)((uintptr_t)g_model.tok_emb & 31));
    if (((uintptr_t)g_model.tok_emb & 31) != 0) die("tok_emb not 32-byte aligned");
    start_cores(ncores);
    if (strcmp(mode, "check") == 0) do_check();
    else if (strcmp(mode, "bench") == 0) {
        if (argc < 8) die("bench needs CALLS RUNS GAP_MS");
        do_bench(ncores, atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), argc > 8 ? argv[8] : 0);
    } else die("unknown mode");
    fflush(stdout);
    _exit(0);
}
