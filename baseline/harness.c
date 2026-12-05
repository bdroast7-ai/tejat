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
extern MS void matvec_q8_0_avx2(float *out, const void *w_q8_0, const float *x,
                                uint64_t n_blocks, uint64_t r_start, uint64_t r_end);
extern MS void dequant_q8_0_row_avx2(float *dst, const void *w_q8_0, uint64_t n_blocks, uint64_t row);
extern MS void vec_add_f32_avx2(float *dst, const float *src, uint64_t count);
extern MS void rmsnorm_f32_avx2(float *out, const float *x, const float *w, uint64_t dim, uint32_t eps_bits);
extern MS void rope_init_tables_avx2(float *cos_table, float *sin_table, uint64_t max_pos, uint64_t rope_dim, uint32_t base_bits);
extern MS void rope_f32_avx2(float *q, float *k, const float *cos_row, const float *sin_row,
                             uint64_t n_heads, uint64_t n_kv_heads, uint64_t head_dim, uint64_t rope_dim);
extern MS void attn_head_f32_avx2(float *att_out_head, const float *q_head,
                                  const float *k_cache_layer, const float *v_cache_layer,
                                  float *scores, uint64_t pos, uint64_t kv_stride_floats,
                                  uint64_t head_dim, uint32_t scale_bits);
extern MS void swiglu_mul_f32_avx2(float *gate, const float *up, uint64_t count);
extern MS uint32_t argmax_f32_avx2(const float *logits, uint64_t count);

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
static void do_inspect(void) {
    printf("is_llama=%u tensors=%u data_offset=%llu\n",
           g_model.is_llama_gguf, g_model.tensor_count, (unsigned long long)g_model.data_offset);
    if (!g_model.is_llama_gguf) return;
    printf("layers=%u embd=%u ff=%u heads=%u kv_heads=%u ctx=%u vocab=%u rope_dim=%u\n",
           g_model.n_layers, g_model.n_embd, g_model.n_ff, g_model.n_heads,
           g_model.n_kv_heads, g_model.n_ctx, g_model.vocab_size, g_model.rope_dim);
    printf("bos=%u eos=%u unk=%u tok_array=%s tok_scores=%s\n",
           g_model.bos_id, g_model.eos_id, g_model.unk_id,
           g_model.tok_array_data ? "ok" : "null", g_model.tok_scores ? "ok" : "null");
    printf("token_embd=(%llu,%llu) type=%u | blk.0.attn_q=(%llu,%llu) type=%u | blk.5.ffn_down=(%llu,%llu) type=%u\n",
           (unsigned long long)g_model.token_embd.dims[0], (unsigned long long)g_model.token_embd.dims[1], g_model.token_embd.type,
           (unsigned long long)g_model.layers[0].attn_q.dims[0], (unsigned long long)g_model.layers[0].attn_q.dims[1], g_model.layers[0].attn_q.type,
           (unsigned long long)g_model.layers[5].ffn_down.dims[0], (unsigned long long)g_model.layers[5].ffn_down.dims[1], g_model.layers[5].ffn_down.type);
}

static void do_q8test(void) {
    if (!g_model.is_llama_gguf) die("q8test requires a Llama GGUF model");
    uint32_t embd = g_model.n_embd;
    uint32_t ff = g_model.n_ff;
    float *x = aligned_alloc(32, embd * sizeof(float));
    float *h = aligned_alloc(32, ff * sizeof(float));
    float *out_avx = aligned_alloc(32, embd * sizeof(float));
    float *row_tmp = aligned_alloc(32, ff * sizeof(float));

    dequant_row_q8_0(x, g_model.token_embd.data, embd / 32, 1);

    /* Test 1: blk.0.attn_q.weight (288 x 288) */
    uint64_t t0 = read_cpu_cycles();
    matvec_q8_0_avx2(out_avx, g_model.layers[0].attn_q.data, x, embd / 32, 0, embd / 2);
    matvec_q8_0_avx2(out_avx, g_model.layers[0].attn_q.data, x, embd / 32, embd / 2, embd);
    uint64_t t1 = read_cpu_cycles();

    double max_abs_q = 0.0, max_rel_q = 0.0;
    for (uint32_t r = 0; r < embd; r++) {
        dequant_row_q8_0(row_tmp, g_model.layers[0].attn_q.data, embd / 32, r);
        double ref = 0.0;
        for (uint32_t c = 0; c < embd; c++) ref += (double)row_tmp[c] * (double)x[c];
        double err = ref - (double)out_avx[r];
        if (err < 0) err = -err;
        double denom = ref < 0 ? -ref : ref;
        if (denom < 1e-7) denom = 1e-7;
        if (err > max_abs_q) max_abs_q = err;
        if (err / denom > max_rel_q) max_rel_q = err / denom;
    }

    /* Test 2: blk.0.ffn_down.weight (768 -> 288) */
    for (uint32_t i = 0; i < ff; i++) h[i] = ((float)((int)(i % 17) - 8)) * 0.05f;
    uint64_t t2 = read_cpu_cycles();
    matvec_q8_0_avx2(out_avx, g_model.layers[0].ffn_down.data, h, ff / 32, 0, embd);
    uint64_t t3 = read_cpu_cycles();

    double max_abs_d = 0.0, max_rel_d = 0.0;
    for (uint32_t r = 0; r < embd; r++) {
        dequant_row_q8_0(row_tmp, g_model.layers[0].ffn_down.data, ff / 32, r);
        double ref = 0.0;
        for (uint32_t c = 0; c < ff; c++) ref += (double)row_tmp[c] * (double)h[c];
        double err = ref - (double)out_avx[r];
        if (err < 0) err = -err;
        double denom = ref < 0 ? -ref : ref;
        if (denom < 1e-7) denom = 1e-7;
        if (err > max_abs_d) max_abs_d = err;
        if (err / denom > max_rel_d) max_rel_d = err / denom;
    }

    printf("Q8_0 attn_q (288x288): max_abs=%.3e max_rel=%.3e cycles=%llu\n",
           max_abs_q, max_rel_q, (unsigned long long)(t1 - t0));
    printf("Q8_0 ffn_down (288x768): max_abs=%.3e max_rel=%.3e cycles=%llu\n",
           max_abs_d, max_rel_d, (unsigned long long)(t3 - t2));
    printf("out_avx[0..3] = [%.6f, %.6f, %.6f, %.6f]\n",
           out_avx[0], out_avx[1], out_avx[2], out_avx[3]);
}

static void do_llama(const char *prompt, int gen_tokens) {
    if (!g_model.is_llama_gguf) die("llama mode requires a Llama GGUF model");
    init_llama_runtime();
    uint32_t ptoks[128];
    uint32_t np = llama_tokenize(prompt, ptoks, 128);
    printf("prompt=%s | tokens(%u):", prompt, np);
    for (uint32_t i = 0; i < np; i++) printf(" %u", ptoks[i]);
    printf("\n");

    char out[512];
    run_inference_llama(prompt, out, sizeof(out), (uint32_t)gen_tokens);
    uint64_t mn, p50, p99;
    compute_stats(&mn, &p50, &p99);
    printf("GEN|%s\n", out);
    printf("CYCLES|avg=%llu min=%llu p50=%llu p99=%llu\n",
           (unsigned long long)g_last_cycles_per_token,
           (unsigned long long)mn,
           (unsigned long long)p50,
           (unsigned long long)p99);
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[1], "q8test") == 0) {
        uint64_t nb = 0;
        const uint8_t *b = load_file(argv[2], &nb);
        g_model_bytes = nb;
        if (!parse_gguf(b)) die("parse_gguf failed");
        do_q8test();
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "inspect") == 0) {
        uint64_t nb = 0;
        const uint8_t *b = load_file(argv[2], &nb);
        g_model_bytes = nb;
        if (!parse_gguf(b)) die("parse_gguf failed");
        do_inspect();
        return 0;
    }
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
    if (!g_model.is_llama_gguf && ((uintptr_t)g_model.tok_emb & 31) != 0) die("tok_emb not 32-byte aligned");
    start_cores(ncores);
    if (strcmp(mode, "check") == 0) do_check();
    else if (strcmp(mode, "llama") == 0) {
        const char *pr = argc > 5 ? argv[5] : "Once upon a time";
        int gt = argc > 6 ? atoi(argv[6]) : 16;
        do_llama(pr, gt);
    }
    else if (strcmp(mode, "bench") == 0) {
        if (argc < 8) die("bench needs CALLS RUNS GAP_MS");
        do_bench(ncores, atoi(argv[5]), atoi(argv[6]), atoi(argv[7]), argc > 8 ? argv[8] : 0);
    } else die("unknown mode");
    fflush(stdout);
    _exit(0);
}
