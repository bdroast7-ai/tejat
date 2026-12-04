typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef unsigned long long uint64_t;
typedef signed short       int16_t;
typedef signed int         int32_t;
typedef signed long long   int64_t;

typedef uint64_t EFI_STATUS;
typedef void*    EFI_HANDLE;

typedef struct {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t  Data4[8];
} EFI_GUID;

typedef struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL {
    void *Reset;
    EFI_STATUS (*OutputString)(struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This, uint16_t *String);
    void *TestString;
    void *QueryMode;
    void *SetMode;
    void *SetAttribute;
    EFI_STATUS (*ClearScreen)(struct _EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *This);
} EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL;

typedef struct _EFI_FILE_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (*Open)(struct _EFI_FILE_PROTOCOL *This, struct _EFI_FILE_PROTOCOL **NewHandle, uint16_t *FileName, uint64_t OpenMode, uint64_t Attributes);
    EFI_STATUS (*Close)(struct _EFI_FILE_PROTOCOL *This);
    void *Delete;
    EFI_STATUS (*Read)(struct _EFI_FILE_PROTOCOL *This, uint64_t *BufferSize, void *Buffer);
    void *Write;
} EFI_FILE_PROTOCOL;

typedef struct _EFI_SIMPLE_FILE_SYSTEM_PROTOCOL {
    uint64_t Revision;
    EFI_STATUS (*OpenVolume)(struct _EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *This, EFI_FILE_PROTOCOL **Root);
} EFI_SIMPLE_FILE_SYSTEM_PROTOCOL;

typedef struct {
    uint8_t  Hdr[24];
    void    *RaiseTPL;
    void    *RestoreTPL;
    EFI_STATUS (*AllocatePages)(int Type, int MemoryType, uint64_t Pages, uint64_t *Memory);
    void    *FreePages;
    void    *GetMemoryMap;
    void    *AllocatePool;
    void    *FreePool;
    void    *Fns[30];
    EFI_STATUS (*LocateProtocol)(EFI_GUID *Protocol, void *Registration, void **Interface);
} EFI_BOOT_SERVICES;

typedef struct {
    uint8_t                          Hdr[24];
    uint16_t                        *FirmwareVendor;
    uint32_t                         FirmwareRevision;
    uint32_t                         Padding;
    EFI_HANDLE                       ConsoleInHandle;
    void                            *ConIn;
    EFI_HANDLE                       ConsoleOutHandle;
    EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *ConOut;
    EFI_HANDLE                       StandardErrorHandle;
    void                            *StdErr;
    void                            *RuntimeServices;
    EFI_BOOT_SERVICES               *BootServices;
} EFI_SYSTEM_TABLE;

extern void init_cpu_avx2(void);
extern void enable_1gb_hugepages_cr3(void);
extern uint64_t read_cpu_cycles(void);
extern uint32_t boot_smp_cores(void);
extern int32_t dot_product_quant_avx2(const int16_t *a, const int16_t *b, uint64_t count);
extern void matvec_rows_avx2(int16_t *out, const int16_t *w, const int16_t *x, uint64_t r_start, uint64_t r_end);
extern void vec_copy_256_avx2(int16_t *dst, const int16_t *src);

/* 1 = print [HTTP] rx/tx lines on the UEFI console (slow, per-char). 0 = silent hot path. */
#define HTTP_VERBOSE 1

static inline void outb(uint16_t port, uint8_t val) {
    __asm__ volatile("outb %0, %1" : : "a"(val), "Nd"(port));
}
static inline uint8_t inb(uint16_t port) {
    uint8_t ret;
    __asm__ volatile("inb %1, %0" : "=a"(ret) : "Nd"(port));
    return ret;
}

#define COM1 0x3F8
#define API_COM 0x3E8

static void uart_init(uint16_t port) {
    outb(port + 1, 0x00);
    outb(port + 3, 0x80);
    outb(port + 0, 0x01);
    outb(port + 1, 0x00);
    outb(port + 3, 0x03);
    outb(port + 2, 0xC7);
    outb(port + 4, 0x0B);
}

static void uart_putc(uint16_t port, char c) {
    while ((inb(port + 5) & 0x20) == 0) {
        __asm__ volatile("pause");
    }
    outb(port, (uint8_t)c);
}

static void uart_puts(uint16_t port, const char *s) {
    while (*s) uart_putc(port, *s++);
}

static EFI_SIMPLE_TEXT_OUTPUT_PROTOCOL *g_con_out = 0;

static void print(const char *s) {
    uart_puts(COM1, s);
    if (g_con_out) {
        uint16_t buf[2];
        buf[1] = 0;
        while (*s) {
            if (*s == '\n') {
                buf[0] = '\r';
                g_con_out->OutputString(g_con_out, buf);
            }
            buf[0] = (uint16_t)(uint8_t)*s++;
            g_con_out->OutputString(g_con_out, buf);
        }
    }
}

static void print_u64(uint64_t val) {
    char buf[24];
    int i = 22;
    buf[23] = 0;
    if (val == 0) {
        print("0");
        return;
    }
    while (val > 0 && i >= 0) {
        buf[i--] = '0' + (val % 10);
        val /= 10;
    }
    print(&buf[i + 1]);
}

#define DIM        256
#define N_HEADS    4
#define HEAD_DIM   64
#define FFN_DIM    256
#define VOCAB_SIZE 64
#define MAX_SEQ    16
#define GEN_TOKENS 12

typedef struct {
    const int16_t *tok_emb;
    const int16_t *rms_att_w;
    const int16_t *rms_ffn_w;
    const int16_t *rope_cos;
    const int16_t *rope_sin;
    const int16_t *wq;
    const int16_t *wk;
    const int16_t *wv;
    const int16_t *wo;
    const int16_t *w1;
    const int16_t *w2;
    const int16_t *w_cls;
    const char    *tok_str;
    uint32_t tensor_count;
    uint64_t data_offset;
} GGUFModel;

static GGUFModel g_model;
static const char *g_storage_source = "FAT32: \\\\MODEL.GGUF";
static uint64_t g_model_bytes = 0;

static int str_eq(const char *a, const char *b, uint64_t len) {
    for (uint64_t i = 0; i < len; i++) {
        if (a[i] != b[i] || b[i] == 0) return 0;
    }
    return b[len] == 0;
}

static const uint8_t* load_gguf_from_fat32(EFI_SYSTEM_TABLE *SystemTable, uint64_t *out_bytes) {
    if (!SystemTable || !SystemTable->BootServices) return 0;

    EFI_GUID fs_guid = { 0x964e5b22, 0x6459, 0x11d2, { 0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b } };
    EFI_SIMPLE_FILE_SYSTEM_PROTOCOL *fs = 0;
    EFI_STATUS st = SystemTable->BootServices->LocateProtocol(&fs_guid, 0, (void**)&fs);
    if (st != 0 || !fs) return 0;

    EFI_FILE_PROTOCOL *root = 0;
    st = fs->OpenVolume(fs, &root);
    if (st != 0 || !root) return 0;

    uint16_t filename[] = { 'M','O','D','E','L','.','G','G','U','F', 0 };
    EFI_FILE_PROTOCOL *file = 0;
    st = root->Open(root, &file, filename, 1, 0);
    if (st != 0 || !file) {
        root->Close(root);
        return 0;
    }

    uint64_t phys_addr = 0;
    st = SystemTable->BootServices->AllocatePages(0, 2, 256, &phys_addr);
    if (st != 0 || phys_addr == 0) {
        file->Close(file);
        root->Close(root);
        return 0;
    }

    uint64_t read_size = 256 * 4096;
    st = file->Read(file, &read_size, (void*)phys_addr);
    file->Close(file);
    root->Close(root);

    if (st != 0 || read_size < 64) return 0;
    *out_bytes = read_size;
    return (const uint8_t*)phys_addr;
}

static int parse_gguf(const uint8_t *base) {
    if (!base) return 0;
    if (base[0] != 'G' || base[1] != 'G' || base[2] != 'U' || base[3] != 'F') return 0;
    uint32_t version = *(const uint32_t*)(base + 4);
    if (version != 3) return 0;

    uint64_t n_tensors = *(const uint64_t*)(base + 8);
    uint64_t n_kv      = *(const uint64_t*)(base + 16);
    if (n_tensors < 12) return 0;
    g_model.tensor_count = (uint32_t)n_tensors;

    const uint8_t *p = base + 24;
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t klen = *(const uint64_t*)p; p += 8 + klen;
        uint32_t vtype = *(const uint32_t*)p; p += 4;
        if (vtype == 4) p += 4;
        else if (vtype == 8) {
            uint64_t slen = *(const uint64_t*)p; p += 8 + slen;
        } else {
            return 0;
        }
    }

    typedef struct {
        const char *name;
        uint64_t    nlen;
        uint64_t    offset;
    } TEntry;
    TEntry entries[16];

    for (uint64_t i = 0; i < n_tensors && i < 16; i++) {
        uint64_t nlen = *(const uint64_t*)p; p += 8;
        const char *name = (const char*)p; p += nlen;
        uint32_t ndims = *(const uint32_t*)p; p += 4;
        p += ndims * 8;
        p += 4;
        uint64_t offset = *(const uint64_t*)p; p += 8;
        entries[i].name = name;
        entries[i].nlen = nlen;
        entries[i].offset = offset;
    }

    uint64_t hdr_bytes = (uint64_t)(p - base);
    uint64_t data_off  = (hdr_bytes + 31ULL) & ~31ULL;
    g_model.data_offset = data_off;
    const uint8_t *data_base = base + data_off;

    for (uint64_t i = 0; i < n_tensors && i < 16; i++) {
        const int16_t *ptr = (const int16_t*)(data_base + entries[i].offset);
        if      (str_eq(entries[i].name, "tok_emb",   entries[i].nlen)) g_model.tok_emb   = ptr;
        else if (str_eq(entries[i].name, "rms_att_w", entries[i].nlen)) g_model.rms_att_w = ptr;
        else if (str_eq(entries[i].name, "rms_ffn_w", entries[i].nlen)) g_model.rms_ffn_w = ptr;
        else if (str_eq(entries[i].name, "rope_cos",  entries[i].nlen)) g_model.rope_cos  = ptr;
        else if (str_eq(entries[i].name, "rope_sin",  entries[i].nlen)) g_model.rope_sin  = ptr;
        else if (str_eq(entries[i].name, "wq",        entries[i].nlen)) g_model.wq        = ptr;
        else if (str_eq(entries[i].name, "wk",        entries[i].nlen)) g_model.wk        = ptr;
        else if (str_eq(entries[i].name, "wv",        entries[i].nlen)) g_model.wv        = ptr;
        else if (str_eq(entries[i].name, "wo",        entries[i].nlen)) g_model.wo        = ptr;
        else if (str_eq(entries[i].name, "w1",        entries[i].nlen)) g_model.w1        = ptr;
        else if (str_eq(entries[i].name, "w2",        entries[i].nlen)) g_model.w2        = ptr;
        else if (str_eq(entries[i].name, "w_cls",     entries[i].nlen)) g_model.w_cls     = ptr;
        else if (str_eq(entries[i].name, "tok_str",   entries[i].nlen)) g_model.tok_str   = (const char*)ptr;
    }

    if (!g_model.tok_emb || !g_model.wq || !g_model.w_cls || !g_model.tok_str) return 0;
    return 1;
}

static inline const char* gguf_vocab_token(uint32_t id) {
    return g_model.tok_str + ((id & 63) << 4);
}

static int16_t g_x[DIM]      __attribute__((aligned(32)));
static int16_t g_xb[DIM]     __attribute__((aligned(32)));
static int16_t g_q[DIM]      __attribute__((aligned(32)));
static int16_t g_k[DIM]      __attribute__((aligned(32)));
static int16_t g_v[DIM]      __attribute__((aligned(32)));
static int16_t g_att_out[DIM]__attribute__((aligned(32)));
static int16_t g_hb[FFN_DIM] __attribute__((aligned(32)));
static int16_t g_logits[VOCAB_SIZE] __attribute__((aligned(32)));

static int16_t g_k_cache[MAX_SEQ][DIM] __attribute__((aligned(32)));
static int16_t g_v_cache[MAX_SEQ][DIM] __attribute__((aligned(32)));

#define JOB_MATVEC   1
#define JOB_QKV_ROPE 2
#define JOB_ATTN     3
#define JOB_FFN_W1   4
#define JOB_WO_RES   5
#define JOB_W2_RES   6

typedef struct {
    int16_t       *out;
    const int16_t *w;
    const int16_t *x;
    uint32_t       rows;
    uint32_t       type;
    uint32_t       pos;
    volatile uint32_t next_chunk;
    volatile uint32_t done_chunks;
    volatile uint32_t ready;
} SMPJob;

static SMPJob g_job_ring[64] __attribute__((aligned(64)));
static uint32_t g_job_seq = 0;
typedef struct { volatile uint32_t chunks; volatile uint32_t seq; } __attribute__((aligned(64))) PerCore;
static PerCore g_pc[8];
static uint32_t g_online_cores = 1;

static uint32_t isqrt32(uint32_t n) {
    if (n == 0) return 1;
    uint32_t x = n;
    uint32_t y = (x + 1) >> 1;
    while (y < x) {
        x = y;
        y = (x + n / x) >> 1;
    }
    return x > 0 ? x : 1;
}

static void rmsnorm(int16_t *out, const int16_t *x, const int16_t *w) {
    int32_t ss = dot_product_quant_avx2(x, x, DIM);
    uint32_t mean_sq = (uint32_t)(ss >> 8) + 1;
    uint32_t rms = isqrt32(mean_sq);
    int32_t inv_rms = (int32_t)(65536U / rms);
    for (int i = 0; i < DIM; i++) {
        int32_t sc = ((int32_t)x[i] * (int32_t)w[i]) >> 8;
        out[i] = (int16_t)((sc * inv_rms) >> 16);
    }
}

static void execute_job_chunk(SMPJob *job, uint32_t chunk) {
    uint32_t r_start = (chunk * job->rows) >> 2;
    uint32_t r_end   = ((chunk + 1) * job->rows) >> 2;

    if (job->type == JOB_MATVEC) {
        matvec_rows_avx2(job->out, job->w, job->x, r_start, r_end);
    } else if (job->type == JOB_WO_RES) {
        matvec_rows_avx2(g_xb, g_model.wo, g_att_out, r_start, r_end);
        for (uint32_t i = r_start; i < r_end; i++) {
            g_x[i] += g_xb[i];
        }
    } else if (job->type == JOB_W2_RES) {
        matvec_rows_avx2(g_att_out, g_model.w2, g_hb, r_start, r_end);
        for (uint32_t i = r_start; i < r_end; i++) {
            g_x[i] += g_att_out[i];
        }
    } else if (job->type == JOB_QKV_ROPE) {
        matvec_rows_avx2(g_q, g_model.wq, g_xb, r_start, r_end);
        matvec_rows_avx2(g_k, g_model.wk, g_xb, r_start, r_end);
        matvec_rows_avx2(g_v, g_model.wv, g_xb, r_start, r_end);

        uint32_t pos = job->pos;
        for (uint32_t i = r_start; i < r_end; i += 2) {
            uint32_t pair = (i & 63) >> 1;
            int32_t c = g_model.rope_cos[pair];
            int32_t s = g_model.rope_sin[pair];
            int32_t q0 = g_q[i], q1 = g_q[i + 1];
            int32_t k0 = g_k[i], k1 = g_k[i + 1];
            g_q[i]     = (int16_t)((q0 * c - q1 * s) >> 8);
            g_q[i + 1] = (int16_t)((q0 * s + q1 * c) >> 8);
            g_k[i]     = (int16_t)((k0 * c - k1 * s) >> 8);
            g_k[i + 1] = (int16_t)((k0 * s + k1 * c) >> 8);
            g_k_cache[pos][i]     = g_k[i];
            g_k_cache[pos][i + 1] = g_k[i + 1];
            g_v_cache[pos][i]     = g_v[i];
            g_v_cache[pos][i + 1] = g_v[i + 1];
        }
    } else if (job->type == JOB_ATTN) {
        uint32_t h = chunk;
        uint32_t h_off = h * HEAD_DIM;
        uint32_t pos = job->pos;
        int32_t scores[MAX_SEQ];
        int32_t max_s = -1000000;

        for (uint32_t t = 0; t <= pos; t++) {
            int32_t sc = dot_product_quant_avx2(&g_q[h_off], &g_k_cache[t][h_off], HEAD_DIM);
            sc >>= 11;
            scores[t] = sc;
            if (sc > max_s) max_s = sc;
        }

        int32_t sum = 0;
        for (uint32_t t = 0; t <= pos; t++) {
            int32_t d = scores[t] - max_s;
            int32_t w = (d > -256) ? (256 + d) : 1;
            scores[t] = w;
            sum += w;
        }
        if (sum <= 0) sum = 1;
        int32_t inv_sum = (1 << 24) / sum;
        for (uint32_t t = 0; t <= pos; t++) {
            scores[t] = (scores[t] * inv_sum) >> 16;
        }

        for (uint32_t d = 0; d < HEAD_DIM; d++) {
            int32_t acc = 0;
            for (uint32_t t = 0; t <= pos; t++) {
                acc += scores[t] * (int32_t)g_v_cache[t][h_off + d];
            }
            g_att_out[h_off + d] = (int16_t)(acc >> 8);
        }
    } else if (job->type == JOB_FFN_W1) {
        matvec_rows_avx2(g_hb, g_model.w1, g_xb, r_start, r_end);
        for (uint32_t i = r_start; i < r_end; i++) {
            if (g_hb[i] < 0) g_hb[i] = 0;
        }
    }
}

/* single in-flight job; ticket = (seq<<32)|chunks_claimed, low word 4 = all claimed */
static SMPJob g_job __attribute__((aligned(64)));
static volatile uint64_t g_ticket __attribute__((aligned(64))) = 4;
static volatile uint32_t g_done __attribute__((aligned(64))) = 0;
static inline int try_claim(uint32_t *chunk, uint32_t *seq) {
    uint64_t t = g_ticket;
    uint32_t c = (uint32_t)t;
    if (c >= 4) return 0;
    if (__sync_val_compare_and_swap(&g_ticket, t, t + 1) != t) return 2;
    *chunk = c;
    *seq = (uint32_t)(t >> 32);
    return 1;
}
void ap_worker_entry(uint64_t core_id) {
    uint32_t cid = (core_id < 8) ? (uint32_t)core_id : 7;
    while (1) {
        uint32_t chunk, seq;
        int r = try_claim(&chunk, &seq);
        if (r == 0) { __asm__ volatile("pause"); continue; }
        if (r == 2) continue;
        g_pc[cid].seq = seq;
        execute_job_chunk(&g_job, chunk);
        __sync_fetch_and_add(&g_done, 1);
        g_pc[cid].chunks++;
    }
}
static void smp_execute_job(uint32_t type, int16_t *out, const int16_t *w, const int16_t *x, uint32_t rows, uint32_t pos) {
    g_job_seq++;
    g_job.out = out;
    g_job.w = w;
    g_job.x = x;
    g_job.rows = rows;
    g_job.type = type;
    g_job.pos = pos;
    g_done = 0;
    __asm__ volatile("" ::: "memory");
    g_ticket = ((uint64_t)g_job_seq << 32);
    while (1) {
        uint32_t chunk, seq;
        int r = try_claim(&chunk, &seq);
        if (r == 0) break;
        if (r == 2) continue;
        execute_job_chunk(&g_job, chunk);
        __sync_fetch_and_add(&g_done, 1);
    }
    while (g_done < 4) {
        __asm__ volatile("pause");
    }
}
static uint32_t transformer_step(uint32_t token, uint32_t pos) {
    vec_copy_256_avx2(g_x, &g_model.tok_emb[token * DIM]);

    rmsnorm(g_xb, g_x, g_model.rms_att_w);
    smp_execute_job(JOB_QKV_ROPE, 0, 0, 0, DIM, pos);
    smp_execute_job(JOB_ATTN, 0, 0, 0, N_HEADS, pos);
    smp_execute_job(JOB_WO_RES, 0, 0, 0, DIM, pos);

    rmsnorm(g_xb, g_x, g_model.rms_ffn_w);
    smp_execute_job(JOB_FFN_W1, 0, 0, 0, FFN_DIM, pos);
    smp_execute_job(JOB_W2_RES, 0, 0, 0, DIM, pos);

    smp_execute_job(JOB_MATVEC, g_logits, g_model.w_cls, g_x, VOCAB_SIZE, pos);

    uint32_t best_id = 1;
    int16_t  best_val = g_logits[1];
    for (uint32_t v = 2; v < VOCAB_SIZE; v++) {
        if (g_logits[v] > best_val) {
            best_val = g_logits[v];
            best_id = v;
        }
    }
    return best_id;
}

/* ---------------- cycle statistics ---------------- */
#define SAMPLE_N 256

static uint64_t g_last_cycles_per_token = 0;
static uint64_t g_best_cycles_per_token = 0;
static uint64_t g_total_requests = 0;

static uint64_t g_samples[SAMPLE_N];
static uint64_t g_sorted[SAMPLE_N];
static uint32_t g_sample_head  = 0;
static uint32_t g_sample_count = 0;

static void record_sample(uint64_t c) {
    g_samples[g_sample_head] = c;
    g_sample_head = (g_sample_head + 1) & (SAMPLE_N - 1);
    if (g_sample_count < SAMPLE_N) g_sample_count++;
}

/* Computed outside any timed region (called when building a response / boot report). */
static void compute_stats(uint64_t *mn, uint64_t *p50, uint64_t *p99) {
    uint32_t n = g_sample_count;
    if (n == 0) { *mn = 0; *p50 = 0; *p99 = 0; return; }
    for (uint32_t i = 0; i < n; i++) {
        uint64_t v = g_samples[i];
        uint32_t j = i;
        while (j > 0 && g_sorted[j - 1] > v) {
            g_sorted[j] = g_sorted[j - 1];
            j--;
        }
        g_sorted[j] = v;
    }
    uint32_t i99 = (n * 99) / 100;
    if (i99 >= n) i99 = n - 1;
    *mn  = g_sorted[0];
    *p50 = g_sorted[n / 2];
    *p99 = g_sorted[i99];
}

static char to_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

/* Tokenize user prompt against the GGUF embedded vocabulary table */
static uint32_t tokenize_prompt_gguf(const char *prompt) {
    for (uint32_t v = 1; v < VOCAB_SIZE - 1; v++) {
        const char *vt = gguf_vocab_token(v);
        if (*vt == ' ') vt++;
        int vlen = 0;
        while (vt[vlen] && vt[vlen] != '.' && vt[vlen] != ',') vlen++;
        if (vlen < 3) continue;

        for (int p = 0; prompt[p]; p++) {
            int match = 1;
            for (int k = 0; k < vlen; k++) {
                if (to_lower(prompt[p + k]) != to_lower(vt[k])) {
                    match = 0;
                    break;
                }
            }
            if (match) return v;
        }
    }
    /* Deterministic sentence start based on prompt hash */
    uint32_t starts[4] = { 1, 17, 39, 50 };
    uint32_t h = 0;
    while (*prompt) h = (h * 31) + (uint8_t)(*prompt++);
    return starts[h & 3];
}

static void run_inference(const char *prompt, char *out_buf, int max_len) {
    transformer_step(0, 0);

    uint32_t tok = tokenize_prompt_gguf(prompt);
    int out_idx = 0;

    uint64_t t0 = read_cpu_cycles();
    for (uint32_t pos = 0; pos < GEN_TOKENS; pos++) {
        const char *piece = gguf_vocab_token(tok);
        if (pos == 0 && *piece == ' ') piece++;
        while (*piece && out_idx < max_len - 1) {
            out_buf[out_idx++] = *piece++;
        }
        uint64_t ts = read_cpu_cycles();
        tok = transformer_step(tok, pos);
        record_sample(read_cpu_cycles() - ts);
    }
    uint64_t t1 = read_cpu_cycles();
    out_buf[out_idx] = 0;

    uint64_t c_per_tok = (t1 - t0) / GEN_TOKENS;
    g_last_cycles_per_token = c_per_tok;
    if (g_best_cycles_per_token == 0 || c_per_tok < g_best_cycles_per_token) {
        g_best_cycles_per_token = c_per_tok;
    }
    g_total_requests++;
}

static int buf_append(char *dst, int idx, const char *src) {
    while (*src) dst[idx++] = *src++;
    dst[idx] = 0;
    return idx;
}

static int buf_append_u64(char *dst, int idx, uint64_t val) {
    char tmp[24];
    int i = 22;
    tmp[23] = 0;
    if (val == 0) {
        dst[idx++] = '0';
        dst[idx] = 0;
        return idx;
    }
    while (val > 0 && i >= 0) {
        tmp[i--] = '0' + (val % 10);
        val /= 10;
    }
    return buf_append(dst, idx, &tmp[i + 1]);
}

static const char *WEB_UI_HTML =
"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Tejat v1.2 Bare-Metal Control Plane</title>"
"<style>"
"body{background:#090d16;color:#e2e8f0;font-family:monospace;margin:0;padding:24px}"
".wrap{max-width:920px;margin:0 auto}"
".hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #1e293b;padding-bottom:14px;margin-bottom:20px}"
".badge{background:#065f46;color:#34d399;padding:5px 12px;border-radius:6px;font-weight:bold}"
".grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:14px}"
".card{background:#111827;border:1px solid #1f2937;border-radius:8px;padding:14px}"
".lbl{color:#94a3b8;font-size:11px;text-transform:uppercase}"
".val{font-size:20px;font-weight:bold;color:#38bdf8;margin-top:6px}"
".note{color:#64748b;font-size:11px;margin:0 0 14px}"
"#chat{background:#0f172a;border:1px solid #1e293b;border-radius:8px;height:300px;overflow-y:auto;padding:16px;margin-bottom:14px}"
".msg{margin-bottom:12px;line-height:1.5}.usr{color:#a78bfa}.ai{color:#34d399}.err{color:#f87171}"
".row{display:flex;gap:10px}input{flex:1;background:#1e293b;border:1px solid #334155;color:#fff;padding:12px;border-radius:6px;font-family:monospace}"
"button{background:#2563eb;color:#fff;border:none;padding:12px 20px;border-radius:6px;cursor:pointer;font-family:monospace;font-weight:bold}"
"button:disabled{opacity:.5;cursor:wait}"
"</style></head><body><div class='wrap'>"
"<div class='hdr'><div><h2 style='margin:0'>Tejat v1.2 Unikernel Control Plane</h2>"
"<div style='color:#64748b;font-size:12px;margin-top:4px'>16KB Pure Kernel | 64GB HugePages | 4-Row AVX2 | Lock-Free SMP | FAT32 GGUF</div></div>"
"<span class='badge' id='st'>ONLINE</span></div>"
"<div class='grid'>"
"<div class='card'><div class='lbl'>Storage Volume</div><div class='val' id='vol' style='font-size:14px'>FAT32: \\MODEL.GGUF</div></div>"
"<div class='card'><div class='lbl'>Last Cycles / Token</div><div class='val' id='cy'>--</div></div>"
"<div class='card'><div class='lbl'>Best Cycles / Token</div><div class='val' id='bcy'>--</div></div>"
"<div class='card'><div class='lbl'>API Inferences</div><div class='val' id='rq'>0</div></div>"
"<div class='card'><div class='lbl'>Min Token Cycles</div><div class='val' id='mn'>--</div></div>"
"<div class='card'><div class='lbl'>p50 Token Cycles</div><div class='val' id='p50'>--</div></div>"
"<div class='card'><div class='lbl'>p99 Token Cycles</div><div class='val' id='p99'>--</div></div>"
"<div class='card'><div class='lbl'>Browser Round Trip</div><div class='val' id='rt'>--</div></div>"
"</div>"
"<div class='note'>Demo model: a deterministic token chain, not a trained LM. Cycle stats are per generated token (rdtsc, last 256 samples). Round trip includes the host serial bridge.</div>"
"<div id='chat'><div class='msg ai'>[SYSTEM] Unikernel booted. \\MODEL.GGUF (weights + tokenizer) mounted from FAT32.</div></div>"
"<div class='row'><input id='inp' placeholder='Try: future of AI, eliminating Linux syscalls, Every token, Welcome...' value='The future of AI'/>"
"<button id='btn' onclick='send()'>Infer</button></div></div>"
"<script>"
"const $=id=>document.getElementById(id);"
"function add(c,t){const d=document.createElement('div');d.className='msg '+c;d.textContent=t;const h=$('chat');h.appendChild(d);h.scrollTop=h.scrollHeight}"
"function show(u){$('cy').innerText=u.cycles_per_token;$('bcy').innerText=u.best_cycles_per_token;$('rq').innerText=u.total_requests;"
"$('mn').innerText=u.min_token_cycles;$('p50').innerText=u.p50_token_cycles;$('p99').innerText=u.p99_token_cycles;"
"if(u.storage_source)$('vol').innerText=u.storage_source;$('st').innerText='ONLINE: '+u.smp_cores+' CORES'}"
"async function send(){"
"const i=$('inp'),b=$('btn'),p=i.value.trim();if(!p||b.disabled)return;"
"add('usr','> '+p);i.value='';b.disabled=true;const t0=performance.now();"
"try{const r=await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:p})});"
"if(!r.ok)throw new Error('HTTP '+r.status);const d=await r.json();"
"add('ai',d.choices[0].message.content);show(d.usage);$('rt').innerText=Math.round(performance.now()-t0)+' ms'}"
"catch(e){add('err','[ERROR] '+e.message)}"
"b.disabled=false;i.focus()}"
"$('inp').addEventListener('keydown',e=>{if(e.key==='Enter')send()});"
"fetch('/v1/stats').then(r=>r.json()).then(show).catch(()=>{});"
"</script></body></html>";

/* ---------------- HTTP over API_COM ---------------- */
#define HTTP_REQ_MAX 2040
#define RX_TIMEOUT_CYCLES (1ULL << 34)   /* ~6 s of silence mid-request => drop it */

static char g_http_hdr[512];
static char g_http_req[2048];
static char g_http_reply[512];
static char g_http_json[1536];
static char g_http_prompt[128];

static int g_rx_len = 0;
static uint64_t g_last_rx_tsc = 0;
static uint64_t g_rx_max_gap = 0;
static int g_rx_hdr_end = -1;
static int g_method_len = 0;
static int g_path_off = 0;
static int g_path_len = 0;

static void send_http_response(const char *status, const char *ctype, const char *body) {
    int blen = 0;
    while (body[blen]) blen++;

    int idx = 0;
    idx = buf_append(g_http_hdr, idx, "HTTP/1.1 ");
    idx = buf_append(g_http_hdr, idx, status);
    idx = buf_append(g_http_hdr, idx, "\r\nContent-Type: ");
    idx = buf_append(g_http_hdr, idx, ctype);
    idx = buf_append(g_http_hdr, idx, "\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: ");
    idx = buf_append_u64(g_http_hdr, idx, (uint64_t)blen);
    idx = buf_append(g_http_hdr, idx, "\r\nConnection: close\r\n\r\n");

    uart_puts(API_COM, g_http_hdr);
    uart_puts(API_COM, body);
#if HTTP_VERBOSE
    print("[HTTP] tx done\n");
#endif
}

static void extract_prompt(const char *req, char *prompt_out, int max_len) {
    const char *p = req;
    const char *last_val = 0;
    while (*p) {
        if (p[0]=='"' && (
               (p[1]=='p' && p[2]=='r' && p[3]=='o' && p[4]=='m' && p[5]=='p' && p[6]=='t' && p[7]=='"') ||
               (p[1]=='c' && p[2]=='o' && p[3]=='n' && p[4]=='t' && p[5]=='e' && p[6]=='n' && p[7]=='t' && p[8]=='"'))) {
            while (*p && *p != ':') p++;
            if (*p == ':') p++;
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '"') {
                last_val = p + 1;
            }
        }
        if (*p) p++;
    }
    if (!last_val) {
        buf_append(prompt_out, 0, "The future");
        return;
    }
    int i = 0;
    const char *q = last_val;
    while (*q && *q != '"' && i < max_len - 1) {
        char c = *q;
        if (c == '\\' && q[1]) {
            q++;
            c = *q;
            if (c == 'n' || c == 't' || c == 'r') c = ' ';
        }
        prompt_out[i++] = c;
        q++;
    }
    prompt_out[i] = 0;
}

static int ci_prefix(const char *s, const char *lower_prefix) {
    for (int k = 0; lower_prefix[k]; k++) {
        if (to_lower(s[k]) != lower_prefix[k]) return 0;
    }
    return 1;
}

static int parse_content_length(const char *req, int header_end) {
    int i = 0;
    while (i < header_end) {
        while (i < header_end && req[i] != '\n') i++;
        i++;
        if (i >= header_end) break;
        if (ci_prefix(&req[i], "content-length:")) {
            int m = i + 15;
            while (req[m] == ' ' || req[m] == '\t') m++;
            int n = 0;
            while (req[m] >= '0' && req[m] <= '9') {
                n = n * 10 + (req[m] - '0');
                if (n > 100000) break;
                m++;
            }
            return n;
        }
    }
    return 0;
}

static void uart_drain_rx(void) {
    int idle = 0;
    while (idle < 3000) {
        if (inb(API_COM + 5) & 0x01) {
            (void)inb(API_COM);
            idle = 0;
        } else {
            idle++;
            __asm__ volatile("pause");
        }
    }
}

static void dump_dropped(int n) {
    static const char hx[] = "0123456789abcdef";
    print("[HTTP] rx timeout, dropped ");
    print_u64((uint64_t)n);
    print(" B, max gap ");
    print_u64(g_rx_max_gap / 1000);
    print(" kcyc, hex: ");
    char b[4]; b[2] = ' '; b[3] = 0;
    for (int i = 0; i < n && i < 16; i++) {
        uint8_t v = (uint8_t)g_http_req[i];
        b[0] = hx[v >> 4]; b[1] = hx[v & 15];
        print(b);
    }
    print("| text: ");
    char t[2]; t[1] = 0;
    for (int i = 0; i < n && i < 32; i++) {
        char c = g_http_req[i];
        t[0] = (c >= 32 && c < 127) ? c : '.';
        print(t);
    }
    print("\n");
}

/* Returns 0 when a full request is in g_http_req, -1 on overflow / oversized body. */
static int http_receive(void) {
    int idx = 0;
    int header_end = -1;
    int content_len = 0;
    uint64_t idle_since = 0;

    g_http_req[0] = 0;
    g_rx_max_gap = 0;

    while (1) {
        if ((inb(API_COM + 5) & 0x01) != 0) {
            char c = (char)inb(API_COM);
            idle_since = 0;

            if (idx == 0 && (c == '\r' || c == '\n')) continue;   /* skip stray CRLF between requests */
            {
                uint64_t nowb = read_cpu_cycles();
                if (idx > 0 && nowb - g_last_rx_tsc > g_rx_max_gap) g_rx_max_gap = nowb - g_last_rx_tsc;
                g_last_rx_tsc = nowb;
            }

            if (idx >= HTTP_REQ_MAX) {
                g_rx_len = idx; g_rx_hdr_end = header_end;
                return -1;
            }
            g_http_req[idx++] = c;
            g_http_req[idx] = 0;

            if (header_end < 0 && idx >= 4 &&
                g_http_req[idx-4]=='\r' && g_http_req[idx-3]=='\n' &&
                g_http_req[idx-2]=='\r' && g_http_req[idx-1]=='\n') {
                header_end = idx;
                content_len = parse_content_length(g_http_req, header_end);
                if (content_len > HTTP_REQ_MAX - header_end) {
                    g_rx_len = idx; g_rx_hdr_end = header_end;
                    return -1;
                }
            }
            if (header_end >= 0 && idx >= header_end + content_len) {
                g_rx_len = idx;
                g_rx_hdr_end = header_end;
                return 0;
            }
        } else {
            if (idx > 0) {
                uint64_t now = read_cpu_cycles();
                if (idle_since == 0) {
                    idle_since = now;
                } else if (now - idle_since > RX_TIMEOUT_CYCLES) {
                    dump_dropped(idx);
                    idx = 0; header_end = -1; content_len = 0; idle_since = 0;
                    g_http_req[0] = 0;
                }
            }
            for (int w = 0; w < 400; w++) __asm__ volatile("pause");
        }
    }
}

static int parse_request_line(void) {
    int i = 0;
    while (g_http_req[i] && g_http_req[i] != ' ' && g_http_req[i] != '\r') i++;
    if (g_http_req[i] != ' ' || i == 0 || i > 8) return 0;
    g_method_len = i;
    i++;
    g_path_off = i;
    while (g_http_req[i] && g_http_req[i] != ' ' && g_http_req[i] != '?' && g_http_req[i] != '\r') i++;
    g_path_len = i - g_path_off;
    return (g_path_len > 0 && g_http_req[g_path_off] == '/');
}

static int method_is(const char *m) { return str_eq(g_http_req, m, (uint64_t)g_method_len); }
static int path_is(const char *p)   { return str_eq(&g_http_req[g_path_off], p, (uint64_t)g_path_len); }

static void log_req(void) {
#if HTTP_VERBOSE
    char line[48];
    int i = 0;
    while (i < 47 && g_http_req[i] && g_http_req[i] != '\r') { line[i] = g_http_req[i]; i++; }
    line[i] = 0;
    print("[HTTP] rx: ");
    print(line);
    print(" (");
    print_u64((uint64_t)g_rx_len);
    print(" B, max byte gap ");
    print_u64(g_rx_max_gap / 1000);
    print(" kcyc)\n");
#endif
}

static int append_stats_fields(char *dst, int j) {
    uint64_t mn, p50, p99;
    compute_stats(&mn, &p50, &p99);
    j = buf_append(dst, j, "\"cycles_per_token\":");
    j = buf_append_u64(dst, j, g_last_cycles_per_token);
    j = buf_append(dst, j, ",\"best_cycles_per_token\":");
    j = buf_append_u64(dst, j, g_best_cycles_per_token);
    j = buf_append(dst, j, ",\"min_token_cycles\":");
    j = buf_append_u64(dst, j, mn);
    j = buf_append(dst, j, ",\"p50_token_cycles\":");
    j = buf_append_u64(dst, j, p50);
    j = buf_append(dst, j, ",\"p99_token_cycles\":");
    j = buf_append_u64(dst, j, p99);
    j = buf_append(dst, j, ",\"samples\":");
    j = buf_append_u64(dst, j, g_sample_count);
    j = buf_append(dst, j, ",\"total_requests\":");
    j = buf_append_u64(dst, j, g_total_requests);
    j = buf_append(dst, j, ",\"smp_cores\":");
    j = buf_append_u64(dst, j, g_online_cores);
    return j;
}

static void serve_http_forever(void) {
    while (1) {
        int rc = http_receive();
        log_req();

        if (rc < 0) {
            uart_drain_rx();
            send_http_response("413 Payload Too Large", "application/json", "{\"error\":\"request too large\"}");
            continue;
        }
        if (!parse_request_line()) {
            uart_drain_rx();
            send_http_response("400 Bad Request", "application/json", "{\"error\":\"malformed request line\"}");
            continue;
        }

        if (method_is("OPTIONS")) {
            send_http_response("200 OK", "text/plain", "");
        } else if (method_is("GET")) {
            if (path_is("/") || path_is("/index.html")) {
                send_http_response("200 OK", "text/html; charset=utf-8", WEB_UI_HTML);
            } else if (path_is("/v1/models")) {
                send_http_response("200 OK", "application/json",
                    "{\"object\":\"list\",\"data\":[{\"id\":\"tejat-gguf-v1.2-smp\",\"object\":\"model\"}]}");
            } else if (path_is("/v1/bench")) {
                uint64_t saved = g_total_requests;
                uint64_t r[8];
                for (int k = 0; k < 8; k++) {
                    run_inference("Every token", g_http_reply, 512);
                    r[k] = g_last_cycles_per_token;
                }
                g_total_requests = saved;
                int j = buf_append(g_http_json, 0, "{\"runs\":[");
                for (int k = 0; k < 8; k++) {
                    if (k) j = buf_append(g_http_json, j, ",");
                    j = buf_append_u64(g_http_json, j, r[k]);
                }
                j = buf_append(g_http_json, j, "],\"chunks\":[");
                uint32_t apsum = g_pc[1].chunks + g_pc[2].chunks + g_pc[3].chunks;
                j = buf_append_u64(g_http_json, j, (uint32_t)(g_job_seq * 4u - apsum));
                for (int k = 1; k < 4; k++) {
                    j = buf_append(g_http_json, j, ",");
                    j = buf_append_u64(g_http_json, j, g_pc[k].chunks);
                }
                j = buf_append(g_http_json, j, "],\"lag\":[0");
                for (int k = 1; k < 4; k++) {
                    j = buf_append(g_http_json, j, ",");
                    j = buf_append_u64(g_http_json, j, (uint32_t)(g_job_seq - g_pc[k].seq));
                }
                j = buf_append(g_http_json, j, "]}");
                send_http_response("200 OK", "application/json", g_http_json);
            } else if (path_is("/v1/stats")) {
                int j = buf_append(g_http_json, 0, "{\"object\":\"tejat.stats\",");
                j = append_stats_fields(g_http_json, j);
                j = buf_append(g_http_json, j, ",\"storage_source\":\"");
                j = buf_append(g_http_json, j, g_storage_source);
                j = buf_append(g_http_json, j, "\"}");
                send_http_response("200 OK", "application/json", g_http_json);
            } else {
                send_http_response("404 Not Found", "application/json", "{\"error\":\"not found\"}");
            }
        } else if (method_is("POST")) {
            if (path_is("/v1/chat/completions")) {
                extract_prompt(g_http_req + (g_rx_hdr_end > 0 ? g_rx_hdr_end : 0), g_http_prompt, 128);
                run_inference(g_http_prompt, g_http_reply, 512);

                int j = 0;
                j = buf_append(g_http_json, j, "{\"id\":\"chatcmpl-tejat\",\"object\":\"chat.completion\",\"model\":\"tejat-gguf-v1.2-smp\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
                j = buf_append(g_http_json, j, g_http_reply);
                j = buf_append(g_http_json, j, "\"},\"finish_reason\":\"stop\"}],\"usage\":{");
                j = append_stats_fields(g_http_json, j);
                j = buf_append(g_http_json, j, ",\"storage_source\":\"");
                j = buf_append(g_http_json, j, g_storage_source);
                j = buf_append(g_http_json, j, "\"}}");

                send_http_response("200 OK", "application/json", g_http_json);
            } else {
                send_http_response("404 Not Found", "application/json", "{\"error\":\"not found\"}");
            }
        } else {
            send_http_response("405 Method Not Allowed", "application/json", "{\"error\":\"method not allowed\"}");
        }
    }
}

EFI_STATUS efi_main(EFI_HANDLE ImageHandle, EFI_SYSTEM_TABLE *SystemTable) {
    (void)ImageHandle;
    g_con_out = SystemTable->ConOut;
    g_con_out->ClearScreen(g_con_out);
    uart_init(COM1);
    uart_init(API_COM);

    print("================================================================\n");
    print("  Tejat v1.2 | 16KB Pure Unikernel + FAT32 GGUF Tokenizer/Model\n");
    print("================================================================\n");

    const uint8_t *model_ptr = load_gguf_from_fat32(SystemTable, &g_model_bytes);
    if (!model_ptr || !parse_gguf(model_ptr)) {
        print("[ERR] Failed to mount \\MODEL.GGUF from FAT32 ESP!\n");
        while (1) __asm__ volatile("hlt");
    }

    print("[OK] Storage: Mounted FAT32 ESP & loaded \\MODEL.GGUF (");
    print_u64(g_model_bytes);
    print(" bytes, 4KB Page-Aligned)\n");

    init_cpu_avx2();
    print("[OK] AVX2 256-bit YMM registers unlocked (4-Row Unrolled Engine)\n");

    enable_1gb_hugepages_cr3();
    print("[OK] 64GB Identity-Mapped 1GB HugePages active in CR3\n");

    print("[OK] GGUF v3 parsed: ");
    print_u64(g_model.tensor_count);
    print(" tensors (Weights + Tokenizer) at offset ");
    print_u64(g_model.data_offset);
    print("\n");

    g_online_cores = boot_smp_cores();
    print("[OK] Bare-Metal SMP Online Cores: ");
    print_u64(g_online_cores);
    print(" (Fused Residual Work-Stealing Active)\n");

    for (int r = 0; r < 5; r++) {
        run_inference("The future of AI", g_http_reply, 512);
    }
    uint64_t mn, p50, p99;
    compute_stats(&mn, &p50, &p99);

    print("\n[BENCHMARK] Live SMP GGUF Inference Output:\n  \"");
    print(g_http_reply);
    print("\"\n[BENCHMARK] Speed: last ");
    print_u64(g_last_cycles_per_token);
    print(" | best ");
    print_u64(g_best_cycles_per_token);
    print(" CPU cycles/token across ");
    print_u64(g_online_cores);
    print(" cores (5 runs)\n[BENCHMARK] Per-token over ");
    print_u64(g_sample_count);
    print(" samples: min ");
    print_u64(mn);
    print(" | p50 ");
    print_u64(p50);
    print(" | p99 ");
    print_u64(p99);
    print("\n\n");

    g_total_requests = 0;   /* UI counter = API inferences only */

    print("[READY] Bare-Metal HTTP/1.1 Server listening on http://127.0.0.1:8080\n");
    serve_http_forever();
    return 0;
}
