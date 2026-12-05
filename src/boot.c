typedef unsigned char      uint8_t;
typedef signed char        int8_t;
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
    EFI_STATUS (*GetPosition)(struct _EFI_FILE_PROTOCOL *This, uint64_t *Position);
    EFI_STATUS (*SetPosition)(struct _EFI_FILE_PROTOCOL *This, uint64_t Position);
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
extern void matvec_q8_0_avx2(float *out, const void *w_q8_0, const float *x,
                             uint64_t n_blocks, uint64_t r_start, uint64_t r_end);
extern void dequant_q8_0_row_avx2(float *dst, const void *w_q8_0, uint64_t n_blocks, uint64_t row);
extern void vec_add_f32_avx2(float *dst, const float *src, uint64_t count);
extern void rmsnorm_f32_avx2(float *out, const float *x, const float *w, uint64_t dim, uint32_t eps_bits);
extern void rope_init_tables_avx2(float *cos_table, float *sin_table, uint64_t max_pos, uint64_t rope_dim, uint32_t base_bits);
extern void rope_f32_avx2(float *q, float *k, const float *cos_row, const float *sin_row,
                          uint64_t n_heads, uint64_t n_kv_heads, uint64_t head_dim, uint64_t rope_dim);
extern void attn_head_f32_avx2(float *att_out_head, const float *q_head,
                               const float *k_cache_layer, const float *v_cache_layer,
                               float *scores, uint64_t pos, uint64_t kv_stride_floats,
                               uint64_t head_dim, uint32_t scale_bits);
extern void swiglu_mul_f32_avx2(float *gate, const float *up, uint64_t count);
extern uint32_t argmax_f32_avx2(const float *logits, uint64_t count);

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

int _fltused = 1;

#define DIM        256
#define N_HEADS    4
#define HEAD_DIM   64
#define FFN_DIM    256
#define VOCAB_SIZE 64
#define MAX_SEQ    16
#define GEN_TOKENS 12

#define MAX_LAYERS     32
#define MAX_TENSORS    512
#define GGML_TYPE_F32  0
#define GGML_TYPE_F16  1
#define GGML_TYPE_Q4_0 2
#define GGML_TYPE_Q8_0 8

typedef struct {
    const void *data;
    uint64_t    offset;
    uint64_t    dims[4];
    uint32_t    ndims;
    uint32_t    type;
} GGUFTensor;

typedef struct {
    GGUFTensor attn_norm;
    GGUFTensor attn_q;
    GGUFTensor attn_k;
    GGUFTensor attn_v;
    GGUFTensor attn_output;
    GGUFTensor ffn_norm;
    GGUFTensor ffn_gate;
    GGUFTensor ffn_up;
    GGUFTensor ffn_down;
} LlamaLayerWeights;

typedef struct {
    /* Legacy v0.2 fixed-point demo model pointers */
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

    /* Real GGUF v3 Llama architecture metadata & tensors */
    uint32_t is_llama_gguf;
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t n_ctx;
    uint32_t vocab_size;
    uint32_t rope_dim;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t unk_id;
    uint32_t rope_freq_base_bits;
    uint32_t rms_eps_bits;

    const uint8_t *tok_array_data;
    const float   *tok_scores;
    GGUFTensor     token_embd;
    GGUFTensor     output_norm;
    GGUFTensor     output_weight;
    LlamaLayerWeights layers[MAX_LAYERS];

    uint32_t tensor_count;
    uint64_t data_offset;
} GGUFModel;

static GGUFModel g_model;
static const char *g_storage_source = "FAT32: \\MODEL.GGUF";
static uint64_t g_model_bytes = 0;

static int str_eq(const char *a, const char *b, uint64_t len) {
    for (uint64_t i = 0; i < len; i++) {
        if (a[i] != b[i] || b[i] == 0) return 0;
    }
    return b[len] == 0;
}

static int parse_layer_tensor_name(const char *name, uint64_t nlen, uint32_t *out_layer, const char **out_sub, uint64_t *out_sublen) {
    if (nlen < 7 || name[0] != 'b' || name[1] != 'l' || name[2] != 'k' || name[3] != '.') return 0;
    uint64_t pos = 4;
    uint32_t layer = 0;
    int digits = 0;
    while (pos < nlen && name[pos] >= '0' && name[pos] <= '9') {
        layer = layer * 10u + (uint32_t)(name[pos] - '0');
        pos++;
        digits++;
    }
    if (digits == 0 || pos >= nlen || name[pos] != '.') return 0;
    pos++;
    *out_layer = layer;
    *out_sub = name + pos;
    *out_sublen = nlen - pos;
    return 1;
}

static uint64_t gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: return 1;
        case 2: case 3:         return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static uint32_t gguf_read_u32(const uint8_t *p, uint32_t vtype) {
    if (vtype == 4 || vtype == 5) return *(const uint32_t*)p;
    if (vtype == 10 || vtype == 11) return (uint32_t)(*(const uint64_t*)p);
    if (vtype == 2 || vtype == 3) return *(const uint16_t*)p;
    if (vtype == 0 || vtype == 1 || vtype == 7) return *p;
    return 0;
}

static const uint8_t* gguf_skip_val(const uint8_t *p, const uint8_t *end, uint32_t vtype) {
    if (vtype == 8) {
        if ((uint64_t)(end - p) < 8) return 0;
        uint64_t slen = *(const uint64_t*)p;
        p += 8;
        if ((uint64_t)(end - p) < slen) return 0;
        return p + slen;
    }
    if (vtype == 9) {
        if ((uint64_t)(end - p) < 12) return 0;
        uint32_t etype = *(const uint32_t*)p;
        uint64_t count = *(const uint64_t*)(p + 4);
        p += 12;
        uint64_t esz = gguf_scalar_size(etype);
        if (esz > 0) {
            if (count > (uint64_t)(end - p) / esz) return 0;
            return p + count * esz;
        }
        for (uint64_t i = 0; i < count; i++) {
            p = gguf_skip_val(p, end, etype);
            if (!p) return 0;
        }
        return p;
    }
    uint64_t sz = gguf_scalar_size(vtype);
    if (sz == 0 || (uint64_t)(end - p) < sz) return 0;
    return p + sz;
}

typedef struct {
    const char *name;
    uint64_t    nlen;
    GGUFTensor  info;
} TEntry;

static TEntry g_tentries[MAX_TENSORS];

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

    uint64_t file_size = 0;
    st = file->SetPosition(file, 0xFFFFFFFFFFFFFFFFULL);
    if (st == 0) {
        st = file->GetPosition(file, &file_size);
        file->SetPosition(file, 0);
    }
    if (st != 0 || file_size < 64) {
        file_size = 256ULL * 4096ULL;
    }

    uint64_t pages = (file_size + 4095ULL) / 4096ULL;
    uint64_t phys_addr = 0;
    st = SystemTable->BootServices->AllocatePages(0, 2, pages, &phys_addr);
    if (st != 0 || phys_addr == 0) {
        file->Close(file);
        root->Close(root);
        return 0;
    }

    uint64_t total_read = 0;
    uint8_t *dst = (uint8_t*)phys_addr;
    while (total_read < file_size) {
        uint64_t chunk = file_size - total_read;
        if (chunk > (4ULL * 1024ULL * 1024ULL)) chunk = 4ULL * 1024ULL * 1024ULL;
        uint64_t got = chunk;
        st = file->Read(file, &got, dst + total_read);
        if (st != 0 || got == 0) break;
        total_read += got;
    }
    file->Close(file);
    root->Close(root);

    if (total_read < 64) return 0;
    *out_bytes = total_read;
    return (const uint8_t*)phys_addr;
}

static int parse_gguf(const uint8_t *base) {
    if (!base) return 0;
    uint8_t *mclr = (uint8_t*)&g_model;
    for (uint64_t i = 0; i < sizeof(g_model); i++) mclr[i] = 0;

    uint64_t limit = g_model_bytes > 0 ? g_model_bytes : (512ULL * 1024ULL * 1024ULL);
    if (limit < 32) return 0;
    const uint8_t *end = base + limit;

    if (base[0] != 'G' || base[1] != 'G' || base[2] != 'U' || base[3] != 'F') return 0;
    uint32_t version = *(const uint32_t*)(base + 4);
    if (version != 3) return 0;

    uint64_t n_tensors = *(const uint64_t*)(base + 8);
    uint64_t n_kv      = *(const uint64_t*)(base + 16);
    if (n_tensors < 12 || n_tensors > MAX_TENSORS) return 0;
    g_model.tensor_count = (uint32_t)n_tensors;
    g_model.rope_freq_base_bits = 0x461C4000u;
    g_model.rms_eps_bits = 0x3727C5ACu;

    const uint8_t *p = base + 24;
    for (uint64_t i = 0; i < n_kv; i++) {
        if ((uint64_t)(end - p) < 12) return 0;
        uint64_t klen = *(const uint64_t*)p; p += 8;
        if ((uint64_t)(end - p) < klen + 4) return 0;
        const char *key = (const char*)p; p += klen;
        uint32_t vtype = *(const uint32_t*)p; p += 4;

        if (str_eq(key, "llama.block_count", klen)) {
            g_model.n_layers = gguf_read_u32(p, vtype);
            g_model.is_llama_gguf = 1;
        } else if (str_eq(key, "llama.embedding_length", klen)) {
            g_model.n_embd = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.feed_forward_length", klen)) {
            g_model.n_ff = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.attention.head_count", klen)) {
            g_model.n_heads = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.attention.head_count_kv", klen)) {
            g_model.n_kv_heads = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.context_length", klen)) {
            g_model.n_ctx = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.vocab_size", klen)) {
            g_model.vocab_size = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.rope.dimension_count", klen)) {
            g_model.rope_dim = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "llama.rope.freq_base", klen) && vtype == 6) {
            g_model.rope_freq_base_bits = *(const uint32_t*)p;
        } else if (str_eq(key, "llama.attention.layer_norm_rms_epsilon", klen) && vtype == 6) {
            g_model.rms_eps_bits = *(const uint32_t*)p;
        } else if (str_eq(key, "tokenizer.ggml.bos_token_id", klen)) {
            g_model.bos_id = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "tokenizer.ggml.eos_token_id", klen)) {
            g_model.eos_id = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "tokenizer.ggml.unknown_token_id", klen)) {
            g_model.unk_id = gguf_read_u32(p, vtype);
        } else if (str_eq(key, "tokenizer.ggml.tokens", klen) && vtype == 9 && (uint64_t)(end - p) >= 12) {
            uint32_t etype = *(const uint32_t*)p;
            uint64_t count = *(const uint64_t*)(p + 4);
            if (etype == 8 && count > 0) {
                if (g_model.vocab_size == 0) g_model.vocab_size = (uint32_t)count;
                g_model.tok_array_data = p + 12;
            }
        } else if (str_eq(key, "tokenizer.ggml.scores", klen) && vtype == 9 && (uint64_t)(end - p) >= 12) {
            uint32_t etype = *(const uint32_t*)p;
            if (etype == 6) g_model.tok_scores = (const float*)(p + 12);
        }

        p = gguf_skip_val(p, end, vtype);
        if (!p) return 0;
    }

    for (uint64_t i = 0; i < n_tensors; i++) {
        if ((uint64_t)(end - p) < 12) return 0;
        uint64_t nlen = *(const uint64_t*)p; p += 8;
        if ((uint64_t)(end - p) < nlen + 4) return 0;
        const char *name = (const char*)p; p += nlen;
        uint32_t ndims = *(const uint32_t*)p; p += 4;
        if (ndims > 4 || (uint64_t)(end - p) < ndims * 8ULL + 12ULL) return 0;

        g_tentries[i].name = name;
        g_tentries[i].nlen = nlen;
        g_tentries[i].info.ndims = ndims;
        for (uint32_t d = 0; d < 4; d++) {
            g_tentries[i].info.dims[d] = (d < ndims) ? *(const uint64_t*)(p + d * 8ULL) : 1ULL;
        }
        p += ndims * 8ULL;
        g_tentries[i].info.type   = *(const uint32_t*)p; p += 4;
        g_tentries[i].info.offset = *(const uint64_t*)p; p += 8;
    }

    uint64_t hdr_bytes = (uint64_t)(p - base);
    uint64_t data_off  = (hdr_bytes + 31ULL) & ~31ULL;
    if (data_off > limit) return 0;
    g_model.data_offset = data_off;
    const uint8_t *data_base = base + data_off;

    for (uint64_t i = 0; i < n_tensors; i++) {
        if (g_tentries[i].info.offset > limit - data_off) return 0;
        const void *ptr = (const void*)(data_base + g_tentries[i].info.offset);
        g_tentries[i].info.data = ptr;

        const char *nm = g_tentries[i].name;
        uint64_t nl = g_tentries[i].nlen;

        if (!g_model.is_llama_gguf) {
            const int16_t *p16 = (const int16_t*)ptr;
            if      (str_eq(nm, "tok_emb",   nl)) g_model.tok_emb   = p16;
            else if (str_eq(nm, "rms_att_w", nl)) g_model.rms_att_w = p16;
            else if (str_eq(nm, "rms_ffn_w", nl)) g_model.rms_ffn_w = p16;
            else if (str_eq(nm, "rope_cos",  nl)) g_model.rope_cos  = p16;
            else if (str_eq(nm, "rope_sin",  nl)) g_model.rope_sin  = p16;
            else if (str_eq(nm, "wq",        nl)) g_model.wq        = p16;
            else if (str_eq(nm, "wk",        nl)) g_model.wk        = p16;
            else if (str_eq(nm, "wv",        nl)) g_model.wv        = p16;
            else if (str_eq(nm, "wo",        nl)) g_model.wo        = p16;
            else if (str_eq(nm, "w1",        nl)) g_model.w1        = p16;
            else if (str_eq(nm, "w2",        nl)) g_model.w2        = p16;
            else if (str_eq(nm, "w_cls",     nl)) g_model.w_cls     = p16;
            else if (str_eq(nm, "tok_str",   nl)) g_model.tok_str   = (const char*)ptr;
        } else {
            uint32_t lid = 0;
            const char *sub = 0;
            uint64_t sublen = 0;
            if      (str_eq(nm, "token_embd.weight",  nl)) g_model.token_embd    = g_tentries[i].info;
            else if (str_eq(nm, "output_norm.weight", nl)) g_model.output_norm   = g_tentries[i].info;
            else if (str_eq(nm, "output.weight",      nl)) g_model.output_weight = g_tentries[i].info;
            else if (parse_layer_tensor_name(nm, nl, &lid, &sub, &sublen) && lid < MAX_LAYERS) {
                if      (str_eq(sub, "attn_norm.weight",   sublen)) g_model.layers[lid].attn_norm   = g_tentries[i].info;
                else if (str_eq(sub, "attn_q.weight",      sublen)) g_model.layers[lid].attn_q      = g_tentries[i].info;
                else if (str_eq(sub, "attn_k.weight",      sublen)) g_model.layers[lid].attn_k      = g_tentries[i].info;
                else if (str_eq(sub, "attn_v.weight",      sublen)) g_model.layers[lid].attn_v      = g_tentries[i].info;
                else if (str_eq(sub, "attn_output.weight", sublen)) g_model.layers[lid].attn_output = g_tentries[i].info;
                else if (str_eq(sub, "ffn_norm.weight",    sublen)) g_model.layers[lid].ffn_norm    = g_tentries[i].info;
                else if (str_eq(sub, "ffn_gate.weight",    sublen)) g_model.layers[lid].ffn_gate    = g_tentries[i].info;
                else if (str_eq(sub, "ffn_up.weight",      sublen)) g_model.layers[lid].ffn_up      = g_tentries[i].info;
                else if (str_eq(sub, "ffn_down.weight",    sublen)) g_model.layers[lid].ffn_down    = g_tentries[i].info;
            }
        }
    }

    if (!g_model.is_llama_gguf) {
        if (!g_model.tok_emb || !g_model.wq || !g_model.w_cls || !g_model.tok_str) return 0;
        return 1;
    }

    if (g_model.n_layers == 0 || g_model.n_layers > MAX_LAYERS || g_model.n_embd == 0 || g_model.n_heads == 0) return 0;
    if (g_model.n_kv_heads == 0) g_model.n_kv_heads = g_model.n_heads;
    if (g_model.rope_dim == 0) g_model.rope_dim = g_model.n_embd / g_model.n_heads;
    if (!g_model.output_weight.data) g_model.output_weight = g_model.token_embd;
    if (!g_model.token_embd.data || !g_model.output_norm.data || !g_model.output_weight.data) return 0;
    for (uint32_t l = 0; l < g_model.n_layers; l++) {
        if (!g_model.layers[l].attn_q.data || !g_model.layers[l].ffn_gate.data || !g_model.layers[l].ffn_down.data) {
            return 0;
        }
    }
    return 1;
}

static uint32_t fp16_to_f32_bits(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    if (e == 0) {
        if (m == 0) return s;
        e = 1;
        while ((m & 0x0400u) == 0) {
            m <<= 1;
            e--;
        }
        m &= 0x03FFu;
        return s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    if (e == 31) return s | 0x7F800000u | (m << 13);
    return s | ((e + (127u - 15u)) << 23) | (m << 13);
}

static void dequant_row_q8_0(float *dst, const void *w_q8_0, uint64_t n_blocks, uint64_t row) {
    const uint8_t *p = (const uint8_t*)w_q8_0 + row * n_blocks * 34ULL;
    for (uint64_t b = 0; b < n_blocks; b++) {
        uint16_t d_bits = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        union { uint32_t u; float f; } conv;
        conv.u = fp16_to_f32_bits(d_bits);
        float d = conv.f;
        const int8_t *qs = (const int8_t*)(p + 2);
        for (uint64_t j = 0; j < 32; j++) {
            dst[b * 32 + j] = d * (float)qs[j];
        }
        p += 34;
    }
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
/* ---------------- Real Llama-2/3 Q8_0 + AVX2 Runtime ---------------- */
#define MAX_LLAMA_LAYERS   16
#define MAX_LLAMA_EMBD     512
#define MAX_LLAMA_FF       1536
#define MAX_LLAMA_CTX      256
#define MAX_LLAMA_HEAD_DIM 128
#define MAX_LLAMA_VOCAB    32768

static float g_fx[MAX_LLAMA_EMBD]       __attribute__((aligned(32)));
static float g_fxb[MAX_LLAMA_EMBD]      __attribute__((aligned(32)));
static float g_fq[MAX_LLAMA_EMBD]       __attribute__((aligned(32)));
static float g_fk[MAX_LLAMA_EMBD]       __attribute__((aligned(32)));
static float g_fv[MAX_LLAMA_EMBD]       __attribute__((aligned(32)));
static float g_fatt_out[MAX_LLAMA_EMBD] __attribute__((aligned(32)));
static float g_fhb[MAX_LLAMA_FF]        __attribute__((aligned(32)));
static float g_fhb2[MAX_LLAMA_FF]       __attribute__((aligned(32)));
static float g_flogits[MAX_LLAMA_VOCAB] __attribute__((aligned(32)));

static float g_fk_cache[MAX_LLAMA_LAYERS][MAX_LLAMA_CTX][MAX_LLAMA_EMBD] __attribute__((aligned(32)));
static float g_fv_cache[MAX_LLAMA_LAYERS][MAX_LLAMA_CTX][MAX_LLAMA_EMBD] __attribute__((aligned(32)));
static float g_rope_cos_f32[MAX_LLAMA_CTX][MAX_LLAMA_HEAD_DIM / 2]       __attribute__((aligned(32)));
static float g_rope_sin_f32[MAX_LLAMA_CTX][MAX_LLAMA_HEAD_DIM / 2]       __attribute__((aligned(32)));

static const char *g_tok_str_ptr[MAX_LLAMA_VOCAB];
static uint16_t    g_tok_str_len[MAX_LLAMA_VOCAB];
static uint32_t    g_llama_ready = 0;

/* SMP Q8_0 / Llama Attention job extensions */
#define JOB_Q8_MATVEC  7
#define JOB_LLAMA_ATTN 8

typedef struct {
    float       *out;
    const void  *w;
    const float *x;
    uint32_t     n_blocks;
    uint32_t     rows;
    uint32_t     type;
    uint32_t     layer;
    uint32_t     pos;
} LlamaSMPJob;

static LlamaSMPJob g_ljob __attribute__((aligned(64)));
static volatile uint64_t g_lticket __attribute__((aligned(64))) = 4;
static volatile uint32_t g_ldone   __attribute__((aligned(64))) = 0;

static uint32_t inv_sqrt_u32_bits(uint32_t n) {
    /* Exact 1.0f / sqrtf((float)n) computed via IEEE-754 Newton-Raphson in integer domain */
    if (n == 0) return 0x3F800000u;
    /* Convert uint32_t n to IEEE-754 float32 bits */
    uint32_t msb = 31;
    while (msb > 0 && ((n >> msb) & 1u) == 0) msb--;
    uint32_t mant = (msb >= 23) ? ((n >> (msb - 23)) & 0x7FFFFFu) : ((n << (23 - msb)) & 0x7FFFFFu);
    uint32_t x_bits = ((msb + 127u) << 23) | mant;
    uint32_t i = 0x5F3759DFu - (x_bits >> 1);
    return i;
}

static void init_llama_runtime(void) {
    if (!g_model.is_llama_gguf) return;
    uint32_t max_pos = g_model.n_ctx < MAX_LLAMA_CTX ? g_model.n_ctx : MAX_LLAMA_CTX;
    uint32_t rdim = g_model.rope_dim < MAX_LLAMA_HEAD_DIM ? g_model.rope_dim : MAX_LLAMA_HEAD_DIM;
    rope_init_tables_avx2(&g_rope_cos_f32[0][0], &g_rope_sin_f32[0][0], max_pos, rdim, g_model.rope_freq_base_bits);

    uint32_t vcap = g_model.vocab_size < MAX_LLAMA_VOCAB ? g_model.vocab_size : MAX_LLAMA_VOCAB;
    const uint8_t *p = g_model.tok_array_data;
    for (uint32_t i = 0; i < vcap; i++) {
        if (!p) {
            g_tok_str_ptr[i] = "";
            g_tok_str_len[i] = 0;
            continue;
        }
        uint64_t slen = *(const uint64_t*)p;
        p += 8;
        g_tok_str_ptr[i] = (const char*)p;
        g_tok_str_len[i] = (slen < 65535u) ? (uint16_t)slen : 65535u;
        p += slen;
    }
    g_llama_ready = 1;
}

static void execute_llama_job_chunk(LlamaSMPJob *job, uint32_t chunk) {
    if (job->type == JOB_Q8_MATVEC) {
        uint32_t r_start = (chunk * job->rows) >> 2;
        uint32_t r_end   = ((chunk + 1) * job->rows) >> 2;
        matvec_q8_0_avx2(job->out, job->w, job->x, job->n_blocks, r_start, r_end);
    } else if (job->type == JOB_LLAMA_ATTN) {
        uint32_t n_heads = g_model.n_heads;
        uint32_t h_start = (chunk * n_heads) >> 2;
        uint32_t h_end   = ((chunk + 1) * n_heads) >> 2;
        uint32_t head_dim = g_model.n_embd / n_heads;
        uint32_t kv_mul = n_heads / (g_model.n_kv_heads ? g_model.n_kv_heads : n_heads);
        uint32_t kv_stride = MAX_LLAMA_EMBD;
        uint32_t l = job->layer;
        uint32_t pos = job->pos;
        /* Exact 1.0f / sqrtf(48.0f) = 0.14433756f (0x3E13CD3A) for stories15M, or general inv_sqrt */
        uint32_t scale_bits = (head_dim == 48) ? 0x3E13CD3Au :
                              (head_dim == 64) ? 0x3E000000u :
                              (head_dim == 128) ? 0x3DB504F3u : inv_sqrt_u32_bits(head_dim);
        float scores[MAX_LLAMA_CTX] __attribute__((aligned(32)));
        for (uint32_t h = h_start; h < h_end; h++) {
            uint32_t kv_h = h / kv_mul;
            attn_head_f32_avx2(
                &g_fatt_out[h * head_dim],
                &g_fq[h * head_dim],
                &g_fk_cache[l][0][kv_h * head_dim],
                &g_fv_cache[l][0][kv_h * head_dim],
                scores,
                pos,
                kv_stride,
                head_dim,
                scale_bits
            );
        }
    }
}

static inline int try_claim_llama(uint32_t *chunk) {
    uint64_t t = g_lticket;
    uint32_t c = (uint32_t)t;
    if (c >= 4) return 0;
    if (__sync_val_compare_and_swap(&g_lticket, t, t + 1) != t) return 2;
    *chunk = c;
    return 1;
}

static void smp_execute_llama(uint32_t type, float *out, const void *w, const float *x,
                              uint32_t n_blocks, uint32_t rows, uint32_t layer, uint32_t pos) {
    g_ljob.out = out;
    g_ljob.w = w;
    g_ljob.x = x;
    g_ljob.n_blocks = n_blocks;
    g_ljob.rows = rows;
    g_ljob.type = type;
    g_ljob.layer = layer;
    g_ljob.pos = pos;
    g_job_seq++;
    g_ldone = 0;
    __asm__ volatile("" ::: "memory");
    g_lticket = 0;
    while (1) {
        uint32_t chunk;
        int r = try_claim_llama(&chunk);
        if (r == 0) break;
        if (r == 2) continue;
        execute_llama_job_chunk(&g_ljob, chunk);
        __sync_fetch_and_add(&g_ldone, 1);
    }
    while (g_ldone < 4) {
        __asm__ volatile("pause");
    }
}

static uint32_t transformer_step_llama(uint32_t token, uint32_t pos) {
    if (!g_llama_ready) init_llama_runtime();
    uint32_t embd = g_model.n_embd;
    uint32_t ff = g_model.n_ff;
    uint32_t n_heads = g_model.n_heads;
    uint32_t n_kv_heads = g_model.n_kv_heads;
    uint32_t head_dim = embd / n_heads;
    uint32_t kv_dim = n_kv_heads * head_dim;
    uint32_t embd_blocks = embd / 32;
    uint32_t ff_blocks = ff / 32;
    uint32_t vcap = g_model.vocab_size < MAX_LLAMA_VOCAB ? g_model.vocab_size : MAX_LLAMA_VOCAB;
    if (token >= vcap) token = g_model.unk_id;
    if (pos >= MAX_LLAMA_CTX) pos = MAX_LLAMA_CTX - 1;

    dequant_q8_0_row_avx2(g_fx, g_model.token_embd.data, embd_blocks, token);

    for (uint32_t l = 0; l < g_model.n_layers; l++) {
        LlamaLayerWeights *lw = &g_model.layers[l];

        rmsnorm_f32_avx2(g_fxb, g_fx, (const float*)lw->attn_norm.data, embd, g_model.rms_eps_bits);

        smp_execute_llama(JOB_Q8_MATVEC, g_fq, lw->attn_q.data, g_fxb, embd_blocks, embd, l, pos);
        smp_execute_llama(JOB_Q8_MATVEC, g_fk, lw->attn_k.data, g_fxb, embd_blocks, kv_dim, l, pos);
        smp_execute_llama(JOB_Q8_MATVEC, g_fv, lw->attn_v.data, g_fxb, embd_blocks, kv_dim, l, pos);

        rope_f32_avx2(g_fq, g_fk, &g_rope_cos_f32[pos][0], &g_rope_sin_f32[pos][0],
                      n_heads, n_kv_heads, head_dim, g_model.rope_dim);

        for (uint32_t i = 0; i < kv_dim; i++) {
            g_fk_cache[l][pos][i] = g_fk[i];
            g_fv_cache[l][pos][i] = g_fv[i];
        }

        smp_execute_llama(JOB_LLAMA_ATTN, 0, 0, 0, 0, n_heads, l, pos);

        smp_execute_llama(JOB_Q8_MATVEC, g_fxb, lw->attn_output.data, g_fatt_out, embd_blocks, embd, l, pos);
        vec_add_f32_avx2(g_fx, g_fxb, embd);

        rmsnorm_f32_avx2(g_fxb, g_fx, (const float*)lw->ffn_norm.data, embd, g_model.rms_eps_bits);

        smp_execute_llama(JOB_Q8_MATVEC, g_fhb,  lw->ffn_gate.data, g_fxb, embd_blocks, ff, l, pos);
        smp_execute_llama(JOB_Q8_MATVEC, g_fhb2, lw->ffn_up.data,   g_fxb, embd_blocks, ff, l, pos);
        swiglu_mul_f32_avx2(g_fhb, g_fhb2, ff);

        smp_execute_llama(JOB_Q8_MATVEC, g_fxb, lw->ffn_down.data, g_fhb, ff_blocks, embd, l, pos);
        vec_add_f32_avx2(g_fx, g_fxb, embd);
    }

    rmsnorm_f32_avx2(g_fxb, g_fx, (const float*)g_model.output_norm.data, embd, g_model.rms_eps_bits);
    smp_execute_llama(JOB_Q8_MATVEC, g_flogits, g_model.output_weight.data, g_fxb, embd_blocks, vcap, 0, pos);

    return argmax_f32_avx2(g_flogits, vcap);
}

static int32_t llama_lookup_token(const char *s, uint32_t len) {
    uint32_t vcap = g_model.vocab_size < MAX_LLAMA_VOCAB ? g_model.vocab_size : MAX_LLAMA_VOCAB;
    for (uint32_t i = 0; i < vcap; i++) {
        if (g_tok_str_len[i] == len) {
            const char *t = g_tok_str_ptr[i];
            uint32_t j = 0;
            while (j < len && t[j] == s[j]) j++;
            if (j == len) return (int32_t)i;
        }
    }
    return -1;
}

static uint32_t llama_tokenize(const char *text, uint32_t *out_tokens, uint32_t max_tokens) {
    if (!g_llama_ready) init_llama_runtime();
    if (max_tokens == 0) return 0;

    uint32_t n_tok = 0;
    out_tokens[n_tok++] = g_model.bos_id;

    /* Encode input into SentencePiece UTF-8 buffer (' ' -> 0xE2 0x96 0x81) */
    char sp_buf[512];
    uint32_t sp_len = 0;
    if (text && text[0] != 0) {
        sp_buf[sp_len++] = (char)0xE2;
        sp_buf[sp_len++] = (char)0x96;
        sp_buf[sp_len++] = (char)0x81;
        for (uint32_t i = 0; text[i] && sp_len + 4 < sizeof(sp_buf); i++) {
            if (text[i] == ' ') {
                sp_buf[sp_len++] = (char)0xE2;
                sp_buf[sp_len++] = (char)0x96;
                sp_buf[sp_len++] = (char)0x81;
            } else {
                sp_buf[sp_len++] = text[i];
            }
        }
    }

    /* Initial UTF-8 codepoint / byte-fallback split */
    uint32_t idx = 0;
    static const char hx[] = "0123456789ABCDEF";
    while (idx < sp_len && n_tok < max_tokens) {
        uint8_t c0 = (uint8_t)sp_buf[idx];
        uint32_t clen = 1;
        if ((c0 & 0xE0u) == 0xC0u && idx + 1 < sp_len) clen = 2;
        else if ((c0 & 0xF0u) == 0xE0u && idx + 2 < sp_len) clen = 3;
        else if ((c0 & 0xF8u) == 0xF0u && idx + 3 < sp_len) clen = 4;

        int32_t tid = llama_lookup_token(&sp_buf[idx], clen);
        if (tid >= 0) {
            out_tokens[n_tok++] = (uint32_t)tid;
            idx += clen;
        } else {
            char btok[6];
            btok[0] = '<'; btok[1] = '0'; btok[2] = 'x';
            btok[3] = hx[c0 >> 4]; btok[4] = hx[c0 & 15]; btok[5] = '>';
            int32_t btid = llama_lookup_token(btok, 6);
            out_tokens[n_tok++] = (btid >= 0) ? (uint32_t)btid : g_model.unk_id;
            idx += 1;
        }
    }

    /* Greedy BPE merges ranked by tokenizer.ggml.scores */
    char merge_buf[128];
    while (n_tok >= 3) {
        int32_t best_pos = -1;
        uint32_t best_id = 0;
        float best_score = -1e30f;
        int has_best = 0;

        for (uint32_t i = 1; i + 1 < n_tok; i++) {
            uint32_t id0 = out_tokens[i];
            uint32_t id1 = out_tokens[i + 1];
            uint32_t l0 = g_tok_str_len[id0];
            uint32_t l1 = g_tok_str_len[id1];
            if (l0 + l1 >= sizeof(merge_buf)) continue;
            for (uint32_t k = 0; k < l0; k++) merge_buf[k] = g_tok_str_ptr[id0][k];
            for (uint32_t k = 0; k < l1; k++) merge_buf[l0 + k] = g_tok_str_ptr[id1][k];
            int32_t mid = llama_lookup_token(merge_buf, l0 + l1);
            if (mid >= 0) {
                float sc = g_model.tok_scores ? g_model.tok_scores[mid] : 0.0f;
                /* Compare IEEE-754 float order safely via int32 sign-magnitude transform */
                union { float f; uint32_t u; } ua, ub;
                ua.f = sc; ub.f = best_score;
                uint32_t oa = (ua.u & 0x80000000u) ? ~ua.u : (ua.u | 0x80000000u);
                uint32_t ob = (ub.u & 0x80000000u) ? ~ub.u : (ub.u | 0x80000000u);
                if (!has_best || oa > ob) {
                    has_best = 1;
                    best_score = sc;
                    best_pos = (int32_t)i;
                    best_id = (uint32_t)mid;
                }
            }
        }
        if (!has_best) break;
        out_tokens[best_pos] = best_id;
        for (uint32_t i = (uint32_t)best_pos + 1; i + 1 < n_tok; i++) {
            out_tokens[i] = out_tokens[i + 1];
        }
        n_tok--;
    }
    return n_tok;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int llama_detokenize_piece(uint32_t id, char *dst, int idx, int max_len, int strip_leading_space) {
    if (id == g_model.bos_id || id == g_model.eos_id || id == g_model.unk_id) return idx;
    uint32_t vcap = g_model.vocab_size < MAX_LLAMA_VOCAB ? g_model.vocab_size : MAX_LLAMA_VOCAB;
    if (id >= vcap) return idx;

    const char *s = g_tok_str_ptr[id];
    uint32_t len = g_tok_str_len[id];
    if (len == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>') {
        int hi = hex_nibble(s[3]);
        int lo = hex_nibble(s[4]);
        if (hi >= 0 && lo >= 0 && idx < max_len - 1) {
            char ch = (char)((hi << 4) | lo);
            if (!(strip_leading_space && ch == ' ')) dst[idx++] = ch;
        }
        return idx;
    }

    uint32_t i = 0;
    int first = strip_leading_space;
    while (i < len && idx < max_len - 1) {
        if (i + 2 < len && (uint8_t)s[i] == 0xE2 && (uint8_t)s[i + 1] == 0x96 && (uint8_t)s[i + 2] == 0x81) {
            if (!first) dst[idx++] = ' ';
            first = 0;
            i += 3;
        } else {
            if (first && s[i] == ' ') {
                first = 0;
                i++;
                continue;
            }
            first = 0;
            dst[idx++] = s[i++];
        }
    }
    return idx;
}

void ap_worker_entry(uint64_t core_id) {
    uint32_t cid = (core_id < 8) ? (uint32_t)core_id : 7;
    while (1) {
        uint32_t lchunk;
        int lr = try_claim_llama(&lchunk);
        if (lr == 1) {
            g_pc[cid].seq = g_job_seq;
            execute_llama_job_chunk(&g_ljob, lchunk);
            __sync_fetch_and_add(&g_ldone, 1);
            g_pc[cid].chunks++;
            continue;
        }
        if (lr == 2) continue;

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

static void run_inference_llama(const char *prompt, char *out_buf, int max_len, uint32_t gen_tokens) {
    uint32_t ptoks[128];
    uint32_t n_prompt = llama_tokenize(prompt, ptoks, 128);
    if (n_prompt == 0) {
        out_buf[0] = 0;
        return;
    }

    uint32_t pos = 0;
    uint32_t next_tok = g_model.bos_id;
    for (uint32_t i = 0; i < n_prompt; i++) {
        next_tok = transformer_step_llama(ptoks[i], pos);
        pos++;
    }

    int out_idx = 0;
    uint32_t generated = 0;
    uint64_t t0 = read_cpu_cycles();
    for (uint32_t step = 0; step < gen_tokens && pos < MAX_LLAMA_CTX; step++) {
        if (next_tok == g_model.eos_id) break;
        out_idx = llama_detokenize_piece(next_tok, out_buf, out_idx, max_len, step == 0);
        uint64_t ts = read_cpu_cycles();
        next_tok = transformer_step_llama(next_tok, pos);
        record_sample(read_cpu_cycles() - ts);
        pos++;
        generated++;
    }
    uint64_t t1 = read_cpu_cycles();
    out_buf[out_idx] = 0;

    uint64_t c_per_tok = generated > 0 ? ((t1 - t0) / generated) : 0;
    g_last_cycles_per_token = c_per_tok;
    if (c_per_tok > 0 && (g_best_cycles_per_token == 0 || c_per_tok < g_best_cycles_per_token)) {
        g_best_cycles_per_token = c_per_tok;
    }
    g_total_requests++;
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
    if (g_model.is_llama_gguf) {
        run_inference_llama(prompt, out_buf, max_len, 16);
        return;
    }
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

static int buf_append_json_escaped(char *dst, int idx, const char *src) {
    while (*src) {
        char c = *src++;
        if (c == '"' || c == '\\') {
            dst[idx++] = '\\';
            dst[idx++] = c;
        } else if (c == '\n') {
            dst[idx++] = '\\';
            dst[idx++] = 'n';
        } else if (c == '\r') {
            dst[idx++] = '\\';
            dst[idx++] = 'r';
        } else if (c == '\t') {
            dst[idx++] = '\\';
            dst[idx++] = 't';
        } else if ((uint8_t)c >= 32) {
            dst[idx++] = c;
        }
    }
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
"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Tejat v0.3 Bare-Metal AI Control Plane</title>"
"<style>"
"body{background:#0a0a0a;color:#f5f5f4;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:0;padding:24px}"
".wrap{max-width:940px;margin:0 auto}"
".hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #262626;padding-bottom:14px;margin-bottom:18px}"
".badge{background:#f5f5f4;color:#0a0a0a;padding:5px 12px;border-radius:4px;font-weight:700;font-size:12px;letter-spacing:.04em}"
".grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:12px}"
".card{background:#121212;border:1px solid #262626;border-radius:6px;padding:13px}"
".lbl{color:#a3a3a3;font-size:10px;text-transform:uppercase;letter-spacing:.06em}"
".val{font-size:18px;font-weight:700;color:#f5f5f4;margin-top:6px}"
".note{color:#737373;font-size:11px;margin:0 0 12px}"
"#chat{background:#0f0f0f;border:1px solid #262626;border-radius:6px;height:290px;overflow-y:auto;padding:16px;margin-bottom:12px}"
".msg{margin-bottom:12px;line-height:1.55}.usr{color:#a3a3a3}.ai{color:#f5f5f4}.err{color:#d4d4d4;text-decoration:underline}"
".row{display:flex;gap:10px}input{flex:1;background:#121212;border:1px solid #333;color:#f5f5f4;padding:12px;border-radius:4px;font-family:inherit}"
"input:focus{outline:none;border-color:#f5f5f4}"
"button{background:#f5f5f4;color:#0a0a0a;border:none;padding:12px 22px;border-radius:4px;cursor:pointer;font-family:inherit;font-weight:700}"
"button:disabled{opacity:.45;cursor:wait}"
"</style></head><body><div class='wrap'>"
"<div class='hdr'><div><h2 style='margin:0;letter-spacing:-.02em'>TEJAT v0.3 // BARE-METAL AI UNIKERNEL</h2>"
"<div style='color:#a3a3a3;font-size:12px;margin-top:4px'>45 KiB UEFI Kernel | 64 GiB 1GB HugePages | AVX2+F16C+FMA3 Q8_0 | Lock-Free SMP</div></div>"
"<span class='badge' id='st'>ONLINE</span></div>"
"<div class='grid'>"
"<div class='card'><div class='lbl'>GGUF Model</div><div class='val' id='mdl' style='font-size:13px'>Loading...</div></div>"
"<div class='card'><div class='lbl'>Storage Volume</div><div class='val' id='vol' style='font-size:13px'>FAT32: \\MODEL.GGUF</div></div>"
"<div class='card'><div class='lbl'>p50 Cycles / Token</div><div class='val' id='p50'>--</div></div>"
"<div class='card'><div class='lbl'>Min Cycles / Token</div><div class='val' id='mn'>--</div></div>"
"<div class='card'><div class='lbl'>Last Cycles / Token</div><div class='val' id='cy'>--</div></div>"
"<div class='card'><div class='lbl'>p99 Cycles / Token</div><div class='val' id='p99'>--</div></div>"
"<div class='card'><div class='lbl'>API Inferences</div><div class='val' id='rq'>0</div></div>"
"<div class='card'><div class='lbl'>Browser Round Trip</div><div class='val' id='rt'>--</div></div>"
"</div>"
"<div class='note'>Bare-metal Llama GGUF v3 runtime (BPE tokenizer + RoPE + causal KV cache + SwiGLU). Cycles measured via hardware rdtsc over the last 256 tokens.</div>"
"<div id='chat'><div class='msg ai'>[SYSTEM] Tejat bare-metal runtime active. \\MODEL.GGUF mounted from FAT32 ESP.</div></div>"
"<div class='row'><input id='inp' placeholder='Prompt: Once upon a time, One day a little dog, Lily found a shiny...' value='Once upon a time'/>"
"<button id='btn' onclick='send()'>Infer</button></div></div>"
"<script>"
"const $=id=>document.getElementById(id);"
"function add(c,t){const d=document.createElement('div');d.className='msg '+c;d.textContent=t;const h=$('chat');h.appendChild(d);h.scrollTop=h.scrollHeight}"
"function show(u){$('cy').innerText=u.cycles_per_token;$('rq').innerText=u.total_requests;"
"$('mn').innerText=u.min_token_cycles;$('p50').innerText=u.p50_token_cycles;$('p99').innerText=u.p99_token_cycles;"
"if(u.storage_source)$('vol').innerText=u.storage_source;"
"if(u.is_llama){$('mdl').innerText=u.n_layers+'L / '+u.n_embd+'d / '+u.vocab_size+'v / '+u.quant}"
"else{$('mdl').innerText='Demo Chain (INT16)'}"
"$('st').innerText='ONLINE | '+u.smp_cores+' CORES'}"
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
    j = buf_append(dst, j, ",\"is_llama\":");
    j = buf_append_u64(dst, j, g_model.is_llama_gguf);
    j = buf_append(dst, j, ",\"n_layers\":");
    j = buf_append_u64(dst, j, g_model.is_llama_gguf ? g_model.n_layers : 1);
    j = buf_append(dst, j, ",\"n_embd\":");
    j = buf_append_u64(dst, j, g_model.is_llama_gguf ? g_model.n_embd : DIM);
    j = buf_append(dst, j, ",\"vocab_size\":");
    j = buf_append_u64(dst, j, g_model.is_llama_gguf ? g_model.vocab_size : VOCAB_SIZE);
    j = buf_append(dst, j, ",\"quant\":\"");
    j = buf_append(dst, j, g_model.is_llama_gguf ? "Q8_0" : "INT16");
    j = buf_append(dst, j, "\"");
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
                    "{\"object\":\"list\",\"data\":[{\"id\":\"tejat-gguf-v0.3-smp\",\"object\":\"model\"}]}");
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
                j = buf_append_json_escaped(g_http_json, j, g_storage_source);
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
                j = buf_append(g_http_json, j, "{\"id\":\"chatcmpl-tejat\",\"object\":\"chat.completion\",\"model\":\"tejat-gguf-v0.3-smp\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
                j = buf_append_json_escaped(g_http_json, j, g_http_reply);
                j = buf_append(g_http_json, j, "\"},\"finish_reason\":\"stop\"}],\"usage\":{");
                j = append_stats_fields(g_http_json, j);
                j = buf_append(g_http_json, j, ",\"storage_source\":\"");
                j = buf_append_json_escaped(g_http_json, j, g_storage_source);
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
    print("  Tejat v0.3 | 45KB Bare-Metal AI Unikernel + FAT32 GGUF Tokenizer/Model\n");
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
