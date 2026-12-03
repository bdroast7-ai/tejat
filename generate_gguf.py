import struct
import math

DIM = 256
N_HEADS = 4
HEAD_DIM = 64
FFN_DIM = 256
VOCAB_SIZE = 64
TOK_STR_LEN = 16

VOCAB = [
    "<bos>", "The", " future", " of", " AI", " is", " bare-metal", " unikernels",
    " running", " directly", " on", " Ring-0", " silicon", " with", " zero", " OS",
    " overhead.", " By", " eliminating", " Linux", " syscalls,", " context", " switches,", " and",
    " page-table", " jitter,", " our", " AVX2", " matrix", " engine", " saturates", " all",
    " physical", " CPU", " cores", " in", " lockstep", " parallel", " execution.", " Every",
    " token", " streams", " at", " deterministic", " sub-ms", " latency", " through", " 1GB",
    " huge", " pages.", " Welcome", " to", " the", " next", " era", " of",
    " autonomous", " infra.", " Fast.", " Pure.", " Unstoppable.", " Ready.", " Now.", " "
]

def pack_str(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b

def isqrt32(n):
    if n <= 0:
        return 1
    x = n
    y = (x + 1) >> 1
    while y < x:
        x = y
        y = (x + n // x) >> 1
    return x if x > 0 else 1

def rmsnorm_sim(x, w):
    ss = sum(int(a) * int(a) for a in x)
    mean_sq = (ss >> 8) + 1
    rms = isqrt32(mean_sq)
    inv_rms = 65536 // rms
    out = []
    for i in range(DIM):
        sc = (x[i] * w[i]) >> 8
        out.append((sc * inv_rms) >> 16)
    return out

def matvec_sim(w, x, rows):
    out = []
    for r in range(rows):
        row_off = r * DIM
        acc = 0
        for c in range(DIM):
            acc += w[row_off + c] * x[c]
        val = acc >> 8
        if val > 32767: val = 32767
        if val < -32768: val = -32768
        out.append(val)
    return out

def make_gguf():
    tensors = []

    # 1. Orthogonal multi-harmonic tok_emb [VOCAB_SIZE, DIM]
    tok_emb = []
    for v in range(VOCAB_SIZE):
        for d in range(DIM):
            h1 = math.sin((v + 1) * (d + 1) * 0.317)
            h2 = math.cos((v + 3) * (d + 5) * 0.613)
            val = int(round((h1 + h2) * 64))
            tok_emb.append(val)
    tensors.append(("tok_emb", [VOCAB_SIZE, DIM], tok_emb))

    # 2..3. rms_att_w, rms_ffn_w [DIM]
    rms_att_w = [256 for _ in range(DIM)]
    rms_ffn_w = [256 for _ in range(DIM)]
    tensors.append(("rms_att_w", [DIM], rms_att_w))
    tensors.append(("rms_ffn_w", [DIM], rms_ffn_w))

    # 4..5. rope_cos, rope_sin [HEAD_DIM // 2]
    rope_cos = []
    rope_sin = []
    for i in range(HEAD_DIM // 2):
        theta = 1.0 / (10000.0 ** ((2.0 * i) / HEAD_DIM))
        rope_cos.append(int(round(math.cos(theta) * 256)))
        rope_sin.append(int(round(math.sin(theta) * 256)))
    tensors.append(("rope_cos", [HEAD_DIM // 2], rope_cos))
    tensors.append(("rope_sin", [HEAD_DIM // 2], rope_sin))

    # 6..9. wq, wk, wv, wo [DIM, DIM]
    wq, wk, wv, wo = [], [], [], []
    for r in range(DIM):
        for c in range(DIM):
            wq.append(128 if r == c else int(round(math.cos((r - c) * 0.17 + 0.1) * 4)))
            wk.append(128 if r == c else int(round(math.cos((r - c) * 0.17 + 0.2) * 4)))
            wv.append(64  if r == c else int(round(math.cos((r - c) * 0.17 + 0.3) * 2)))
            wo.append(64  if r == c else int(round(math.cos((r - c) * 0.17 + 0.4) * 2)))
    tensors.append(("wq", [DIM, DIM], wq))
    tensors.append(("wk", [DIM, DIM], wk))
    tensors.append(("wv", [DIM, DIM], wv))
    tensors.append(("wo", [DIM, DIM], wo))

    # 10..11. w1, w2 [FFN_DIM, DIM]
    w1, w2 = [], []
    for r in range(FFN_DIM):
        for c in range(DIM):
            w1.append(96 if r == c else int(round(math.sin((r + c) * 0.13 + 0.5) * 3)))
            w2.append(96 if r == c else int(round(math.sin((r + c) * 0.13 + 0.6) * 3)))
    tensors.append(("w1", [FFN_DIM, DIM], w1))
    tensors.append(("w2", [FFN_DIM, DIM], w2))

    # Simulate exact forward pass per token so w_cls[next_v] is the exact matched filter
    final_states = []
    for v in range(VOCAB_SIZE):
        x = list(tok_emb[v * DIM : (v + 1) * DIM])
        xb = rmsnorm_sim(x, rms_att_w)
        v_vec = matvec_sim(wv, xb, DIM)
        att_b = matvec_sim(wo, v_vec, DIM)
        x = [x[i] + att_b[i] for i in range(DIM)]
        xb = rmsnorm_sim(x, rms_ffn_w)
        hb = [max(0, val) for val in matvec_sim(w1, xb, FFN_DIM)]
        ffn_b = matvec_sim(w2, hb, DIM)
        x = [x[i] + ffn_b[i] for i in range(DIM)]
        final_states.append(x)

    # 12. w_cls [VOCAB_SIZE, DIM]: row `next_v` matches `final_states[v]`
    w_cls = [0] * (VOCAB_SIZE * DIM)
    for v in range(1, VOCAB_SIZE):
        next_v = 1 if v == VOCAB_SIZE - 1 else v + 1
        st = final_states[v]
        norm_sq = max(1, sum(s * s for s in st))
        scale = (256.0 * 140.0) / norm_sq
        for d in range(DIM):
            w_cls[next_v * DIM + d] = int(round(st[d] * scale))
    tensors.append(("w_cls", [VOCAB_SIZE, DIM], w_cls))

    # 13. tok_str [VOCAB_SIZE, TOK_STR_LEN // 2] packed as INT16 (16 bytes per token string)
    tok_str_i16 = []
    for s in VOCAB:
        b = s.encode('utf-8')
        assert len(b) <= TOK_STR_LEN - 1, 'token %r is %d bytes, max %d' % (s, len(b), TOK_STR_LEN - 1)
        b = b + b'\x00' * (TOK_STR_LEN - len(b))
        tok_str_i16.extend(struct.unpack('<8h', b))
    tensors.append(("tok_str", [VOCAB_SIZE, TOK_STR_LEN // 2], tok_str_i16))

    header = bytearray()
    header += b'GGUF'
    header += struct.pack('<I', 3)
    header += struct.pack('<Q', len(tensors))
    header += struct.pack('<Q', 2)

    header += pack_str("general.architecture")
    header += struct.pack('<I', 8)
    header += pack_str("llama")

    header += pack_str("llama.embedding_length")
    header += struct.pack('<I', 4)
    header += struct.pack('<I', DIM)

    offset = 0
    tensor_blobs = []
    for name, dims, data in tensors:
        header += pack_str(name)
        header += struct.pack('<I', len(dims))
        for d in dims:
            header += struct.pack('<Q', d)
        header += struct.pack('<I', 1)
        header += struct.pack('<Q', offset)

        blob = struct.pack(f'<{len(data)}h', *data)
        padded_len = (len(blob) + 31) & ~31
        blob += b'\x00' * (padded_len - len(blob))
        tensor_blobs.append(blob)
        offset += len(blob)

    while len(header) % 32 != 0:
        header += b'\x00'

    with open("model.gguf", "wb") as f:
        f.write(header)
        for blob in tensor_blobs:
            f.write(blob)

    print(f"[GGUF] Generated model.gguf ({len(header) + sum(len(b) for b in tensor_blobs)} bytes, {len(tensors)} tensors)")

if __name__ == "__main__":
    make_gguf()
