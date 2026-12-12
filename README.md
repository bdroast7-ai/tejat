# Tejat: Bare-Metal x86-64 UEFI AI Unikernel

![Build Status](https://github.com/bdroast7-ai/tejat/actions/workflows/build.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

![Tejat Bare-Metal UEFI Inference Demo](assets/demo1.gif)

A freestanding x86-64 UEFI unikernel (`BOOTX64.EFI`, ~45 KiB, freestanding C + NASM AVX2/F16C/FMA3 assembly) that boots directly on bare metal or under QEMU/KVM + OVMF with no underlying OS kernel, mounts a GGUF v3 model (`\MODEL.GGUF`) from the FAT32 EFI System Partition, and executes multi-core Llama transformer inference using lock-free atomic work-stealing across AP cores.

## Key Capabilities (v0.3)
- **Zero-OS Execution:** Boots directly from UEFI into 64-bit long mode with 64 GiB identity-mapped 1 GiB huge pages in `CR3`, unlocked 256-bit `YMM` registers, and INIT-SIPI-SIPI SMP bring-up across all online CPU cores (`cli` active on hot paths).
- **Real GGUF v3 Llama Engine:** Parses arbitrary GGUF v3 key-value metadata and tensor descriptors (`F32` norms + `Q8_0` 34-byte block weights), initializes an embedded SentencePiece BPE tokenizer/detokenizer (`tokenizer.ggml.tokens` + `tokenizer.ggml.scores`), and runs full multi-layer causal attention with RoPE, KV cache, and SwiGLU.
- **Hand-Tuned AVX2 + F16C + FMA3 Kernels (`src/matmul_avx2.asm`):**
  - `matvec_q8_0_avx2`: Fused on-the-fly FP16 scale decode (`vcvtph2ps`), INT8 sign-extension (`vpmovsxbd`), and 8-wide FMA (`vfmadd231ps`) dot products.
  - `rmsnorm_f32_avx2`, `rope_init_tables_avx2`, `rope_f32_avx2`, `attn_head_f32_avx2`, `swiglu_mul_f32_avx2`, and `argmax_f32_avx2`.
- **OpenAI-Compatible Control Plane:** Serves an embedded dark-monochrome browser dashboard (`GET /`), `GET /v1/models`, `GET /v1/stats`, `GET /v1/bench`, and `POST /v1/chat/completions` over serial UART (`COM2` `0x3E8`) bridged via `tools/proxy.py`.

## Verified Benchmark Results (`stories15M-Q8_0.gguf`)
Model: `stories15M-Q8_0.gguf` (`26,672,064` bytes, `57` tensors, `6` layers, `dim=288`, `ff=768`, `6` heads, `vocab=32,000`).  
Host: Intel Core i7-5600U (2 physical cores / 4 threads, measured TSC `2.5939 GHz`), pinned vCPUs/threads, greedy decoding (`"Once upon a time"` -> `", there was a little girl named Lily. She loved to play outside in..."` — exact token-for-token match with Python `Q8_0` reference):

| Configuration | Linux `baseline` p50 | Linux Throughput | Tejat Bare-Metal p50 | Tejat Throughput | Bare-Metal Advantage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 Core** (`CPU 1`) | 6,518,813 cyc/tok | 397.9 tok/s | 6,497,227 cyc/tok | 399.2 tok/s | **+0.3%** (compute parity) |
| **2 Physical Cores** (`CPU 1,2`) | 3,689,249 cyc/tok | 703.1 tok/s | 3,488,751 cyc/tok | 743.5 tok/s | **+5.4%** (`1.86x` scaling) |
| **4 SMT Threads** (`CPU 0,1,2,3`) | 3,378,996 cyc/tok | 767.6 tok/s | 2,746,661 cyc/tok | **944.4 tok/s** | **+18.7%** (`1,028.7 tok/s` min) |

## Build and Run
Dependencies: `clang`, `lld` (`ld.lld`), `nasm`, `python3`, `qemu-system-x86_64`, OVMF (`/usr/share/ovmf/OVMF.fd`).

    # 1. Build 45 KiB UEFI unikernel (esp/EFI/BOOT/BOOTX64.EFI) + demo model.gguf
    make

    # 2. Build Linux userspace baseline & CLI model inspector
    bash baseline/build.sh
    ./baseline/build/baseline inspect /path/to/stories15M-Q8_0.gguf
    taskset -c 1,2 ./baseline/build/baseline llama /path/to/stories15M-Q8_0.gguf 2 1,2 "Once upon a time" 32

    # 3. Boot any supported Q8_0 Llama GGUF model on bare-metal UEFI in QEMU/KVM
    cp /path/to/stories15M-Q8_0.gguf esp/MODEL.GGUF
    python3 tools/proxy.py &
    qemu-system-x86_64 -machine q35 -m 2G -smp 4 -enable-kvm -cpu host \
      -bios /usr/share/ovmf/OVMF.fd -drive format=raw,file=fat:rw:esp \
      -chardev socket,id=api,host=127.0.0.1,port=9001,server=on,wait=off \
      -device isa-serial,chardev=api,iobase=0x3e8,irq=5 -serial file:guest.log

License: MIT (see `LICENSE`).

## Commercial Engineering & Custom Porting

Tejat's core UEFI runtime, AVX2 Q8_0 inference kernel, and benchmarking suite are open source under the MIT License.

For organizations building dedicated edge-AI appliances or bare-metal embedded systems, paid engineering and support services are available:
- **Board & Firmware Bring-Up:** Porting to custom x86-64 industrial boards, mini-PCs, and headless appliances.
- **SIMD & Model Optimization:** Custom `AVX-512` / `FMA3` kernels and domain-specific GGUF packaging.
- **Air-Gapped Edge Deployment:** Turnkey offline inference setups without cloud dependencies.

Contact via GitHub profile (`@bdroast7-ai`) for consulting and custom hardware inquiries.
