# ai-os: a bare-metal AI unikernel (research prototype)

A UEFI application (`BOOTX64.EFI`, freestanding C + x86_64/AVX2 asm, about 30 KB) that boots
under QEMU/KVM, loads a GGUF-style model file from the FAT32 ESP, and runs a small
fixed-point transformer on the bare CPU with no OS underneath. It counts `rdtsc` cycles per
generated token and shows them in a built-in web UI.

## What this is NOT
- **The model is not a trained language model.** It is a deterministic token chain: a matched
  filter classifier, `next = token + 1`, and the last token wraps to 1. Output text is fixed demo
  text (for example it mentions "1GB huge pages"; that is just vocabulary, not a claim about the system).
  This project currently demonstrates execution latency, not model quality.
- **There is no network stack.** The path is browser -> Python proxy (`tools/proxy.py`) -> QEMU
  socket chardev -> guest UART. It is a serial-to-TCP bridge.
- Interrupts are masked (`cli`) and UEFI boot services are still active (`ExitBootServices` is not called).

## Model shape
DIM=256, 4 heads, FFN=256, vocab 64, max sequence 16, 12 generated tokens, int16 fixed point.
Each token runs 6 jobs (QKV+RoPE, attention, WO, FFN W1, W2, classifier), each split into 4 chunks
across cores.

## Measured results (one laptop, several sessions; treat as indicative)
Host: Intel i7-5600U (2 cores / 4 threads), QEMU/KVM, vCPUs pinned to host CPUs 0..N-1, desktop
session (Chrome, VS Code) running. Metric: median of the per-call floor (best of 8 back-to-back
inferences per call, 60 calls per boot), thousands of cycles per token.

| config | before SMP fix | after SMP fix |
|---|---|---|
| 4 vCPUs (3 boots) | 83.9K / 82.8K / 82.8K | 38.3K / 38.6K / 38.7K |
| 2 vCPUs (2 boots) | 68.6K / 70.7K | 40.6K / 40.5K |
| 1 vCPU (2 boots) | 68.0K / 68.4K | 67.3K / 67.8K |

- 1 vCPU -> 4 vCPUs after the fix: about 1.7-1.75x on the floor metric (1.76x in the first session; 1.71x, 1.72x, 1.75x from three `make bench` reps).
- The "before" numbers were slow because worker cores permanently fell behind a 64-slot job ring
  and stopped contributing (observed with per-core chunk counters in a diagnostic build; neither that build nor the "before" build is in this repo, so the "before" column cannot be re-run from this history). The fix uses a single in-flight
  job with a CAS ticket.
- **The floor is a best case, not a typical case.** Across 22 post-fix 4-vCPU boots (counted from saved terminal output), 20 had a floor median of 38.3-39.6K and 2 had 51K and 55K (host was busy; cause not confirmed). The all-run median ranged 39-62K, p90 68-248K, and 11-54 of 480 runs exceeded 200K cycles. The floor repeated much better than the tail did. Two builds differing only in UI text and two vocab strings were compared 3 times with alternating order: floors within 3%, tails overlapping. The tail is not yet explained
  (host preemption is a hypothesis, not tested). A worker preempted after claiming a chunk still stalls the whole job.
- `cycles/token` covers compute only. The end-to-end HTTP request over the serial bridge took about 60-130 ms in our runs (inference was roughly 0.15 ms of that), so "sub-ms" in the demo text refers to token generation, not request latency.
- The host has only 2 physical cores, which may explain why 4 vCPUs gain little over 2 (hypothesis, not tested on a machine with more cores).
- Not yet measured: a proper p99 (needs more than 256 samples), more than one machine, and a comparison against an established runtime such as llama.cpp (the baseline below uses our own engine).

Raw notes: `results/session1_notes.md` (transcribed by hand) and one example `make bench` log, `results/bench_*.log`, produced at commit `a79f2b5` of a private development history that is not part of this repo.

## Linux baseline (same engine, same asm)
`baseline/` builds a Linux userspace program from the same engine code. `baseline/extract.py` copies the engine out of `src/boot.c` at build time (it aborts unless each anchor matches exactly once, and if any UEFI/UART symbol leaks in). `src/matmul_avx2.asm` is assembled unchanged as elf64 and called through clang's `ms_abi` attribute. Worker pthreads are pinned to host CPUs and run the same `ap_worker_entry` spin/CAS loop as the guest; the main thread acts as the BSP.

Differences from the guest: the model is read with `fread` into a 4096-aligned buffer; `rdtsc` is inline instead of a call; Linux 6.19 scheduling instead of a bare UEFI app; and the guest runs inside QEMU/KVM while the baseline does not, so the comparison mixes OS and virtualization effects and cannot separate them. It is not a futex/condvar dispatch design. It compares against our own engine, not llama.cpp or another established runtime.

Correctness check (`baseline check`): hashes of the logits and hidden state after every step are identical at 1, 2 and 4 threads and across 20 repeats at 4 threads, and the generated text equals the guest's `POST reply`. The hashes are not compared with the guest (that would need a guest change), and the text check is weak because the model is a `token + 1` chain.

Protocol: 60 calls x 8 runs, 300 ms gap, 3 reps, variant order rotated per rep, pinned to CPUs 0..N-1, same i7-5600U laptop with Chrome and VS Code running. G = guest in QEMU/KVM, S = baseline sleeping in the gap, P = baseline spinning in the gap. Values are K TSC cycles per token (TSC ticks, not core-clock cycles), median of per-call floors, one value per rep:

| config | G (guest) | S (Linux, sleep gap) | P (Linux, spin gap) |
|---|---|---|---|
| 1 core | 67.2 / 67.1 / 67.4 | 65.5 / 65.6 / 65.8 | 65.3 / 65.4 / 65.4 |
| 4 cores | 38.2 / 38.2 / 38.7 | 38.3 / 38.3 / 38.5 | 38.4 / 37.9 / 38.6 |

Runs over 200K cycles, out of 480 per rep:

| config | G | S | P |
|---|---|---|---|
| 1 core | 9 / 7 / 36 | 10 / 11 / 5 | 4 / 8 / 3 |
| 4 cores | 4 / 11 / 16 | 5 / 14 / 15 | 7 / 12 / 15 |

What this shows:
- **At 4 cores the floors of all three variants agree within about 2%.** On this machine and this workload, the unikernel shows no compute-floor advantage over pinned Linux threads. This repo does not claim one.
- **1 to 4 cores gives about 1.75x in the guest and about 1.7x in the baseline.**
- **Tails exist in both environments.** The 4-core p90 ranged 58-78K (G), 53-63K (S) and 57-77K (P). The baseline's tail is not better than the guest's, so the "deterministic latency" idea is not supported by these data. It remains untested on isolated or quiet cores.
- **At 1 core the guest floor is consistently about 2-3% above the baseline's** (all 3 reps). The cause is unknown; candidate explanations (nested-paging cost, code layout, the `ms_abi` shim) are untested. The guest's 36 slow runs in rep 3 coincided with the lowest host idle of the session (observed, not explained).
- **Host load** is a single `vmstat` sample before each run (runnable 0-19, idle 53-87%), not a measurement during it. The guest's 300 ms gap includes the HTTP round trip and the baseline's does not.
- **Provenance.** Log: `results/baseline_cmp_20261203_214025_7002a37.log`. It was produced at commit `7002a37` while `baseline/` was still untracked (the log header shows 1 dirty file). The code is committed afterwards; `baseline/build.sh` was later amended only to create its directories and generate the model file.

Reproduce: `make`, then `bash baseline/build.sh`, then `bash baseline/bench_all.sh` (~11 min; it calls `tools/pin_bench4.sh`, which kills any QEMU on the machine). Correctness check: `baseline/build/baseline check baseline/build/model.gguf 4 0,1,2,3`.

## Build and run (Kali/Debian-like; untested on other systems)
Needs: clang, lld (`ld.lld`), nasm, python3, qemu-system-x86_64, OVMF (`/usr/share/ovmf/OVMF.fd`).

    make
    python3 tools/proxy.py &        # serves http://127.0.0.1:8080
    qemu-system-x86_64 -machine q35 -m 2G -smp 4 -enable-kvm -cpu host \
      -bios /usr/share/ovmf/OVMF.fd -drive format=raw,file=fat:rw:esp \
      -chardev socket,id=api,host=127.0.0.1,port=9001,server=on,wait=off \
      -device isa-serial,chardev=api,iobase=0x3e8,irq=5 -serial file:guest.log

Benchmark: `make bench` (builds, then 3 interleaved reps each of 1 and 4 vCPUs pinned to host CPUs 0..N-1; saves host info and results to `results/bench_<time>_<commit>.log`). Single run: `bash tools/pin_bench4.sh "label" 4 "0 1 2 3" esp`.

**Warnings for `make bench` / `tools/pin_bench4.sh` / `baseline/bench_all.sh`:** the script runs `pkill -f qemu-system-x86_64` and `pkill -f tools/proxy.py`, which kills ANY QEMU on the machine, so do not run it next to other VMs. It needs `/dev/kvm` access, `taskset`, `vmstat`, `lscpu`, and at least as many host CPUs as vCPUs (it pins to host CPUs 0..N-1).

## Endpoints
`GET /`, `/v1/models`, `/v1/stats`, `/v1/bench`; `POST /v1/chat/completions`.

## Known limitations / roadmap
1. Real networking (virtio-net) instead of the serial bridge.
2. A real trained checkpoint and tokenizer.
3. Multi-boot best-of-N and p99; a tail-latency test on quiet/isolated cores for both guest and baseline.
4. Explain the latency tail; consider `ExitBootServices`.
5. Token strings are capped at 15 bytes; the generator now asserts on longer ones.

License: MIT (see `LICENSE`).
