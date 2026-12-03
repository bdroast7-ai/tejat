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
- Not yet measured: a Linux/pthreads baseline on the same engine, a proper p99 (needs more than 256 samples), more than one machine.

Raw notes: `results/session1_notes.md` (transcribed by hand) and one example `make bench` log, `results/bench_*.log`, produced at commit `a79f2b5` of a private development history that is not part of this repo.

## Build and run (Kali/Debian-like; untested on other systems)
Needs: clang, lld (`ld.lld`), nasm, python3, qemu-system-x86_64, OVMF (`/usr/share/ovmf/OVMF.fd`).

    make
    python3 tools/proxy.py &        # serves http://127.0.0.1:8080
    qemu-system-x86_64 -machine q35 -m 2G -smp 4 -enable-kvm -cpu host \
      -bios /usr/share/ovmf/OVMF.fd -drive format=raw,file=fat:rw:esp \
      -chardev socket,id=api,host=127.0.0.1,port=9001,server=on,wait=off \
      -device isa-serial,chardev=api,iobase=0x3e8,irq=5 -serial file:guest.log

Benchmark: `make bench` (builds, then 3 interleaved reps each of 1 and 4 vCPUs pinned to host CPUs 0..N-1; saves host info and results to `results/bench_<time>_<commit>.log`). Single run: `bash tools/pin_bench4.sh "label" 4 "0 1 2 3" esp`.

**Warnings for `make bench` / `tools/pin_bench4.sh`:** the script runs `pkill -f qemu-system-x86_64` and `pkill -f tools/proxy.py`, which kills ANY QEMU on the machine, so do not run it next to other VMs. It needs `/dev/kvm` access, `taskset`, `vmstat`, `lscpu`, and at least as many host CPUs as vCPUs (it pins to host CPUs 0..N-1).

## Endpoints
`GET /`, `/v1/models`, `/v1/stats`, `/v1/bench`; `POST /v1/chat/completions`.

## Known limitations / roadmap
1. Real networking (virtio-net) instead of the serial bridge.
2. A real trained checkpoint and tokenizer.
3. Linux/pthreads comparison harness, multi-boot best-of-N and p99.
4. Explain the latency tail; consider `ExitBootServices`.
5. Token strings are capped at 15 bytes; the generator now asserts on longer ones.

License: MIT (see `LICENSE`).
