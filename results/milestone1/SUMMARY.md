# Milestone 1: Quiet / Isolated Core Tail-Latency Study (i7-5600U)

- **Topology (`lscpu -e`):** Core 0 = CPUs 0,2 | Core 1 = CPUs 1,3 (2 physical cores / 4 threads, 2.60 GHz base, 15W TDP).
- **Kernel Isolation:** `isolcpus=managed_irq,domain,1-3 nohz_full=1-3 rcu_nocbs=1-3 processor.max_cstate=1`, `scaling_governor=performance`, `no_turbo=1`.
- **Linux Baseline (`CPUs 1,2`, `sleep` gap, 2,400 runs):** min `48,421`, floor med `48,763`, p50 `49,292`, p90 `66,851`, p99 `72,448`, p99.9 `156,747`, max `313,820`, `>200K`: `1/2400` (0.04%), chunk share `50% / 49%`.
- **Tejat QEMU/KVM Guest (`CPUs 1,2`, 480 runs):** min `48,431`, floor med `48,794`, p50 `51,008`, p90 `76,187`, `>200K`: `1/480` (0.21%), chunk share `52% / 48%`.
- **Key Findings:**
  1. Pinning 1 thread per physical core (`1,2`) balances chunk share to ~50/50 and eliminates worker starvation (`0` zero-chunk calls).
  2. Core isolation cuts `>200K` spikes from `0.46%` (unisolated) to `0.04%` (isolated) on Linux.
  3. Tejat guest floor matches native Linux within 31 TSC ticks (`<0.07%`), while guest `p50`/`p90` shows ~3–14% hypervisor/VM-exit overhead to be eliminated in Milestone 4 (`ExitBootServices`).
