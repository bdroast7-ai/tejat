#!/bin/bash
# Standard benchmark protocol. Usage: bash tools/bench_all.sh   (or: make bench)
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
OUT="results/bench_$(date +%Y%m%d_%H%M%S)_$(git rev-parse --short HEAD 2>/dev/null).log"
exec > >(tee "$OUT") 2>&1
make > /dev/null 2>&1 || { echo "BUILD FAILED"; exit 1; }
echo "commit: $(git rev-parse --short HEAD)  dirty files (excluding results/): $(git status --porcelain -- . ':!results' | wc -l)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
echo "kernel: $(uname -r)  qemu: $(qemu-system-x86_64 --version | head -n 1)"
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "protocol: smp1 and smp4, 3 interleaved reps, vCPUs pinned to host CPUs 0..N-1"
for rep in 1 2 3; do
  for cfg in "1|0" "4|0 1 2 3"; do
    n=${cfg%%|*}; map=${cfg#*|}
    echo "host before: $(vmstat 1 2 | tail -n 1 | awk '{print "runnable="$1" idle%="$15}')"
    bash tools/pin_bench4.sh "smp$n rep$rep" "$n" "$map" esp
  done
done
echo "saved: $OUT"
