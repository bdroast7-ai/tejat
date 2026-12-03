#!/bin/bash
# Guest vs Linux-baseline comparison. Usage: bash baseline/bench_all.sh
# WARNING: tools/pin_bench4.sh kills ANY qemu-system-x86_64 / tools/proxy.py on this machine.
cd "$(dirname "$0")/.." || exit 1
B=baseline/build/baseline; M=baseline/build/model.gguf
mkdir -p results
OUT="results/baseline_cmp_$(date +%Y%m%d_%H%M%S)_$(git rev-parse --short HEAD 2>/dev/null).log"
exec > >(tee "$OUT") 2>&1
TMPD=$(mktemp -d)
echo "commit: $(git rev-parse --short HEAD 2>/dev/null)  dirty files (excluding results/): $(git status --porcelain -- . ':!results' | wc -l)"
echo "cpu: $(lscpu | grep 'Model name' | sed 's/.*: *//')"
echo "kernel: $(uname -r)  qemu: $(qemu-system-x86_64 --version | head -n 1)  clang: $(clang --version | head -n 1)"
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
echo "protocol: 60 calls x 8 runs, 300 ms gap, 3 reps, variant order rotated per rep, pinned to CPUs 0..N-1"
echo "variants: G = guest in QEMU/KVM; S = Linux baseline sleeping in gap; P = Linux baseline spinning in gap"
echo "note: guest gap also includes the HTTP round trip; baseline gap does not"
orders=("G S P" "S P G" "P G S")
for rep in 1 2 3; do
  for n in 1 4; do
    if [ "$n" = 1 ]; then gmap="0"; bcpu="0"; else gmap="0 1 2 3"; bcpu="0,1,2,3"; fi
    for v in ${orders[$((rep-1))]}; do
      echo "host before: $(vmstat 1 2 | tail -n 1 | awk '{print "runnable="$1" idle%="$15}')"
      f="$TMPD/n${n}_${v}_rep${rep}.txt"
      case $v in
        G) echo "## GUEST smp$n rep$rep"
           bash tools/pin_bench4.sh "smp$n rep$rep" "$n" "$gmap" esp 2>&1 | tee "$f" ;;
        S) echo "## BASE sleep-gap n$n rep$rep"
           BASELINE_GAP=sleep timeout 180 "$B" bench "$M" "$n" "$bcpu" 60 8 300 2>&1 | tee "$f" ;;
        P) echo "## BASE spin-gap n$n rep$rep"
           BASELINE_GAP=spin timeout 180 "$B" bench "$M" "$n" "$bcpu" 60 8 300 2>&1 | tee "$f" ;;
      esac
    done
  done
done
echo
echo "===== SUMMARY (floor = min per call; med = median of per-call floors; K cycles/token) ====="
for n in 1 4; do for v in G S P; do for rep in 1 2 3; do
  f="$TMPD/n${n}_${v}_rep${rep}.txt"
  line=$(grep -m1 '^calls ' "$f" 2>/dev/null)
  echo "n=$n $v rep$rep: ${line:-NO DATA}"
done; done; done
echo "saved: $OUT"
rm -rf "$TMPD"
