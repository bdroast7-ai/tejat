# Session 1 notes (transcribed by hand from terminal output; not machine-saved)
Host: i7-5600U (2C/4T laptop), QEMU/KVM, vCPUs pinned to host CPUs 0..N-1,
desktop session (Chrome, VS Code) running. Metric: per-call floor median,
cycles/token (K = thousands), 60 calls x 8 runs per boot. Model = deterministic demo chain.

| config | bak6 (before) | fix (after) |
|---|---|---|
| smp4 reps 1/2/3 | 83.9K / 82.8K / 82.8K | 38.3K / 38.6K / 38.7K |
| smp2 reps 1/2   | 68.6K / 70.7K         | 40.6K / 40.5K |
| smp1 reps 1/2   | 68.0K / 68.4K         | 67.3K / 67.8K |

Tail (smp4 fix): all-run p90 80-91K vs median 40-42K; 12-23 of 480 runs >200K. Not yet explained.

## Release-0 interleaved smp4, fix vs rc (rc = fix + banner text + 2 vocab strings; rc always ran second)
| rep | fix floor med | rc floor med | fix p90 / >200K | rc p90 / >200K |
|---|---|---|---|---|
| 1 | 51.1K | 55.3K | 120K / 34 | 248K / 54 |
| 2 | 39.3K | 38.9K | 100K / 26 | 117K / 37 |
| 3 | 38.6K | 38.9K | 101K / 19 | 103K / 22 |
Host was busy in rep 1 (9 runnable tasks seen in /proc/loadavg afterwards). Tail difference vs order effect: unresolved.

## Order-alternated fix vs rc, smp4 (1st / 2nd): floor med 38.3/38.6, 38.5/38.6, 39.1/39.6 (rc first in reps 1,3)
p90 67.8/71.9, 86.3/83.6, 106.6/86.7 ; >200K 11/11, 19/17, 26/16. Conclusion: builds equivalent within noise.

## make bench (commit a79f2b5), smp1 vs smp4 floor med: 67.2/39.2, 67.3/39.0, 67.9/38.8 (1.71-1.75x)
smp4 p90 91-112K, runs>200K 25/29/29 of 480. Full log: results/bench_20261203_000136_a79f2b5.log
