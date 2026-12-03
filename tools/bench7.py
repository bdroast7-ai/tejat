import json, sys, time, urllib.request, statistics as st
N = int(sys.argv[1]); GAP = float(sys.argv[2]); SMP = int(sys.argv[3])
def get(p): return urllib.request.urlopen("http://127.0.0.1:8080" + p, timeout=10).read().decode()
try:
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
        data=b'{"prompt":"Every token"}', headers={"Content-Type": "application/json"})
    j = json.loads(urllib.request.urlopen(req, timeout=10).read().decode())
    print("POST reply:", repr(j["choices"][0]["message"]["content"])[:100])
except Exception as e:
    print("POST ERR", e)
floors = []; allr = []; prev = None; first = None; last = None; err = 0
zero = {k: 0 for k in range(1, SMP)}
for i in range(N):
    try: j = json.loads(get("/v1/bench"))
    except Exception: err += 1; time.sleep(GAP); continue
    r = j["runs"]; floors.append(min(r)); allr += r
    ch = j.get("chunks")
    if ch:
        if first is None: first = ch[:]
        if prev:
            for k in range(1, SMP):
                if ch[k] - prev[k] == 0: zero[k] += 1
        prev = ch; last = ch
    time.sleep(GAP)
if not floors: print("NO DATA, errors:", err); sys.exit(1)
sa = sorted(allr)
print("per-call floor (K):", " ".join(str(f // 1000) for f in floors))
print("calls %d err %d | floor min %d med %d | calls floor<60K: %d | all-run med %d p90 %d | runs>200K: %d/%d" % (
    len(floors), err, min(floors), int(st.median(floors)), sum(f < 60000 for f in floors),
    int(st.median(allr)), sa[int(len(sa) * 0.9)], sum(v > 200000 for v in allr), len(allr)))
if first and last:
    d = [last[k] - first[k] for k in range(4)]; t = sum(d) or 1
    print("chunk share over run (BSP est, c1, c2, c3) %%: %s" % " ".join("%.0f" % (100.0 * x / t) for x in d))
    print("calls where AP k took 0 chunks:", zero if zero else "n/a (no APs)")
else:
    print("no chunk counters in this build")
