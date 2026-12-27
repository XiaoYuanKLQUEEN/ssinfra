import json, re
from pathlib import Path
import pyarrow.parquet as pq

RAW = Path("/data/projects/guojiamei/ssinfra/training/raw")
t = pq.read_table(RAW / "socsci_00.parquet")
seen = set()
for i in range(0, t.num_rows, 2000):
    sid = t["study_id"][i].as_py()
    if sid in seen:
        continue
    seen.add(sid)
    resp = t["response"][i].as_py()
    stim = str(t["stimuli"][i].as_py())
    prm = str(t["prompt"][i].as_py())
    print(f"=== STUDY {sid} | resp={resp!r} | len_stim={len(stim)} ===")
    print("STIM TAIL:", stim[-600:])
    print("PROMPT TAIL:", prm[-350:])
    if len(seen) >= 6:
        break

print("\n=== ALL DOWNLOADED FILES ===")
for f in sorted(RAW.iterdir()):
    print(f"  {f.name:28s} {f.stat().st_size/1e6:6.1f} MB")

print("\n=== PSYCH101 EXPS ACROSS SLICES ===")
for p in sorted(RAW.glob("psych101_slice_*.bin")):
    if p.stat().st_size < 10000:
        continue
    raw = p.read_bytes().decode("utf-8", errors="ignore")
    lines = [ln for ln in raw.splitlines()[1:-1] if ln.strip().startswith("{")]
    exps = {}
    for ln in lines:
        try:
            obj = json.loads(ln)
            e = obj.get("experiment", "?")
            if e not in exps:
                exps[e] = obj.get("text", "")[:350]
        except Exception:
            pass
    print(f"  {p.name}: {len(lines)} lines, exps={list(exps.keys())}")
    for ek, txt in list(exps.items())[:1]:
        matches = re.findall(r"<<([^>]{1,12})>>", txt)
        print(f"    sample({ek}) choices={matches[:5]} | {txt[:220]!r}")
