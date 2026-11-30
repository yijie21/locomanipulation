"""targeted_stancepick_20261130: the test's numbers and criteria (read only).

  python3 sp_eval.py <run dir>

Per scene: successes at 45 s of A, RD, RDT (60 episodes, chosen stance), the exact McNemar tests RDT vs A, RD vs A, RDT vs RD,
per level, wrong presses, falls; then the same scene's earlier ScaleBFM results on the same test episodes for comparison
(targeted_stance_20261130 start-at-stance, targeted_dex1_20261130 walk-in), and the entry's criterion per scene.
"""
import json, math, sys
from pathlib import Path
RUN = Path(sys.argv[1])
CTL = sys.argv[2] if len(sys.argv) > 2 else "scalebfm"  # sonic: targeted_stancepick_sonic_20261130 (no walk-in run)
T = Path("/workspace/code/locomanipulation-selfwm/outputs/targeted_20261130")
OLD = {"start-at-stance (targeted_stance)": T / "test_stance" / CTL}
if CTL == "scalebfm":
    OLD["walk-in (targeted_dex1)"] = T / "test_dex1"


def load(f):
    f = Path(f)
    return {(r["level"], int(r["index"])): r for r in map(json.loads, open(f))} if f.exists() else None


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def ok(r):
    return bool(r.get("success_45"))


chosen = json.loads((RUN / "chosen.json").read_text())["choice"]
for task in ("PianoPress", "ButtonPress", "ShelfPick"):
    R = {a: load(RUN / "test" / task / f"{task}_{a}.jsonl") for a in ("A", "RD", "RDT")}
    if any(v is None for v in R.values()):
        print(f"== {task}: missing rows"); continue
    keys = sorted(set(R["A"]) & set(R["RD"]) & set(R["RDT"]))
    print(f"== {task}: stance {chosen[task]}; rows A {len(R['A'])}, RD {len(R['RD'])}, RDT {len(R['RDT'])}; same episodes {len(keys) == 60}")
    print("   success: " + ", ".join(f"{a} {sum(ok(R[a][k]) for k in keys)}/{len(keys)}" for a in R))
    for x, y in (("RDT", "A"), ("RD", "A"), ("RDT", "RD")):
        b = sum(ok(R[x][k]) and not ok(R[y][k]) for k in keys); c = sum(ok(R[y][k]) and not ok(R[x][k]) for k in keys)
        print(f"   {x} vs {y}: {x} only {b}, {y} only {c}, diff {b - c:+d}, exact McNemar p {mcnemar(b, c):.4g}")
        if (x, y) == ("RDT", "A"):
            crit = (b - c) >= 10 and mcnemar(b, c) < 0.05
    for lv in sorted({k[0] for k in keys}):
        ks = [k for k in keys if k[0] == lv]
        print(f"   level {lv} (n {len(ks)}): " + ", ".join(f"{a} {sum(ok(R[a][k]) for k in ks)}" for a in R))
    if task != "ShelfPick":
        print("   wrong presses: " + ", ".join(f"{a} {sum(bool((R[a][k].get('press') or {}).get('wrong') is not None) for k in keys)}" for a in R))
    print("   fell: " + ", ".join(f"{a} {sum(R[a][k].get('fell') is not None for k in keys)}" for a in R))
    for nm, d in OLD.items():
        o = {a: load(d / task / f"{task}_{a}.jsonl") for a in ("A", "RD", "RDT")}
        if all(v is not None for v in o.values()):
            print(f"   earlier, {nm}: " + ", ".join(f"{a} {sum(ok(r) for r in o[a].values())}/{len(o[a])}" for a in o))
            for a in ("A", "RDT"):
                kk = [k for k in keys if k in o[a]]
                b = sum(ok(R[a][k]) and not ok(o[a][k]) for k in kk); c = sum(ok(o[a][k]) and not ok(R[a][k]) for k in kk)
                print(f"     paired {a} this stance vs {nm}: this only {b}, earlier only {c}, exact McNemar p {mcnemar(b, c):.4g}")
    print(f"   criterion (RDT - A >= +10 and p < 0.05): {crit}")
