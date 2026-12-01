"""selfmodel_sonicdex1data_20261201's targeted evaluation (registered with the pre-registration; reads rows only).

  sdx_eval.py <run dir>
<run dir>/tg/stance/<task>_{RDT,RDTX}.jsonl: SONIC, Dex1, test 0-59, targeted_stancepick_sonic_20261130's stances and start
jitter; RDT = D_S (rerun), RDTX = D_Sx (D_S's recipe on the Dex1 body). The earlier rows: outputs/targeted_stancepick_sonic_
20261130/test/<task>/ (A = the direct command, no model; RDT = D_S). Same printout as selfmodel_dex1data_20261201's dx_eval.py
(its helpers are imported): the RDT rerun against the earlier rows; success (45 s) of A, RDT, RDTX; exact McNemar RDTX vs RDT,
RDTX vs A, RDT vs A by (level, index); per stage the tool point's landed - predicted z and 3-D miss (medians); for the presses
the entry tip depth and the target key fraction; then the three tasks pooled.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "selfmodel_dex1data_20261201"))
import dx_eval as X  # noqa: E402

OLD = "/workspace/code/locomanipulation-selfwm/outputs/targeted_stancepick_sonic_20261130/test/{t}"


def main(run):
    pool = {a: {} for a in ("A", "RDT", "RDTX")}
    for t in X.TASKS:
        od = OLD.format(t=t)
        G = {"A": X.rows(f"{od}/{t}_A.jsonl"), "RDT_old": X.rows(f"{od}/{t}_RDT.jsonl"),
             "RDT": X.rows(f"{run}/tg/stance/{t}_RDT.jsonl"), "RDTX": X.rows(f"{run}/tg/stance/{t}_RDTX.jsonl")}
        print(f"== stance {t}")
        N, O = G["RDT"], G["RDT_old"]
        if N and O:
            ks = sorted(set(N) & set(O))
            ds = sum(bool(N[k]["success_45"]) != bool(O[k]["success_45"]) for k in ks)
            de = sum([s.get("err_cm") for s in N[k]["stages"]] != [s.get("err_cm") for s in O[k]["stages"]] for k in ks)
            print(f"  reproduction RDT rerun vs the earlier rows: {len(ks)} common, success differs {ds}, stage errors differ {de}")
        for a in ("A", "RDT", "RDTX"):
            R = G[a]
            if not R:
                continue
            pool[a].update({(t,) + k: r for k, r in R.items()})
            line = f"  {a:4s}: success {sum(bool(r['success_45']) for r in R.values())}/{len(R)}"
            if a != "A":
                line += " | " + X.tip(R, "pregrasp") + "; " + X.tip(R, "entry")
                if t != "ShelfPick":
                    line += "; " + X.press(R)
            print(line)
        for x, y in (("RDTX", "RDT"), ("RDTX", "A"), ("RDT", "A")):
            if G[x] and G[y]:
                print(f"  {x} vs {y}: {x} only : {y} only = {X.mcn(G[x], G[y])}")
    print("== stance pooled (three tasks)")
    for a, R in pool.items():
        if R:
            print(f"  {a:4s}: success {sum(bool(r['success_45']) for r in R.values())}/{len(R)}")
    for x, y in (("RDTX", "RDT"), ("RDTX", "A"), ("RDT", "A")):
        if pool[x] and pool[y]:
            print(f"  {x} vs {y}: {x} only : {y} only = {X.mcn(pool[x], pool[y])}")


if __name__ == "__main__":
    main(sys.argv[1])
