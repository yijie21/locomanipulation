"""Rebuilds results/episodes_simple.csv, results/episodes_targeted.csv and results/results.json from the raw rows.

    python3 rss2027_paper/paper_inputs_20261202/tools/build_results.py            (from the repository root, on the machine that holds outputs/)

Scope (the user's decision of 2026-12-02): only two comparisons go into the paper, each "direct command" against "self model":
  1. SIMPLE (public benchmark), controllers ScaleBFM and SONIC;
  2. the three self-built Dex1 tasks (PianoPress, ButtonPress, ShelfPick), controllers ScaleBFM and SONIC, with the self model
     trained on data collected with the Dex1 hands.
The raw rows live under outputs/ (not in git); this script only reads them. Paired test: exact two-sided sign test on the
episodes where the two arms disagree (the same test as exact McNemar).
"""

import csv
import json
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "outputs")
HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))


def rows(rel):
    return [json.loads(line) for line in open(os.path.join(OUT, rel))]


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def stage(r, name):
    for s in r.get("stages") or []:
        if s.get("stage") == name:
            return s
    return {}


# ---------------------------------------------------------------- SIMPLE
SIMPLE = [  # controller, task, official limit s, direct rows, self-model rows, metric, pace note, experiment id
    ("ScaleBFM", "XMovePick", 16, "selfmodel_unified_w12_test_20261130/run/rows/AW12_XMovePickTeleop.jsonl",
     "selfmodel_unified_w12_test_20261130/run/rows/UW12_XMovePickTeleop.jsonl", "success_official", "main-table pace", "selfmodel_unified_w12_test_20261130"),
    ("ScaleBFM", "XMoveBendPick", 16, "selfmodel_unified_w12_test_20261130/run/rows/AW12_XMoveBendPickTeleop.jsonl",
     "selfmodel_unified_w12_test_20261130/run/rows/UW12_XMoveBendPickTeleop.jsonl", "success_official", "main-table pace", "selfmodel_unified_w12_test_20261130"),
    ("ScaleBFM", "BendPick", 8, "selfmodel_unified_w12_test_20261130/run/rows/AW12_BendPickMP.jsonl",
     "selfmodel_unified_w12_test_20261130/run/rows/UW12_BendPickMP.jsonl", "success_official", "main-table pace", "selfmodel_unified_w12_test_20261130"),
    ("ScaleBFM", "TabletopGrasp", 16, "selfmodel_unified_w12_test_20261130/run/rows/AW12_TabletopGraspMP.jsonl",
     "selfmodel_unified_w12_test_20261130/run/rows/UW12_TabletopGraspMP.jsonl", "success_official", "main-table pace", "selfmodel_unified_w12_test_20261130"),
    ("ScaleBFM", "BendPickTeleop", 16, "simple_newtasks_20261129/test/rows/A.jsonl", "simple_newtasks_20261129/test/rows/RD2.jsonl",
     "success_official", "earlier pace (waits copied from the data)", "simple_newtasks_20261129"),
    ("SONIC", "XMovePick", 16, "sonic_simple_test_20261202/run/rows/AC_F1_XMovePickTeleop.jsonl",
     "sonic_simple_test_20261202/run/rows/UQC_F1_XMovePickTeleop.jsonl", "success_45", "same pace in both arms (F1 + lift/walk/clear fixes, pos+rot inversion)", "sonic_simple_test_20261202"),
    ("SONIC", "XMoveBendPick", 16, "sonic_simple_test_20261202/run/rows/AC_F1_XMoveBendPickTeleop.jsonl",
     "sonic_simple_test_20261202/run/rows/UQC_F1_XMoveBendPickTeleop.jsonl", "success_45", "same pace in both arms (F1 + lift/walk/clear fixes, pos+rot inversion)", "sonic_simple_test_20261202"),
    ("SONIC", "BendPick", 8, "sonic_simple_test_20261202/run/rows/AC_F1_BendPickMP.jsonl",
     "sonic_simple_test_20261202/run/rows/UQC_F1_BendPickMP.jsonl", "success_45", "same pace in both arms (F1 + lift/walk/clear fixes, pos+rot inversion)", "sonic_simple_test_20261202"),
    ("SONIC", "TabletopGrasp", 16, "sonic_simple_test_20261202/run/rows/AC_F1_TabletopGraspMP.jsonl",
     "sonic_simple_test_20261202/run/rows/UQC_F1_TabletopGraspMP.jsonl", "success_45", "same pace in both arms (F1 + lift/walk/clear fixes, pos+rot inversion)", "sonic_simple_test_20261202"),
]

# ---------------------------------------------------------------- the three Dex1 tasks
PR = "piano_route_20261202/test"
DX = "selfmodel_dex1data_20261201/tg"
TARGETED = [  # controller, setting, task, direct rows, self-model rows, self model, route, status, experiment ids
    ("ScaleBFM", "walk_in", "PianoPress", f"{PR}/H7_walk_A/PianoPress_A.jsonl", f"{PR}/H7_walk_RDTX/PianoPress_RDTX.jsonl", "D2x (Dex1 data)",
     "tip 7 cm over the key before the press", "final", "piano_route_20261202"),
    ("ScaleBFM", "walk_in", "ButtonPress", "targeted_20261130/test_dex1/ButtonPress/ButtonPress_A.jsonl", f"{DX}/walk/ButtonPress_RDTX.jsonl",
     "D2x (Dex1 data)", "as designed", "final", "targeted_dex1_20261130 (direct), selfmodel_dex1data_20261201 (self model)"),
    ("ScaleBFM", "walk_in", "ShelfPick", "targeted_20261130/test_dex1/ShelfPick/ShelfPick_A.jsonl", f"{DX}/walk/ShelfPick_RDTX.jsonl",
     "D2x (Dex1 data)", "as designed", "final", "targeted_dex1_20261130 (direct), selfmodel_dex1data_20261201 (self model)"),
    ("ScaleBFM", "in_place", "PianoPress", f"{PR}/H7_stance_A/PianoPress_A.jsonl", f"{PR}/H7_stance_RDTX/PianoPress_RDTX.jsonl", "D2x (Dex1 data)",
     "tip 7 cm over the key before the press", "final", "piano_route_20261202"),
    ("ScaleBFM", "in_place", "ButtonPress", "targeted_stancepick_20261130/test/ButtonPress/ButtonPress_A.jsonl", f"{DX}/stance/ButtonPress_RDTX.jsonl",
     "D2x (Dex1 data)", "as designed", "final", "targeted_stancepick_20261130 (direct), selfmodel_dex1data_20261201 (self model)"),
    ("ScaleBFM", "in_place", "ShelfPick", "targeted_stancepick_20261130/test/ShelfPick/ShelfPick_A.jsonl", f"{DX}/stance/ShelfPick_RDTX.jsonl",
     "D2x (Dex1 data)", "as designed", "final", "targeted_stancepick_20261130 (direct), selfmodel_dex1data_20261201 (self model)"),
    ("SONIC", "in_place", "PianoPress", "selfmodel_sonicdex1data_20261201/targeted_4090_keypre7/out/stance/PianoPress_A.jsonl",
     "selfmodel_sonicdex1data_20261201/targeted_4090_keypre7/out/stance/PianoPress_RDTX.jsonl", "D_Sx (Dex1 data)",
     "tip 7 cm over the key before the press", "final", "selfmodel_sonicdex1data_20261201 (4090)"),
    ("SONIC", "in_place", "ButtonPress", "selfmodel_sonicdex1data_20261201/targeted_4090/out/stance/ButtonPress_A.jsonl",
     "selfmodel_sonicdex1data_20261201/targeted_4090/out/stance/ButtonPress_RDTX.jsonl", "D_Sx (Dex1 data)",
     "as designed", "final", "selfmodel_sonicdex1data_20261201 (4090)"),
    ("SONIC", "in_place", "ShelfPick", "selfmodel_sonicdex1data_20261201/targeted_4090/out/stance/ShelfPick_A.jsonl",
     "selfmodel_sonicdex1data_20261201/targeted_4090/out/stance/ShelfPick_RDTX.jsonl", "D_Sx (Dex1 data)",
     "as designed", "final", "selfmodel_sonicdex1data_20261201 (4090)"),
]
LEVEL = {"PianoPress": {"0": "keys x1.5", "1": "keys x2"}, "ButtonPress": {"0": "button 2 cm", "1": "button 3 cm", "2": "button 5 cm"},
         "ShelfPick": {"0": "bottom row", "1": "middle row", "2": "top row"}}  # fmt: skip


def paired(A, B, key):
    a = {(str(r["level"]), int(r["index"])): bool(r[key]) for r in A}
    b = {(str(r["level"]), int(r["index"])): bool(r[key]) for r in B}
    assert set(a) == set(b), "the two arms do not hold the same episodes"
    up, down = sum(b[k] and not a[k] for k in a), sum(a[k] and not b[k] for k in a)
    return dict(n=len(a), direct=sum(a.values()), selfmodel=sum(b.values()), selfmodel_only=up, direct_only=down, p_sign_exact=sign_p(up, down))


def main():
    os.makedirs(HERE, exist_ok=True)
    cells, pooled = [], {}
    with open(os.path.join(HERE, "episodes_simple.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "task", "official_limit_s", "level", "index", "arm", "success_official", "success_45s", "t_success_s", "fell"])
        for ctrl, task, lim, pa, pb, key, pace, exp in SIMPLE:
            A, B = rows(pa), rows(pb)
            for arm, R in (("direct", A), ("selfmodel", B)):
                for r in R:
                    w.writerow([ctrl, task, lim, r["level"], r["index"], arm, int(bool(r["success_official"])), int(bool(r["success_45"])),
                                "" if r.get("t_success") is None else round(r["t_success"], 2), int(r.get("fell") is not None)])  # fmt: skip
            c = dict(table="simple", controller=ctrl, task=task, official_limit_s=lim, metric=key, pace=pace, experiment=exp,
                     rows_direct="outputs/" + pa, rows_selfmodel="outputs/" + pb, **paired(A, B, key))  # fmt: skip
            cells.append(c)
            if task != "BendPickTeleop":
                p = pooled.setdefault(("simple", ctrl, key), dict(n=0, direct=0, selfmodel=0, selfmodel_only=0, direct_only=0))
                for k in p:
                    p[k] += c[k]
    with open(os.path.join(HERE, "episodes_targeted.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "setting", "task", "level", "level_meaning", "index", "arm", "self_model", "success", "t_success_s", "fell",
                    "wrong_key_or_button", "first_reach_tip_miss_cm", "press_tip_sideways_cm", "press_tip_depth_cm"])  # fmt: skip
        for ctrl, setting, task, pa, pb, model, route, status, exp in TARGETED:
            A, B = rows(pa), rows(pb)
            for arm, R in (("direct", A), ("selfmodel", B)):
                for r in R:
                    pre, ent = stage(r, "pregrasp"), stage(r, "entry")
                    miss = pre.get("tip_miss_cm")
                    w.writerow([ctrl, setting, task, r["level"], LEVEL[task][str(r["level"])], r["index"], arm, model if arm == "selfmodel" else "",
                                int(bool(r["success_45"])), "" if r.get("t_success") is None else round(r["t_success"], 2), int(r.get("fell") is not None),
                                "" if not r.get("press") else int(bool(r["press"].get("wrong"))),
                                "" if miss is None else round(math.sqrt(sum(v * v for v in miss)), 2),
                                ent.get("tip_lat_cm", ""), ent.get("tip_depth_cm", "")])  # fmt: skip
            c = dict(table="dex1_tasks", controller=ctrl, setting=setting, task=task, metric="success (task rule, within 45 s)", self_model=model,
                     route=route, status=status, experiment=exp, rows_direct="outputs/" + pa, rows_selfmodel="outputs/" + pb, **paired(A, B, "success_45"))  # fmt: skip
            c["by_level"] = {LEVEL[task][lv]: dict(direct=sum(bool(r["success_45"]) for r in A if str(r["level"]) == lv),
                                                   selfmodel=sum(bool(r["success_45"]) for r in B if str(r["level"]) == lv),
                                                   n=sum(str(r["level"]) == lv for r in A)) for lv in LEVEL[task]}  # fmt: skip
            cells.append(c)
            p = pooled.setdefault(("dex1_tasks", ctrl, setting), dict(n=0, direct=0, selfmodel=0, selfmodel_only=0, direct_only=0))
            for k in p:
                p[k] += c[k]
    pool = [dict(table=k[0], controller=k[1], group=k[2], **v, p_sign_exact=sign_p(v["selfmodel_only"], v["direct_only"])) for k, v in pooled.items()]
    json.dump(dict(scope="direct command vs self model: SIMPLE (ScaleBFM, SONIC) and the three Dex1 tasks (ScaleBFM, SONIC)", cells=cells, pooled=pool),
              open(os.path.join(HERE, "results.json"), "w"), indent=1, ensure_ascii=False)  # fmt: skip
    for c in cells:
        tag = c.get("setting", "")
        print(f"{c['table']:10s} {c['controller']:8s} {tag:8s} {c['task']:14s} direct {c['direct']:3d} self model {c['selfmodel']:3d} / {c['n']} "
              f"(+{c['selfmodel_only']} / -{c['direct_only']}, p {c['p_sign_exact']:.3g}) {c.get('status', '')[:11]}")  # fmt: skip
    for p in pool:
        print(f"POOLED {p['table']:10s} {p['controller']:8s} {p['group']:16s} direct {p['direct']:3d} self model {p['selfmodel']:3d} / {p['n']} "
              f"(+{p['selfmodel_only']} / -{p['direct_only']}, p {p['p_sign_exact']:.3g})")  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
