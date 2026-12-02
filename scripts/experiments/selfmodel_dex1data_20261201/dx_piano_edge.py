"""selfmodel_dex1data_20261201, read-only follow-up (TODO 39.12.5.1.3): where the first reach of PianoPress ends.

    python3 dx_piano_edge.py <run dir> > <run dir>/diag/piano_edge.txt

Reads the targeted-test rows (A = direct command, RDT = D2, RDTX = D2x) and the per-step records of the first reach
(corr_PianoPress_<arm>/data/*.npz, rows W = pelvis xyz, yaw, right hand xyz, ... in the world; S[58:61] = gravity in the pelvis frame).
Nothing is run in the simulator.

Geometry (tg_scene.py): the piano's front is +y (world), the keys run along -x; key top 0.75 m; white key 22.5 x 150 x 22.5 mm times the
scale s (level 0: 1.5, level 1: 2); the tip's target is 3 s cm behind the key's front end; the first reach (stage "pregrasp") aims the
tip 5 cm over the key top. A row's stages[0].tip_miss_cm is tip - target in the world, so

    behind the front end (cm) = 3 s - miss_y      above the key top (cm) = miss_z + 5      keys to the right = -miss_x / (2.35 s)

"at the front face": behind the front end < 1.5 cm and above the key top < 1 cm (limits picked after looking; section 2 prints the
values so the gap can be checked).
"""

import collections
import glob
import json
import sys

import numpy as np

O = sys.argv[1].rstrip("/")
W = O.rsplit("/", 1)[0]
OLD = {"walk": f"{W}/targeted_20261130/test_dex1/PianoPress", "stance": f"{W}/targeted_stancepick_20261130/test/PianoPress",
       "match": f"{W}/targeted_matchstart_20261201/match"}  # fmt: skip
NAME = {"A": "direct", "RDT": "D2", "RDTX": "D2x"}
SETS = ("walk", "stance", "match")


def base(s, arm):
    return OLD[s] if arm == "A" or (s == "match" and arm == "RDT") else f"{O}/tg/{s}"


def rows(s, arm):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(f"{base(s, arm)}/PianoPress_{arm}.jsonl"))}


def end_of_first_reach(r):
    st = r["stages"][0]
    if st.get("tip_miss_cm") is None:
        return None
    s = 2.0 if str(r["level"]) == "1" else 1.5
    dv = np.array(st["tip_miss_cm"], float)
    behind, above = 3 * s - dv[1], dv[2] + 5.0
    return dict(behind=behind, above=above, keys=-dv[0] / (2.35 * s), face=bool(behind < 1.5 and above < 1.0), dz=dv[2])


def first_hit(r):
    return max([h[3] for h in r["hits"] if h[0] == "pregrasp"], default=0.0)


def outcome(r):
    return "ok" if r["success_45"] else "wrong" if (r["press"] or {}).get("wrong") else "fail"


def traj(s, arm, key):
    d = f"{base(s, arm)}/corr_PianoPress_{arm}"
    z = np.load(glob.glob(d + "/data/*.npz")[0])
    lg = [json.loads(line) for line in open(glob.glob(d + "/log/*.jsonl")[0])]
    i = [j for j, e in enumerate(lg) if (str(e["level"]), int(e["index"])) == key][0]
    n = z["n_steps"]
    a = int(n[:i].sum())
    b, k0 = a + int(n[i]), int(z["k0"][i])
    Wr, S, C = z["W"][a:b].astype(float), z["S"][a:b].astype(float), z["C"][a:b].astype(float)
    p0, yaw = Wr[k0, :3], Wr[k0, 3]
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    head = lambda v: np.c_[(v[:, :2] - p0[:2]) @ R, v[:, 2]]  # noqa: E731
    return dict(t=C[:, 3], hand=head(Wr[:, 4:7]), pel=head(Wr[:, :3]), pitch=np.degrees(np.arctan2(-S[:, 58], -S[:, 60])), k0=k0)


def main():
    R = {(s, a): rows(s, a) for s in SETS for a in NAME}
    E = {k: {e: end_of_first_reach(r) for e, r in v.items()} for k, v in R.items()}

    print("(1) PianoPress: the first reach ends with the tip at the keys' front face -- episodes (of them successes) | the rest (successes)")
    for s in SETS:
        for a in NAME:
            c = collections.Counter()
            for e, r in R[s, a].items():
                x = E[s, a][e]
                if x is None:
                    c[e[0], "none"] += 1
                    continue
                c[e[0], x["face"]] += 1
                c[e[0], x["face"], "ok"] += bool(r["success_45"])
            g = lambda lv, f: f"{c[lv, f]:2d} ({c[lv, f, 'ok']:2d})"  # noqa: E731
            rest = [x["dz"] for x in E[s, a].values() if x and not x["face"]]
            print(f"  {s:6s} {NAME[a]:6s} | 1.5x keys: at the face {g('0', True)}, rest {g('0', False)} | 2x keys: at the face {g('1', True)}, "
                  f"rest {g('1', False)} | rest: tip z - aim median {np.median(rest):+.2f} cm")  # fmt: skip

    print("\n(2) every episode where D2x's first reach ends at the front face: the tip's end relative to the key, D2x | D2 on the same episode")
    print("    set   lvl idx key | D2x out  keys-right behind-front above-top | D2 out  keys-right behind-front above-top  D2 first-reach key contact cm | command z D2x - D2 cm | D2x pelvis back cm")  # fmt: skip
    for s in SETS:
        for e in sorted(R[s, "RDTX"], key=lambda k: (k[0], k[1])):
            x, d = E[s, "RDTX"][e], E[s, "RDT"][e]
            if not (x and x["face"]):
                continue
            rx, rd = R[s, "RDTX"][e], R[s, "RDT"][e]
            dz = 100 * (rx["stages"][0]["correct"]["u"][3] - rd["stages"][0]["correct"]["u"][3])
            T = traj(s, "RDTX", e)
            print(f"    {s:6s} {e[0]}  {e[1]:3d} {rx['press']['target']:3d} | {outcome(rx):5s} {x['keys']:+5.2f} {x['behind']:+6.1f} {x['above']:+6.1f} | "
                  f"{outcome(rd):5s} {d['keys']:+5.2f} {d['behind']:+6.1f} {d['above']:+6.1f}  {first_hit(rd):.2f} | {dz:+.2f} | "
                  f"{100 * (T['pel'][-1, 0] - T['pel'][T['k0'], 0]):+.1f}")  # fmt: skip
    for s in SETS:
        v = [x for x in E[s, "RDTX"].values() if x]
        f, n = [x for x in v if x["face"]], [x for x in v if not x["face"]]
        print(f"    {s}: at the face n {len(f)}: behind-front {min(x['behind'] for x in f):+.1f}..{max(x['behind'] for x in f):+.1f}, above-top "
              f"{min(x['above'] for x in f):+.1f}..{max(x['above'] for x in f):+.1f} | rest n {len(n)}: behind-front "
              f"{min(x['behind'] for x in n):+.1f}..{max(x['behind'] for x in n):+.1f}, above-top {min(x['above'] for x in n):+.1f}..{max(x['above'] for x in n):+.1f}")  # fmt: skip

    print("\n(3) 2x keys: D2 touched a key during its first reach (and got past) vs D2x ends at the front face, per episode")
    for s in SETS:
        c = collections.Counter()
        for e in R[s, "RDTX"]:
            x, d = E[s, "RDTX"][e], E[s, "RDT"][e]
            if e[0] != "1" or not x or not d:
                continue
            dk = "D2 at the face" if d["face"] else "D2 touched, passed" if first_hit(R[s, "RDT"][e]) > 0 else "D2 no contact"
            c[dk, x["face"]] += 1
        print("  " + s + ": " + "; ".join(f"{k}: D2x at the face {c[k, True]}, not {c[k, False]}" for k in ("D2 no contact", "D2 touched, passed", "D2 at the face")))  # fmt: skip

    print("\n(4) stance, 2x keys, D2x: how steeply the hand has to rise (command - hand at the command, heading frame) vs the outcome")
    print("    idx key  forward cm  up cm  up/forward  at the face")
    tab = []
    for e in sorted(R["stance", "RDTX"], key=lambda k: k[1]):
        if e[0] != "1":
            continue
        r = R["stance", "RDTX"][e]
        T = traj("stance", "RDTX", e)
        u = np.array(r["stages"][0]["correct"]["u"][1:4])
        d = 100 * (u - T["hand"][T["k0"]])
        tab.append((d[2] / d[0], E["stance", "RDTX"][e]["face"], r["press"]["target"]))
        print(f"    {e[1]:3d} {r['press']['target']:3d}  {d[0]:6.1f} {d[2]:6.1f}  {d[2] / d[0]:5.2f}   {'yes' if tab[-1][1] else '-'}")
    inner = [t for t in tab if t[2] != 13]
    print(f"    keys 0-12 (key 13 is the last one on the right, no key beside it): at the face up/forward {min(t[0] for t in inner if t[1]):.2f}.."
          f"{max(t[0] for t in inner if t[1]):.2f} (n {sum(t[1] for t in inner)}); not {min(t[0] for t in inner if not t[1]):.2f}.."
          f"{max(t[0] for t in inner if not t[1]):.2f} (n {sum(not t[1] for t in inner)}); key 13: n {len(tab) - len(inner)}, at the face "
          f"{sum(t[1] for t in tab if t[2] == 13)}, up/forward {min(t[0] for t in tab if t[2] == 13):.2f}..{max(t[0] for t in tab if t[2] == 13):.2f}")  # fmt: skip

    print("\n(5) one episode, stance level 1 index 0 (target key 0): the hand during the first reach, heading frame, cm (t from the command)")
    key = ("1", 0)
    T = {a: traj("stance", a, key) for a in ("RDT", "RDTX")}
    print("       t   |  D2 hand x y z      pelvis x  pitch |  D2x hand x y z     pelvis x  pitch")
    for k in range(0, min(len(T["RDT"]["t"]), len(T["RDTX"]["t"])), 3):
        f = lambda a: f"{100 * T[a]['hand'][k, 0]:6.1f} {100 * T[a]['hand'][k, 1]:6.1f} {100 * T[a]['hand'][k, 2]:6.1f}   {100 * T[a]['pel'][k, 0]:+5.1f}  {T[a]['pitch'][k]:+5.1f}"  # noqa: E731
        print(f"    {T['RDT']['t'][k]:5.2f}  | {f('RDT')} | {f('RDTX')}")
    for a in ("RDT", "RDTX"):
        r = R["stance", a][key]
        c = r["stages"][0]["correct"]
        print(f"    {NAME[a]}: command {np.round(c['u'][1:4], 3).tolist()}, tip predicted {np.round(c['pred_htip'], 3).tolist()}, landed "
              f"{np.round(c['land_htip'], 3).tolist()}, outcome {outcome(r)}, pressed {r['press']['pressed']}")  # fmt: skip


if __name__ == "__main__":
    main()
