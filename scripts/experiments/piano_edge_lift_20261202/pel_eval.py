"""piano_edge_lift_20261202: python3 pel_eval.py <run dir> > <run dir>/eval.txt

Reads the four arms' rows and the earlier in-place rows of D2x and D2 (selfmodel_dex1data_20261201/tg/stance). "At the face" as in
selfmodel_dex1data_20261201/dx_piano_edge.py: the first reach ends with the tip less than 1.5 cm behind the keys' front end and less
than 1 cm above the key top (stages[0].tip_miss_cm is tip - aim in the world; the front is +y; the aim is 3 s cm behind the front end
and 5 cm over the key top, s = 1.5 at level 0, 2 at level 1).
"""

import collections
import json
import sys

import numpy as np

O = sys.argv[1].rstrip("/")
W = O.rsplit("/", 1)[0]
OLD = f"{W}/selfmodel_dex1data_20261201/tg/stance"
ARMS = {"x0": ("RDTX", 0.0, "D2x as it is"), "xh": ("RDTX", 0.006, "D2x +0.6 cm"), "xu": ("RDTX", 0.012, "D2x +1.2 cm"),
        "td": ("RDT", -0.012, "D2 -1.2 cm")}  # fmt: skip


def rows(p):
    return {(str(r["level"]), int(r["index"])): r for r in map(json.loads, open(p))}


def face(r):
    dv = np.array(r["stages"][0]["tip_miss_cm"], float)
    s = 2.0 if str(r["level"]) == "1" else 1.5
    return bool(3 * s - dv[1] < 1.5 and dv[2] + 5.0 < 1.0)


def kind(r):
    return "ok" if r["success_45"] else "wrong" if (r["press"] or {}).get("wrong") else "fail"


def main():
    G = {t: rows(f"{O}/{t}/PianoPress_{a}.jsonl") for t, (a, _, _) in ARMS.items()}
    G["D2x before"] = rows(f"{OLD}/PianoPress_RDTX.jsonl")
    G["D2 before"] = rows(f"{OLD}/PianoPress_RDT.jsonl")
    name = {t: v[2] for t, v in ARMS.items()} | {"D2x before": "D2x, earlier run", "D2 before": "D2, earlier run"}

    print("(0) the switch as recorded in the rows (stages[0].pre_cmd_dz, m)")
    for t, (_, dz, _) in ARMS.items():
        got = collections.Counter(r["stages"][0].get("pre_cmd_dz", 0.0) for r in G[t].values())
        print(f"  {t}: expected {dz}, rows {dict(got)} -> {'ok' if set(got) == {dz} else 'MISMATCH'}")

    print("\n(1) x0 against the earlier D2x rows (the same code path with the switch off)")
    a, b = G["x0"], G["D2x before"]
    common = sorted(set(a) & set(b))
    ds = sum(a[k]["success_45"] != b[k]["success_45"] for k in common)
    df = sum(face(a[k]) != face(b[k]) for k in common)
    dm = max(float(np.abs(np.array(a[k]["stages"][i]["tip_miss_cm"]) - np.array(b[k]["stages"][i]["tip_miss_cm"])).max())
             for k in common for i in range(min(len(a[k]["stages"]), len(b[k]["stages"]))))  # fmt: skip
    print(f"  common {len(common)}, success differs {ds}, at-the-face differs {df}, stage count differs "
          f"{sum(len(a[k]['stages']) != len(b[k]['stages']) for k in common)}, largest tip_miss difference {dm:.2f} cm")  # fmt: skip

    print("\n(2) per arm: first reach at the keys' front face / successes")
    for t in ("D2x before", "x0", "xh", "xu", "D2 before", "td"):
        out = []
        for lv, lab in (("1", "2x keys"), ("0", "1.5x keys")):
            R = [r for k, r in G[t].items() if k[0] == lv]
            if not R:
                out.append(f"{lab}: not run")
                continue
            z = [r["stages"][0]["tip_miss_cm"][2] for r in R if not face(r)]
            out.append(f"{lab}: at the face {sum(face(r) for r in R):2d}/{len(R)}, success {sum(r['success_45'] for r in R):2d}/{len(R)}, wrong key "
                       f"{sum(kind(r) == 'wrong' for r in R):2d}, tip z - aim (not at the face) median {np.median(z):+.2f} cm")  # fmt: skip
        print(f"  {name[t]:18s} | " + " | ".join(out))

    print("\n(3) 2x keys, the same episodes: at the face before -> after (pairs), and successes gained : lost")
    for ref, t in (("x0", "xh"), ("x0", "xu"), ("D2 before", "td")):
        c = collections.Counter()
        gain = lost = 0
        for k in G[t]:
            if k[0] != "1" or k not in G[ref]:
                continue
            c[face(G[ref][k]), face(G[t][k])] += 1
            gain += (not G[ref][k]["success_45"]) and G[t][k]["success_45"]
            lost += G[ref][k]["success_45"] and (not G[t][k]["success_45"])
        print(f"  {name[ref]} -> {name[t]}: face->face {c[True, True]}, face->free {c[True, False]}, free->face {c[False, True]}, "
              f"free->free {c[False, False]}; successes gained {gain} : lost {lost}")  # fmt: skip

    print("\n(4) 2x keys per episode: at the face (F) or not (-), outcome in brackets")
    print("    idx key | D2x before  x0        +0.6      +1.2      | D2 before  D2 -1.2")
    for k in sorted((k for k in G["x0"] if k[0] == "1"), key=lambda k: k[1]):
        f = lambda t: f"{'F' if face(G[t][k]) else '-'} [{kind(G[t][k]):5s}]" if k in G[t] else "   n/a   "  # noqa: E731
        print(f"    {k[1]:3d} {G['x0'][k]['press']['target']:3d} | {f('D2x before')}   {f('x0')} {f('xh')} {f('xu')} | {f('D2 before')}  {f('td')}")

    big = lambda t: [r for k, r in G[t].items() if k[0] == "1"]  # noqa: E731
    small = lambda t: [r for k, r in G[t].items() if k[0] == "0"]  # noqa: E731
    nf = lambda R: sum(face(r) for r in R)  # noqa: E731
    ns = lambda R: sum(bool(r["success_45"]) for r in R)  # noqa: E731
    print("\n(5) the registered predictions")
    print(f"  P1 x0 reproduces (success differs 0, at-the-face differs 0): {'in' if ds == 0 and df == 0 and len(common) == 60 else 'OUT'}")
    print(f"  P2 +1.2 cm, 2x keys: at the face {nf(big('xu'))} (predicted 0-3): {'in' if nf(big('xu')) <= 3 else 'OUT'}; success {ns(big('xu'))}/30 "
          f"(predicted >= 26): {'in' if ns(big('xu')) >= 26 else 'OUT'}; 1.5x keys success {ns(small('xu'))}/30 (predicted >= 28): "
          f"{'in' if ns(small('xu')) >= 28 else 'OUT'}, at the face {nf(small('xu'))} (predicted 0): {'in' if nf(small('xu')) == 0 else 'OUT'}")  # fmt: skip
    print(f"  P3 D2 -1.2 cm, 2x keys: at the face {nf(big('td'))} (predicted >= 10; D2 before {nf(big('D2 before'))}): "
          f"{'in' if nf(big('td')) >= 10 else 'OUT'}; success {ns(big('td'))}/30 (predicted <= 12; D2 before {ns(big('D2 before'))}): "
          f"{'in' if ns(big('td')) <= 12 else 'OUT'}")  # fmt: skip
    print(f"  P4 +0.6 cm, 2x keys: at the face {nf(big('xh'))} (predicted 4-12): {'in' if 4 <= nf(big('xh')) <= 12 else 'OUT'}")
    xu, td = nf(big("xu")), nf(big("td"))
    verdict = ("confirmed: the height of the first command decides it" if xu <= 3 and td >= 10 else
               "refuted: raising the first command does not free the hand" if xu >= 10 else
               "half: raising frees D2x, lowering does not stop D2" if xu <= 3 and td < 5 else "in between")  # fmt: skip
    print(f"  criterion (+1.2 cm at the face <= 3 and D2 -1.2 cm at the face >= 10): {verdict}")


if __name__ == "__main__":
    main()
