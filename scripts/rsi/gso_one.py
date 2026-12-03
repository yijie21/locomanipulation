"""Mode 4 of the hand-picked logistics room scenes (user 2026-12-02, TODO 57): a one-object baseline. The first step of
the mode picks one object; this script lists the candidates and writes the one-task family the inner loop then runs as
it runs every family (diagnosis, Reviewer, Prober, Manager, Engineers, compose, gate), from the empty skills package.

    python3 scripts/rsi/gso_one.py list [--sealed <sealed/summary.json> ...]
    python3 scripts/rsi/gso_one.py make <object key>          # e.g. gso_0016, nor_cal_box

The candidates are the tasks of the two hand-picked families (user Q6): `gso_single_grasp`'s 20 one-hand objects and
`gso_bimanual_lift`'s two-hand objects and the carton. The object decides the family it comes from (user Q2), and so
one hand or two. `list` prints each with its family, task, size and mass; `--sealed` adds a column per summary file
(a sealed.py `summary.json`): that file's final version on the object's task.

`make <key>` writes `families/gso_one_<key>.json` and `gso_one_<key>_tasks.jsonl`:
- the parent's task row as it is (goal, placement, timing) and the parent's scene: the other objects stay on the
  platform and move at every start (`shuffle_others`), so the object's starts come from the same distribution as in
  modes 1 and 2 (user Q6);
- pools of PER_TASK starts (user Q8: 15 / 80 / 100; on one task the diagnostic redraw is not capped per task,
  diag_pool.refresh), pool seeds POOL_SEED + 1000 x the candidate's index, + 0 / 100000 / 200000 per pool, a block
  no other family's pools start in (SEED_STEP; D7: the diagnostic redraws never reach the hidden pools);
- the stops STOPS (user Q9: 95 % of the acceptance pool, 5 iterations, 10 h, 2 iterations in a row without progress;
  the 12 gate calls are loop.py's) and the parent's `compose`;
- `sandbox.seed` the empty package SEED_PACKAGE (user: start from an empty skills package, the atomic skills only), an
  `about` and a `skills_note` that say so and name the skill to build (rules.md 24), the shared plan PLAN and the
  parent's base plan (gso_grasp.md / gso_bimanual.md) in place of the parent's own plan, which describes 20 objects
  and the main library;
- `one_object`: the parent, task, object and phrase, for report/run_report.py's header line.

Commit the two files before building the sandbox (sandbox.py exports the committed tree):

    python3 scripts/rsi/sandbox.py $S gso_one_<key> --fresh
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FAMILIES = HERE / "families"
sys.path.insert(0, str(HERE))

import gso_family as GF  # noqa: E402

PARENTS = ("gso_single_grasp", "gso_bimanual_lift")  # in this order: the candidates' index, the pool seeds
KIND = {"gso_single_grasp": "single", "gso_bimanual_lift": "bimanual"}
SKILL = {"single": "the one-hand pick and lift", "bimanual": "the two-hand lift"}
BASE_PLAN = {"single": "scripts/rsi/plans/gso_grasp.md", "bimanual": "scripts/rsi/plans/gso_bimanual.md"}
PLAN = "scripts/rsi/plans/gso_one_object.md"
SEED_PACKAGE = "scripts/rsi/seeds/atomic"
PER_TASK = {"diag": 15, "accept": 80, "sealed": 100}
STOPS = {"stop_rate": 0.95, "max_wall_h": 10.0, "max_run_iters": 5, "stop_no_progress": 2}
POOL_SEED = 9_800_000  # the picked families use 9.0-9.7 x 10^6
# per candidate. The carton skips about 3 seeds in 4 (smoke 2026-12-02: 15 diagnostic starts from 57 seeds), so its
# diagnostic redraws (up to 90 fresh starts an iteration) can run past 1000 seeds into the next candidate's range;
# that is another family with another task, so other starts. The hidden pools stay 100000 seeds away (D7).
SEED_STEP = 1_000
PREFIX = "gso_one_"


def name_of(key: str) -> str:
    return f"{PREFIX}{key}"


def _load_parent(families_dir: Path, repo: Path, parent: str) -> tuple[dict, dict, dict]:
    """(family file, {task id: row}, scene file) of a parent family."""
    fam = json.loads((families_dir / f"{parent}.json").read_text())
    rows = {}
    for line in (repo / fam["tasks_file"]).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    meta = json.loads((repo / fam["scene"] / "scene_meta.json").read_text())
    return fam, rows, meta


def candidates(families_dir: Path = FAMILIES, repo: Path = REPO) -> list[dict]:
    """Every task of the two parent families, in PARENTS then task order: key, family, kind, task, row, phrase, size
    (cm, the box's full extents), mass (kg) and the parent's family file and scene file."""
    out = []
    for parent in PARENTS:
        fam, rows, meta = _load_parent(families_dir, repo, parent)
        for tid in fam["tasks"]:
            key = tid.split("_", 1)[1]
            o = meta["objects"][key]
            sem = o.get("semantic") or {}
            half = (o.get("box") or {}).get("half_extent") or [0, 0, 0]
            out.append(dict(key=key, family=parent, kind=KIND[parent], task=tid, row=rows[tid],
                            phrase=sem.get("phrase", key), size_cm=[round(200 * float(h), 1) for h in half],
                            mass_kg=sem.get("mass_kg"), parent=fam, meta=meta))  # fmt: skip
    return out


def find(key: str, cands: list[dict]) -> tuple[int, dict]:
    for i, c in enumerate(cands):
        if c["key"] == key:
            return i, c
    raise SystemExit(f"{key}: not an object of {' or '.join(PARENTS)}; `gso_one.py list` shows the candidates")


def family_for(index: int, c: dict) -> dict:
    """The one-task family of candidate `c` (module docstring)."""
    parent, kind, key, tid = c["family"], c["kind"], c["key"], c["task"]
    name = name_of(key)
    tasks_file = f"scripts/rsi/families/{name}_tasks.jsonl"
    others = sum(1 for k, o in c["meta"]["objects"].items() if o.get("free") and k != key)
    hands = "one hand" if kind == "single" else "both hands"
    p = c["parent"]
    near, far = p["spawn"]["distance_m"]
    face = max(abs(float(x)) for x in p["spawn"].get("face_target_deg") or [180])
    own = {p["plan"], f"scripts/rsi/families/{parent}.json", p["tasks_file"]}
    keep = [k for k in p["sandbox"]["keep"] if k not in own]
    keep += [x for x in (BASE_PLAN[kind], PLAN, f"scripts/rsi/families/{name}.json", tasks_file) if x not in keep]
    return {
        "name": name,
        "about": (
            f"mode 4, the one-object baseline (user 2026-12-02): {' and '.join(c['row']['goal'])} with {hands}, judged "
            f"over the round's last {p.get('judge_s', GF.TIMING['judge_s']):g} s, on one object only: {key} = "
            f"{c['phrase']}, the task {tid} of {parent} ({p['scene'].rsplit('/', 1)[-1]}); the other {others} objects "
            f"of the scene stay on the platform and move at every start (shuffle_others); the object starts within "
            f"{c['row']['placement']['depth_m'][1]} m of a platform edge, the robot {near:g}-{far:g} m away where it "
            f"can walk from, turned towards the object within {face:g} deg; the skills package starts empty ({SEED_PACKAGE}: the "
            f"motor layer only, no one-hand pick, no two-hand hug pick); new skills: {SKILL[kind]}"
        ),  # fmt: skip
        "scene": p["scene"],
        "scene_note": p["scene_note"],
        "tasks_file": tasks_file,
        "tasks": [tid],
        "spawn": p["spawn"],
        **{k: p[k] for k in ("hold_s", "judge_s") if k in p},
        **STOPS,
        "compose": p.get("compose", "program"),
        "pool_per_task": dict(PER_TASK),
        "pools": GF.pools(POOL_SEED + SEED_STEP * index, 1, PER_TASK),
        "plan": PLAN,
        "skills_note": (
            f"the incumbent's skills; the seed was empty ({SEED_PACKAGE}: `__init__.py`, plan_for covers no goal; no "
            "one-hand pick, no two-hand hug pick), everything else in it the loop wrote"
        ),
        "one_object": {"parent": parent, "task": tid, "object": key, "phrase": c["phrase"], "kind": kind},
        "sandbox": dict(p["sandbox"], seed=SEED_PACKAGE, keep=keep),
    }


def make(key: str, families_dir: Path = FAMILIES, repo: Path = REPO, out_dir: Path | None = None) -> dict:
    """Write the family file and tasks file of `key` into `out_dir` (default `families_dir`); returns their paths."""
    cands = candidates(families_dir, repo)
    index, c = find(key, cands)
    fam = family_for(index, c)
    out_dir = out_dir or families_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fam_p, tasks_p = out_dir / f"{fam['name']}.json", out_dir / Path(fam["tasks_file"]).name
    tasks_p.write_text(json.dumps(c["row"]) + "\n")
    fam_p.write_text(json.dumps(fam, indent=1) + "\n")
    return dict(family=fam["name"], parent=c["family"], task=c["task"], files=[str(fam_p), str(tasks_p)])


def sealed_column(path: Path) -> dict:
    """{task: "ok/n"} of a sealed.py summary's final version."""
    d = json.loads(path.read_text())
    return dict((d.get("versions") or {}).get(d.get("final"), {}).get("per_task") or {})


def table(cands: list[dict], sealed: list[Path]) -> str:
    cols = [(str(p), sealed_column(p)) for p in sealed]
    head = ["key", "family", "task", "size_cm", "mass_kg"] + [f"sealed[{i}]" for i in range(len(cols))] + ["object"]
    rows = [head]
    for c in cands:
        size = "x".join(f"{x:g}" for x in c["size_cm"])
        mass = "" if c["mass_kg"] is None else f"{float(c['mass_kg']):.3f}"
        rows.append([c["key"], c["family"], c["task"], size, mass] + [col.get(c["task"], "-") for _, col in cols]
                    + [c["phrase"]])  # fmt: skip
    width = [max(len(r[i]) for r in rows) for i in range(len(head) - 1)]
    lines = ["  ".join([x.ljust(w) for x, w in zip(r, width)] + [r[-1]]) for r in rows]
    if cols:
        lines += [""] + [f"sealed[{i}] = {p} (its final version)" for i, (p, _) in enumerate(cols)]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="the candidate objects")
    ls.add_argument("--sealed", type=Path, nargs="+", default=[], help="sealed.py summary.json files: a column each")
    mk = sub.add_parser("make", help="write the one-object family of an object")
    mk.add_argument("key", help="the object key, e.g. gso_0016 or nor_cal_box")
    for p in (ls, mk):
        p.add_argument("--families-dir", type=Path, default=FAMILIES)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print(table(candidates(a.families_dir), a.sealed))
        return 0
    out = make(a.key, a.families_dir)
    print(json.dumps(out, indent=1))
    print(f"next: git add {' '.join(Path(f).relative_to(REPO).as_posix() if Path(f).is_relative_to(REPO) else f for f in out['files'])} && git commit; "
          f"then python3 scripts/rsi/sandbox.py <sandbox> {out['family']} --fresh")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
