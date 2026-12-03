"""TODO 27.2.4 (plan docs/handoff/scene-rsi-plan-20261016.md D7): a task family (families/<name>.json -- the scene, the
tasks file, the task ids, the pools' seeds and sizes) and its start pools. A pool is a directory of one JSON per start,
`<task>_s<seed>.json` = {"task", "start"}: start i of a pool takes the family's task i mod n and seed `seed + i`
(start.sample_start, with the family's `spawn` option; a start the scene cannot give -- no free spot, no reachable spawn -- or one where the goal already
holds (scene_discovery.lint.goal_holds, plan §12) moves on to the next seed and is recorded). The diagnostic pool lives in the loop's tree, the acceptance and sealed pools in its hidden tree, and the
sealed pool is drawn only after the loop ends. In a sandbox the acceptance and sealed seeds are blank in the family file
and read from outputs/scene_rsi_20261016_hidden/<family>/seeds.json (sandbox.py hide_seeds, TODO 36, review 2026-10-22).

A joint family (TODO 58, user 2026-12-02, mode 5) names other families in `parts` instead of a scene and tasks of its
own: one skills package learns every part's tasks, each task on its own part's scene. `load` gives it the parts'
tasks and rows in part order, `part_of` (task -> part) and `part_fams` (part -> its loaded family); `owner(fam, task)`
is the family whose scene a task runs on (the family itself when it has no parts). Each part draws its own starts with
its own seeds (`draw`), so a joint pool holds the parts' pools as they would draw them alone. In a sandbox the parts'
acceptance and sealed seeds sit in the joint family's hidden seeds.json, {part: {pool: seed}}.

    PY=third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
    PYTHONPATH=src $PY scripts/rsi/family.py draw pick_single diag <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "src")]

from locomani.primitives.navigator import build  # noqa: E402
from locomani.scene_discovery.lint import goal_holds  # noqa: E402
from locomani.tasks.scene.start import sample_start  # noqa: E402
from locomani.tasks.scene.world import BODY_RADIUS_M, Task  # noqa: E402

SKIP_LIMIT = 20  # seeds tried per start before the pool gives up on that task


def hidden_seeds(name: str) -> dict:
    """The seeds a sandbox keeps out of its family file (sandbox.py hide_seeds); {} when it holds none -- or when the
    hidden tree cannot be read: while a role runs it has mode 000 (loop.py hidden_locked), and Path.exists raises
    PermissionError there on Python 3.10, so every scene_round.py a role started in a sandbox crashed in load() and
    the roles wrote their own wrappers that stub this function (run C's round1.py, TODO 37.1, 2026-10-23). The
    diagnostic pool's seed is in the family file; only drawing a hidden pool needs these, and no role draws one."""
    p = REPO / "outputs" / "scene_rsi_20261016_hidden" / name / "seeds.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except PermissionError:
        return {}


def load(name: str) -> dict:
    fam = json.loads((HERE / "families" / f"{name}.json").read_text())
    if fam.get("parts"):
        return load_joint(fam)
    for pool, spec in fam.get("pools", {}).items():  # TODO 36 (review 2026-10-22): blank seeds -> the hidden file's
        if spec.get("seed") is None and pool in (hid := hidden_seeds(name)):
            fam["pools"][pool] = dict(spec, seed=hid[pool])
    fam["scene_dir"] = REPO / fam["scene"]
    fam["meta"] = json.loads((fam["scene_dir"] / "scene_meta.json").read_text())
    rows = {
        json.loads(x)["id"]: json.loads(x) for x in (REPO / fam["tasks_file"]).read_text().splitlines() if x.strip()
    }
    fam["rows"] = {t: rows[t] for t in fam["tasks"]}
    return fam


def load_joint(fam: dict) -> dict:
    """A joint family (module docstring): its parts loaded in order, their tasks and rows, `part_of` and `part_fams`;
    `pools` gives each pool's total `n` and the parts' seeds, {part: seed}. No `scene_dir` and no `meta`: a reader of
    one family-wide scene fails here instead of running a task on another part's scene."""
    hid = hidden_seeds(fam["name"])
    parts = {}
    for name in fam["parts"]:
        pf = load(name)
        for pool, seed in (hid.get(name) or {}).items():
            if pool in pf["pools"] and pf["pools"][pool].get("seed") is None:
                pf["pools"][pool] = dict(pf["pools"][pool], seed=seed)
        parts[name] = pf
    part_of: dict[str, str] = {}
    for name, pf in parts.items():
        for t in pf["tasks"]:
            if t in part_of:
                raise SystemExit(f"{fam['name']}: task {t} is in both {part_of[t]} and {name}")
            part_of[t] = name
    fam["part_fams"], fam["part_of"] = parts, part_of
    fam["tasks"] = [t for pf in parts.values() for t in pf["tasks"]]
    fam["rows"] = {t: pf["rows"][t] for pf in parts.values() for t in pf["tasks"]}
    fam["pools"] = {
        k: dict(n=sum(int(pf["pools"][k]["n"]) for pf in parts.values()),
                seed={name: pf["pools"][k].get("seed") for name, pf in parts.items()})
        for k in ("diag", "accept", "sealed") if all(k in pf["pools"] for pf in parts.values())
    }  # fmt: skip
    return fam


def owner(fam: dict, task_id: str) -> dict:
    """The family whose scene `task_id` runs on: a joint family's part, else the family itself."""
    return fam["part_fams"][fam["part_of"][task_id]] if fam.get("part_fams") else fam


def parts(fam: dict) -> list[dict]:
    """A joint family's parts in order, or [the family]: one entry per scene."""
    return list(fam["part_fams"].values()) if fam.get("part_fams") else [fam]


def seed_plus(fam: dict, pool: str, delta: int):
    """The pool's seed moved by `delta`: an int, or a joint family's {part: seed} (loop.redraw_accept's fresh draw)."""
    seed = fam["pools"][pool]["seed"]
    return {k: int(v) + delta for k, v in seed.items()} if isinstance(seed, dict) else int(seed) + delta


def task(fam: dict, task_id: str) -> Task:
    return Task.from_row(fam["rows"][task_id], owner(fam, task_id)["meta"])


def timing(fam: dict, task_id: str) -> dict:
    """A round's success timing, `hold_s` (the end-of-plan hold) and `judge_s` (the judging window, TODO 38.19): the
    task row's, else the family's (a joint family's: the task's part's, then its own); a key none sets is absent (the
    caller's default). gso_all mixes one-hand picks, judged at the end, with two-hand lifts and packs judged over the
    last 5 s (user 2026-11-06)."""
    row, own = fam["rows"][task_id], owner(fam, task_id)
    vals = {k: row.get(k, own.get(k, fam.get(k))) for k in ("hold_s", "judge_s")}
    return {k: v for k, v in vals.items() if v is not None}


def draw_joint(fam: dict, pool: str, out: Path, seed=None, n=None, tasks=None, start_i: int = 0) -> dict:
    """A joint family's `draw`: each part draws its tasks' starts with its own seeds into `out`, in part order. With
    `n` (the diagnostic redraw), the parts split it as one rotation over `tasks` from `start_i` would: the k-th start
    goes to the part of tasks[(start_i + k) % len(tasks)], and each part's rotation starts where its share of the
    first `start_i` left it. Without `n` every part draws its own pool's size, so the initial pools are the parts'
    own (TODO 58, Q11: paired with modes 1 and 2 start by start). `seed`: {part: seed}, by default the family's
    `pools[pool].seed` (load_joint: the parts' own; loop.redraw_accept moves it). `_pool.json` gets the parts'
    summaries and `next_seed` as {part: seed}."""
    tasks = list(fam["tasks"] if tasks is None else tasks)
    seed = seed or (fam["pools"].get(pool) or {}).get("seed") or {}
    res = {}
    for name, pf in fam["part_fams"].items():
        mine = [t for t in tasks if fam["part_of"].get(t) == name]
        if not mine:
            continue
        if n is None:
            n_p, i_p = None, 0
        else:
            n_p = sum(fam["part_of"][tasks[(int(start_i) + k) % len(tasks)]] == name for k in range(int(n)))
            i_p = sum(fam["part_of"][tasks[k % len(tasks)]] == name for k in range(int(start_i)))
            if not n_p:
                continue
        res[name] = draw(pf, pool, out, seed=seed.get(name), n=n_p, tasks=mine, start_i=i_p)
    summary = dict(family=fam["name"], pool=pool, written=sum(r["written"] for r in res.values()),
                   unavailable={k: v for r in res.values() for k, v in r["unavailable"].items()},
                   skipped=[x for r in res.values() for x in r["skipped"]],
                   next_seed={name: r["next_seed"] for name, r in res.items()},
                   parts={name: {k: r[k] for k in ("written", "unavailable", "next_seed")} for name, r in res.items()})  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "_pool.json").write_text(json.dumps(summary, indent=1))
    return summary


def draw(fam: dict, pool: str, out: Path, seed=None, n=None, tasks=None, start_i: int = 0) -> dict:
    """Write the pool's starts into `out`; returns {"written": n, "skipped": [(task, seed, why)], "next_seed": s}.
    `seed`, `n` and `tasks` override the family's pool spec and `start_i` is where the task rotation starts (TODO
    33.23: the diagnostic pool's redraw continues from the seed after the last one the pool used, over the unparked
    tasks only, so it never touches the hidden pools' seed ranges). A joint family draws per part (draw_joint)."""
    if fam.get("part_fams"):
        return draw_joint(fam, pool, out, seed, n, tasks, start_i)
    spec = fam["pools"][pool]
    if seed is None and spec.get("seed") is None:
        raise SystemExit(f"{fam['name']}: the {pool} pool's seed is blank and the hidden seeds.json has none")
    occ, nav = build(fam["meta"], body_radius=BODY_RADIUS_M)
    out.mkdir(parents=True, exist_ok=True)
    tasks = list(fam["tasks"] if tasks is None else tasks)
    n = int(spec["n"]) if n is None else int(n)
    skipped, unavailable, written, seed, i = [], {}, 0, int(spec["seed"] if seed is None else seed), int(start_i)
    while written < n and tasks:
        t = task(fam, tasks[i % len(tasks)])
        st = None
        for _ in range(SKIP_LIMIT):
            try:
                st = sample_start(
                    fam["meta"],
                    occ,
                    nav,
                    list(t.objects),
                    np.random.default_rng(seed),
                    seed=seed,
                    room=t.room,
                    spawn=fam.get("spawn"),
                    placement={**(fam.get("placement") or {}), **(fam["rows"][t.id].get("placement") or {})} or None,
                )
                if goal_holds(fam["rows"][t.id]["goal"], fam["meta"], st.to_dict()):
                    raise RuntimeError("the goal holds at the start")
                break
            except RuntimeError as e:
                st = None
                skipped.append((t.id, seed, str(e)))
                seed += 1
        if st is None:  # the scene cannot give this task a start (no reachable spawn): out of the pool, recorded
            unavailable[t.id] = skipped[-1][2]
            tasks.remove(t.id)
            continue
        (out / f"{t.id}_s{seed}.json").write_text(json.dumps(dict(task=t.id, start=st.to_dict()), indent=1))
        written += 1
        seed += 1
        i += 1
    summary = dict(family=fam["name"], pool=pool, written=written, unavailable=unavailable, skipped=skipped,
                   next_seed=seed)  # fmt: skip
    (out / "_pool.json").write_text(json.dumps(summary, indent=1))
    return summary


def labels(pool: Path) -> list[str]:
    return sorted(p.stem for p in pool.glob("*.json") if not p.name.startswith("_"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("family")
    d.add_argument("pool", choices=("diag", "accept", "sealed"))
    d.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    res = draw(load(a.family), a.pool, a.out)
    print(f"{res['written']} starts, {len(res['skipped'])} seeds skipped, unavailable {res['unavailable']} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
