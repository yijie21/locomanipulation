"""selfbench_20261127: the self-built benchmark seen through simple_eval_20261112/episodes.py's interface, so simple_bench.py runs
its episodes as task "SelfBench" (simple_bench.py swaps its `EP` and pick.py's for this module when the task is SelfBench).

    SB_EPISODES   the episode file (default outputs/selfbench_20261127/episodes/dev.jsonl)
    SB_BENCH_OUT  the bench's working folder (default outputs/selfbench_20261127/bench_dev): scene/<name>/ (the MuJoCo
                  scenes, sb_scene.py), cloud_truth/ (sb_prep.py), rows

Episodes: in the file's order, which is band by band (low, midlow, midhigh), the same count per band; level = the band's
number (0, 1, 2), index = the place within the band, so simple_bench's names are SelfBench_L<band>_e<index> and its
--episodes positions are band * per_band + index.
build(ep): sb_scene.build_spec with the robot (the scene lowered so its floor is at z 0), written as simple_bench's scene
directory; info carries what simple_bench reads (dir, start, target, objects, tables, lift) and the stance's heading
(`stand`: facing the surface's front, simple_bench's SelfBench walk).
Success (`lifted`): the target 5 cm over where it rested (the design: >= 5 cm; no per-task official limit, LIMIT_S = 45 s).
No pseudo-gravity (pull_objects does nothing): the objects have their own mass and normal gravity.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as _EP  # noqa: E402  SIMPLE's: robot_spec, write_scene, HEAD_CAM
import sb_scene as SS  # noqa: E402

TASK = "SelfBench"
O = REPO / "outputs" / "selfbench_20261127"
EPISODES = Path(os.environ.get("SB_EPISODES", O / "episodes" / "dev.jsonl"))
OUT = Path(os.environ.get("SB_BENCH_OUT", O / "bench_dev"))
SIMPLE = _EP.SIMPLE
HEAD_CAM = _EP.HEAD_CAM
LIFT = {TASK: 0.05}
BANDS = ("low", "midlow", "midhigh")
ARGS = argparse.Namespace(mjroom=str(O / "mjroom"), objects=str(REPO / "outputs/reachwm_20261030/simready"),
                          floors=str(O / "surfaces"))  # fmt: skip


def episodes(task: str = TASK) -> list[dict]:
    assert task == TASK, task
    E = [json.loads(line) for line in open(EPISODES)]
    out, k = [], {b: 0 for b in BANDS}
    for e in E:
        lv = BANDS.index(e["band"])
        out.append(dict(task=TASK, level=str(lv), index=k[e["band"]], instruction=f"pick up the {e['target']['type']}",
                        sb=e))  # fmt: skip
        k[e["band"]] += 1
    return out


def build(ep: dict, out: Path | None = None) -> dict:
    e = ep["sb"]
    out = out or OUT / "scene" / f"{TASK}_L{ep['level']}_e{ep['index']}"
    out.mkdir(parents=True, exist_ok=True)
    spec, info = SS.build_spec(e, ARGS, robot=True)
    fur = e["surface"].split("/")[1]
    f = e["front"]
    info.update(dir=str(out), lift=0.0, tables={"room": dict(top=info["surface_z"], furniture=fur)},  # the room's static body
                stand=dict(yaw=math.atan2(-f[1], -f[0]), front=f, edge_m=e["target"]["edge_m"]),
                start=dict(xy=e["start"]["xy"], yaw=e["start"]["yaw"]), band=e["band"], sb_id=e["id"])  # fmt: skip
    _EP.write_scene(spec, out, dict(surfaces={}, objects={}, simple=info, selfbench=info))
    return info


def pull_objects(m, d, info) -> None:  # no pseudo-gravity here
    return None


def lifted(task: str, z0: float, z: float) -> bool:
    return z - z0 >= LIFT[TASK]
