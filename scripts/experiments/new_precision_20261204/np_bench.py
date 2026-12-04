"""Adapter implementing simple_bench.py's EP interface for PegBox, BreakerToggle, and JengaPush,
plus thin runner `np_run_one.py` entrypoint so ZERO frozen files in simple_eval_20261112 or
targeted_20261130 need to be modified!
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
import episodes as _EP  # noqa: E402
import np_scene as NS  # noqa: E402

O = REPO / "outputs" / "new_precision_20261204"
OUT = Path(os.environ.get("TG_BENCH_OUT", O / "bench"))
SIMPLE = _EP.SIMPLE
HEAD_CAM = _EP.HEAD_CAM


def episodes(task: str) -> list[dict]:
    ep_file = Path(os.environ.get("TG_EPFILE") or O / "episodes" / f"test_{task}.jsonl")
    out = []
    for line in open(ep_file):
        e = json.loads(line)
        out.append(dict(task=task, level=str(e["level"]), index=int(e["index"]), instruction=e["instruction"], tg=e))
    return out


def build(ep: dict, out: Path | None = None) -> dict:
    e = ep["tg"]
    task = ep["task"]
    out = out or OUT / "scene" / f"{task}_L{ep['level']}_e{ep['index']}"
    out.mkdir(parents=True, exist_ok=True)
    if task == "PegBox":
        spec = NS.robot_spec_peg(peg_radius=NS.PEG_R)
        built = NS.build_pegbox_scene(spec, e)
    elif task == "BreakerToggle":
        spec = NS.robot_spec_dex1()
        built = NS.build_breaker_scene(spec, e)
    elif task == "JengaPush":
        use_peg = os.environ.get("NP_JENGA_PEG", "1") == "1"
        spec = NS.robot_spec_peg(peg_radius=NS.PEG_R) if use_peg else NS.robot_spec_dex1()
        built = NS.build_jenga_scene(spec, e)
    else:
        raise ValueError(f"Unknown new precision task: {task}")

    info = dict(
        dir=str(out),
        lift=0.0,
        start=dict(xy=e["start"]["xy"], yaw=e["start"]["yaw"]),
        sb_id=e["id"],
        **built,
    )
    _EP.write_scene(spec, out, dict(surfaces={}, objects={}, simple=info, targeted=info))
    return info


def pull_objects(m, d, info) -> None:
    return None


def lifted(task: str, z0: float, z: float) -> bool:
    return False
