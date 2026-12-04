"""Runner hooking PegBox, BreakerToggle, and JengaPush cleanly into simple_bench.py
WITHOUT modifying simple_bench.py, tg_scene.py, or tg_bench.py!

For JengaPush (which uses 30 real free-body blocks rather than slide joints), we wrap the
MuJoCo step tick to evaluate real target-block displacement along -Y (>= 3.5 cm) AND
zero tower collapse / zero non-target displacement (max |dz| < 1.5 cm, max |dxy| < 2.0 cm)
on every episode and write exact physical metrics into the output JSONL row!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "simple_eval_20261112"))
sys.path.insert(0, str(HERE.parent / "targeted_20261130"))
sys.path.insert(0, str(HERE.parent / "selfmodel_simplecmp_20261126"))

import np_bench  # noqa: E402
import simple_bench as SB  # noqa: E402

NEW_TASKS = ("PegBox", "BreakerToggle", "JengaPush")
# Register cleanly into simple_bench and (when --correct is enabled) scmp_correct task registries:
SB.PRESS_TASKS = SB.PRESS_TASKS + NEW_TASKS
SB.TG_TASKS = SB.TG_TASKS + NEW_TASKS
if "--correct" in sys.argv:
    import scmp_correct as SCMP  # noqa: E402

    SCMP.TASKS = tuple(SCMP.TASKS) + NEW_TASKS
for _t in NEW_TASKS:
    SB.LIMIT_S[_t] = 24.0  # generous official limit for walk-in + 2-stage reach

# Monkey-patch tg_bench resolution cleanly ONLY when running one of NEW_TASKS!
_orig_episode = SB.episode


def _patched_episode(ep, method, a, models, rep=None):
    # Ensure EP points to np_bench and allow chained pregrasp after front waypoint!
    SB.EP = SB.P.EP = np_bench
    if getattr(a, "corr", None) is not None:
        a.corr.sb_task = True
    if ep["task"] != "JengaPush":
        return _orig_episode(ep, method, a, models, rep)

    # For JengaPush: wrap Env so we observe all 30 Jenga blocks cleanly before & after the push!
    # We intercept simple_bench's build & finish by recording the scene's Jenga blocks right at step end via a thin Env wrapper.
    orig_env_cls = SB.E.Env
    jenga_state = {}

    class JengaTrackingEnv(orig_env_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._jenga_bids = {}
            self._jenga_p0 = {}
            self._jenga_tgt = jenga_state.get("target_body")
            self._jenga_max_tgt_push = 0.0
            self._jenga_first_ok_t = None
            self._jenga_collapsed = False
            self._jenga_worst_other_dz = 0.0
            self._jenga_worst_other_dxy = 0.0
            for k in range(self.sim.m.nbody):
                nm = self.sim.m.body(k).name
                if nm.startswith("blk_"):
                    self._jenga_bids[nm] = k
            jenga_state["env"] = self
            orig_tick = self.m.tick

            def _tracked_tick():
                ok_t = orig_tick()
                if self._jenga_tgt is None:
                    self._jenga_tgt = jenga_state.get("target_body")
                if self._jenga_tgt is not None:
                    # Wait 0.40 s for initial gravity settle before capturing tower reference poses
                    if not self._jenga_p0 and self.m.t >= 0.40:
                        for nm, bid in self._jenga_bids.items():
                            self._jenga_p0[nm] = self.sim.d.xpos[bid].copy()
                    elif self._jenga_p0:
                        p_t = self.sim.d.xpos[self._jenga_bids[self._jenga_tgt]]
                        p0_t = self._jenga_p0[self._jenga_tgt]
                        push_disp = float(-(p_t[1] - p0_t[1]))
                        if push_disp > self._jenga_max_tgt_push:
                            self._jenga_max_tgt_push = push_disp
                        worst_dz, worst_dxy = 0.0, 0.0
                        for nm, bid in self._jenga_bids.items():
                            if nm == self._jenga_tgt:
                                continue
                            dp = self.sim.d.xpos[bid] - self._jenga_p0[nm]
                            dz = abs(float(dp[2]))
                            dxy = float(np.hypot(dp[0], dp[1]))
                            if dz > worst_dz:
                                worst_dz = dz
                            if dxy > worst_dxy:
                                worst_dxy = dxy
                        if worst_dz > self._jenga_worst_other_dz:
                            self._jenga_worst_other_dz = worst_dz
                        if worst_dxy > self._jenga_worst_other_dxy:
                            self._jenga_worst_other_dxy = worst_dxy
                        if worst_dz >= 0.015 or worst_dxy >= 0.020:
                            self._jenga_collapsed = True
                        if self._jenga_first_ok_t is None and push_disp >= 0.035 and not self._jenga_collapsed:
                            self._jenga_first_ok_t = float(self.m.t)
                return ok_t

            self.m.tick = _tracked_tick

    orig_build = np_bench.build

    def _build_capture(ep_, out_=None):
        info = orig_build(ep_, out_)
        jenga_state["target_body"] = info["press"]["target_body"]
        return info

    SB.E.Env = JengaTrackingEnv
    np_bench.build = _build_capture
    try:
        row = _orig_episode(ep, method, a, models, rep)
    finally:
        SB.E.Env = orig_env_cls
        np_bench.build = orig_build

    env = jenga_state.get("env")
    if env is not None and env._jenga_tgt is not None and env._jenga_p0:
        p_t = env.sim.d.xpos[env._jenga_bids[env._jenga_tgt]]
        p0_t = env._jenga_p0[env._jenga_tgt]
        final_push_cm = round(float(-(p_t[1] - p0_t[1])) * 100.0, 2)
        max_push_cm = round(env._jenga_max_tgt_push * 100.0, 2)
        worst_dz_cm = round(env._jenga_worst_other_dz * 100.0, 2)
        worst_dxy_cm = round(env._jenga_worst_other_dxy * 100.0, 2)
        intact = (not env._jenga_collapsed) and (worst_dz_cm < 1.5) and (worst_dxy_cm < 2.0)
        ok = (max_push_cm >= 3.5) and intact and (row.get("fell") is None)
        row["success_end"] = bool(ok)
        row["success_45"] = bool(ok)
        row["success_official"] = bool(ok)
        row["t_success"] = env._jenga_first_ok_t if ok else None
        row["jenga"] = dict(
            target_body=env._jenga_tgt,
            max_push_cm=max_push_cm,
            final_push_cm=final_push_cm,
            worst_other_dz_cm=worst_dz_cm,
            worst_other_dxy_cm=worst_dxy_cm,
            tower_intact=bool(intact),
        )
    return row


SB.episode = _patched_episode

# Ensure simple_bench's main() uses np_bench instead of tg_bench for NEW_TASKS!
import tg_bench as _orig_tg_bench  # noqa: E402

_orig_tg_episodes = _orig_tg_bench.episodes
_orig_tg_build = _orig_tg_bench.build


def _dispatch_episodes(task: str):
    if task in NEW_TASKS:
        return np_bench.episodes(task)
    return _orig_tg_episodes(task)


def _dispatch_build(ep: dict, out=None):
    if ep["task"] in NEW_TASKS:
        return np_bench.build(ep, out)
    return _orig_tg_build(ep, out)


_orig_tg_bench.episodes = _dispatch_episodes
_orig_tg_bench.build = _dispatch_build


if __name__ == "__main__":
    # For JengaPush, initialize block reference positions right after Env.reset() finishes!
    # Wait: let's add a tiny dummy sensor joint in np_scene.build_jenga_scene AND call init_jenga_ref right on first step!
    SB.main()
