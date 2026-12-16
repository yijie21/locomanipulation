"""Two-level screening of a takeover at its handback point (decision Q10 C).

Level 1 (`level1`, always): what the simulator shows at handback against the root. Physical-monitor alerts during the
teacher's control, judge progress gained (stages and normalized score), the primary object's displacement and height
change, the pelvis tilt, and `has_valid_progress` on the monitor's metrics. The score is

    level1 = 0                                                        if the robot fell or an alert fired
           = stage gain + score gain + min(1, object displacement / 0.10 m) * 0.5     otherwise

Level 2 (`level2`, when a risk model is given): the student's risk of failing from the handback state, from
`policy.features` of the chunk the student would sample there and `risk.predict_risk`; `level2 = 1 - risk`.
"""

from __future__ import annotations

import numpy as np

OBJECT_SCALE_M = 0.10


def state_of(env, judge) -> dict:
    """The quantities level 1 compares: judge stage and score, primary object position, pelvis tilt."""
    from locomani.locoman import g1

    b = env.im.base_qpos
    obj = np.asarray(env._get_primary_obj_pos(), dtype=float).copy()
    return dict(
        stage=int(judge.completed_steps),
        score=float(judge.r.get("normalized_score", 0.0)),
        object=obj,
        tilt_deg=float(g1.pelvis_tilt_and_roll_deg(env.mjData.qpos[b + 3 : b + 7])[0]),
        tick=int(env.step_50hz),
    )


def level1(start: dict, end: dict, *, alerts, tilt_max_deg: float, fell: bool, valid_progress: bool | None) -> dict:
    disp = end["object"] - start["object"]
    out = dict(
        physical_alert=bool(alerts),
        alert_reasons=sorted({a["reason"] for a in alerts}),
        stage_gain=end["stage"] - start["stage"],
        score_gain=round(end["score"] - start["score"], 4),
        object_disp_m=round(float(np.linalg.norm(disp)), 4),
        object_dz_m=round(float(disp[2]) if disp.size >= 3 else 0.0, 4),
        tilt_max_deg=round(float(tilt_max_deg), 1),
        tilt_end_deg=round(float(end["tilt_deg"]), 1),
        fell=bool(fell),
        valid_progress=valid_progress,
        ticks=end["tick"] - start["tick"],
    )
    if fell or alerts:
        score = 0.0
    else:
        score = out["stage_gain"] + out["score_gain"] + 0.5 * min(1.0, out["object_disp_m"] / OBJECT_SCALE_M)
    out["level1"] = round(float(score), 4)
    return out


def level2(env, judge, policy, risk, history, *, noise=None) -> dict:
    """The student's failure risk at the current state (None when the policy has no features)."""
    obs = env._last_obs if env._last_obs is not None else env.get_gr00t_obs()
    chunk = np.asarray(policy.chunk(obs, noise), dtype=np.float32)
    feats = policy.features(obs, chunk)
    if not feats or "vis_tokens" not in feats:
        return dict(risk=None, level2=None, why="the policy has no features")
    r = float(
        risk.predict_risk(
            feats["vis_tokens"],
            np.stack(history).astype(np.float32),
            chunk,
            judge.completed_steps,
            judge.total_steps,
            env.step_50hz / float(env.spec["max_steps_50hz"]),
        )
    )
    return dict(risk=round(r, 4), level2=round(1.0 - r, 4))
