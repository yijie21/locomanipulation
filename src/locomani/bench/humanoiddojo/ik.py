"""Damped-least-squares bimanual arm + waist IK directly on the live HumanoidDojo MuJoCo model.

Uses a private `mj.MjData(model)` scratch buffer so IK never mutates simulator state.
Solves world-frame left and/or right palm targets into a 29-joint MuJoCo body configuration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.truth import DEFAULT_PALM_OFFSET

WAIST_IDX = (12, 13, 14)
LEFT_ARM_IDX = (15, 16, 17, 18, 19, 20, 21)
RIGHT_ARM_IDX = (22, 23, 24, 25, 26, 27, 28)


def _rot_err_vec(r_cur: np.ndarray, r_des: np.ndarray) -> np.ndarray:
    """Small-angle world-frame rotation error vector from `r_cur` to `r_des`."""
    r_err = r_des @ r_cur.T
    return 0.5 * np.array(
        [r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]],
        dtype=np.float64,
    )


class BimanualArmIK:
    """Fast MuJoCo Jacobian DLS solver for G1 bimanual box grasping & carrying."""

    def __init__(
        self,
        model: Any,
        qa_body29: np.ndarray,
        va_body29: np.ndarray,
        rootqa: int,
        wrist_bids: dict[str, int],
        palm_ids: dict[str, list[int]],
    ):
        import mujoco as mj

        self._mj = mj
        self.model = model
        self.data = mj.MjData(model)
        self.qa = np.asarray(qa_body29, dtype=np.int64).reshape(29)
        self.va = np.asarray(va_body29, dtype=np.int64).reshape(29)
        self.rootqa = int(rootqa)
        self.wrist_bids = {k: int(v) for k, v in wrist_bids.items()}
        self.palm_ids = {k: [int(i) for i in v] for k, v in palm_ids.items()}

        qpos2jnt = {int(model.jnt_qposadr[j]): j for j in range(int(model.njnt))}
        jids = [qpos2jnt[int(a)] for a in self.qa]
        self.lo = np.array([float(model.jnt_range[j][0]) for j in jids], dtype=np.float64)
        self.hi = np.array([float(model.jnt_range[j][1]) for j in jids], dtype=np.float64)
        # Keep waist pitch/roll safe for standing balance while allowing shelf/conveyor reach
        self.lo[12], self.hi[12] = max(self.lo[12], -0.45), min(self.hi[12], 0.45)
        self.lo[13], self.hi[13] = max(self.lo[13], -0.20), min(self.hi[13], 0.20)
        self.lo[14], self.hi[14] = max(self.lo[14], -0.15), min(self.hi[14], 0.34)

    def _palm_pos_and_jac(self, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mj = self._mj
        bid = self.wrist_bids[side]
        pids = self.palm_ids.get(side) or []
        nv = int(self.model.nv)
        if pids:
            pos = np.mean([self.data.xpos[i] for i in pids], axis=0)
            jp = np.zeros((3, nv), dtype=np.float64)
            tmp = np.zeros((3, nv), dtype=np.float64)
            for i in pids:
                mj.mj_jacBody(self.model, self.data, tmp, None, i)
                jp += tmp
            jp /= len(pids)
            jr = np.zeros((3, nv), dtype=np.float64)
            mj.mj_jacBody(self.model, self.data, None, jr, bid)
            return pos, jp, jr
        pos = self.data.xpos[bid] + self.data.xmat[bid].reshape(3, 3) @ DEFAULT_PALM_OFFSET
        jp = np.zeros((3, nv), dtype=np.float64)
        jr = np.zeros((3, nv), dtype=np.float64)
        mj.mj_jac(self.model, self.data, jp, jr, pos, bid)
        return pos.copy(), jp, jr

    def __call__(
        self,
        pelvis: dict,
        q_init29: np.ndarray,
        targets: dict[str, np.ndarray],
        orientations: dict[str, np.ndarray | None],
        *,
        use_waist: bool = False,
        iters: int = 80,
        damping: float = 0.03,
        rot_weight: float = 0.15,
        posture_weight: float = 0.01,
    ) -> np.ndarray:
        """Solve 29-joint body targets for world-frame left/right palm goals."""
        mj = self._mj
        q = np.asarray(q_init29, dtype=np.float64).reshape(29).copy()
        q_ref = q.copy()
        active: list[int] = []
        if use_waist:
            active.extend(WAIST_IDX)
        if "left" in targets:
            active.extend(LEFT_ARM_IDX)
        if "right" in targets:
            active.extend(RIGHT_ARM_IDX)
        if not active:
            return q
        act_idx = np.asarray(active, dtype=np.int64)
        dof_cols = self.va[act_idx]
        w_reg = np.full(len(act_idx), damping, dtype=np.float64)
        if use_waist:
            w_reg[:3] = damping * 2.5  # prefer arms, allow smooth forward torso lean

        self.data.qpos[:] = self.model.qpos0
        self.data.qpos[self.rootqa : self.rootqa + 3] = np.asarray(pelvis["pos"], dtype=np.float64)
        self.data.qpos[self.rootqa + 3 : self.rootqa + 7] = np.asarray(pelvis["quat"], dtype=np.float64)

        for _ in range(int(iters)):
            self.data.qpos[self.qa] = q
            mj.mj_kinematics(self.model, self.data)
            mj.mj_comPos(self.model, self.data)
            rows_j, rows_e = [], []
            max_pos_err = 0.0
            for side, p_des in targets.items():
                p_cur, jp, jr = self._palm_pos_and_jac(side)
                err = np.asarray(p_des, dtype=np.float64).reshape(3) - p_cur
                max_pos_err = max(max_pos_err, float(np.linalg.norm(err)))
                rows_j.append(jp[:, dof_cols])
                rows_e.append(err)
                r_des = orientations.get(side)
                if r_des is not None:
                    r_cur = self.data.xmat[self.wrist_bids[side]].reshape(3, 3)
                    rows_j.append(rot_weight * jr[:, dof_cols])
                    rows_e.append(rot_weight * _rot_err_vec(r_cur, np.asarray(r_des, dtype=np.float64)))
            if max_pos_err < 0.004:
                break
            j_mat = np.vstack(rows_j)
            e_vec = np.concatenate(rows_e)
            lhs = j_mat.T @ j_mat + np.diag(w_reg)
            rhs = j_mat.T @ e_vec + posture_weight * (q_ref[act_idx] - q[act_idx])
            dq = np.linalg.solve(lhs, rhs)
            q[act_idx] = np.clip(q[act_idx] + np.clip(dq, -0.25, 0.25), self.lo[act_idx], self.hi[act_idx])
        return q
