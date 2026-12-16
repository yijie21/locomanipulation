"""The `humano` replacement: a SONIC v1.1 decoder controller with the interface the legacy LocoMan env used.

The legacy env imported `humano.wbc.sonic.controller.SonicController` and `humano.wbc.base.{RobotState,
MotorCommand}` from a cluster checkout that is not available here. This module wraps the official LocoMan
`eval/sync_eval_mujoco/sonic.py::SonicController` (imported under a private name, see `g1.official_module`) and
adds what the env needs: `reset(reload_model=False)`, `log_state_only(rs)`, `step(rs, token64) -> MotorCommand` and
a picklable `get_state()` / `set_state()`.

What the official controller does, per call (verified by reading its source at 1ccfdde):
  * one history entry of 93 values: base angular velocity (body frame), (q - default_angles) and dq in IsaacLab order,
    the previous raw action, the body-frame gravity direction; 10 entries are kept;
  * the decoder input is token(64) + the 10-entry history regrouped per field = 994 values, cast to float32;
  * after `reset` the history holds 10 sentinel entries (zeros, gravity +z, matching the C++ StateLogger's padding);
  * `q_target = default_angles + raw[isaaclab_to_mujoco] * g1_action_scale`; `last_action` becomes raw (float64).

What this shim adds, and what is inferred about `humano` rather than verified:
  * `step` returns MotorCommand(q_target, dq_target=0, kp=kps, kd=kds, tau_ff=0); the env's PD and effort clip
    consume it like the legacy env did. That humano's command had zero dq_target and tau_ff is inferred from the
    legacy env, which reads both fields but never sets them (its own stand command used zeros).
  * `log_state_only` appends the same 93-value entry without running the decoder, using the current `last_action`
    (zeros right after `reset`). Inferred from the name and from the legacy reset, which calls it 10 times so that
    the first decoder call sees a full history of real states; whether humano also advanced a frame counter or
    stored a different last-action value is not known.
  * Last-action timing: the entry logged at tick t carries the raw action decoded at tick t-1 (the official layout,
    `his_last_actions_10frame_step1`). humano's StateLogger was written against the same C++ deploy, so the same
    timing is assumed; not verifiable without humano.
  * Precision: history in float64, the decoder input float32 (official). humano's internal dtype is unknown; any
    difference is below float32 resolution of the decoder input except where float64 sums round differently.
  * Gravity is computed from the base quaternion (`g1.gravity_body`, float64), as the legacy env passed only the
    quaternion. The official eval uses the pelvis xmat instead; the two agree to ~1e-16.
  * humano kept `_frame_index`, `_control_tick_count`, `_last_inference_index` and a cached command. At 50 Hz with
    one decoder call per control tick those counters carry no extra information, so they are not reproduced;
    `get_state()` carries history, last action and the last command instead.
Fidelity against cluster runs therefore stays unverified until the same episode is replayed on both.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from locomani.locoman import g1


@dataclass
class RobotState:
    body_q: np.ndarray  # 29 body joint positions, MuJoCo order
    body_dq: np.ndarray  # 29 body joint velocities, MuJoCo order
    base_quat: np.ndarray  # pelvis orientation, wxyz (world)
    base_ang_vel: np.ndarray  # pelvis angular velocity in the body frame (MuJoCo free-joint qvel[3:6])
    pelvis_z: float


@dataclass
class MotorCommand:
    q_target: np.ndarray
    dq_target: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    tau_ff: np.ndarray


class SonicController:
    """SONIC v1.1 decoder at one call per 50 Hz tick, wrapping the official LocoMan controller.

    `cfg` is a `LocomanConfig`: `sonic_dir` (decoder, encoder, observation_config.yaml), `parameters_hpp`,
    `official_root` and `onnx_threads`. Construction runs the encoder once for the standing token
    (`initial_token`), as the official constructor does.
    """

    def __init__(self, cfg):
        self._cfg = cfg
        module = g1.official_module(cfg.path("official_root"), "sync_eval_mujoco.sonic")
        self._official = module.SonicController(
            cfg.path("sonic_dir"), parameters=cfg.path("parameters_hpp"), threads=int(cfg.onnx_threads)
        )
        self._module = module
        p = self._official.parameters
        self.parameters = {k: v.copy() for k, v in p.items()}
        self.default_angles = p["default_angles"].copy()
        self.kps = p["kps"].copy()
        self.kds = p["kds"].copy()
        self.action_scale = p["g1_action_scale"].copy()
        self.mujoco_to_isaaclab = p["mujoco_to_isaaclab"].copy()
        self.isaaclab_to_mujoco = p["isaaclab_to_mujoco"].copy()
        self.initial_token = np.asarray(self._official.initial_token, dtype=np.float32).copy()
        self.last_command: MotorCommand | None = None
        self.last_obs: np.ndarray | None = None  # the most recent 994-D decoder input (float32)

    # -- lifecycle -------------------------------------------------------------------------------------------------
    def reset(self, reload_model: bool = False) -> None:
        """Clear history and last action (official sentinel history); `reload_model` rebuilds the ONNX session."""
        if reload_model:
            decoder = self._module.session(self._cfg.sonic_file("model_decoder.onnx"), int(self._cfg.onnx_threads))
            self._official.decoder = decoder
        self._official.reset()
        self.last_command = None
        self.last_obs = None

    # -- per tick ---------------------------------------------------------------------------------------------------
    def _entry(self, rs: RobotState) -> np.ndarray:
        order = self.mujoco_to_isaaclab
        return np.concatenate(
            [
                np.asarray(rs.base_ang_vel, dtype=np.float64),
                (np.asarray(rs.body_q, dtype=np.float64) - self.default_angles)[order],
                np.asarray(rs.body_dq, dtype=np.float64)[order],
                self._official.last_action,
                g1.gravity_body(rs.base_quat),
            ]
        )

    def log_state_only(self, rs: RobotState) -> None:
        """Append one measured state to the decoder history without running the decoder."""
        entry = self._entry(rs)
        if entry.shape != (93,) or not np.isfinite(entry).all():
            raise ValueError("invalid measured SONIC state")
        self._official.history.append(entry)

    def step(self, rs: RobotState, token64: np.ndarray) -> MotorCommand:
        """Append the state, decode one action for `token64`, return the body PD command (MuJoCo order)."""
        token = np.asarray(token64, dtype=np.float64).reshape(64)
        target, _raw, obs = self._official.action(
            token,
            np.asarray(rs.body_q, dtype=np.float64),
            np.asarray(rs.body_dq, dtype=np.float64),
            np.asarray(rs.base_ang_vel, dtype=np.float64),
            g1.gravity_body(rs.base_quat),
        )
        self.last_obs = obs
        cmd = MotorCommand(
            q_target=np.asarray(target, dtype=np.float64),
            dq_target=np.zeros(29, dtype=np.float64),
            kp=self.kps.copy(),
            kd=self.kds.copy(),
            tau_ff=np.zeros(29, dtype=np.float64),
        )
        self.last_command = cmd
        return cmd

    # -- snapshot ---------------------------------------------------------------------------------------------------
    @property
    def last_action(self) -> np.ndarray:
        return self._official.last_action.copy()

    def get_state(self) -> dict:
        """A picklable deep copy of everything the next decoder call depends on."""
        return {
            "history": np.stack([np.asarray(e, dtype=np.float64) for e in self._official.history]),
            "last_action": np.asarray(self._official.last_action, dtype=np.float64).copy(),
            "last_command": copy.deepcopy(self.last_command),
        }

    def set_state(self, state: dict) -> None:
        history = np.asarray(state["history"], dtype=np.float64)
        if history.shape != (10, 93):
            raise ValueError(f"SONIC history must be (10, 93), got {history.shape}")
        self._official.history.clear()
        for row in history:
            self._official.history.append(row.copy())
        self._official.last_action = np.asarray(state["last_action"], dtype=np.float64).copy()
        self.last_command = copy.deepcopy(state.get("last_command"))
        self.last_obs = None

    def metadata(self) -> dict:
        """File hashes and parameters, as the official controller reports them."""
        return self._official.metadata()
