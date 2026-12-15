from dataclasses import dataclass

import numpy as np


@dataclass
class RepairSpec:
    skill_id: str
    family: str
    basis_key: str | None = None
    scale: float = 1.
    duration: int = 40
    particle_idx: int = 0
    hand_delay_ticks: int = 0
    hand_side: str = "keep"
    dx_dy_dyaw: tuple[float, float, float] = (0., 0., 0.)
    handback_ticks: int = 40


def synthesize_repair_chunk(spec, base_chunks, wb_basis, projector=None):
    base = base_chunks[spec.particle_idx]
    if spec.duration > len(base):
        base = np.pad(base, ((0, spec.duration - len(base)), (0, 0)), mode="edge")
    actions = base[:spec.duration].astype(np.float32, copy=True)
    mask = np.ones_like(actions)
    if spec.family == "particle_resample":
        return actions, mask
    if spec.family == "hand_timing":
        mask[:, :64] = 0
    else:
        if spec.family == "wb_residual":
            delta = wb_basis[spec.basis_key][:len(actions)]
        elif spec.family == "tangent_steer":
            alpha = projector.project(*spec.dx_dy_dyaw, max_norm=2.5)
            delta = np.einsum("r,rtd->td", alpha, projector.scaled_psi_np[:, :len(actions)])
        else:
            raise ValueError(spec.family)
        # Exact SONIC v1.1 grid in code_v2/sonic_latent_manifold.py.
        tokens = actions[:, :64] + spec.scale * delta
        actions[:, :64] = np.clip(np.round(tokens * 16) / 16, -.625, .625)
    if spec.hand_delay_ticks:
        hands = {"L": [64], "R": [65], "Bi": [64, 65]}[spec.hand_side]
        index = np.clip(np.arange(len(actions)) - spec.hand_delay_ticks, 0, len(base)-1)
        actions[:, hands] = base[index][:, hands]
        mask[:, 64:] = 0
        mask[:, hands] = 1
    return actions, mask


def skill_score(skill):
    return skill["verified_pass_rate"], skill["contrastive_wins"]


def propose_default_candidates(diag, active_hand, stage, matched_skills):
    first = [RepairSpec(**s["repair_spec"]) for s in sorted(matched_skills, key=skill_score, reverse=True)]
    cue = diag.get("visual_cue")
    delta = diag["dx_dy_dyaw"]
    lower = diag.get("category") == "Lower-Body-Control"
    if cue == "step_closer":
        basis = "psi_step_fwd"
    elif cue == "step_back":
        basis = "psi_step_back"
    elif cue == "turn_align":
        basis = "psi_turn_left" if delta[2] >= 0 else "psi_turn_right"
    elif lower:
        basis = "psi_step_fwd"
    elif diag["needs_floor_squat"] and stage == 0:
        basis = {"L": "psi_bend_left", "R": "psi_bend_right", "Bi": "psi_bend_bi"}[active_hand]
    else:
        basis = "psi_push_fwd"
    if all(abs(x) < 1e-4 for x in delta):
        delta = (.08, 0., 0.)
    defaults = [RepairSpec("resample", "particle_resample", particle_idx=1)]
    if lower:
        defaults.append(RepairSpec("psi_leg_push", "wb_residual", "psi_leg_push", duration=60))
    defaults.append(RepairSpec(basis, "wb_residual", basis, scale=.85))
    if lower and basis != "psi_step_fwd":
        defaults.append(RepairSpec("psi_step_fwd", "wb_residual", "psi_step_fwd", scale=.85))
    defaults += [
        RepairSpec("align", "tangent_steer", dx_dy_dyaw=delta),
        RepairSpec("delay", "hand_timing", hand_side=active_hand, hand_delay_ticks=8),
        RepairSpec("advance", "hand_timing", hand_side=active_hand, hand_delay_ticks=-8),
    ]
    preferred = diag.get("preferred_families", ())
    defaults.sort(key=lambda spec: spec.family not in preferred)
    used = {(s.family, s.basis_key, s.hand_delay_ticks) for s in first}
    return first + [s for s in defaults if (s.family, s.basis_key, s.hand_delay_ticks) not in used]
