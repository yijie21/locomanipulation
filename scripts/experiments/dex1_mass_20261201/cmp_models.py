# dex1_mass_20261201, before the run: # read-only: SIMPLE's G1+Dex3 (D2's training robot) vs the targeted scenes' G1+Dex1 (TG_HAND=dex1), per body and per arm joint
import importlib, os, sys
import mujoco, numpy as np
W = "/workspace/code/locomanipulation-selfwm"
sys.path[:0] = [W + "/scripts/experiments/targeted_20261130", W + "/scripts/experiments/simple_eval_20261112"]
os.environ["TG_HAND"] = "dex3"; import tg_scene as T3; m3 = T3.robot_spec().compile()
os.environ["TG_HAND"] = "dex1"; T1 = importlib.reload(T3); m1 = T1.robot_spec().compile()
def sub(m, root):
    r = m.body(root).id; ids = [b for b in range(m.nbody) if b == r or any(p == r for p in anc(m, b))]; return ids
def anc(m, b):
    out = []
    while b > 0: b = m.body_parentid[b]; out.append(b)
    return out
for m, nm in ((m3, "dex3"), (m1, "dex1")):
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    wy = m.body("right_wrist_yaw_link").id; Rw, pw = d.xmat[wy].reshape(3, 3), d.xpos[wy]
    ids = sub(m, "right_wrist_yaw_link"); M = m.body_mass[ids].sum(); c = (m.body_mass[ids, None] * d.xipos[ids]).sum(0) / M
    print(f"{nm}: right wrist-yaw subtree mass {M:.4f} kg, CoM in wrist frame {np.round(Rw.T @ (c - pw), 4).tolist()}, bodies {len(ids)}; total robot mass {m.body_mass.sum():.3f}")
names = lambda m: {m.body(i).name for i in range(m.nbody)}
common = sorted(names(m3) & names(m1))
print("bodies whose mass / CoM / inertia differ (common names):")
for n in common:
    a, b = m3.body(n), m1.body(n)
    dm, dc, di = float(b.mass - a.mass), np.abs(b.ipos - a.ipos).max(), np.abs(b.inertia - a.inertia).max()
    if abs(dm) > 1e-4 or dc > 1e-4 or di > 1e-6:
        print(f"  {n:32s} mass {float(a.mass):.4f} -> {float(b.mass):.4f}  CoM max d {dc*100:.2f} cm  inertia max d {di:.2e}")
print("joints (right arm, waist): armature / damping / frictionloss / range")
for j in ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"] + [f"right_{x}_joint" for x in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")]:
    a, b = m3.joint(j), m1.joint(j)
    da = (float(m3.dof_armature[a.dofadr[0]]), float(m1.dof_armature[b.dofadr[0]])); dd = (float(m3.dof_damping[a.dofadr[0]]), float(m1.dof_damping[b.dofadr[0]]))
    df = (float(m3.dof_frictionloss[a.dofadr[0]]), float(m1.dof_frictionloss[b.dofadr[0]]))
    print(f"  {j:28s} arm {da[0]:.4f}/{da[1]:.4f} damp {dd[0]:.3f}/{dd[1]:.3f} fric {df[0]:.3f}/{df[1]:.3f} range {np.round(a.range,3).tolist()}/{np.round(b.range,3).tolist()}")
print("actuators: dex3", m3.nu, "dex1", m1.nu, "; option timestep", m3.opt.timestep, m1.opt.timestep, "gravity", m3.opt.gravity, m1.opt.gravity)
