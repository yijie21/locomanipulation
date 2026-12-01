"""selfmodel_dex1data_20261201: the self model's data scene with the Dex1 hands (the targeted scenes' robot) on an empty floor.

  dex1_floor.py <frozen repo> <out dir>
1. rebuilds SIMPLE's Dex3 floor scene with the frozen repo's episodes.floor() into <out dir>/dex3_rebuild and compares it,
   compiled, with the frozen repo's outputs/scene/simple_g1_sonic (the scene D and D2's data were recorded in);
2. writes <out dir>/simple_g1_dex1/scene_locomani.xml with episodes.write_scene() from tg_scene.robot_spec() (TG_HAND=dex1:
   SONIC's g1_29dof_with_dex1.xml, episodes.robot_spec's solver options and head camera, the massless Dex3 stand-ins the
   recorder reads), meta as the Dex3 floor's;
3. compares the Dex1 floor with simple_g1_sonic: every body outside the two hands, every joint's dynamics, the options.
Run from the current worktree (its tg_scene.py and episodes.py) with the sim venv; PYTHONPATH=src.
"""
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

FROZEN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
W = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(W / "scripts/experiments/targeted_20261130"), str(W / "scripts/experiments/simple_eval_20261112")]
os.environ["TG_HAND"] = "dex1"
import episodes as EP  # noqa: E402
import tg_scene as T  # noqa: E402

ref = mujoco.MjModel.from_xml_path(str(FROZEN / "outputs/scene/simple_g1_sonic/scene_locomani.xml"))
meta = json.loads((FROZEN / "outputs/scene/simple_g1_sonic/scene_meta.json").read_text())


def hand(m, b):
    wy = {m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")}
    while b > 0:
        if b in wy:
            return True
        b = int(m.body_parentid[b])
    return False


def compare(a, b, tag, skip_hands):
    bad = []
    na = {a.body(i).name: i for i in range(a.nbody)}
    nb = {b.body(i).name: i for i in range(b.nbody)}
    for n, i in na.items():
        if skip_hands and hand(a, i):
            continue
        j = nb.get(n)
        if j is None:
            bad.append(f"body {n} missing")
            continue
        for k in ("body_mass", "body_ipos", "body_inertia", "body_pos", "body_quat"):
            if np.abs(np.asarray(getattr(a, k)[i]) - np.asarray(getattr(b, k)[j])).max() > 1e-6:
                bad.append(f"body {n} {k}")
    for n in [a.joint(i).name for i in range(a.njnt)]:
        ja = a.joint(n)
        if skip_hands and hand(a, int(ja.bodyid[0])):
            continue
        jb = b.joint(n)
        da, db = int(ja.dofadr[0]), int(jb.dofadr[0])
        for k in ("dof_armature", "dof_damping", "dof_frictionloss"):
            if abs(float(getattr(a, k)[da]) - float(getattr(b, k)[db])) > 1e-9:
                bad.append(f"joint {n} {k}")
        if np.abs(ja.range - jb.range).max() > 1e-9:
            bad.append(f"joint {n} range")
    for k in ("timestep", "gravity", "integrator", "cone", "impratio", "noslip_iterations"):
        if np.any(np.asarray(getattr(a.opt, k)) != np.asarray(getattr(b.opt, k))):
            bad.append(f"option {k}")
    print(f"{tag}: {'IDENTICAL' if not bad else 'DIFFERENT'} ({a.nbody} / {b.nbody} bodies, {a.njnt} / {b.njnt} joints, "
          f"{a.nu} / {b.nu} actuators{', hands skipped' if skip_hands else ''}); {bad[:12]}")
    return not bad


# 1. the Dex3 floor rebuilt with the frozen repo's episodes.floor()
sys.path.insert(0, str(FROZEN / "scripts/experiments/simple_eval_20261112"))
import importlib.util  # noqa: E402

spec_ = importlib.util.spec_from_file_location("episodes_frozen", FROZEN / "scripts/experiments/simple_eval_20261112/episodes.py")
EPF = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(EPF)
EPF.floor(OUT / "dex3_rebuild")
ok1 = compare(ref, mujoco.MjModel.from_xml_path(str(OUT / "dex3_rebuild/scene_locomani.xml")), "Dex3 floor rebuilt vs simple_g1_sonic", False)
# 2. the Dex1 floor
d1 = OUT / "simple_g1_dex1"
d1.mkdir(parents=True, exist_ok=True)
EP.write_scene(T.robot_spec(), d1, meta)
m1 = mujoco.MjModel.from_xml_path(str(d1 / "scene_locomani.xml"))
# 3. the Dex1 floor vs the Dex3 floor outside the hands, and the hands
ok2 = compare(ref, m1, "Dex1 floor vs simple_g1_sonic", True)
for s in ("right", "left"):
    for m, tag in ((ref, "Dex3"), (m1, "Dex1")):
        ids = [i for i in range(m.nbody) if hand(m, i)]
        print(f"  {s} hand {tag}: {m.body_mass[ids].sum():.4f} kg, {len(ids)} bodies")
print("FLOOR CHECKS PASS" if ok1 and ok2 else "FLOOR CHECKS FAIL")
