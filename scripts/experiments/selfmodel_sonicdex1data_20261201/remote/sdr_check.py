"""selfmodel_sonicdex1data_20261201 on another machine: this machine against the reference recorded on vastgpu (ref.json).

  $PY sdr_check.py makeref <vastgpu smoke dir>   vastgpu only: writes ref.json beside this file (SX_REPO = the frozen copy)
  $PY sdr_check.py env                           library versions, the SONIC policy files, the Dex1 floor and walk_mars compiled
  $PY sdr_check.py smoke <smoke dir>             the smoke's segments (<smoke dir>/<part>/data/w000_000.npz) against vastgpu's
  $PY sdr_check.py repeat <smoke dir> <other>    two smokes of this machine against each other (INFO lines only)
SX_REPO = the frozen tree (sdr_env.sh). Lines start with OK, WARN or FAIL; the last line is "ENV OK" / "ENV FAIL" or
"SMOKE OK" / "SMOKE FAIL" (exit 0 / 1). FAIL: do not go on. WARN: go on, and copy the line into the report.
  env    FAIL: an encoder / decoder ONNX with another md5; a body mass, inertia, frame, joint range or joint dynamics of the
         Dex1 floor off by more than 1e-9; a scene that does not compile.  WARN: a library version, a policy yaml, a geom
         or the mesh vertices differ.
  smoke  FAIL: a missing part, no common segment, a data3 command more than CMD_TOL = 1e-6 from vastgpu's (the commands
         come from the seed and the planner's kinematic model alone; they are stored as float32, whose step is 6e-8 to
         1.2e-7 at their size, so another numpy build may round the last bit differently: 12-01, the 4090 with numpy 2.2.6
         against vastgpu's 1.26.4 gave 5.96e-08; another seed or model gives 1e-3 and more), a collection code file with
         another md5.  The landed points are reported only: SONIC's rollouts need not repeat bit for bit across machines.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = Path(os.environ.get("SDR_REF", HERE / "ref.json"))
CMD_TOL = 1e-6
REPO = Path(os.environ["SX_REPO"])
FLOOR = REPO / "outputs/scene/simple_g1_dex1/scene_locomani.xml"
MARS = REPO / "outputs/scene/walk_mars/scene_locomani.xml"
POLICY = ("model_encoder.onnx", "model_decoder.onnx", "config.yaml", "model_config.yaml", "observation_config.yaml")
HARD = ("body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat", "jnt_range", "jnt_stiffness", "dof_armature",
        "dof_damping", "dof_frictionloss", "actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange", "actuator_forcerange")  # fmt: skip
SOFT = ("geom_size", "geom_pos", "geom_quat", "geom_friction")
PARTS = ("data3", "data3b")
lines = []


def say(level, text):
    lines.append(level)
    print(f"{level} {text}", flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def versions():
    import mujoco
    import onnxruntime
    import scipy
    import torch

    return dict(python=sys.version.split()[0], mujoco=mujoco.__version__, numpy=np.__version__, onnxruntime=onnxruntime.__version__,
                torch=torch.__version__, scipy=scipy.__version__)  # fmt: skip


def policy():
    sys.path.insert(0, str(REPO / "src"))
    from locomani import paths

    return {f: md5(paths.sonic_policy_file(f)) for f in POLICY if os.path.exists(paths.sonic_policy_file(f))}


def floor():
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(FLOOR))
    o = dict(nq=int(m.nq), nv=int(m.nv), nu=int(m.nu), nbody=int(m.nbody), ngeom=int(m.ngeom), nmesh=int(m.nmesh), timestep=float(m.opt.timestep),
             bodies=[m.body(i).name for i in range(m.nbody)])  # fmt: skip
    for k in HARD + SOFT:
        o[k] = np.asarray(getattr(m, k), float).tolist()
    o["mesh_vert_md5"] = hashlib.md5(np.ascontiguousarray(m.mesh_vert, np.float32).tobytes()).hexdigest()
    return o


def segments(smoke, part):
    for k in ("REACHWM_GOAL_REF", "REACHWM_APPROACH", "REACHWM_QFIX", "REACHWM_FDVEL"):
        os.environ.setdefault(k, "1")
    sys.path.insert(0, str(REPO / "scripts/experiments/reachwm_20261030"))
    import data as DT

    D = DT.load(f"{smoke}/{part}/data/w000_000.npz")
    run = json.loads(Path(f"{smoke}/{part}/run.json").read_text())
    segs = [dict(key=[int(D["reset"][i]), int(D["chain"][i]), int(D["side"][i])], u=np.asarray(D["u"][i], float).tolist(),
                 pos_f=np.asarray(D["pos_f"][i], float).tolist()) for i in range(len(D["reset"]))]  # fmt: skip
    code = {k: v for k, v in run["md5"].items() if not k.endswith(".xml")}
    return dict(segments=segs, code_md5=code, table_md5=run.get("table_md5"), clean_stance_z=float(run["clean_stance"]["z"]))


def makeref(smoke):
    ref = dict(machine="vastgpu", versions=versions(), policy=policy(), floor=floor(), smoke={p: segments(smoke, p) for p in PARTS})
    REF.write_text(json.dumps(ref))
    print(f"wrote {REF}: {REF.stat().st_size} bytes; smoke segments {[len(ref['smoke'][p]['segments']) for p in PARTS]}")


def env():
    ref = json.loads(REF.read_text())
    v = versions()
    for k, r in ref["versions"].items():
        say("OK" if v[k] == r else "WARN", f"{k} {v[k]} (vastgpu {r})")
    p = policy()
    for f, r in ref["policy"].items():
        if p.get(f) == r:
            say("OK", f"policy {f} md5 {r[:8]}")
        else:
            say("FAIL" if f.endswith(".onnx") else "WARN", f"policy {f} md5 {str(p.get(f))[:8]}, vastgpu {r[:8]} (SONIC_POLICY={os.environ.get('SONIC_POLICY')})")
    try:
        f, r = floor(), ref["floor"]
        ints = [k for k in ("nq", "nv", "nu", "nbody", "ngeom", "nmesh", "timestep", "bodies") if f[k] != r[k]]
        bad = ints + [k for k in HARD if not ints and np.abs(np.asarray(f[k]) - np.asarray(r[k])).max() > 1e-9]
        soft = [k for k in SOFT if not ints and np.abs(np.asarray(f[k]) - np.asarray(r[k])).max() > 1e-9]
        soft += ["mesh_vert"] if f["mesh_vert_md5"] != r["mesh_vert_md5"] else []
        mass = float(np.sum(f["body_mass"]))
        say("FAIL" if bad else "OK", f"Dex1 floor: {f['nbody']} bodies, total mass {mass:.6f} kg; differs from vastgpu's in {bad or 'nothing that moves it'}")
        if soft:
            say("WARN", f"Dex1 floor: {soft} differ from vastgpu's (collision shapes / drawing)")
    except Exception as e:  # noqa: BLE001
        say("FAIL", f"Dex1 floor does not compile: {e}")
    try:
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(MARS))
        say("OK", f"walk_mars compiles: {m.nbody} bodies ({os.path.realpath(MARS)})")
    except Exception as e:  # noqa: BLE001
        say("FAIL", f"walk_mars does not compile: {e}")
    print("ENV FAIL" if "FAIL" in lines else "ENV OK")
    return 1 if "FAIL" in lines else 0


def smoke(d):
    ref = json.loads(REF.read_text())["smoke"]
    for part in PARTS:
        try:
            s = segments(d, part)
        except Exception as e:  # noqa: BLE001
            say("FAIL", f"{part}: no smoke data ({e})")
            continue
        r = ref[part]
        code = sorted(k for k in r["code_md5"] if s["code_md5"].get(k) != r["code_md5"][k])
        say("FAIL" if code else "OK", f"{part}: collection code md5s {'differ: ' + str(code) if code else 'as vastgpu'}; reach table "
            f"{'as vastgpu' if s['table_md5'] == r['table_md5'] else 'DIFFERS'}")  # fmt: skip
        if s["table_md5"] != r["table_md5"]:
            say("FAIL", f"{part}: reach table md5 {s['table_md5']}, vastgpu {r['table_md5']}")
        dz = abs(s["clean_stance_z"] - r["clean_stance_z"])
        say("OK" if dz < 1e-6 else "WARN", f"{part}: clean stance z {s['clean_stance_z']:.9f} m, vastgpu {r['clean_stance_z']:.9f} (differs {dz:.1e} m)")
        a = {tuple(x["key"]): x for x in s["segments"]}
        b = {tuple(x["key"]): x for x in r["segments"]}
        ks = sorted(set(a) & set(b))
        if not ks:
            say("FAIL", f"{part}: no common segment with vastgpu's smoke ({len(a)} here, {len(b)} there)")
            continue
        dua = np.concatenate([np.abs(np.asarray(a[k]["u"]) - np.asarray(b[k]["u"])) for k in ks])
        du, nu = float(dua.max()), f"{int((dua > 0).sum())} of {dua.size} numbers differ"
        dp = np.array([np.linalg.norm(np.asarray(a[k]["pos_f"]) - np.asarray(b[k]["pos_f"])) for k in ks]) * 100
        same = "bit-identical with vastgpu" if dp.max() == 0 else f"differ from vastgpu's by median {np.median(dp):.2f} cm, max {dp.max():.2f} cm"
        if part == "data3":
            say("OK" if du < CMD_TOL else "FAIL", f"{part}: {len(a)} segments here, {len(b)} on vastgpu, {len(ks)} common; max |command diff| {du:.2e} "
                f"({nu}; limit {CMD_TOL:.0e}, float32 step at this size about 6e-08)")  # fmt: skip
        else:
            say("OK", f"{part}: {len(a)} segments here, {len(b)} on vastgpu, {len(ks)} common; max |command diff| {du:.2e} ({nu}; data3b's commands depend on the state)")
        say("OK" if dp.max() == 0 else "WARN", f"{part}: landed points {same}; {int((dp == 0).sum())} of {len(ks)} segments bit-identical, {int((dp > 1).sum())} more than 1 cm away")
    print("SMOKE FAIL" if "FAIL" in lines else "SMOKE OK")
    return 1 if "FAIL" in lines else 0


def repeat(d, other):
    for part in PARTS:
        try:
            a = {tuple(x["key"]): x for x in segments(d, part)["segments"]}
            b = {tuple(x["key"]): x for x in segments(other, part)["segments"]}
        except Exception as e:  # noqa: BLE001
            print(f"INFO {part}: no repeat comparison ({e})")
            continue
        ks = sorted(set(a) & set(b))
        if not ks:
            print(f"INFO {part}: the two smokes of this machine share no segment ({len(a)}, {len(b)})")
            continue
        du = max(float(np.abs(np.asarray(a[k]["u"]) - np.asarray(b[k]["u"])).max()) for k in ks)
        dp = np.array([np.linalg.norm(np.asarray(a[k]["pos_f"]) - np.asarray(b[k]["pos_f"])) for k in ks]) * 100
        same = "bit-identical" if dp.max() == 0 else f"differ by median {np.median(dp):.2f} cm, max {dp.max():.2f} cm"
        print(f"INFO {part}: two smokes of this machine, {len(a)} and {len(b)} segments, {len(ks)} common; max |command diff| {du:.2e}; landed points {same}")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "repeat":
        sys.exit(repeat(sys.argv[2], sys.argv[3]))
    sys.exit(makeref(sys.argv[2]) if cmd == "makeref" else env() if cmd == "env" else smoke(sys.argv[2]))
