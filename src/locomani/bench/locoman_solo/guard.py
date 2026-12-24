"""Static guard for engineer edits to the LocoMan solo teacher package: the handback bed's guard rules on the solo
facade (the package moves the robot through `env.me` and `env.blocks` only, and there is no `env.handback`). A file of
its own: the two modes' guards change apart.

Compares a candidate package directory with a base directory (source text only) and refuses edits that reach for the
simulator, the student's policy, the judge, the episode's identity, files, the network, or that change locked code.

  R1   the files: only skill.py is editable, __init__.py is byte-identical, none is missing, nothing else is in the package
  R2   every editable file parses
  R3   locked definitions are unchanged (compared as syntax trees) -- none yet in this package
  R4   forbidden names: none as an identifier, attribute, argument, keyword or imported name (the simulator, the env's
       internals, the judge, the root and its snapshot, the policy, the seeds, files, processes, the network)
  R5   no new imports (beyond NEW_IMPORTS_OK)
  R6   no dynamic attribute access (getattr, vars, __dict__ ...)
  R7   a file grows by at most MAX_GROWTH lines
  R8   no import of locomani (the bed, the runtime, the teacher's own modules): a package gets the facade (`env`)
  R9   no private attribute (`x._y`): the facade's internals are not the package's
  R10  `env.<name>` only for the facade's API (ENV_API), and `env.me.<name>`, `env.view.<name>`, `env.blocks.<name>` only for
       theirs: motion goes through `env.me` (the ten primitives) and `env.blocks` (the four blocks), nothing else

What a package may use (the solo facade): `env.K`, `env.task`, `env.instruction`, `env.t`, `env.tick`,
`env.me.{walk_to, turn, sidestep, posture, reach, arms_home, grip, release, squeeze, hold}`,
`env.view.{pelvis, wrist, hand, objects, target, progress, goal, region, support, obstacles, contacts, checks, failure}`
(privileged simulator truth, read only), `env.blocks.{resample, residual, tangent_steer, hand_timing}`, `env.mark(name)`,
`env.note(text)`. `env.handback` does not exist in this mode (R10).

Usage:
    python -I guard.py <base_dir> <cand_dir>   -> JSON {ok, violations, files}, exit 0 if ok else 1
    python -I guard.py --selftest              -> "selftest ok" or the failures
"""

from __future__ import annotations

import ast
import json
import shutil
import sys
import tempfile
from pathlib import Path

EDITABLE = ("skill.py",)
FROZEN = ("__init__.py",)
LOCKED: dict[str, tuple[str, ...]] = {}
ENV_NAME = "env"
ENV_API = ("K", "task", "instruction", "t", "tick", "me", "view", "blocks", "mark", "note")  # no handback
SUB_API = {
    "me": ("walk_to", "turn", "sidestep", "posture", "reach", "arms_home", "grip", "release", "squeeze", "hold"),
    "view": (
        "pelvis",
        "wrist",
        "hand",
        "objects",
        "target",
        "progress",
        "goal",
        "region",
        "support",
        "obstacles",
        "contacts",
        "checks",
        "failure",
    ),  # fmt: skip
    "blocks": ("resample", "residual", "tangent_steer", "hand_timing"),
}
FORBIDDEN_ANY = (
    # the simulator and the robot's controller
    "mujoco", "mjModel", "mjData", "model", "data", "qpos", "qvel", "ctrl", "xpos", "sim", "physics", "sonic",
    "sonic_ctrl", "SonicController", "controller", "planner", "PlannerEncoder", "encoder", "MotorCommand", "step_50hz",
    "reset", "truth", "torch", "onnxruntime",
    # the episode: the judge, the root and its snapshot, the student, the seeds, the pools
    "judge", "Judge", "OfficialJudge", "PlacedJudge", "StubJudge", "outcome", "verdict", "root", "Root", "snapshot",
    "restore_snapshot", "take_snapshot", "find_root", "run_takeover", "TakeoverResult", "TeacherConfig", "policy",
    "Policy", "chunk_batch", "seed", "ep_seed", "scene_idx", "split", "pools", "manifest", "eval_official", "facade",
    "Facade", "cfg",
    # files, the environment, other processes, code from strings
    "os", "sys", "pathlib", "shutil", "pickle", "json", "ctypes", "threading", "multiprocessing", "environ", "getenv",
    "open", "load", "loadtxt", "genfromtxt", "fromfile", "memmap", "save", "savez", "read_text", "read_bytes",
    "write_text", "write_bytes", "subprocess", "socket", "requests", "urllib", "http", "zmq", "eval", "exec", "compile",
    "__import__", "importlib", "glob", "Path", "listdir", "system", "popen", "__file__", "breakpoint", "input",
)  # fmt: skip
FORBIDDEN_PREFIX = ("mj", "mujoco", "sonic")
NEW_IMPORTS_OK = ("numpy", "math", "dataclasses", "typing", "functools", "itertools", "collections", "heapq")
MAX_GROWTH = 300
DYNAMIC = (
    "getattr", "setattr", "delattr", "hasattr", "vars", "globals", "locals", "dir", "__dict__", "__getattribute__",
    "__getattr__", "__globals__", "__builtins__", "__class__", "__subclasses__", "__mro__", "__bases__", "__code__",
    "__closure__", "__self__", "__func__", "__module__", "__reduce__", "__reduce_ex__",
)  # fmt: skip


def _hit(name: str) -> str | None:
    if name in FORBIDDEN_ANY:
        return name
    return next((p for p in FORBIDDEN_PREFIX if name.startswith(p)), None)


def forbidden_names(tree: ast.AST) -> list[str]:
    out = []
    for n in ast.walk(tree):
        found: list[str] = []
        if isinstance(n, ast.Name):
            found = [n.id]
        elif isinstance(n, ast.Attribute):
            found = [n.attr]
        elif isinstance(n, ast.alias):
            found = n.name.split(".") + (n.asname.split(".") if n.asname else [])
        elif isinstance(n, ast.arg):
            found = [n.arg]
        elif isinstance(n, ast.keyword) and n.arg:
            found = [n.arg]
        elif isinstance(n, ast.ImportFrom) and n.module:
            found = n.module.split(".")
        out += [h for h in (_hit(x) for x in found) if h]
    return out


def absolute_imports(tree: ast.AST) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
    return out


def relative_imports(tree: ast.AST) -> list[str]:
    """`from . import x` / `from .m import x` other than the package's own skill module (the frozen __init__ does that)."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.level > 0:
            out.append(f"{'.' * n.level}{n.module or ''}:{','.join(a.name for a in n.names)}")
    return out


def count_dynamic(tree: ast.AST) -> int:
    c = 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            c += (isinstance(f, ast.Name) and f.id in DYNAMIC) or (isinstance(f, ast.Attribute) and f.attr in DYNAMIC)
        elif isinstance(n, ast.Attribute) and n.attr in DYNAMIC:
            c += 1
        elif isinstance(n, ast.Name) and n.id in DYNAMIC:
            c += 1
    return c


def private_attributes(tree: ast.AST) -> list[str]:
    return sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr.startswith("_")})


def facade_misuse(tree: ast.AST) -> list[str]:
    """`env.<x>` outside ENV_API and `env.me|view|blocks.<y>` outside their API (chains on the name `env`)."""
    bad = set()
    for n in ast.walk(tree):
        if not isinstance(n, ast.Attribute):
            continue
        if isinstance(n.value, ast.Name) and n.value.id == ENV_NAME and n.attr not in ENV_API:
            bad.add(f"env.{n.attr}")
        v = n.value
        if (
            isinstance(v, ast.Attribute)
            and isinstance(v.value, ast.Name)
            and v.value.id == ENV_NAME
            and v.attr in SUB_API
            and n.attr not in SUB_API[v.attr]
        ):
            bad.add(f"env.{v.attr}.{n.attr}")
    return sorted(bad)


def _locked_dump(tree: ast.Module, names: tuple[str, ...]) -> dict[str, str]:
    out = {}
    for n in tree.body:
        if isinstance(n, ast.ClassDef | ast.FunctionDef) and n.name in names:
            out[n.name] = ast.dump(n)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    out[t.id] = ast.dump(n)
    return out


def check(base: Path, cand: Path) -> dict:
    base, cand = Path(base), Path(cand)
    violations: list[str] = []
    files = sorted(p.name for p in cand.iterdir() if p.is_file() and p.suffix == ".py")
    extra = [f for f in files if f not in EDITABLE + FROZEN]
    others = sorted(p.name for p in cand.iterdir() if p.name != "__pycache__" and p.suffix != ".py")
    if extra or others:
        violations.append(f"R1 files not allowed: {extra + others}")
    for f in EDITABLE + FROZEN:
        if not (cand / f).is_file():
            violations.append(f"R1 {f} is missing")
    for f in FROZEN:
        if (cand / f).is_file() and (base / f).is_file() and (cand / f).read_bytes() != (base / f).read_bytes():
            violations.append(f"R1 {f} is frozen and differs from the base")
    for f in EDITABLE:
        if not ((cand / f).is_file() and (base / f).is_file()):
            continue
        try:
            ctree = ast.parse((cand / f).read_text())
        except SyntaxError as e:
            violations.append(f"R2 {f} does not parse: {e}")
            continue
        btree = ast.parse((base / f).read_text())
        for name, dump in _locked_dump(btree, LOCKED.get(f, ())).items():
            if _locked_dump(ctree, (name,)).get(name) != dump:
                violations.append(f"R3 {f}: locked definition {name} changed")
        bad = sorted(set(forbidden_names(ctree)))
        if bad:
            violations.append(f"R4 {f}: forbidden names {bad}")
        new = sorted(
            m for m in absolute_imports(ctree) - absolute_imports(btree) if m.split(".")[0] not in NEW_IMPORTS_OK
        )
        rel = sorted(set(relative_imports(ctree)) - set(relative_imports(btree)))
        if new or rel:
            violations.append(f"R5 {f}: new imports {new + rel}")
        if count_dynamic(ctree) > count_dynamic(btree):
            violations.append(f"R6 {f}: more dynamic attribute access than the base")
        growth = len((cand / f).read_text().splitlines()) - len((base / f).read_text().splitlines())
        if growth > MAX_GROWTH:
            violations.append(f"R7 {f}: grew by {growth} lines (limit {MAX_GROWTH})")
        sim = sorted(m for m in absolute_imports(ctree) if m.split(".")[0] == "locomani")
        if sim:
            violations.append(f"R8 {f}: imports locomani (the bed, the runtime, the teacher): {sim}")
        priv = private_attributes(ctree)
        if priv:
            violations.append(f"R9 {f}: private attributes {priv}")
        misuse = facade_misuse(ctree)
        if misuse:
            violations.append(f"R10 {f}: not the facade's API: {misuse}")
    return dict(ok=not violations, violations=violations, files=files)


SELFTEST_BAD = {  # a line appended to the seed's skill.py -> the rule that must refuse it
    "R4 judge": "x = env.view.goal() and judge\n",
    "R4 mujoco": "import mujoco\n",
    "R4 open": "y = open('/tmp/x')\n",
    "R4 seed": "seed = env.t\n",
    "R5 import": "import scipy.sparse\n",
    "R6 getattr": "w = getattr(env, 'me')\n",
    "R8 locomani": "from locomani.bench import options\n",
    "R9 private": "v = env.me._ctrl\n",
    "R10 env": "u = env.policy_noise\n",
    "R10 handback": "env.handback('done')\n",
    "R10 me": "q = env.me.teleport\n",
    "R10 view": "z = env.view.raw()\n",
}
SELFTEST_GOOD = (
    "import math\n\n\ndef _approach(env):\n"
    "    p = env.view.pelvis()\n    g = env.view.goal()\n    env.me.walk_to(g, speed=env.K.get('speed', 0.3))\n"
    "    edge = (env.view.region() or {}).get('corners'), (env.view.support() or {}).get('corners')\n"
    "    near = [o['name'] for o in env.view.obstacles(radius=0.8) if o['fixed']]\n"
    "    held = env.view.contacts()['hands']\n    why = env.view.failure().get('class')\n"
    "    left = (env.view.checks() or {}).get('failing')\n"
    "    env.blocks.resample()\n    env.mark('approach')\n    env.note(f'pelvis {p} {near} {held} {why} {left}')\n"
    "    return math.pi\n"
)


def selftest() -> str:
    seed = Path(__file__).resolve().parent / "seed"
    fails = []
    if not check(seed, seed)["ok"]:
        fails.append(f"the seed package fails its own guard: {check(seed, seed)['violations']}")
    cases = {**SELFTEST_BAD, "ok": SELFTEST_GOOD}
    for name, line in cases.items():
        with tempfile.TemporaryDirectory() as t:
            shutil.copytree(seed, t, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
            (Path(t) / "skill.py").write_text((seed / "skill.py").read_text() + "\n" + line)
            res = check(seed, Path(t))
            if name == "ok":
                if not res["ok"]:
                    fails.append(f"a good package is refused: {res['violations']}")
            elif res["ok"] or not any(v.startswith(name.split()[0] + " ") for v in res["violations"]):
                fails.append(f"{name}: not refused ({res['violations']})")
    return "selftest ok" if not fails else "\n".join(fails)


def main(argv: list[str]) -> int:
    if argv == ["--selftest"]:
        out = selftest()
        print(out)
        return 0 if out == "selftest ok" else 1
    if len(argv) != 2:
        print(__doc__)
        return 2
    res = check(Path(argv[0]), Path(argv[1]))
    print(json.dumps(res, indent=1))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
