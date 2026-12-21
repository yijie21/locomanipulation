"""The LocoMan teacher package's static guard: the seed and a scripted package pass; the simulator, the judge, the root,
files, the network, dynamic access, private attributes and motion outside env.me / env.blocks are refused."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from locomani.bench.locoman import guard as G
from locomani.bench.locoman.config import SEED_DIR

GOOD = """
import math


def _approach(env):
    p = env.view.pelvis()
    g = env.view.goal()
    board, table = env.view.region(), env.view.support()
    if board is not None and table is not None:
        env.note(f"board {board['name']} table {table['name']}")
    env.me.walk_to(g, speed=env.K.get("walk_speed", 0.3))
    env.blocks.resample()
    env.mark("approach")
    env.note(f"pelvis {p}")
    return math.hypot(1.0, 2.0)


def run(env):
    _approach(env)
    env.me.arms_home()
    env.me.reach("left", env.view.target())
    env.me.grip("both")
    env.handback("gripped")
    return {"ok": True}
"""

BAD = {
    "R4": ["x = env.view.goal()\njudge = 1\n", "import mujoco\n", "f = open('/tmp/x')\n", "seed = 3\n",
           "snapshot = env.t\n", "import socket\n", "y = env.me.walk_to.mjData\n"],
    "R5": ["import scipy\n", "from collections.abc import Mapping\nimport random\n"],
    "R6": ["z = getattr(env, 'me')\n", "w = env.__dict__\n"],
    "R8": ["from locomani.bench import options\n"],
    "R9": ["v = env.me._ctrl\n", "u = env.view._env\n"],
    "R10": ["env.step(None)\n", "q = env.me.teleport\n", "env.blocks.encode_direct()\n", "env.policy_noise = 1\n"],
}  # fmt: skip


def cand(tmp_path, text, extra=None):
    d = tmp_path / "pkg"
    shutil.copytree(SEED_DIR, d, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    (d / "skill.py").write_text(text)
    for name, body in (extra or {}).items():
        (d / name).write_text(body)
    return d


def test_selftest_and_the_seed():
    assert G.selftest() == "selftest ok"
    assert G.check(SEED_DIR, SEED_DIR)["ok"]


def test_the_motion_names_the_guard_allows_are_the_motors():
    from locomani.locoman.teacher.motor import LocomanMotor

    assert "arms_home" in G.SUB_API["me"] and len(G.SUB_API["me"]) == 10
    assert all(callable(getattr(LocomanMotor, name, None)) for name in G.SUB_API["me"])


def test_a_scripted_package_passes(tmp_path):
    seed = (SEED_DIR / "skill.py").read_text()
    res = G.check(SEED_DIR, cand(tmp_path, seed.replace("def run(env):", GOOD.strip() + "\n\n\ndef _old_run(env):")))
    assert res["ok"], res["violations"]


@pytest.mark.parametrize("rule,line", [(r, x) for r, xs in BAD.items() for x in xs])
def test_bad_packages_are_refused(tmp_path, rule, line):
    res = G.check(SEED_DIR, cand(tmp_path, (SEED_DIR / "skill.py").read_text() + "\n" + line))
    assert not res["ok"] and any(v.startswith(rule + " ") for v in res["violations"]), res["violations"]


def test_files_frozen_init_and_growth(tmp_path):
    d = cand(tmp_path, (SEED_DIR / "skill.py").read_text(), {"helper.py": "x = 1\n", "notes.txt": "hi\n"})
    v = G.check(SEED_DIR, d)["violations"]
    assert any(x.startswith("R1 files not allowed") and "helper.py" in x and "notes.txt" in x for x in v)
    d2 = tmp_path / "p2"
    shutil.copytree(SEED_DIR, d2, ignore=shutil.ignore_patterns("__pycache__"))
    (d2 / "__init__.py").write_text((SEED_DIR / "__init__.py").read_text() + "\n# edited\n")
    assert any("R1 __init__.py is frozen" in x for x in G.check(SEED_DIR, d2)["violations"])
    (d2 / "__init__.py").write_bytes((SEED_DIR / "__init__.py").read_bytes())
    (d2 / "skill.py").write_text((SEED_DIR / "skill.py").read_text() + "x = 1\n" * (G.MAX_GROWTH + 1))
    assert any(x.startswith("R7") for x in G.check(SEED_DIR, d2)["violations"])
    (d2 / "skill.py").write_text("def run(env:\n")
    assert any(x.startswith("R2") for x in G.check(SEED_DIR, d2)["violations"])


def test_the_guard_runs_isolated_as_the_loop_runs_it(tmp_path):
    """backend_bench.run_guard: `python -I guard.py <base> <cand>` -> JSON, exit 0 / 1 (stdlib only)."""
    g = Path(G.__file__)
    ok = subprocess.run([sys.executable, "-I", str(g), str(SEED_DIR), str(SEED_DIR)], capture_output=True, text=True)
    assert ok.returncode == 0 and json.loads(ok.stdout)["ok"]
    bad = cand(tmp_path, (SEED_DIR / "skill.py").read_text() + "\nimport os\n")
    r = subprocess.run([sys.executable, "-I", str(g), str(SEED_DIR), str(bad)], capture_output=True, text=True)
    assert r.returncode == 1 and json.loads(r.stdout)["violations"][0].startswith("R4")
