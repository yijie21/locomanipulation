"""The LocoMan bed is registered: its switches resolve, `python -m locomani.bench table` lists it, the loop's adapter
table and family file agree with the bed's pools and tasks, and the hidden pool blocks fall inside the built pools."""

import copy
import io
import json
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RSI = REPO / "scripts" / "rsi"
sys.path.insert(0, str(RSI))

import backend_bench as BB  # noqa: E402
import bench_pools as BP  # noqa: E402

from locomani import profiles  # noqa: E402
from locomani.bench import BENCHES, registry, resolve  # noqa: E402
from locomani.bench import __main__ as bench_cli  # noqa: E402
from locomani.bench.locoman import SPEC  # noqa: E402
from locomani.bench.locoman.config import KINDS, POOLS, SCOPE, TASKS, check_scope, pool_size  # noqa: E402


def test_the_bench_is_registered_and_resolves():
    assert "locoman" in BENCHES and profiles.names("bench") == sorted(BENCHES)
    assert registry.spec("locoman") is SPEC
    o = resolve("locoman").options
    assert (o.target, o.sensor, o.self_pose, o.controller_root, o.controller) == (
        "truth",
        "none",
        "truth",
        "truth",
        "native",
    )
    check_scope(o)
    for axis, ok in SCOPE.items():
        assert getattr(o, axis) in ok


def test_the_table_lists_locoman():
    out = io.StringIO()
    with redirect_stdout(out):
        bench_cli.main(["table"])
    assert "LocoMan (locoman)" in out.getvalue()


def test_the_adapter_entry_matches_the_bed():
    ad = BB.ADAPTERS["locoman"]
    assert ad["module"] == "locomani.bench.locoman" and ad["rows"] == "bench_locoman" and ad["units"] == 1
    assert ad["pool_mode"] == "seeds" and ad["stub_file"] == "skill.py"
    assert ad["pool_sizes"] == {k: pool_size(k) for k in KINDS}
    assert set(ad["tasks"]) == set(TASKS)
    assert (REPO / ad["seed"] / "skill.py").is_file() and (REPO / ad["guard"]).is_file()
    assert {"pools", "run_dir", "lock_file"} <= set(ad["own"])
    assert BP.id_refusal(ad, "bc1/E/0") and BP.id_refusal(ad, "bc1/P/60") and BP.id_refusal(ad, "bc1/A/160")
    assert BP.id_refusal(ad, "bc1/A/104", "P") and BP.id_refusal(ad, "nope/P/0")
    assert BP.id_refusal(ad, "bc1/P/59") is None and BP.id_refusal(ad, "bc6/S/159") is None


def test_the_family_file_and_the_hidden_blocks(tmp_path):
    fam = json.loads((RSI / "families" / "locoman_bc.json").read_text())
    assert fam["backend"] == "bench" and fam["bench"]["name"] == "locoman" and fam["tasks"] == ["bc1", "bc3", "bc6"]
    assert fam["bench"]["python"] == "third_party/SIMPLE/.venv/bin/python" and "GR00T" in fam["bench"]["about_python"]
    assert fam["caps"]["teacher_caps"] == dict(tier_b_cap=0.30, fallback_cap=0.20, exempt=[], learn_tol=0.05)
    assert fam["pools"]["accept"]["seed"] == fam["pools"]["sealed"]["seed"]
    assert (RSI / "rules_notes" / "locoman.md").read_text().startswith("## ")
    assert BB.seeded(fam)
    BB.check_bench(fam)
    ad = BB.ADAPTERS["locoman"]
    for pool, letter in (("diag", "P"), ("accept", "A"), ("sealed", "S")):
        out = tmp_path / pool
        res = BP.draw(fam, ad, pool, out)
        ids = [json.loads(p.read_text())["episode_id"] for p in sorted(out.glob("*_s*.json"))]
        assert res["written"] == fam["pools"][pool]["n"] == len(ids)
        first, size = POOLS[letter]
        for eid in ids:
            task, let, n = eid.split("/")
            assert let == letter and first <= int(n) < first + size and task in fam["tasks"], eid
            assert BP.id_refusal(ad, eid, "PAS") is None
    keep = fam["sandbox"]["keep"]
    for f in (
        "scripts/rsi/bench_locoman.py",
        "scripts/rsi/bench_seeded.py",
        "scripts/rsi/rules_notes/locoman.md",
        "scripts/rsi/families/locoman_bc.json",
        "scripts/rsi/families/locoman_bc_tasks.jsonl",
    ):
        assert f in keep and (REPO / f).exists(), f


def test_a_later_round_starts_from_an_earlier_rounds_final_package(tmp_path, monkeypatch):
    # bench.seed (2026-12-17): the seed package, the gate's first incumbent and the sandbox's read-only copy all come from
    # the named package below the bench root; without the key they are the adapter's empty seed
    from locomani.bench.locoman import guard

    fam = copy.deepcopy(BB.load("locoman_bc"))
    root = tmp_path / "root"
    root.mkdir()
    for d in ("src", "configs"):
        (root / d).symlink_to(REPO / d)
    fam["bench"]["root"] = str(root)
    assert BB.base_rel(fam) == BB.ADAPTERS["locoman"]["seed"]
    seed = REPO / BB.ADAPTERS["locoman"]["seed"]
    rel = "outputs/locoman/round1/teacher_final/skills"
    shutil.copytree(seed, root / rel, ignore=shutil.ignore_patterns("__pycache__"))
    (root / rel / "skill.py").write_text((seed / "skill.py").read_text() + "\n# round 1 final package\n")
    fam["bench"]["seed"] = rel
    BB.check_bench(fam)
    assert BB.base_rel(fam) == rel and BB.base_dir(fam) == (root / rel).resolve()
    assert BB.layout(fam)["seed"] == (root / rel).resolve()
    monkeypatch.setenv("RSI_PACKAGE_ROOT", str(tmp_path / "state"))
    pkg = BB.ensure_package(fam)
    assert "# round 1 final package" in (pkg / "skill.py").read_text()
    assert guard.check(BB.base_dir(fam), pkg)["ok"]
    with pytest.raises(BB.BaseWriteRefused):
        BB.guard_write(fam, root / rel / "skill.py")
    dest = tmp_path / "sandbox"
    dest.mkdir()
    BB.sandbox(dest, fam)
    copied = dest / fam["sandbox"]["dir"] / rel / "skill.py"
    assert "# round 1 final package" in copied.read_text()
    for bad in ("", "/abs/skills", "../skills", "outputs/../../skills"):
        fam["bench"]["seed"] = bad
        with pytest.raises(ValueError, match="relative path below bench.root"):
            BB.check_bench(fam)
    fam["bench"]["seed"] = "outputs/locoman/round0/teacher_final/skills"
    with pytest.raises(ValueError, match="is not a directory"):
        BB.base_dir(fam)
