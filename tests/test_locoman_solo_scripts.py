"""The step scripts in solo mode (scripts/locoman/*.sh --mode solo, scripts/locoman/solo/): the mode is one option of
every step, the handback values do not move, a solo round resolves its own outputs, pools, sandbox, family and bed, and
the steps that differ hand over to their solo script."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from locomani.bench.locoman_solo.__main__ import build_parser, config_of

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "locoman"
SOLO = SCRIPTS / "solo"
NAMES = ("MODE", "FAMILY", "BENCH", "OUT", "R", "S", "H", "L", "STUDENT", "POOL_DIR", "TEACHER_SEED", "BASELINE",
         "PREV", "B", "M", "JUDGE", "HARVEST_REPS")  # fmt: skip
SOLO_STEPS = ("1b_pools.sh", "1c_baseline.sh", "5_dataset.sh", "7b_eval.sh", "7c_report.sh")  # steps with a solo script
SHARED_STEPS = ("1_serve.sh", "2_sandbox.sh", "3_loop.sh", "4_harvest.sh", "6_train.sh", "6b_export.sh",
                "7a_serve_candidate.sh", "status.sh")  # fmt: skip


def bash(script, *args, check=True):
    env = {**os.environ, "LOCOMAN_SANDBOXES": "/sandboxes"}
    return subprocess.run(["bash", "-c", script, *args], cwd=REPO, capture_output=True, text=True, env=env, check=check)


def round_env(*args) -> dict:
    show = " ".join(f'"${k}"' for k in NAMES)
    out = bash(f'source scripts/locoman/env.sh "$@" && printf "%s\\n" {show} "${{REST[*]}}"', "step.sh", *args).stdout
    return dict(zip((*NAMES, "REST"), out.split("\n")))


@pytest.mark.parametrize("script", sorted(p.name for p in SOLO.glob("*.sh")))
def test_every_solo_script_parses(script):
    subprocess.run(["bash", "-n", str(SOLO / script)], check=True)
    text = (SOLO / script).read_text()
    assert os.access(SOLO / script, os.X_OK) and "\nset -euo pipefail\n" in text
    assert 'source "$(dirname "$0")/../env.sh" "$@" --mode solo\n' in text  # a solo script is solo however it is called
    assert script in SOLO_STEPS and (SCRIPTS / script).is_file()  # and has its step of the same name


def test_the_default_mode_is_handback_and_its_values_do_not_move():
    for n in ("1", "3"):
        plain, named = round_env(n), round_env(n, "--mode", "handback")
        assert plain == named and plain["MODE"] == "handback" and plain["M"] == ""
        assert (plain["FAMILY"], plain["BENCH"], plain["OUT"]) == (
            "locoman_bc",
            "locomani.bench.locoman",
            "outputs/locoman",
        )
    one, three = round_env("1"), round_env("3")
    assert (one["R"], one["S"], one["POOL_DIR"]) == ("outputs/locoman/round1", "/sandboxes/locoman-bc-round1",
                                                     "outputs/locoman_bench_pools_placed")  # fmt: skip
    assert one["H"] == "/sandboxes/locoman-bc-round1/outputs/scene_rsi_20261016_hidden/locoman_bc"
    assert (three["STUDENT"], three["POOL_DIR"]) == ("gr00t-round2", "outputs/locoman_bench_pools_round3")
    assert three["TEACHER_SEED"] == "outputs/locoman/round2/teacher_final/skills"


def test_solo_round_one_is_the_70k_student_on_a_copy_of_the_strict_pools():
    e = round_env("1", "--mode", "solo")
    assert (e["MODE"], e["FAMILY"], e["BENCH"], e["M"]) == (
        "solo",
        "locoman_solo",
        "locomani.bench.locoman_solo",
        " --mode solo",
    )
    assert e["R"] == "outputs/locoman/solo/round1" and e["S"] == "/sandboxes/locoman-solo-round1"
    assert e["H"] == "/sandboxes/locoman-solo-round1/outputs/scene_rsi_20261016_hidden/locoman_solo"
    assert e["L"] == "outputs/locoman/locoman.json" and e["STUDENT"] == "gr00t-70k" and e["TEACHER_SEED"] == ""
    assert e["POOL_DIR"] == "outputs/locoman_solo_pools_round1" and e["PREV"] == ""
    assert e["BASELINE"] == "outputs/locoman/solo/round1/eval_70k" and e["JUDGE"] == "placed"


def test_a_later_solo_round_follows_the_solo_round_before():
    e = round_env("3", "--mode=solo")
    assert e["R"] == "outputs/locoman/solo/round3" and e["L"] == "outputs/locoman/solo/round3/locoman.json"
    assert e["STUDENT"] == "gr00t-solo-round2" and e["POOL_DIR"] == "outputs/locoman_solo_pools_round3"
    assert e["PREV"] == "outputs/locoman/solo/round2" and e["S"] == "/sandboxes/locoman-solo-round3"
    assert e["TEACHER_SEED"] == "outputs/locoman/solo/round2/teacher_final/skills"
    assert e["BASELINE"] == "outputs/locoman/solo/round2/eval_cand"


def test_the_mode_is_taken_out_of_the_steps_arguments_and_a_wrong_one_is_refused():
    assert round_env("2", "--retention", "--mode", "solo", "--run")["REST"] == "--retention --run"
    assert round_env("2", "--mode", "solo", "--run", "--mode", "solo")["MODE"] == "solo"  # as a solo script sources it
    assert round_env("2", "--iters", "3")["REST"] == "--iters 3"
    for bad in (("1", "--mode", "teacher"), ("1", "--mode"), ("1", "--mode=")):
        r = bash('source scripts/locoman/env.sh "$@"', "step.sh", *bad, check=False)
        assert r.returncode == 1 and "--mode must be handback or solo" in r.stderr, bad
    r = bash('source scripts/locoman/env.sh "$@"', "step.sh", "--mode", "solo", check=False)
    assert r.returncode == 1 and "usage: step.sh <round: 1, 2, ...> [--mode handback|solo]" in r.stderr


@pytest.mark.parametrize("n", ["1", "2"])
def test_the_solo_switches_are_the_solo_beds_config(n):
    e = round_env(n, "--mode", "solo")
    words = shlex.split(e["B"])
    assert words[::2] == ["--set"] * (len(words) // 2)
    cfg = config_of(words[1::2])
    assert (cfg.student, cfg.pool_dir, cfg.locoman_config, cfg.judge) == (e["STUDENT"], e["POOL_DIR"], e["L"], "placed")
    assert cfg.policy == "tcp://127.0.0.1:5555" and cfg.render is True and cfg.root_reruns == 2
    a = build_parser().parse_args(
        ["harvest", "bc1", "--skills", "pkg", "--out", "o", "--reps", e["HARVEST_REPS"], *words]
    )
    assert a.reps == 4 and a.set == words[1::2]


@pytest.mark.parametrize("script", SOLO_STEPS)
def test_a_step_that_differs_hands_over_to_its_solo_script(script):
    text = (SCRIPTS / script).read_text()
    head = text.split('source "$(dirname "$0")/env.sh" "$@"\n', 1)
    assert len(head) == 2 and head[1].lstrip().startswith('solo_step "$@"'), (
        script
    )  # before anything of the handback step
    # `exec` replaced by a print: what the step would become in solo mode, and nothing in handback mode
    run = 'source scripts/locoman/env.sh "$@"; exec() { printf "%s\\n" "$@"; }; solo_step "$@"; echo stayed'
    out = bash(run, f"scripts/locoman/{script}", "2", "--mode", "solo", "--retention").stdout.split("\n")
    assert out[:5] == [str(SOLO / script), "2", "--mode", "solo", "--retention"]
    assert bash(run, f"scripts/locoman/{script}", "2", "--retention").stdout == "stayed\n"


@pytest.mark.parametrize("script", SHARED_STEPS)
def test_a_shared_step_takes_the_mode_from_env(script):
    text = (SCRIPTS / script).read_text()
    assert 'source "$(dirname "$0")/env.sh" "$@"\n' in text and "solo_step" not in text
    assert "[--mode handback|solo]" in text  # its usage line names the option
    for fixed in ("locoman_bc", "locomani.bench.locoman ", "outputs/locoman/round", "locoman-bc-round"):
        code = "\n".join(x for x in text.splitlines() if not x.lstrip().startswith("#"))
        assert fixed not in code, (script, fixed)  # nothing of the handback mode is written out in a shared step


def test_the_baseline_step_is_the_solo_modes_and_round_ones():
    r = subprocess.run([str(SCRIPTS / "1c_baseline.sh"), "1"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 1 and "this step is the solo mode's" in r.stderr
    r = subprocess.run(
        [str(SCRIPTS / "1c_baseline.sh"), "2", "--mode", "solo"], cwd=REPO, capture_output=True, text=True
    )
    assert r.returncode == 1 and "the 70k baseline belongs to round 1" in r.stderr


def test_what_the_solo_steps_run():
    pools, base = (SOLO / "1b_pools.sh").read_text(), (SOLO / "1c_baseline.sh").read_text()
    assert (
        '-m "$BENCH" classify --task "$1" --pool "$2" $B' in pools and "pools --task" in pools and "--count 60" in pools
    )
    assert 'cp -rL "$POOL_SOURCE" "$POOL_DIR"' in pools and "POOL_SOURCE=outputs/locoman_bench_pools_placed" in pools
    assert '[ ! -d "$POOL_DIR" ]' in pools and "failure_classes.json" in pools and "xargs -P 6" in pools
    assert "rm " not in pools and "mv " not in pools  # the handback pools are copied, never moved or removed
    for text, out in ((base, '"${BASELINE}_pilot"'), ((SOLO / "7b_eval.sh").read_text(), '"$R/eval_cand_pilot"')):
        assert f"-m locomani.locoman.solo.evaluate run --out-dir {out}" in text
        assert f"-m locomani.locoman.solo.evaluate merge --out-dir {out} --num-shards 4" in text
    evalsh = (SOLO / "7b_eval.sh").read_text()
    assert "-m locomani.locoman.evaluate run --task-set retention" in evalsh  # the retention set stays official
    report = (SOLO / "7c_report.sh").read_text()
    assert "-m locomani.locoman.solo.evaluate report" in report and '--first "70k=$FIRST"' in report
    assert "exit 1" not in report and "Nothing stops by itself on a FAIL" in report
    dataset = (SOLO / "5_dataset.sh").read_text()
    assert "d=$OUT/round$k/harvest" in dataset and "locomani.locoman.placed" not in dataset.replace("# ", "")
    assert "MIN_EPISODES=20" in dataset and "warning:" in dataset and "exit 1" not in dataset
    harvest, loop, sandbox = ((SCRIPTS / n).read_text() for n in ("4_harvest.sh", "3_loop.sh", "2_sandbox.sh"))
    assert '-m "$BENCH" harvest' in harvest and '--mode "$MODE" --run' in harvest
    assert '"$FAMILY"' in loop and '"$FAMILY"' in sandbox and 'BB.ADAPTERS[fam["bench"]["name"]]' in sandbox
