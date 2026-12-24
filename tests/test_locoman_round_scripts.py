"""The step scripts of one round of the LocoMan outer loop (scripts/locoman/): they parse, every round resolves its own
paths, student, pools, teacher seed and baseline, and the bench switches they pass are the bed's config fields."""

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from locomani.bench.locoman.config import LocomanBenchConfig

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "locoman"
NAMES = ("R", "L", "STUDENT", "POOL_DIR", "TEACHER_SEED", "BASELINE", "S", "B", "HARVEST_REPS", "JUDGE")


def round_env(n) -> dict:
    show = " ".join(f'"${k}"' for k in NAMES)
    out = subprocess.run(
        ["bash", "-c", f'source scripts/locoman/env.sh {n} && printf "%s\\n" {show}'],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={**os.environ, "LOCOMAN_SANDBOXES": "/sandboxes"},
        check=True,
    ).stdout
    return dict(zip(NAMES, out.split("\n")))


@pytest.mark.parametrize("script", sorted(p.name for p in SCRIPTS.glob("*.sh")))
def test_every_script_parses(script):
    subprocess.run(["bash", "-n", str(SCRIPTS / script)], check=True)
    if script != "env.sh":
        assert os.access(SCRIPTS / script, os.X_OK), script
        assert "\nset -euo pipefail\n" in (SCRIPTS / script).read_text()


def test_round_one_is_the_70k_student_from_the_empty_seed():
    e = round_env(1)
    assert e["R"] == "outputs/locoman/round1" and e["L"] == "outputs/locoman/locoman.json"
    assert (e["STUDENT"], e["POOL_DIR"], e["TEACHER_SEED"]) == ("gr00t-70k", "outputs/locoman_bench_pools_placed", "")
    assert e["BASELINE"] == "outputs/locoman/round1/eval_70k" and e["S"] == "/sandboxes/locoman-bc-round1"


def test_a_later_round_follows_the_one_before():
    e = round_env(3)
    assert e["R"] == "outputs/locoman/round3" and e["L"] == "outputs/locoman/round3/locoman.json"
    assert e["STUDENT"] == "gr00t-round2" and e["POOL_DIR"] == "outputs/locoman_bench_pools_round3"
    assert e["TEACHER_SEED"] == "outputs/locoman/round2/teacher_final/skills"
    assert e["BASELINE"] == "outputs/locoman/round2/eval_cand" and e["S"] == "/sandboxes/locoman-bc-round3"


@pytest.mark.parametrize("n", [1, 2])
def test_the_bench_switches_are_config_fields(n):
    e = round_env(n)
    words = shlex.split(e["B"])
    assert words[::2] == ["--set"] * (len(words) // 2)
    cfg = LocomanBenchConfig().with_overrides(words[1::2])
    assert (cfg.student, cfg.pool_dir, cfg.locoman_config) == (e["STUDENT"], e["POOL_DIR"], e["L"])
    assert cfg.policy == "tcp://127.0.0.1:5555" and cfg.render is True


def test_the_harvest_takes_four_policy_seeds_per_scene():
    from locomani.bench.locoman.__main__ import build_parser

    reps = round_env(1)["HARVEST_REPS"]
    a = build_parser().parse_args(["harvest", "bc1", "--skills", "pkg", "--out", "out", "--reps", reps])
    assert a.reps == 4
    assert '--reps "$HARVEST_REPS"' in (SCRIPTS / "4_harvest.sh").read_text()


def test_the_round_judges_by_placed_and_the_dataset_reads_the_placed_rescues():
    """Pools, the loop's family file and the harvest take the round's judge; round 1's placed pools are their own."""
    for k in (1, 2):
        e = round_env(k)
        cfg = LocomanBenchConfig().with_overrides(shlex.split(e["B"])[1::2])
        assert e["JUDGE"] == "placed" and cfg.judge == "placed" and cfg.root_reruns == 2
    assert round_env(1)["POOL_DIR"] == "outputs/locoman_bench_pools_placed"
    harvest, sandbox = (SCRIPTS / "4_harvest.sh").read_text(), (SCRIPTS / "2_sandbox.sh").read_text()
    assert '--reps "$HARVEST_REPS" $B ||' in harvest and "is not this loop's final package" in harvest
    assert "pool_dir=pool_dir, judge=judge" in sandbox and '"$ROUND" "$JUDGE" "$LOCK_WAIT_S" <<' in sandbox
    assert "pools --task" in (SCRIPTS / "1b_pools.sh").read_text()
    dataset = (SCRIPTS / "5_dataset.sh").read_text()
    assert "-m locomani.locoman.placed --harvest-root" in dataset and 'roots+=("$p")' in dataset
    assert "p=outputs/locoman/round$k/harvest_placed" in dataset


def bash_env(**over) -> dict:
    """This environment without the workspace variables, plus `over`: what a step script sees from a given shell."""
    env = {k: v for k, v in os.environ.items() if k not in ("LOCOMANI_WORKSPACE", "LOCOMANI_TMP", "RSI_MODEL")}
    return {**env, "LOCOMANI_SANDBOXES": "/sandboxes", **over}


@pytest.mark.parametrize(
    "over, scratch",
    [
        ({}, "/workspace/tmp"),
        ({"LOCOMANI_WORKSPACE": "/ws"}, "/ws/tmp"),
        ({"LOCOMANI_WORKSPACE": "/ws", "LOCOMANI_TMP": "/t"}, "/t"),
        ({"RSI_MODEL": "claude-some-model"}, "/workspace/tmp"),  # the loop's roles read it (scripts/rsi/state.py)
    ],
)
def test_a_unit_gets_the_shells_workspace_and_each_variable_once(tmp_path, over, scratch):
    # systemd-run and systemctl stubbed: start_unit prints the argv it would start the unit with
    stub = "systemd-run() { printf '%s\\n' \"$@\"; }; systemctl() { return 3; }"
    run = (
        f'source scripts/locoman/env.sh 1 && {stub} && echo "$ROLE_SCRATCH" && start_unit locoman-x 1G {tmp_path}/x.log'
    )
    out = subprocess.run(["bash", "-c", run + " --setenv=PYTHONPATH=src --setenv=PATH=/gr00t/bin -- cmd"], cwd=REPO,
                         capture_output=True, text=True, env=bash_env(**over), check=True).stdout.split("\n")  # fmt: skip
    assert out[0] == scratch  # locomani.paths.TMP as the unit sees it: the loop's roles keep their scratch there
    setenv = [a for a in out if a.startswith("--setenv=")]
    names = [a.split("=")[1] for a in setenv]
    assert len(names) == len(set(names))  # systemd-run refuses a name set twice ("Invalid environment block")
    assert "--setenv=PATH=/gr00t/bin" in setenv and "cmd" in out
    assert {f"--setenv={k}={v}" for k, v in over.items()} <= set(setenv)


def test_the_loop_refuses_a_role_scratch_it_cannot_write(tmp_path):
    (tmp_path / "ws").write_text("")  # a file: <workspace>/tmp cannot be made
    out = subprocess.run([str(SCRIPTS / "3_loop.sh"), "1", "--stub"], cwd=REPO, capture_output=True, text=True,
                         env=bash_env(LOCOMANI_WORKSPACE=str(tmp_path / "ws")))  # fmt: skip
    assert out.returncode == 1 and "scratch directory" in out.stderr and "LOCOMANI_WORKSPACE" in out.stderr


def loop_settings(**over) -> list[str]:
    env = {k: v for k, v in os.environ.items() if k not in ("RSI_MAX_WALL_H", "LOOP_LATE_MIN")}
    show = 'source scripts/locoman/env.sh 1 && printf "%s\\n" "$LOOP_WALL_H" "$LOCK_WAIT_S" "$LOOP_LATE_MIN"'
    return subprocess.run(
        ["bash", "-c", show], cwd=REPO, capture_output=True, text=True, env={**env, **over}, check=True
    ).stdout.split()


def test_the_loop_gets_a_48_hour_wall_clock_and_its_jobs_wait_6_hours_for_the_bed():
    assert loop_settings() == ["48", "21600", "30"]
    assert loop_settings(RSI_MAX_WALL_H="72.5") == ["72.5", "21600", "30"]  # the calling shell's value wins
    loop, sandbox = (SCRIPTS / "3_loop.sh").read_text(), (SCRIPTS / "2_sandbox.sh").read_text()
    assert '--setenv=RSI_MAX_WALL_H="$LOOP_WALL_H"' in loop  # a unit does not get the shell's environment
    assert "lock_wait_s=float(lock_wait_s)" in sandbox
    assert LocomanBenchConfig().with_overrides(["lock_wait_s=21600.0"]).lock_wait_s == 21600.0


def test_a_late_engineer_gets_30_minutes_unless_the_calling_shell_says_otherwise():
    assert loop_settings(LOOP_LATE_MIN="0")[2] == "0"  # 0: the loop waits for every draft
    loop = (SCRIPTS / "3_loop.sh").read_text()
    assert 'run+=(--engineer-late-min "$LOOP_LATE_MIN")' in loop
    out = subprocess.run([str(SCRIPTS / "3_loop.sh"), "1", "--stub"], cwd=REPO, capture_output=True, text=True,
                         env=bash_env(LOOP_LATE_MIN="-5"))  # fmt: skip
    assert out.returncode == 1 and "LOOP_LATE_MIN must be a number of minutes" in out.stderr


def test_the_loop_refuses_a_wall_clock_that_is_not_a_number():
    out = subprocess.run([str(SCRIPTS / "3_loop.sh"), "1", "--stub"], cwd=REPO, capture_output=True, text=True,
                         env=bash_env(RSI_MAX_WALL_H="2 days"))  # fmt: skip
    assert out.returncode == 1 and "RSI_MAX_WALL_H must be a number of hours" in out.stderr


@pytest.mark.parametrize("arg", ["", "0", "x", "-1", "1.5"])
def test_a_round_is_a_positive_number(arg):
    out = subprocess.run([str(SCRIPTS / "status.sh"), arg], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 1 and "usage: status.sh <round: 1, 2, ...>" in out.stderr
