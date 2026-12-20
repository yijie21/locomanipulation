"""Re-judge a round's harvested rescues by PlacedJudge: the rescues whose box was really placed, linked for the dataset.

    python -m locomani.locoman.placed --harvest-root R/harvest --out-dir R/harvest_placed --locoman-config L \
        [--settle-s 2.0]

A rescue harvested under the official judge (its pickle's `judge` is "official", or missing: the harvests before
2026-12-20) ends at the official checker's first success: BC1's first box-board contact, the box often still flying;
BC3's box still in the hands, its footprint overlapping the shelf. Each such rescue is replayed from its train_raw
scene's reset under `judge.PlacedJudge` (the replay must retrace the recorded state43, `views.replay`), then released:
the last recorded motion token with both hands open, for at most `settle_s` seconds (past the task's deadline when the
record ends near it: the release tests the end state, not the time budget). It is "placed" when PlacedJudge declares
success within the release. The release only tests the recorded end state; the dataset keeps the recorded
ticks, not the release. A rescue harvested with `judge` "placed" already ended in PlacedJudge's success: it passes as it
is. Round 1 (2026-12-20): 12 of 36 placed (BC1 11/18, BC3 1/18); the BC3 boxes the official checker passed while
still held over the shelf's edge fell to the floor on release (docs/locoman.md 3.7).

Writes, under a new `--out-dir` (it is built as <out-dir>.partial and renamed when done; either existing is refused):

    <task key>/rescues/<name>.pkl   a symlink to each placed rescue's pickle, the harvest's layout (the dataset reads
                                    the pickle; its `mp4_path` still names the harvest's video)
    audit.jsonl                     one row per rescue: rescue, task_id, verdict (VERDICTS), how, stop, stop_tick,
                                    recorded_ticks, release_ticks, deadline_ticks, official_done, checks (PlacedJudge's
                                    at the last tick), max_state_dev, reason
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import traceback
from pathlib import Path

import numpy as np

from locomani.locoman import views

SPLIT = views.SPLIT
SETTLE_S = 2.0
TICK_S = 0.02
VERDICTS = ("placed", "not_placed", "diverged", "skipped", "error")
SUITE = "nominal"  # the harvest's suite: a train_raw scene at its recorded stance, what a reset gives


def release_action(frames) -> np.ndarray:
    """The release: the last recorded motion token, both hands open (0)."""
    a = views.actions(frames[-1:])[0].copy()
    a[64:] = 0.0
    return a


def open_env(cfg, item):
    """The rescue's train_raw scene, reset, without cameras."""
    from locomani.locoman import env as env_module

    env = env_module.LocomanEnv(cfg, item["task_id"], scene_idx=int(item["scene_idx"]), split=SPLIT, render=False)
    env.reset()
    return env


def audit_item(cfg, item: dict, settle_ticks: int, *, opener=open_env) -> dict:
    """One rescue's audit row (module doc), without its path. Raises views.Diverged when the replay leaves the record."""
    from locomani.locoman.judge import make_judge

    if item.get("judge") == "placed":
        return dict(verdict="placed", how="harvested")
    if item.get("suite", SUITE) != SUITE:
        return dict(verdict="skipped", reason=f"suite {item.get('suite')!r}: a reset does not give its start")
    env = opener(cfg, item)
    try:
        judge = make_judge(env, "placed")
        frames = item["rec_frames"]
        dev = views.replay(env, frames, 0, len(frames), lambda k: None, follow=lambda: judge.update(env))
        deadline = int(env.spec["max_steps_50hz"])
        # the release tests the recorded end state, not the task's time budget: the deadline does not cut it short
        env.spec = {**env.spec, "max_steps_50hz": max(deadline, int(env.step_50hz) + settle_ticks)}
        release, k = release_action(frames), 0
        while judge.stop is None and k < settle_ticks:
            env.step(release, render_obs=False)
            judge.update(env)
            k += 1
        return dict(verdict="placed" if judge.stop == "success" else "not_placed", how="released",
                    stop=judge.stop, stop_tick=judge.stop_step, recorded_ticks=len(frames), release_ticks=k,
                    deadline_ticks=deadline, official_done=bool(judge.official_done), checks=list(judge.checks),
                    max_state_dev=dev)  # fmt: skip
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()


def rescues(harvest_root: Path) -> list[Path]:
    """The harvest's rescue pickles (<task key>/rescues/<name>.pkl), sorted."""
    return sorted(Path(harvest_root).glob("**/rescues/*.pkl"))


def audit(harvest_root, out_dir, cfg, *, settle_s: float = SETTLE_S, judge_item=audit_item, log=print) -> dict:
    """Audit every rescue of `harvest_root` into `out_dir` (module doc); returns the verdict counts per task."""
    root, out = Path(harvest_root).resolve(), Path(out_dir)
    partial = out.with_name(out.name + ".partial")
    for p in (out, partial):
        if p.exists() or p.is_symlink():
            raise FileExistsError(f"{p} exists: move it away to audit again")
    paths = rescues(root)
    if not paths:
        raise ValueError(f"{root} has no rescues (<task>/rescues/*.pkl)")
    settle_ticks = int(round(settle_s / TICK_S))
    partial.mkdir(parents=True)
    counts: dict[str, dict[str, int]] = {}
    with (partial / "audit.jsonl").open("w") as fh:
        for path in paths:
            rel = path.relative_to(root)
            item = pickle.loads(path.read_bytes())
            task = str(item.get("task_id"))
            row = dict(rescue=str(path), task_id=task)
            try:
                row.update(judge_item(cfg, item, settle_ticks))
            except views.Diverged as e:
                row.update(verdict="diverged", reason=str(e))
            except Exception:  # noqa: BLE001 - the row says what happened; the other rescues go on
                row.update(verdict="error", reason=traceback.format_exc()[-2000:])
            if row["verdict"] == "placed":
                link = partial / rel
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(path)
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            per = counts.setdefault(task, {})
            per[row["verdict"]] = per.get(row["verdict"], 0) + 1
            log(f"{rel}: {row['verdict']} stop={row.get('stop')} tick={row.get('stop_tick')}")
    partial.rename(out)
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m locomani.locoman.placed", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("--harvest-root", required=True, help="a round's harvest directory (<task>/rescues/*.pkl)")
    ap.add_argument("--out-dir", required=True, help="new directory: the placed rescues' links and audit.jsonl")
    ap.add_argument("--locoman-config", required=True, help="the LocomanConfig JSON the round harvested with")
    ap.add_argument("--settle-s", type=float, default=SETTLE_S, help="the release's length at most, seconds")
    a = ap.parse_args(argv)
    from locomani.locoman.config import LocomanConfig

    if a.settle_s <= 0:
        ap.error("--settle-s must be > 0")
    cfg = LocomanConfig.load(a.locoman_config)
    try:
        counts = audit(a.harvest_root, a.out_dir, cfg, settle_s=a.settle_s, log=lambda s: print(s, file=sys.stderr))
    except (FileExistsError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(counts, indent=1))
    placed = sum(c.get("placed", 0) for c in counts.values())
    total = sum(sum(c.values()) for c in counts.values())
    print(f"{placed} of {total} rescues placed: {a.out_dir}")
    if not placed:
        print("WARN: no rescue passed; a dataset of these rescues has no episodes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
