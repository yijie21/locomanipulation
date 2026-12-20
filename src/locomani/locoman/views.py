"""Third-person videos of a LocoMan correction dataset, for people to watch: each episode replayed from its scene's
reset and filmed over the robot's shoulder, with the episode's own head-camera video as a small inset (picture in
picture, bottom right).

The dataset trains on the head camera only (`dataset.VIDEO_KEY`). These videos sit beside the dataset, never inside it,
so `info.json` and the training inputs stay as they are. A correction episode's row in `meta/episodes.jsonl` names its
harvest video (`source_video`). The rescue's pickle has the same stem and holds every executed action from tick 0
(`rec_frames`), so a fresh `LocomanEnv` at the scene's recorded stance replays the episode; the replay is checked
against the recorded `state43` on every tick. Frame k of a video is parquet row k of its episode: tick
`start_frame + k` of the rescue.

Writes under OUT, never inside the dataset:

    source/<name>.mp4   the full render, one frame per tick (50 fps), WIDTH x HEIGHT: the source recording
    <name>.mp4          its preview under the repository's 500,000-byte cap (`locomani.pipeline.video_preview`;
                        <name>_part1of2.mp4 ... when one file cannot hold it)
    index.jsonl         one row per dataset episode: its preview files, or why it has none

<name> is `episode_<index>_<rescue stem>`. An episode the builder wrote twice (`dataset.build`'s copies) points at its
first copy's files. An episode that cannot be replayed (no pickle, a perturbed start, a replay that leaves the recorded
states) is skipped with a warning: the videos are a viewing aid, so they never fail a dataset build.

    python -m locomani.locoman.views --dataset-dir CORR --out-dir OUT --locoman-config outputs/locoman/locoman.json
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
import traceback
from pathlib import Path

import numpy as np

from . import g1
from .dataset import VIDEO_KEY
from .env import FRONT_HEIGHT, FRONT_WIDTH

SPLIT = "train_raw"  # the harvest's scenes; its suite "nominal" is their recorded stance (harvest.SUITE)
WIDTH, HEIGHT = FRONT_WIDTH, FRONT_HEIGHT  # the scenes' front-camera size, which every scene's offscreen buffer holds
FPS = 50  # one frame per tick, as the dataset's own video
PREVIEW_FPS = 10  # docs/rendering.md#video-export
# The camera stands behind the robot's left shoulder, BEARING degrees counter-clockwise from its start heading (180 is
# straight behind), and keeps that direction for the whole episode. Of the bearings tried on BC1/BC3/BC6 scenes
# (2026-12-20), this one shows the robot, the box and its table, shelf or cart in all three without occluding the arms.
BEARING_DEG = 120.0
DISTANCE_M, ELEVATION_DEG = 2.8, -22.0
LEAD_M = 0.35  # the camera aims this far ahead of the pelvis: between the robot and what its hands work on
AIM_HEIGHT_M = 0.85
# Per tick, the aim moves this fraction of the way to its target (a 20-tick, 0.4 s lag), so the gait's sway does not
# shake the frame.
SMOOTHING = 0.05
STATE_ATOL = 1e-6  # rad: the replay must keep to the recorded states (it is bit for bit on one machine)
INSET_WIDTH, MARGIN = 240, 8  # the head camera's 672x376 at about a third of the frame width
INSET_LABEL = "head camera"


class Diverged(RuntimeError):
    """The replay left the recorded states: the render would not show the dataset's episode."""


def paste_inset(frame: np.ndarray, inset: np.ndarray, width: int = INSET_WIDTH, label: str = INSET_LABEL) -> None:
    """Lay `inset`, scaled to `width` at its own aspect ratio, into the bottom-right corner of `frame`, in place, with
    a hairline border and a label."""
    import cv2

    h = round(inset.shape[0] * width / inset.shape[1])
    x, y = frame.shape[1] - width - MARGIN, frame.shape[0] - h - MARGIN
    frame[y : y + h, x : x + width] = cv2.resize(inset, (width, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(frame, (x - 1, y - 1), (x + width, y + h), (255, 255, 255), 1)
    for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(frame, label, (x + 6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thick, cv2.LINE_AA)


def actions(frames) -> np.ndarray:
    """The executed 66-D actions of a rescue's frames: motion token, left and right hand closure."""
    return np.array([np.r_[np.asarray(f["motion_token"], np.float32), f["lhc"], f["rhc"]] for f in frames], np.float32)


def replay(env, frames, start: int, n: int, film, follow=None) -> float:
    """Step `env`, fresh from its reset, through the rescue's ticks 0 .. start+n-1, calling `film(k)` before the
    action of tick start+k and `follow()` after every step. Returns the largest state deviation; raises Diverged
    past STATE_ATOL."""
    if start < 0 or n < 1 or start + n > len(frames):
        raise ValueError(f"slice {start}+{n} outside the rescue's {len(frames)} ticks")
    worst = 0.0
    for t, a in enumerate(actions(frames[: start + n])):
        dev = float(np.max(np.abs(np.asarray(env.get_flat_state43(), np.float64) - frames[t]["state43"])))
        worst = max(worst, dev)
        if dev > STATE_ATOL:
            raise Diverged(f"tick {t}: state43 is {dev:.3g} off the recorded one")
        if t >= start:
            film(t - start)
        env.step(a, render_obs=False)
        if follow is not None:
            follow()
    return worst


class ShoulderCamera:
    """A free MuJoCo camera behind the robot's left shoulder (BEARING_DEG), aimed LEAD_M ahead of its pelvis."""

    def __init__(self, env) -> None:
        import mujoco

        self.env = env
        self.pelvis = mujoco.mj_name2id(env.mjModel, mujoco.mjtObj.mjOBJ_BODY, g1.PELVIS_BODY)
        if self.pelvis < 0:
            raise KeyError(f"body {g1.PELVIS_BODY!r} is not in the scene")
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(self.cam)
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        heading = math.degrees(math.atan2(*self._forward()[::-1]))
        # MuJoCo's azimuth is the direction the camera looks: from its bearing back towards the robot.
        self.cam.azimuth = heading + BEARING_DEG - 180.0
        self.cam.distance, self.cam.elevation = DISTANCE_M, ELEVATION_DEG
        self.aim = self._target()
        self.cam.lookat[:] = (*self.aim, AIM_HEIGHT_M)

    def _forward(self) -> np.ndarray:
        x = self.env.mjData.xmat[self.pelvis].reshape(3, 3)[:2, 0]
        return x / max(float(np.linalg.norm(x)), 1e-9)

    def _target(self) -> np.ndarray:
        return self.env.mjData.xpos[self.pelvis][:2] + LEAD_M * self._forward()

    def follow(self) -> None:
        """Move the aim one tick's SMOOTHING towards its target; call once per tick."""
        self.aim = self.aim + SMOOTHING * (self._target() - self.aim)
        self.cam.lookat[:] = (*self.aim, AIM_HEIGHT_M)


def film_episode(cfg, item: dict, start: int, n: int, ego_video: Path, dest: Path) -> float:
    """Render ticks start .. start+n-1 of a rescue to `dest` (FPS, WIDTH x HEIGHT) with frames 0 .. n-1 of
    `ego_video` inset; returns the replay's largest state deviation."""
    import imageio.v2 as imageio

    from . import env as env_module

    env_module._prepare_egl(cfg.egl_device)  # before MuJoCo's first import: the env imports it ahead of its own call
    import mujoco

    env = env_module.LocomanEnv(cfg, item["task_id"], scene_idx=int(item["scene_idx"]), split=SPLIT, render=False)
    renderer = None
    try:
        env.reset()
        camera = ShoulderCamera(env)
        renderer = mujoco.Renderer(env.mjModel, height=HEIGHT, width=WIDTH)
        frames = item["rec_frames"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        with (
            imageio.get_reader(ego_video) as reader,
            imageio.get_writer(dest, fps=FPS, codec="libx264", macro_block_size=8, quality=None,
                               ffmpeg_params=["-crf", "20", "-preset", "veryfast"]) as writer,
        ):  # fmt: skip
            ego = iter(reader)

            def film(k: int) -> None:
                inset = next(ego, None)
                if inset is None:
                    raise ValueError(f"{ego_video} ends at frame {k}, the episode has {n}")
                renderer.update_scene(env.mjData, camera=camera.cam)
                frame = renderer.render().copy()
                paste_inset(frame, np.asarray(inset)[..., :3])
                writer.append_data(frame)

            # The camera follows on every tick, filmed or not, so its aim has settled by `start`.
            worst = replay(env, frames, start, n, film, follow=camera.follow)
            if next(ego, None) is not None:
                raise ValueError(f"{ego_video} has more than the episode's {n} frames")
        return worst
    finally:
        if renderer is not None:
            renderer.close()
        env.close()


def render_dataset(dataset_dir, out_dir, cfg, *, film=film_episode, preview=None, log=print) -> list[dict]:
    """Film every correction episode of the LeRobot dataset at `dataset_dir` into `out_dir` (which must not exist);
    returns the index rows."""
    if preview is None:
        from locomani.pipeline.video_preview import make_previews

        def preview(src, stem):
            return [p for p, _, _ in make_previews(src, stem, width=WIDTH, fps=PREVIEW_FPS)]

    dataset_dir, out = Path(dataset_dir), Path(out_dir)
    info = json.loads((dataset_dir / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (dataset_dir / "meta/episodes.jsonl").read_text().splitlines() if line]
    out.mkdir(parents=True)
    rows: list[dict] = []
    first: dict[tuple, dict] = {}  # (source video, start, length) -> the row of the copy that was filmed
    for e in episodes:
        i = int(e["episode_index"])
        row = dict(episode_index=i, task_id=e.get("task_id"), start_frame=e.get("start_frame"), length=e["length"])
        source = e.get("source_video")
        if source is None:
            rows.append(dict(row, status="skipped", reason="not a correction episode (no rescue pickle)"))
            continue
        key = (source, int(e["start_frame"]), int(e["length"]))
        if key in first:
            done = first[key]
            rows.append(dict(row, rescue=done["rescue"], status=done["status"], copy_of=done["episode_index"],
                             **{k: done[k] for k in ("video", "previews", "reason") if k in done}))  # fmt: skip
            continue
        pkl = Path(source).with_suffix(".pkl")
        name = f"episode_{i:06d}_{pkl.stem}"
        row.update(rescue=str(pkl))
        t0 = time.time()
        try:
            item = pickle.loads(pkl.read_bytes())
            if item.get("suite", "nominal") != "nominal":
                raise Diverged(f"suite {item['suite']!r}: the pickle does not record the stance offset")
            ego = dataset_dir / info["video_path"].format(episode_chunk=i // 1000, episode_index=i, video_key=VIDEO_KEY)
            src = out / "source" / f"{name}.mp4"
            worst = film(cfg, item, int(e["start_frame"]), int(e["length"]), ego, src)
            names = [Path(p).name for p in preview(src, out / name)]
            row.update(status="rendered", video=str(Path("source") / src.name), previews=names, max_state_dev=worst)
            size = sum((out / p).stat().st_size for p in names)
            log(f"{name}: {e['length']} frames, preview {size / 1000:.0f} KB in {len(names)} file(s), "
                f"{time.time() - t0:.1f}s")  # fmt: skip
        except Exception as err:  # noqa: BLE001 - a viewing aid: say why and go on
            reason = f"{type(err).__name__}: {err}"
            row.update(status="skipped", reason=reason)
            log(f"WARN {name}: skipped ({reason})")
            if not isinstance(err, (Diverged, FileNotFoundError)):
                log(traceback.format_exc())
        first[key] = row
        rows.append(row)
    (out / "index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = sum(r["status"] == "rendered" and "copy_of" not in r for r in rows)
    skipped = sum(r["status"] == "skipped" for r in rows)
    log(f"third-person videos: {done} rendered, {skipped} of {len(rows)} episodes skipped; index {out / 'index.jsonl'}")
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dataset-dir", type=Path, required=True, help="a correction dataset (locomani.locoman.dataset)")
    p.add_argument("--out-dir", type=Path, required=True, help="a new directory for the videos")
    p.add_argument("--locoman-config", type=Path, required=True, help="the LocomanConfig the harvest ran with")
    args = p.parse_args(argv)
    from .config import LocomanConfig

    cfg = LocomanConfig.load(args.locoman_config)
    if args.out_dir.exists():
        p.error(f"{args.out_dir} exists: move it away to render again")
    render_dataset(args.dataset_dir, args.out_dir, cfg)


if __name__ == "__main__":
    main()
