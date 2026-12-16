"""Offline learnability check of motion-token sources, run before teacher work (decision Q7 C).

A teacher's tokens only help the student if they look like what the student can learn: the demonstrations it was
trained on and the samples it produces itself. This module compares token sources (planner + IK encoded chunks,
demo tokens, student samples; each a list of T x 64 arrays) against the demo set:

- per-dimension mean and std of each source;
- nearest-neighbour L2 distance from every token frame, and from every `chunk_len`-tick window, of a source to the
  demo set (the demo's own leave-one-out distance is the scale reference);
- FSQ grid occupancy: the share of values on the 1/16 grid and inside +-0.625, the levels used per dimension (of
  21), and the share of a source's per-dimension levels that the demo set never uses.

`flow_matching_loss(policy, obs, chunk)` asks a policy for its training loss on a chunk when it offers one.

    python -m locomani.locoman.learnability --sources demo=DATASET_DIR planner=chunks.npz student=s.npy \
        --out report.json

A source is a LeRobot dataset folder (its `action.motion_token` column, read with pyarrow), a `.npy` array
((T, 64) or (N, T, 64)) or a `.npz` of such arrays.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

TOKEN_DIM = 64
FSQ_STEP = 1.0 / 16.0
FSQ_LIMIT = 0.625
FSQ_LEVELS = int(round(2 * FSQ_LIMIT / FSQ_STEP)) + 1  # 21 levels, -10/16 .. 10/16
TOKEN_COLUMN = "action.motion_token"


class LossResult(NamedTuple):
    loss: float | None
    reason: str | None


def flow_matching_loss(policy, obs, chunk):
    """The policy's flow-matching loss on `chunk` given `obs`, or `(None, reason)` when it offers none."""
    method = getattr(policy, "flow_matching_loss", None)
    if not callable(method):
        return LossResult(None, f"{type(policy).__name__} exposes no flow_matching_loss(obs, chunk)")
    return LossResult(float(method(obs, chunk)), None)


def as_chunks(value) -> list[np.ndarray]:
    """A list of (T, 64) float32 arrays from one array (T, 64) / (N, T, 64) or a list of them."""
    if isinstance(value, np.ndarray) and value.ndim == 3:
        value = list(value)
    elif isinstance(value, np.ndarray):
        value = [value]
    chunks = [np.asarray(c, np.float32) for c in value]
    for c in chunks:
        if c.ndim != 2 or c.shape[1] != TOKEN_DIM:
            raise ValueError(f"token chunks must be T x {TOKEN_DIM}; got {c.shape}")
    return chunks


def read_demo_tokens(dataset_dir, tasks=None, max_episodes=None) -> list[np.ndarray]:
    """Motion tokens of each episode of a LeRobot dataset (meta/info.json + episodes.jsonl + parquet files)."""
    import pyarrow.parquet as pq

    root = Path(dataset_dir)
    info = json.loads((root / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line]
    if tasks is not None:
        episodes = [e for e in episodes if e.get("task_id") in set(tasks)]
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
    size = info.get("chunks_size", 1000)
    out = []
    for e in episodes:
        i = e["episode_index"]
        path = root / info["data_path"].format(episode_chunk=i // size, episode_index=i)
        column = pq.read_table(path, columns=[TOKEN_COLUMN]).column(TOKEN_COLUMN).to_pylist()
        out.append(np.asarray(column, np.float32).reshape(-1, TOKEN_DIM))
    return out


def load_source(path, tasks=None, max_episodes=None) -> list[np.ndarray]:
    path = Path(path)
    if path.is_dir():
        return read_demo_tokens(path, tasks, max_episodes)
    if path.suffix == ".npy":
        return as_chunks(np.load(path))
    if path.suffix == ".npz":
        with np.load(path) as data:
            return [c for key in sorted(data.files) for c in as_chunks(data[key])]
    raise ValueError(f"{path}: expected a LeRobot folder, .npy or .npz")


def windows(chunks, length) -> np.ndarray:
    """Non-overlapping `length`-tick windows of every chunk, flattened: (M, length * 64)."""
    out = [c[s : s + length].ravel() for c in chunks for s in range(0, len(c) - length + 1, length)]
    return np.stack(out) if out else np.zeros((0, length * TOKEN_DIM), np.float32)


def _subsample(x, limit, rng):
    if limit is None or len(x) <= limit:
        return x
    return x[np.sort(rng.choice(len(x), limit, replace=False))]


def nearest_distances(queries, reference, *, exclude_self=False, block=1024) -> np.ndarray:
    """L2 distance from each query row to its nearest reference row (rows matched by index skipped if asked)."""
    queries = np.asarray(queries, np.float64)
    reference = np.asarray(reference, np.float64)
    if not len(queries) or not len(reference):
        return np.zeros(0)
    ref_sq = (reference**2).sum(1)
    out = np.empty(len(queries))
    for start in range(0, len(queries), block):
        q = queries[start : start + block]
        d2 = (q**2).sum(1)[:, None] + ref_sq[None] - 2 * q @ reference.T
        if exclude_self:
            rows = np.arange(len(q))
            d2[rows, start + rows] = np.inf
        out[start : start + len(q)] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def _summary(d):
    if not len(d) or not np.isfinite(d).any():
        return None
    return dict(
        n=int(len(d)),
        mean=float(d.mean()),
        median=float(np.median(d)),
        p90=float(np.percentile(d, 90)),
        max=float(d.max()),
    )


def fsq_levels(frames) -> np.ndarray:
    """Integer FSQ level of every value, clipped to the grid: -10 .. 10."""
    half = (FSQ_LEVELS - 1) // 2
    return np.clip(np.rint(np.asarray(frames) / FSQ_STEP), -half, half).astype(np.int64)


def fsq_occupancy(frames, demo_levels_used=None, tol=1e-4):
    """`(stats, used)` of (N, 64) token frames: grid statistics and the (64, 21) table of levels used.

    With `demo_levels_used` (the demo's table) the stats include `unseen_level_fraction`.
    """
    frames = np.asarray(frames, np.float64)
    scaled = frames / FSQ_STEP
    levels = fsq_levels(frames)
    half = (FSQ_LEVELS - 1) // 2
    used = np.zeros((TOKEN_DIM, FSQ_LEVELS), bool)
    for d in range(TOKEN_DIM):
        used[d, np.unique(levels[:, d]) + half] = True
    out = dict(
        on_grid_fraction=float((np.abs(scaled - np.rint(scaled)) <= tol).mean()),
        out_of_range_fraction=float((np.abs(frames) > FSQ_LIMIT + tol).mean()),
        levels_used_per_dim=used.sum(1).tolist(),
        mean_levels_used=float(used.sum(1).mean()),
        level_histogram=np.bincount((levels + half).ravel(), minlength=FSQ_LEVELS).tolist(),
    )
    if demo_levels_used is not None:
        seen = demo_levels_used[np.arange(TOKEN_DIM)[None, :], levels + half]
        out["unseen_level_fraction"] = float(1.0 - seen.mean())
    return out, used


def report(sources, demo="demo", chunk_len=10, max_frames=20000, seed=0) -> dict:
    """Statistics of every source against `sources[demo]`; `sources` maps names to lists of T x 64 chunks."""
    if demo not in sources:
        raise ValueError(f"no demo source {demo!r} among {sorted(sources)}")
    rng = np.random.default_rng(seed)
    frames = {name: np.concatenate(as_chunks(chunks)) for name, chunks in sources.items()}
    demo_frames = _subsample(frames[demo], max_frames, rng)
    demo_windows = _subsample(windows(as_chunks(sources[demo]), chunk_len), max_frames, rng)
    _, demo_used = fsq_occupancy(frames[demo])
    out = dict(
        demo=demo,
        chunk_len=chunk_len,
        max_frames=max_frames,
        seed=seed,
        fsq=dict(step=FSQ_STEP, limit=FSQ_LIMIT, levels=FSQ_LEVELS),
        sources={},
    )
    for name, chunks in sources.items():
        x = frames[name]
        own = name == demo
        q_frames = demo_frames if own else _subsample(x, max_frames, rng)
        q_windows = demo_windows if own else _subsample(windows(as_chunks(chunks), chunk_len), max_frames, rng)
        occupancy, _ = fsq_occupancy(x, demo_used)
        out["sources"][name] = dict(
            chunks=len(chunks),
            frames=int(len(x)),
            mean=x.mean(0).tolist(),
            std=x.std(0).tolist(),
            nn_frame_to_demo=_summary(nearest_distances(q_frames, demo_frames, exclude_self=own)),
            nn_window_to_demo=_summary(nearest_distances(q_windows, demo_windows, exclude_self=own)),
            fsq=occupancy,
        )
    return out


def _source(text):
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, Path(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sources", nargs="+", type=_source, required=True, metavar="NAME=PATH")
    p.add_argument("--demo", default="demo", help="the source name of the demo set")
    p.add_argument("--tasks", nargs="+", help="LeRobot sources: only these task ids")
    p.add_argument("--max-episodes", type=int, help="LeRobot sources: at most this many episodes")
    p.add_argument("--chunk-len", type=int, default=10, help="window length of the chunk-level distance")
    p.add_argument("--max-frames", type=int, default=20000, help="subsample each side of a distance to this")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    names = [name for name, _ in args.sources]
    if len(set(names)) != len(names):
        p.error("source names must be unique")
    if args.chunk_len < 1:
        p.error("--chunk-len must be >= 1")
    sources = {name: load_source(path, args.tasks, args.max_episodes) for name, path in args.sources}
    result = report(sources, args.demo, args.chunk_len, args.max_frames, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for name, row in result["sources"].items():
        nn = row["nn_frame_to_demo"] or {}
        print(
            f"{name}: {row['frames']} frames, nn-to-demo median {nn.get('median')}, "
            f"on-grid {row['fsq']['on_grid_fraction']:.3f}, unseen levels {row['fsq'].get('unseen_level_fraction')}"
        )


if __name__ == "__main__":
    main()
