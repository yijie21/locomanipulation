"""Serve one student policy to several simulator processes (decision Q10 C: one shared, batching GR00T server).

The simulator side (`collect`, `evaluate`, the bench adapter) runs in the SIMPLE venv and connects with
`--policy tcp://127.0.0.1:PORT` (a `policy.PolicyClient`); this process runs in a venv that has LocoMan's GR00T tree,
the way the official evaluation splits its simulator and its GR00T server.

    python -m locomani.locoman.serve --endpoint tcp://127.0.0.1:5555 --policy gr00t \
        --locoman-config outputs/locoman/locoman.json --gr00t-root third_party/LocoMan/train/repo/Isaac-GR00T
    python -m locomani.locoman.serve --endpoint tcp://127.0.0.1:5555 --policy fake      # smoke, CPU only

Once bound it prints one JSON line (`serving`, `policy`, `identity`) and serves until SIGINT or SIGTERM, then
prints the request counts. Endpoints are loopback TCP or ipc only (`policy.check_endpoint`).
"""

from __future__ import annotations

import argparse
import json
import signal
import threading
from pathlib import Path


def open_served_policy(kind: str, cfg, *, device: str = "cuda:0", gr00t_root=None):
    """(policy, identity) for `--policy fake|gr00t`; fake is the seeded-noise standing policy of the smoke runs."""
    from . import policy as policies

    if kind == "fake":
        from .env import shared_runtime

        controller, _ = shared_runtime(cfg)
        return policies.FakePolicy.standing(controller, noise_scale=0.02, with_features=True), "fake"
    if kind == "gr00t":
        return policies.Gr00tPolicy(cfg, device=device, gr00t_root=gr00t_root), str(cfg.path("checkpoint"))
    raise ValueError(f"--policy must be fake or gr00t, got {kind!r}")


def main(argv=None) -> int:
    from .config import LocomanConfig
    from .policy import PolicyServer

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--endpoint", required=True, help="tcp://127.0.0.1:PORT or ipc://PATH")
    p.add_argument("--policy", choices=("gr00t", "fake"), default="gr00t")
    p.add_argument("--locoman-config", type=Path)
    p.add_argument("--locoman-set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--gr00t-root", type=Path, help="LocoMan's Isaac-GR00T tree, put first on sys.path")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-batch", type=int, default=8)
    p.add_argument("--max-wait-ms", type=float, default=5.0)
    args = p.parse_args(argv)

    cfg = LocomanConfig.load(args.locoman_config) if args.locoman_config else LocomanConfig()
    cfg = cfg.with_overrides(args.locoman_set)
    policy, identity = open_served_policy(args.policy, cfg, device=args.device, gr00t_root=args.gr00t_root)
    server = PolicyServer(
        policy, args.endpoint, max_batch=args.max_batch, max_wait_ms=args.max_wait_ms, identity=identity
    ).start()
    done = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: done.set())
    print(json.dumps({"serving": server.endpoint, "policy": args.policy, "identity": identity}), flush=True)
    while not done.wait(0.5):
        pass
    server.stop()
    print(json.dumps({"stopped": server.endpoint, **server.stats}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
