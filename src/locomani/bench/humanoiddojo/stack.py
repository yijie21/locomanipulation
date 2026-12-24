"""Persistent Isaac Sim renderer and JAX pi05 policy server manager for HumanoidDojo RSI rounds.

Avoids per-episode 55s Isaac Sim and 25s JAX reload overhead across pool construction,
teacher skill rounds, and verified RGB harvesting while matching official `evaluate.py`.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from locomani.bench.humanoiddojo.config import HumanoidDojoConfig
from locomani.bench.humanoiddojo.env import _load_eval_paths


def _wait_for_socket(sock: Path, proc: subprocess.Popen, log_path: Path, timeout_s: float, label: str) -> None:
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        if sock.exists():
            return
        if proc.poll() is not None:
            tail = log_path.read_text()[-1500:] if log_path.is_file() else ""
            raise RuntimeError(f"{label} exited early (rc={proc.returncode}):\n{tail}")
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting {timeout_s}s for {label} socket {sock}")


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


class PersistentStack:
    """Manages persistent Isaac Sim renderer + persistent KV-cached pi05 policy server on one GPU."""

    def __init__(
        self,
        cfg: HumanoidDojoConfig,
        checkpoint: str | Path | None = None,
        *,
        gpu: int = 1,
        work_dir: str | Path | None = None,
        start_renderer: bool = True,
        start_policy: bool = True,
        mem_fraction: float = 0.50,
    ):
        self.cfg = cfg
        self.start_renderer = bool(start_renderer)
        self.start_policy = bool(start_policy)
        if self.start_policy and checkpoint is None:
            raise ValueError("checkpoint is required when start_policy=True")
        self.checkpoint = Path(checkpoint).resolve() if checkpoint is not None else None
        self.gpu = int(gpu)
        self.mem_fraction = float(mem_fraction)
        self._tmp: tempfile.TemporaryDirectory | None = None
        if work_dir is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="dojo_stack_")
            self.work_dir = Path(self._tmp.name)
        else:
            self.work_dir = Path(work_dir).resolve()
            self.work_dir.mkdir(parents=True, exist_ok=True)
        self.render_socket = Path(cfg.render_socket)
        self.policy_socket = Path(cfg.policy_socket)
        self._render_proc: subprocess.Popen | None = None
        self._policy_proc: subprocess.Popen | None = None

    def _start_renderer(self, eval_cfg: dict, paths: dict[str, Path], manifest: Path) -> None:
        if self.render_socket.exists():
            self.render_socket.unlink()
        r_out = self.work_dir / "renderer"
        r_out.mkdir(parents=True, exist_ok=True)
        req_path = self.work_dir / "renderer_request.json"
        req_path.write_text(
            json.dumps(
                {
                    "service_dir": str(paths["service_dir"]),
                    "scene_bundle": str(Path(eval_cfg["scene_bundle"]).resolve()),
                    "renderer_output": str(r_out),
                    "render_socket": str(self.render_socket),
                    "gpu": self.gpu,
                    "batch_dir": str(paths["batch_dir"]),
                    "assets_manifest": str(manifest),
                },
                indent=2,
            )
        )
        r_env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        r_log = self.work_dir / "renderer.log"
        with r_log.open("w") as lf:
            self._render_proc = subprocess.Popen(
                [eval_cfg["isaac_python"], "-B", str(paths["eval_pkg_dir"] / "renderer_worker.py"), "--request", str(req_path)],
                env=r_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        _wait_for_socket(self.render_socket, self._render_proc, r_log, 300.0, "Isaac renderer")

    def _start_policy(self, eval_cfg: dict) -> None:
        if self.policy_socket.exists():
            self.policy_socket.unlink()
        p_env = dict(os.environ)
        p_env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        p_env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(self.mem_fraction)
        p_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        p_log = self.work_dir / "policy_server.log"
        with p_log.open("w") as lf:
            self._policy_proc = subprocess.Popen(
                [
                    eval_cfg["policy_python"],
                    "-B",
                    "-u",
                    "-m",
                    "locomani.bench.humanoiddojo.policy_server",
                    "--checkpoint",
                    str(self.checkpoint),
                    "--socket",
                    str(self.policy_socket),
                ],
                env=p_env,
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        _wait_for_socket(self.policy_socket, self._policy_proc, p_log, 180.0, "pi05 policy server")

    def start(self) -> dict[str, Any]:
        eval_cfg = json.loads(Path(self.cfg.eval_config).read_text())
        paths = _load_eval_paths(self.cfg)
        ws = Path(eval_cfg["workspace"]).resolve()
        manifest = ws / "assets-manifest.json"
        if not manifest.is_file():
            manifest = ws / "prepared/assets-manifest.json"
        if self.start_renderer:
            self._start_renderer(eval_cfg, paths, manifest)
        if self.start_policy:
            self._start_policy(eval_cfg)
        return {
            "render_socket": str(self.render_socket) if self.start_renderer else None,
            "policy_socket": str(self.policy_socket) if self.start_policy else None,
            "checkpoint": str(self.checkpoint) if self.checkpoint is not None else None,
            "gpu": self.gpu,
        }

    def close(self) -> None:
        _terminate_proc(self._policy_proc)
        _terminate_proc(self._render_proc)
        self._policy_proc = None
        self._render_proc = None
        socks = []
        if self.start_policy:
            socks.append(self.policy_socket)
        if self.start_renderer:
            socks.append(self.render_socket)
        for sock in socks:
            try:
                if sock.exists():
                    sock.unlink()
            except OSError:
                pass
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def __enter__(self) -> PersistentStack:
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
