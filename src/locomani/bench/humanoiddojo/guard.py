"""Static AST guard for RSI-evolved HumanoidDojo teacher skill packages.

Refuses any candidate package that touches the simulator, policy, judge, seeds, files, network,
private attributes, dynamic introspection, or calls methods outside the strict Facade allowlist.
"""

from __future__ import annotations

import ast
from pathlib import Path

EDITABLE = ("skill.py",)
FROZEN = ("__init__.py",)
ENV_API = frozenset({"K", "task", "instruction", "t", "tick", "me", "view", "handback", "mark", "note"})
SUB_API = {
    "me": frozenset({"walk_to", "turn", "sidestep", "posture", "reach", "grip", "release", "squeeze", "hold"}),
    "view": frozenset({"pelvis", "wrist", "hand", "target", "goal", "surfaces", "objects", "progress"}),
}
ALLOWED_IMPORTS = frozenset({"numpy", "math", "dataclasses", "typing", "functools", "itertools", "collections"})
FORBIDDEN_NAMES = frozenset(
    {
        "mujoco", "mjModel", "mjData", "model", "data", "qpos", "qvel", "ctrl", "xpos", "sim", "physics",
        "sonic", "controller", "planner", "encoder", "step_50hz", "reset", "torch", "jax", "onnxruntime",
        "judge", "outcome", "verdict", "root", "snapshot", "restore_snapshot", "capture_snapshot",
        "find_root", "run_takeover", "policy", "sample_batch", "learn_loss", "seed", "ep_seed", "pools",
        "os", "sys", "pathlib", "shutil", "pickle", "json", "ctypes", "threading", "multiprocessing",
        "open", "subprocess", "socket", "requests", "urllib", "http", "eval", "exec", "compile",
        "__import__", "importlib", "Path", "system", "popen", "locomani",
        "getattr", "setattr", "delattr", "hasattr", "vars", "globals", "locals", "dir",
        "__dict__", "__class__", "__bases__", "__subclasses__", "__globals__", "__builtins__",
    }
)
MAX_GROWTH = 350


def _check_ast(tree: ast.AST, filename: str) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    violations.append(f"{filename}:{node.lineno}: forbidden import {alias.name!r}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if node.level or top not in ALLOWED_IMPORTS:
                violations.append(f"{filename}:{node.lineno}: forbidden from-import {node.module!r}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            violations.append(f"{filename}:{node.lineno}: forbidden name {node.id!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                violations.append(f"{filename}:{node.lineno}: private attribute .{node.attr}")
            elif node.attr in FORBIDDEN_NAMES:
                violations.append(f"{filename}:{node.lineno}: forbidden attribute .{node.attr}")
            elif isinstance(node.value, ast.Name) and node.value.id == "env" and node.attr not in ENV_API:
                violations.append(f"{filename}:{node.lineno}: disallowed env.{node.attr}")
            elif (
                isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "env"
                and node.value.attr in SUB_API
                and node.attr not in SUB_API[node.value.attr]
            ):
                violations.append(f"{filename}:{node.lineno}: disallowed env.{node.value.attr}.{node.attr}")
    return violations


def check_package(base_dir: Path, cand_dir: Path) -> dict:
    """Validate candidate skill package directory against immutable `base_dir`."""
    base_dir, cand_dir = Path(base_dir), Path(cand_dir)
    violations: list[str] = []
    expected = set(EDITABLE) | set(FROZEN)
    cand_files = {p.name for p in cand_dir.iterdir() if p.is_file()}
    if cand_files != expected:
        violations.append(f"file set mismatch: got {sorted(cand_files)}, expected {sorted(expected)}")
    for fname in FROZEN:
        b, c = base_dir / fname, cand_dir / fname
        if not c.is_file() or b.read_bytes() != c.read_bytes():
            violations.append(f"frozen file {fname} changed or missing")
    for fname in EDITABLE:
        b, c = base_dir / fname, cand_dir / fname
        if not c.is_file():
            violations.append(f"missing editable file {fname}")
            continue
        b_lines = len(b.read_text().splitlines())
        c_src = c.read_text()
        if len(c_src.splitlines()) - b_lines > MAX_GROWTH:
            violations.append(f"{fname} grew by more than {MAX_GROWTH} lines")
        try:
            tree = ast.parse(c_src, filename=fname)
        except SyntaxError as exc:
            violations.append(f"{fname}: syntax error: {exc}")
            continue
        violations.extend(_check_ast(tree, fname))
    return {"ok": len(violations) == 0, "violations": violations}
