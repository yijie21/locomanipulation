"""HumanoidDojo-Main warehouse box-carrying (I05, I06, I07, I10) CoEvoDAgger / RSI teacher adapter."""

from __future__ import annotations

from locomani.bench.spec import READY, BenchSpec

SPEC = BenchSpec(
    name="humanoiddojo",
    title="HumanoidDojo-Main (Warehouse Box-Carrying)",
    about="Unitree G1 + Dex3 hands in MuJoCo + SONIC + Isaac Sim PathTracing; bimanual box tasks I05, I06, I07, I10",
    supports={
        "target": {"truth": READY},
        "sensor": {},
        "depth_noise": {},
        "self_pose": {"truth": READY},
        "controller_root": {"truth": READY},
        "controller": {"native": READY},
    },
    notes={
        "target=perception": "Teacher reads privileged simulator truth; ego PathTracing RGB feeds the student pi05 only",
        "controller=scalebfm": "HumanoidDojo-Main runs its pinned SONIC 64D token decoder + 14D Dex3 hand controller",
    },
)
