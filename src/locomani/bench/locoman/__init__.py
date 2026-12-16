"""LocoMan (GR00T-N1.7 student on MuJoCo + SONIC v1.1, G1 + Dex3): the RSI teacher's benchmark adapter.

An episode is one student failure on a train_raw scene (stub: the stand-in scene): the student ran from reset with
deterministic noise and failed, the takeover root was chosen there (pools.py builds the pools ahead of time); the teacher
package takes over at the root, hands back (or keeps control) and the student finishes. `success` is a rescue: the official
judge's success with at least one teacher tick. The official evaluation scenes (split eval_official) are refused in every
layer (config.py). Spec: docs/handoff/locoman-rsi-teacher-plan-20261215.md (Q1-Q23).
Entry: `python -m locomani.bench.locoman run <key> --ids F --setting J --out F`; pools: `... pools --task bc1 --pool P --count K`.
"""

from locomani.bench.spec import READY, BenchSpec

SPEC = BenchSpec(
    name="locoman",
    title="LocoMan",
    about="the RSI teacher on LocoMan's student failures: MuJoCo + SONIC v1.1, G1 + Dex3, Bimanual-Coordination task1/2/6",
    supports=dict(
        target={"truth": READY},
        sensor={},
        depth_noise={},
        self_pose={"truth": READY},
        controller_root={"truth": READY},
        controller={"native": READY},
    ),
    notes={
        "target=truth": "the teacher reads simulator truth through its facade's view (spec Q3 A)",
        "target=perception": "not planned: spec Q3 A rules out SAM3 and a VLM for the teacher",
        "sensor=rgbd": "the ego camera feeds the student (GR00T), never the teacher",
        "sensor=stereo": "the ego camera feeds the student (GR00T), never the teacher",
        "controller=native": "LocoMan's own SONIC v1.1 planner + encoder (the humano shim), upper body by IK",
        "controller=scalebfm": "the teacher drives LocoMan's SONIC controller, not ScaleBFM",
        "self_pose=odometry": "the teacher reads the pelvis from the simulator",
        "controller_root=odometry": "SONIC reads the simulator's state",
    },
)
