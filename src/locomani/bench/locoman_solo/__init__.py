"""LocoMan, solo mode: the RSI teacher finishes a student failure itself; nothing is handed back to the student.

An episode is one student failure on a train_raw scene (stub: the stand-in scene), the same stored takeover roots as the
handback bed (`locomani.bench.locoman`: its pools, episodes and config are used as they are). The teacher package takes
over at the root and completes the task with privileged simulator truth; the harness holds after the package returns
until the judge stops the episode. `success` is the episode judge's success with at least one package tick; on train_raw
that judge is the strict one (PlacedJudge: the object placed and at rest for a second). Every root carries the record of
how the student failed there (the class and the object's events), which the package may read.
The official evaluation scenes (split eval_official) are refused in every layer (locoman/config.py).
Entry: `python -m locomani.bench.locoman_solo run <key> --ids F --setting J --out F`; `... pools`, `... classify`,
`... classes`, `... harvest`. Runbook: docs/locoman_solo.md.
"""

from locomani.bench.spec import READY, BenchSpec

SPEC = BenchSpec(
    name="locoman_solo",
    title="LocoMan solo",
    about="the RSI teacher finishing LocoMan's student failures alone: MuJoCo + SONIC v1.1, G1 + Dex3, "
    "Bimanual-Coordination task1/3/6, the strict placed judge",
    supports=dict(
        target={"truth": READY},
        sensor={},
        depth_noise={},
        self_pose={"truth": READY},
        controller_root={"truth": READY},
        controller={"native": READY},
    ),
    notes={
        "target=truth": "the teacher reads privileged simulator truth through its facade's view",
        "target=perception": "not planned: the solo teacher is privileged by design",
        "sensor=rgbd": "the ego camera feeds the student (GR00T), never the teacher",
        "sensor=stereo": "the ego camera feeds the student (GR00T), never the teacher",
        "controller=native": "LocoMan's own SONIC v1.1 planner + encoder, upper body by IK",
        "controller=scalebfm": "the teacher drives LocoMan's SONIC controller, not ScaleBFM",
        "self_pose=odometry": "the teacher reads the pelvis from the simulator",
        "controller_root=odometry": "SONIC reads the simulator's state",
    },
)
