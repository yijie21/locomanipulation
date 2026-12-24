"""The RSI teacher's solo mode on LocoMan: the teacher finishes a student failure itself and nothing is handed back.

The handback mode (`locomani.locoman.teacher`) corrects the cause of a failure and returns control to the student.
Here a skill package (`run(env)`) takes over at the same root and completes the task with the ten primitives, reading
privileged simulator truth; its episodes, judged by the strict judge, are the student's new training data. The two
modes share the environment, the judges, the snapshots, the motor and its primitives; this package holds what differs.

    find_root, run_solo      takeover.py   the root with the student's failure record; the solo takeover
    run_takeover             takeover.py   `run_solo` under the name the bed's contract calls
    Root, SoloResult         takeover.py   `Root` is the handback mode's; `SoloResult` a `TakeoverResult`
    SoloFacade, SoloView     facade.py     what the package sees (`env`): no `handback`; the view's four additions
    FailureTracker, classify failure.py    how an episode failed, from simulator truth: CLASSES
    TeacherConfig            the handback mode's knobs (the motor's, the budget, the taper)

Runbook: docs/locoman_solo.md. The strict evaluation of a student is `python -m locomani.locoman.solo.evaluate`.
"""

from locomani.locoman.solo.facade import SoloFacade, SoloView
from locomani.locoman.solo.failure import CLASSES, STUDENT_OK, FailureTracker, classify
from locomani.locoman.solo.takeover import SoloResult, find_root, run_solo
from locomani.locoman.teacher.config import MotorConfig, TeacherConfig
from locomani.locoman.teacher.handback import Root

run_takeover = run_solo  # the bed's contract name (locomani.bench.locoman.run.CONTRACT)

__all__ = [
    "CLASSES",
    "STUDENT_OK",
    "FailureTracker",
    "MotorConfig",
    "Root",
    "SoloFacade",
    "SoloResult",
    "SoloView",
    "TeacherConfig",
    "classify",
    "find_root",
    "run_solo",
    "run_takeover",
]
