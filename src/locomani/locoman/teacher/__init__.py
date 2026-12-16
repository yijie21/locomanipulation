"""The RSI teacher on LocoMan (docs/handoff/locoman-rsi-teacher-plan-20261215.md).

A skill package (`run(env)`) takes over a student failure at its root, moves the robot through the facade's nine
motion primitives and four blocks (tokens chosen from the student's own samples, Q7 C), and hands back; the row's
labels separate the teacher's repair, the handback, a whole-episode recovery and fallback tokens.

    TeacherConfig            config.py      knobs (contract fields first), MotorConfig nested
    find_root, run_takeover  handback.py    the failure's root; the takeover, handback, tiers and segments
    Root, TakeoverResult     handback.py
    Facade                   facade.py      what the package sees (`env`): K, task, instruction, t, tick, me, view,
                                            blocks, handback, mark, note
    LocomanMotor             motor.py       the nine primitives on SONIC (planner + encoder, whole-body IK)
    IntentSelector           intent.py      student samples closest to the intent, fallback ledger
    Blocks                   blocks.py      the old teacher's four repair primitives
    screen, gate             screen.py, gate.py   two-level screening, the Q17 B gate (pure functions)
"""

from locomani.locoman.teacher.config import MotorConfig, TeacherConfig
from locomani.locoman.teacher.facade import Facade
from locomani.locoman.teacher.handback import Root, TakeoverResult, find_root, run_takeover

__all__ = ["Facade", "MotorConfig", "Root", "TakeoverResult", "TeacherConfig", "find_root", "run_takeover"]
