"""Empty seed teacher skill for HumanoidDojo warehouse box-carrying (I05, I06, I07, I10).

Hands back immediately at tick 0 so the seed baseline reproduces the student's original failure
with 0% false rescues (guaranteed by zero-tick noise preservation in `handback.py`).

Allowed Facade API (`env`, enforced by `guard.py`):
  env.K, env.task, env.instruction, env.t, env.tick
  env.me.{walk_to, turn, sidestep, posture, reach, grip, release, squeeze, hold}
  env.view.{pelvis, wrist, hand, target, goal, surfaces, objects, progress}
  env.handback(reason), env.mark(name), env.note(text)
"""

K: dict[str, float] = {}


def run(env):
    env.handback("seed: empty teacher")
    return {}
