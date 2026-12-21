"""The seed teacher skill of the LocoMan package (spec Q23 A: RSI starts from an empty seed): it hands the episode back to
the student at once, so every episode is the student's own failure replayed from the takeover root.

An episode of this package: the student ran from reset and failed; the bed restored the takeover root and calls `run(env)`.
The package corrects what the student got wrong and hands back (tier A), or keeps control to the end when it cannot (tier
B). Its tokens come from the student's own samples closest to the intent (`env.blocks.resample`); a directly encoded token
is a fallback, counted per tick. The gate caps neither, and the teacher's budget (2000 ticks) is longer than an episode.

The facade (`env`; the guard refuses anything else):
  env.K, env.task, env.instruction, env.t, env.tick
  env.me.walk_to / turn / sidestep / posture / reach / arms_home / grip / release / squeeze / hold   ten motion primitives
                                               (arms_home: raised arms back to the standing posture, hands opened)
  env.view.pelvis / wrist / hand / objects / target / progress / goal                       what the teacher sees (truth)
  env.view.region / support                    where the task wants the object, what it stood on (centre, outline);
                                               goal: where the object's pos has to be to rest there
  env.blocks.resample / residual / tangent_steer / hand_timing                              the four blocks
  env.handback(reason), env.mark(name), env.note(text)
Every speed, distance and wait is a key of K. Units: m, m/s, s, rad.
"""

K = dict()


def run(env):
    env.handback("seed: no teacher skill yet")
    return {}
