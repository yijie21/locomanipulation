"""The seed teacher skill of LocoMan's solo package (RSI starts from an empty seed): it returns at once, so the harness
holds the robot where the student left it and every episode ends as the student's failure did.

An episode of this package: the student ran from reset and failed; the bed restored the takeover root (before the
failure) and calls `run(env)`. The package finishes the task itself: nothing is handed back to the student, and the
student's samples are not consulted. When `run` returns the harness holds the motor's last reference until the judge
stops the episode: the strict judge wants the object in its place, supported, centred, released, still and standing
as it should for one second, and the official episode clock ends an episode that never gets there. The teacher's
budget (2000 ticks) is longer than an episode.

The facade (`env`; the guard refuses anything else):
  env.K, env.task, env.instruction, env.t, env.tick
  env.me.walk_to / turn / sidestep / posture / reach / arms_home / grip / release / squeeze / hold   ten motion primitives
                                               (arms_home: raised arms back to the standing posture, hands opened)
  env.view.pelvis / wrist / hand / objects / target / progress / goal                       what the teacher sees (truth)
  env.view.region / support                    where the task wants the object, what it stood on (centre, outline);
                                               goal: where the object's pos has to be to rest there
  env.view.obstacles(around=None, radius=1.0)  the solid things near a point (default: the target surface): a shelf's
                                               posts, a table's top and legs, a hand truck's boards: centre, half
                                               extent, axes, whether it is fixed
  env.view.contacts()                          which hand touches the object, what else it rests on, what the robot
                                               touches besides the object
  env.view.checks()                            the strict judge now: the official check seen, the six placed checks,
                                               the ticks they have held (None: the episode has no strict judge)
  env.view.failure()                           how the student failed from this root: its class (fell, never_lifted,
                                               dropped, not_placed, not_at_target), the ticks of the touch, the lift
                                               and the drop, where the object ended
  env.blocks.resample / residual / tangent_steer / hand_timing                              the four blocks
  env.mark(name), env.note(text)
There is no env.handback. Every speed, distance and wait is a key of K. Units: m, m/s, s, rad.
"""

K = dict()


def run(env):
    return {}
