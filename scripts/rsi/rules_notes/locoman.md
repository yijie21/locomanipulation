## Robot, controller, student
A Unitree G1 (29 degrees of freedom) with a three-finger Dex3 hand on each wrist, in MuJoCo, driven by LocoMan's own SONIC v1.1
whole-body controller: a planner that turns a walking or posture command into a motion, an encoder that turns the motion into
the controller's token, the upper body by inverse kinematics. There is no ScaleBFM and [envelope] does not apply. The student is
a vision-language-action policy (GR00T-N1.7, LocoMan checkpoint 70000) that reads the ego camera and emits chunks of 40 tokens;
it runs from reset and fails on its own, and this family's package is the teacher that takes over where it failed.

An episode: the student ran from reset with fixed noise and failed; the takeover point (the root) was chosen on that run and
stored ahead of time. The bed restores the root and runs the package on the teacher's facade; the package corrects what the
student got wrong and hands back (`env.handback(reason)`, tier A), or keeps control to the end when it cannot (tier B); after a
handback the student finishes the episode. Every speed, distance and wait of a flow is a key of `K` in `skill.py`. Fixed
switches: none.

## The facade and the teacher's tokens
`env.K`, `env.task`, `env.instruction`, `env.t`, `env.tick`; motion through `env.me` only (the nine primitives `walk_to`, `turn`,
`sidestep`, `posture`, `reach`, `grip`, `release`, `squeeze`, `hold`) and `env.blocks` (`resample`, `residual`, `tangent_steer`,
`hand_timing`); `env.mark(name)`, `env.note(text)`. A primitive's motion plan is an intent only: the token the robot gets is the
student's own sampled chunk closest to that intent; a token encoded straight from the plan is a fallback, counted per tick
(`fallback_ticks`) and capped at the gate. Teacher data the student cannot learn from does not help it, so a flow that keeps
close to what the student itself would do is the one to look for.

## Perception
None needed and none to be built: `target=truth`. `env.view` gives the pelvis, the wrists and hands, the task's objects, the
target, the task's progress and the goal, from the simulator. The ego camera is the student's, never the teacher's. The scenes
of a task differ (training scenes, each with its own layout), so a goal value written into code as a number is a memorised
episode; offsets measured from the view and the robot's own readings are fine.

## What the task asks, and what a win means
Three tasks, scored by LocoMan's own judge: `bc1` "Pick up the box from the table, then put it on the hand truck.", `bc2` "Lift
the stool, then carry it.", `bc6` "Pick up the box from the floor, then put it on the table." The student alone (70k) solved
about 11 of 30, 0 of 30 and 23 of 30 of them; every episode here starts from one of its failures. A win is a rescue: the
official judge's success with at least one teacher tick (a success with none is the student's own, `student_ok`, not a win).
The gate also holds the teacher to three caps: whole-episode takeovers (tier B) at most 30 % of the rescues; fallback tokens at
most 20 % of the teacher's ticks (`bc2` is not counted there: the student never solves it, so the teacher may do more of it);
the learnability loss of the teacher's tokens not more than 5 % above the incumbent's. The row carries `success`
(the win), `bench_success` (the official judge), `why` (`""`, `fell`, `no_rescue`, `timeout`, `student_ok`, `not_success`,
`error`), and `teacher`: tier, takeover and handback ticks, teacher, sampled and fallback ticks, the controller segments.

## The seed and its flow
The seed is empty on purpose: `run(env)` hands back at once, so every seed episode is the student's own failure replayed from
the root and nothing is rescued. The marks are `takeover` (the root's tick), the package's own marks in order, then `handback`;
the phase after the last mark reached is the one that failed. A first flow reads the view at the root (where the object is,
what stage the task is at), makes the one correction the stage needs (reach the box, close the hands on it, walk to the target,
set it down), and hands back as soon as the student can go on from there.

## Level 2 here
There is none: no stance keys (a `stance_` key is refused); where the robot stands is part of the flow. Level 1: when to hand
back, how long to hold, the primitives' speeds and offsets, how close a sampled chunk must be to the intent, the order and
timing of the marks. Level 3 ([escalate]): the controller does not follow a primitive (a reach that never arrives, a walk that
drifts against the command), or the student undoes every correction within a few ticks of the handback; give the ticks and the
view's numbers as evidence.

## Reading the classes here
- `error`: an exception in the package, the teacher or the bed (read `error`); a package that raises ends its episode.
- `no_rescue`: the teacher handed back and the student failed after it: the correction did not fix what the student got wrong
  at the takeover, or the handback came too early.
- `timeout`: the teacher kept control and the clock ran out: find the phase that took it.
- `fall`: speeds, turns, a crouch, a hand pulling against the walk, or the moment of the handback.
- `student_ok`: the official judge succeeded with no teacher tick (the student's replay differed from its failure); not a win.
- `short`: the task failed before the clock ran out with the teacher in control: the last mark reached says where.
- The student's sampled chunks and the contacts can make the same code from the same root finish differently ([noise]).
