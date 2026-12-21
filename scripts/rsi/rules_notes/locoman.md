## Robot, controller, student
A Unitree G1 (29 degrees of freedom) with a three-finger Dex3 hand on each wrist, in MuJoCo, driven by LocoMan's own SONIC v1.1
whole-body controller: a planner that turns a walking or posture command into a motion, an encoder that turns the motion into
the controller's token, the upper body by inverse kinematics. There is no ScaleBFM and [envelope] does not apply. The student is
a vision-language-action policy (GR00T-N1.7, LocoMan checkpoint 70000) that reads the ego camera and emits chunks of 40 tokens;
it runs from reset and fails on its own, and this family's package is the teacher that takes over where it failed.

An episode: the student ran from reset with fixed noise and failed; the takeover point (the root) was chosen on that run and
stored ahead of time. The bed restores the root and runs the package on the teacher's facade; the package corrects what the
student got wrong and hands back (`env.handback(reason)`, tier A), or keeps control to the end when it cannot (tier B); after a
handback the student finishes the episode. An episode is 1000 ticks for `bc1` (20 s at 50 ticks a second), 1950 for `bc3`,
850 for `bc6`, counted from reset (`env.tick`). The teacher's budget is 2000 ticks from the takeover, more than any of them:
a flow that keeps control ends on the judge's success or on the episode's clock, and no handback is forced before that.
Every speed, distance and wait of a flow is a key of `K` in `skill.py`. Fixed switches: none.

## The facade and the teacher's tokens
`env.K`, `env.task`, `env.instruction`, `env.t`, `env.tick`; motion through `env.me` only (the nine primitives `walk_to`, `turn`,
`sidestep`, `posture`, `reach`, `grip`, `release`, `squeeze`, `hold`) and `env.blocks` (`resample`, `residual`, `tangent_steer`,
`hand_timing`); `env.mark(name)`, `env.note(text)`. A primitive's motion plan is an intent only: the token the robot gets is the
student's own sampled chunk closest to that intent; a token encoded straight from the plan is a fallback, counted per tick
(`fallback_ticks`) and not capped. The rescue comes first. Between two flows that rescue the same roots, the one that keeps
closer to what the student itself would do gives the student data it learns from more easily.

## Perception
None needed and none to be built: `target=truth`. `env.view` gives the pelvis, the wrists and hands, the task's objects, the
target, the task's progress and the goal, from the simulator. An object's `pos` is its body's origin, which need not be its
middle (the `bc3` box has it in its bottom face): `center` is the middle of its box, `half_extent` its half sizes in its
own frame. `env.view.region()` is where the task wants the object: the surface's body, centre, normal, outline and the free
height above it (`ceiling`: the shelf above, None when open), read from the judge's own placement check (the hand truck's
board, the shelf, the table top). `env.view.goal()` is where the object's `pos` has to be for the object, turned as it is
now, to rest in the middle of that surface. `env.view.support()` is what the object stood on at the start (name, top
height, outline): the edge the robot must not walk into. Neither surface is a free body, so `objects()` shows neither. The
ego camera is the student's, never the teacher's. The scenes of a task differ (training scenes, each with its own layout),
so a goal value written into code as a number is a memorised episode; offsets measured from the view and the robot's own
readings are fine.

## What the task asks, and what a win means
Three tasks: `bc1` "Pick up the box from the table, then put it on the hand truck.", `bc3` "Move the box to the lower shelf.",
`bc6` "Pick up the box from the floor, then put it on the table." By LocoMan's own check the student alone (70k) solved about
11 of 30, 20 of 30 and 23 of 30 of them; every episode here starts from one of its failures, and from every root here the
student, run on alone twice more, failed both times: handing back without a correction wins nothing.

The judge is the pool's, the row's `judge.kind`. `official` is LocoMan's own check. `placed` is that check and then the box
placed: for 50 ticks in a row (1 s) the box rests on the target surface (a supporting contact), its centre lies over the
target, nothing of the robot touches it, it does not move and it stands upright. LocoMan's own check alone passes a box that
only touches the hand truck, and one still held in the hands over the shelf's edge; under `placed` such an episode runs on,
and it fails when the box is never let go or falls on release. So under `placed` a root can also lie after the official
success: every stage of `env.view.progress()` is done and the box is in the hands, not yet set down. A failed row's
`judge` says what was missing: `official_done`, `placed_ticks`, and `checks`, the last tick's `valid` (LocoMan's own
condition), `supported`, `centered`, `released`, `still`, `upright`.

A win is a rescue: the judge's success with at least one teacher tick (a success with none is the student's own,
`student_ok`, not a win). The gate caps neither whole-episode takeovers (tier B) nor fallback tokens: a rescue counts the
same in either tier and with any share of fallback tokens, and the verdict only reports the two shares. One rule beside the
wins is left: the learnability loss of the teacher's tokens not more than 5 % above the incumbent's. The row carries
`success` (the win), `bench_success` (the judge), `why` (`""`, `fell`, `no_rescue`, `timeout`, `student_ok`, `not_success`,
`error`), `judge`, and `teacher`: tier, takeover and handback ticks, teacher, sampled and fallback ticks, the controller
segments.

## The seed and its flow
The seed is empty on purpose: `run(env)` hands back at once, so every seed episode is the student's own failure replayed from
the root and nothing is rescued. The marks are `takeover` (the root's tick), the package's own marks in order, then `handback`;
the phase after the last mark reached is the one that failed. A first flow reads the view at the root (where the object is,
what stage the task is at) and makes the correction the stage needs (reach the box, close the hands on it, walk to the target,
set it down). It hands back where the student can go on from there; where the student cannot (from these roots it failed
twice more on its own), the flow does the stages that are left itself and keeps control until the judge's success.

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
- `student_ok`: the judge succeeded with no teacher tick (the student's replay differed from its failure); not a win.
- `short`: the task failed before the clock ran out with the teacher in control: the last mark reached says where.
- The student's sampled chunks and the contacts can make the same code from the same root finish differently ([noise]).
