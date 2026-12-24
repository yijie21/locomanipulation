## Robot, controller, student
A Unitree G1 (29 degrees of freedom) with a three-finger Dex3 hand on each wrist, in MuJoCo, driven by LocoMan's own SONIC v1.1
whole-body controller: a planner that turns a walking or posture command into a motion, an encoder that turns the motion into
the controller's token, the upper body by inverse kinematics. There is no ScaleBFM and [envelope] does not apply. The student is
a vision-language-action policy (GR00T-N1.7) that reads the ego camera and emits chunks of 40 tokens; it runs from reset and
fails on its own, and this family's package is the teacher that takes over where it failed and finishes the task itself.

An episode: the student ran from reset with fixed noise and failed; the takeover point (the root) was chosen on that run,
before the failure, and stored ahead of time. The bed restores the root and runs the package on the teacher's facade. Nothing
is handed back: there is no `env.handback`, and the student is not asked again. When `run(env)` returns, the harness keeps
the robot as the package left it (the motor's last reference, the hands as they are) until the judge stops the episode. An
episode is 1000 ticks for `bc1` (20 s at 50 ticks a second), 1950 for `bc3`, 850 for `bc6`, counted from reset (`env.tick`):
that clock binds the teacher as it bound the student. The teacher's budget is 2000 package ticks, more than any of them.
Every speed, distance and wait of a flow is a key of `K` in `skill.py`. Fixed switches: none.

What the package does is what the student is trained on next: every tick from the takeover to the judge's success, the still
second at the end included, becomes training data with the same weight. A detour, a wait or a second try that wins the episode
is copied too. Between two flows that solve the same roots, the shorter and plainer one is the better teacher.

## The facade and the teacher's tokens
`env.K`, `env.task`, `env.instruction`, `env.t`, `env.tick`; motion through `env.me` only (the ten primitives `walk_to`, `turn`,
`sidestep`, `posture`, `reach`, `arms_home`, `grip`, `release`, `squeeze`, `hold`) and `env.blocks` (`resample`, `residual`,
`tangent_steer`, `hand_timing`); `env.mark(name)`, `env.note(text)`. Every token the robot gets is encoded straight from the
primitive's motion plan; the student's samples are not consulted. The four blocks are the exception: each executes a student
sample, they stay available, and their ticks are counted apart (`block_ticks`). The first 5 ticks after the takeover crossfade
from the student's chunk into the teacher's tokens.

`env.me.arms_home()` takes the waist and both arms back to the standing posture the walking planner uses (arms hanging, the
palms 0.19 m ahead of the pelvis and 0.10 m below it) and opens the hands. It is a joint trajectory, not a `reach`: there is
no target to miss. It is for the arms a failed student left raised: `walk_to` holds whatever upper body it starts with, and
a `reach` with a wrist rotation that starts from arms folded back to the chest bows the trunk instead of unfolding them. On `bc1`,
arms raised over the table at the takeover, the reach beside the box ended 3.0 cm off after `arms_home` (trunk 10 deg) and
6.6 cm off after a free `reach` that pulled the palms back to the chest (trunk 25 deg): `arms_home` comes before the hug
reach. Not with something in the hands: it ends a squeeze and opens them. It needs room under the hands: above a table whose
edge is nearer than about 0.4 m they come down on the table top and the Outcome is not ok (`arm_err_deg`, `arm_err_joint`);
that happened at half of those roots. The reach after a clean `arms_home` ended within 5 cm 8 times of 9, after one that
ended on the table 8 times of 11. A `reach` with a wrist rotation that starts from elbows folded past a right angle is solved
as if the arms hung (`folded_start` in its Outcome): the trunk bows 14 deg instead of 25, the palms still end 5.2 cm off (3 of
7 within 5 cm), so it is the fallback, not the way. And a walk with the palms tucked to the chest timed out at 3 of those 11
roots, with `arms_home` first at none.

## The clock
On `bc1` 840 ticks are left after a takeover at tick 160, and the judge wants the box at rest for 50 of them. A hand-written
flow in this order (`arms_home`, walk to the box, hug reach, squeeze and grip, lift, carry walk, lowering, release) used 603
to 815 teacher ticks on the 15 of 20 roots it solved (median 698); two runs lost a root with every stage done, 22 and 28 ticks
short of the rest the judge wants. Its stages, in ticks: `arms_home` 50 to 78; walk to the box 33 to 214; hug reach through
one via point 119; squeeze 40 and grip 30; lift 65; carry walk 70 to 211; lowering 0.5 m 111; release 30.
- A `reach` costs its legs (each at least 0.6 s; length / `speed`, default 0.15 m/s, the numbers above are at 0.35 m/s) plus
  its settle. With a box in the hands the palms do not come within 1.5 cm, so the settle runs out: 35 ticks (one correction)
  at the default 0.5 s. `reach(..., settle=s)` sets it per call. At the lowering `settle=0` saved 35 ticks and all 9 roots
  tried were still placed. Not at the lift: with `settle=0` the box hangs low and the carry walk after it stuck at 2 of 9
  roots (393 and 508 ticks); with `settle=1.2` that walk was shorter at 3 of 3 roots (61 to 106 ticks against 68 to 210).
- The walks are the part that varies. `walk_to` stops within 5 cm and is ok within 12.5. To the stance before the box, 0.39
  to 0.51 m with a 21 to 71 deg turn, it took 76 to 254 ticks (median 172); where the goal lay more to the side of the pelvis
  than ahead of it, never under 172: sideways it shuffles a stride at a time. Under 0.2 m it took 33 to 235 (median 59) and
  ended 0.04 to 0.11 m off. Turning 101 to 122 deg on the spot with the box took 85 to 149.
- What did not pay: leaving the walk out when the pelvis already stands within 12.5 cm of the stance (a `turn` of 9 deg cost
  the same 34 ticks and left the pelvis 10 cm off where it had been 3; at the one root with neither walk nor turn the reach
  ended 6.5 cm off). A second `walk_to` after one that ended 0.13 to 0.15 m off costs about 55 ticks more.
- The end counts too: after the release the judge needs 50 ticks with the box still and nothing of the robot on it. Return
  with the hands clear of the box and the robot standing; the hold after the return costs no budget, only the clock.

## The rest a walk leaves
`walk_to` is ok within 12.5 cm of its goal and tells the rest in its outcome: `pos_err_m` and its two parts in the frame of
the facing asked for, `ahead_err_m` (positive: the goal is still ahead) and `side_err_m` (positive: the goal is to the left).
Read them before the next step, and do not walk again for a rest the robot cannot step.
- A rest ahead or behind can be walked off: on the stub a walk of 10 cm forward or back ended within 2 cm.
- A sideways rest under about 12 cm cannot. The planner's sideways stride is 0.25 to 0.3 m. Slower sideways commands and the
  planner's own root target move the root in the plan and not the robot (stub, moves of 5 to 13 cm: under 2 cm). On `bc1` a
  walk ended more than 8 cm sideways in 10 of 78 walks to the box and in 18 of 52 carries.
- It seldom decides an episode. A `reach` takes world targets and the whole-body IK takes up the rest: of those 18 carries,
  17 still placed the box. After a walk to the box that ended more than 8 cm sideways the hug reach was 6.0 cm off against
  3.4 cm (10 walks, hard roots among them): aim the palms from where the pelvis stands, not from the stance that was planned.
- `stalled` in the outcome: the robot stepped on the spot for 2 s (neither the rest nor the facing changed) and `walk_to`
  stood it up instead of running into its timeout. Within 12.5 cm that walk is ok. Farther off it is not, and the ticks are
  still there: do not repeat the same walk as it is. Lower raised arms first (`arms_home`), or go on from where the robot
  stands when the next reach can take the rest.

## Perception and the privileged view
None needed and none to be built: `target=truth`. The teacher may use everything the simulator knows, read only, through
`env.view`; the student sees the ego camera, the teacher never does. `env.view` gives the pelvis, the wrists and hands, the
task's objects, the target, the task's progress and the goal. An object's `pos` is its body's origin, which need not be its
middle (the `bc3` box has it in its bottom face): `center` is the middle of its box, `half_extent` its half sizes in its
own frame. `env.view.region()` is where the task wants the object: the surface's body, centre, normal, outline and the free
height above it (`ceiling`: the shelf above, None when open), read from the judge's own placement check (the hand truck's
board, the shelf, the table top). `env.view.goal()` is where the object's `pos` has to be for the object, turned as it is
now, to rest in the middle of that surface. `env.view.support()` is what the object stood on at the start (name, top
height, outline): the edge the robot must not walk into. Neither surface is a free body, so `objects()` shows neither.

Four more calls, this mode's own:
- `env.view.obstacles(around=None, radius=1.0)`: the solid things within `radius` of a point (default: the middle of the
  target surface), nearest first, the robot, the object and the floor left out. Each has `name`, `body`, `kind`, `center`,
  `half_extent` and `rot` (its box in the world, now), `fixed` (it does not move when pushed) and `dist`. A shelf's posts, a
  table's top and legs and a hand truck's boards are found here and nowhere else.
- `env.view.contacts()`: now, by the judge's own contact rule: `hands` (`left`, `right`: that hand touches the object),
  `robot` (any part of the robot does), `support` (something else does), `on` (the names of what else it touches) and
  `robot_touches` (what the robot touches besides the object, its feet left out: a wrist on a shelf post, a thigh on a table).
- `env.view.checks()`: the judge now: `official` (the task's own check has passed), `checks` (`valid`, `supported`,
  `centered`, `released`, `still`, `upright` at the last tick), `failing` (the names that are false), `placed_ticks` and
  `need` (50). Read it after the release instead of guessing why a box does not count.
- `env.view.failure()`: how the student failed from this root (the next section).

The view writes nothing: no call moves a body or sets a state, and the guard refuses anything that is not the facade. The
scenes of a task differ (training scenes, each with its own layout), so a goal value written into code as a number is a
memorised episode; offsets measured from the view and the robot's own readings are fine.

On `bc3` the box is 0.39 m wide and the shelf's front posts stand about 0.50 m apart: 5.5 cm on each side of a centred box
(one side measured between -0.1 and 8.6 cm). A reach to the box's two sides with the box on the board touched the front posts
and the board's edge before the box: the palms ended 11.7 to 28.9 cm off (median 17.7, 6 reaches); with the collisions of
trunk, arms and hands switched off for the measurement they ended 3.4 cm off (median). So the hands do not fit between a post and the
box's side: a side clamp at the box's centre line fails there. Read the posts from `obstacles()` and take the box where its
sides are in front of the posts, or grasp it another way.

## What the task asks, and what a win means
Three tasks: `bc1` "Pick up the box from the table, then put it on the hand truck.", `bc3` "Move the box to the lower shelf.",
`bc6` "Pick up the box from the floor, then put it on the table." By LocoMan's own check the first student (70k) solved
about 11 of 30, 20 of 30 and 23 of 30 of them; every episode here starts from one of the student's failures, and from every
root here the student, run on alone twice more, failed both times.

The judge is `placed` (the row's `judge.kind`): LocoMan's own check and then the box placed: for 50 ticks in a row (1 s) the
box rests on the target surface (a supporting contact), its centre lies over the target, nothing of the robot touches it, it
does not move and it stands upright. LocoMan's own check alone passes a box that only touches the hand truck, and one still
held in the hands over the shelf's edge; under `placed` such an episode runs on, and it fails when the box is never let go
or falls on release. A root can lie after the official success: every stage of `env.view.progress()` is done and the box is
in the hands, not yet set down. A failed row's `judge` says what was missing: `official_done`, `placed_ticks`, and
`checks`, the last tick's `valid` (LocoMan's own condition), `supported`, `centered`, `released`, `still`, `upright`.

A win is the judge's success with at least one package tick, inside the episode's clock (a success with none is `idle_ok`,
not a win). The gate is paired: the candidate against the incumbent on the same roots. The row carries `success` (the win),
`bench_success` (the judge), `why` (`""`, `error`, `fell`, `idle_ok`, `returned_early`, `budget`, `timeout`, `not_success`),
`judge`, `teacher` (the takeover tick, the package's ticks) and `solo`: `end` (how the package ended: `returned`, `budget`,
`episode_end`, `error`), `return_tick`, `package_ticks`, `block_ticks`, `hold_ticks`, and the two failure records below.

## How the student failed
Every root carries a record of the student's failing run from it, read from the simulator: `env.view.failure()` in the
package, the line "the student's failing run from this root" on a card. Its `class` is the first of these that holds:
- `fell`: the robot fell.
- `never_lifted`: the box never left its support in the robot's hands (10 ticks in a row touching the robot and nothing else
  make a lift).
- `dropped`: lifted, then it left the robot away from the target (`drop_tick`: no robot contact for 5 ticks and no official
  success within 50 ticks after).
- `not_placed`: LocoMan's own check passed and the box was not placed: at the target, but held, tilted, off centre or moving
  (`failing_checks`).
- `not_at_target`: lifted and held, never at the target in time.

The record also has `touch_tick`, `lift_tick`, `carry_ticks`, `loss_ticks`, `official_tick`, `held_at_end`, `max_rise_m`,
`box_start`, `box_end`, `box_moved_m`, `target_gap_m` (the box's origin to the middle of the target surface, horizontal, at
the end), `stop` and `end_tick`. The root lies before the failure, so the record tells what the student went on to do, not
what the scene looks like at the takeover: read the state from the view, and use the record to know which stage the
student could not do (a `never_lifted` root needs the whole task; a `not_placed` one mostly the set-down and the release).
When the teacher fails, the card's "the teacher's part" line is the same record of its own ticks. The classes are for
reading; the pools are not weighted by them.

## The seed and its flow
The seed is empty on purpose: `run(env)` returns at once, the harness holds the robot where the student left it, and every
seed episode ends unsolved. From round 2 on the seed is the final package of the round before. The marks are `takeover` (the
root's tick), the package's own marks in order, then `hold` (the tick the package returned at); the phase after the last mark
reached is the one that failed. A first flow reads the view at the root (where the object is, which hand touches it, what
stage the task is at) and does every stage that is left itself: lower raised arms, walk to the box, take it, carry it to the
target, set it down, let go, take the hands clear, stand still, return.

## Level 2 here
There is none: no stance keys (a `stance_` key is refused); where the robot stands is part of the flow. Level 1: the
primitives' speeds and offsets, the waits, the order and timing of the marks, where the hands take the box, when to return.
Level 3 ([escalate]): the controller does not follow a primitive (a reach that never arrives, a walk that drifts against the
command); give the ticks and the view's numbers as evidence.

## Reading the classes here
- `error`: an exception in the package, the teacher or the bed (read `error`); a package that raises ends its episode.
- `timeout`: the package was still at work when the episode's clock ended: find the phase that took it.
- `returned_early`: the package returned and the task was not done when the hold ended: the judge line and the teacher's
  failure record say what was missing (a box still held fails `released`, one let go too high fails `upright` or `still`).
- `budget`: the 2000 package ticks ran out: a phase waits or repeats.
- `fall`: speeds, turns, a crouch, a hand pulling against the walk, the release.
- `idle_ok`: the judge succeeded with no package tick; not a win.
- `short`: the task failed before the clock ran out with the teacher in control: the last mark reached says where.
- The contacts can make the same code from the same root finish differently ([noise]).
