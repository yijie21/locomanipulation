# One object lifted 20 cm and held, from the empty skills package: the plan the roles read (mode 4, 2026-12-02)

This run's plan for the scene RSI inner loop's roles. Its section numbers are the ones the role prompts cite (0, 2, 3,
4, 7, 8). The family file's `one_object` names this run's object, its task and its `kind`. Everything this plan does not
say is the base plan's: `gso_grasp.md` for a one-hand object (`kind` single), `gso_bimanual.md` for a two-hand object
or the carton (`kind` bimanual). Read that plan's sections 2, 3, 7 and 8 for the structure, the motor layer, the
measurements and the starts that cannot be done.

## 0. Goal

The robot walks to the pallet platform and lifts one object off it, 20 cm up, and holds it there: with one hand when
the object is one of the one-hand objects of `logistics_room_gso_single`, with both hands when it is one of the two-hand
objects or the open carton of `logistics_room_gso_bimanual`. This run is one task family `gso_one_<object>` with one
task, the same task (`pick_<object>` or `lift_<object>`, the same goal, placement and judging) as in the parent family
`gso_single_grasp` or `gso_bimanual_lift` (user 2026-12-02, mode 4: a baseline that learns one object only and is
tested on that object only). The goal:
- `held(X)`: the fingers of one hand (one-hand object) or of both hands (two-hand object) on X and X off every surface;
- `lifted(X, 0.20, 60)`: X's lowest point 20 cm or more above the platform top (0.371 m), its upright axis less than
  60 deg off vertical;
- both checked every 0.1 s and holding at every check over the round's last 5 s (`judge_s`): the end of the plan and
  then 2 s standing still (`hold_s`).

The scene is the parent family's, unchanged: the other objects stay on the platform and move to a new random spot at
every start (`shuffle_others`). They are neighbours and obstacles, never a task. The object starts within 0.35 m of a
platform edge; for a two-hand object each start also keeps 0.18 m free beside the walls a hug squeezes and in front. The
robot spawns where it can walk from, 0.5-4 m from the object and turned towards it within +-80 deg, drawn uniformly.

## 2. Structure

As the base plan's section 2, except:
- **The seed**: this run starts from `seeds/atomic`, an empty skills package (`plan_for` covers no goal; there is no
  `pick.py`, no `bimanual.py`, no one-hand pick and no two-hand hug pick). What the base plans' sections 2 and 3 say
  about a seed's pick or hug does not apply here. Building the skill `about` names on the motor layer is this loop's
  job (rules.md 24), starting from a plain end-to-end version.
- **Pools**: the family has one task, so every pool holds that object's starts only: 15 diagnostic, 80 acceptance and
  100 sealed (user 2026-12-02; the sealed pool is drawn only after the loop ends). On a one-task family the diagnostic
  redraw is not capped at 6 starts per task, so it can keep up to 14 failing starts. The roles see only the diagnostic
  pool.
- **Stops**: the incumbent wins 95 % of the acceptance pool (76 of 80), 5 iterations, 10 h, 12 gate calls, or 2
  iterations in a row without a candidate past the gate's stage 1, whichever comes first.

## 3. What exists below the skills

As the base plan's section 3, with two changes:
- The Skills row is empty at the start for both kinds, not the seed's `bimanual.py`.
- The Scene row is this run's scene (`scene` in the family file): `logistics_room_gso_single` (20 one-hand objects, no
  carton) or `logistics_room_gso_bimanual` (the two-hand objects and the carton).

The motor layer (`src/locomani/backends/scalebfm/motor.py`) for both kinds: walk_to, turn, sidestep, posture, reach
(one hand or `"both"`), grip and release (one hand or `"both"`), squeeze, hold, plus the per-tick hand interface
(`hand`, `jaw`, `tick`, `adopt_hand`) and the sensors. `squeeze` is the two-hand press (rules.md 36; `gso_bimanual.md`
section 3).

## 4. Decisions

As the base plan's section 4, with the goal of this plan's section 0 (20 cm, judged over the last 5 s). The object and
the height are the user's; a role does not change them. Rule 30 holds with one object too: the skill code reads
geometry and the scene file, never an object's name.

## 7. What the layers below deliver (measured)

As the base plan's section 7; none of it was measured on this object at 20 cm from the empty package.

## 8. Starts that cannot be done (D13)

As the base plan's section 8.
