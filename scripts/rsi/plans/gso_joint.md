# Twenty-eight objects, one-hand and two-hand, lifted 20 cm and held by one skills package from the empty seed: the plan the roles read (mode 5, 2026-12-02)

This run's plan for the scene RSI inner loop's roles. Its section numbers are the ones the role prompts cite (0, 2, 3,
4, 7, 8). The family file names this run's two parts in `parts`. Everything this plan does not say is the base plans':
`gso_grasp.md` for the one-hand tasks (`pick_*`), `gso_bimanual.md` for the two-hand tasks (`lift_*`). Read their
sections 2, 3, 7 and 8 for the structure, the motor layer, the measurements and the starts that cannot be done.

## 0. Goal

The robot walks to the pallet platform and lifts one object off it, 20 cm up, and holds it there: with one hand for
the 20 one-hand objects, with both hands for the 7 two-hand objects and the open carton. This run is one task family,
`gso_joint`, made of two parts (user 2026-12-02, mode 5: a baseline that learns all 28 objects with one skills
package):
- `gso_single_grasp`: 20 tasks `pick_X` on the scene `logistics_room_gso_single` (20 one-hand objects on the
  platform, no carton);
- `gso_bimanual_lift`: 8 tasks `lift_X` on the scene `logistics_room_gso_bimanual` (7 two-hand objects and the open
  carton on the platform).

Each task keeps its family's goal, placement, spawn and judging unchanged, and runs on its own part's scene:
- `held(X)`: the fingers of one hand (`pick_*`) or of both hands (`lift_*`) on X and X off every surface;
- `lifted(X, 0.20, 60)`: X's lowest point 20 cm or more above the platform top (0.371 m), its upright axis less than
  60 deg off vertical;
- both checked every 0.1 s and holding at every check over the round's last 5 s (`judge_s`): the end of the plan and
  then 2 s standing still (`hold_s`).

The other objects of a scene stay on its platform and move to a new random spot at every start (`shuffle_others`).
They are neighbours and obstacles, never a task. Every task object starts within 0.35 m of a platform edge; a two-hand
start also keeps 0.18 m free beside the walls a hug squeezes and in front. The robot spawns where it can walk from,
0.5-4 m from the task object and turned towards it within +-80 deg, drawn uniformly.

## 2. Structure

As the base plans' section 2, except:
- **The seed**: this run starts from `seeds/atomic`, an empty skills package (`plan_for` covers no goal; there is no
  `pick.py`, no `bimanual.py`, no one-hand pick and no two-hand hug pick). What the base plans' sections 2 and 3 say
  about a seed's pick or hug does not apply here. Building both skills on the motor layer is this loop's job (rules.md
  24), starting from a plain end-to-end version of each.
- **One package**: the one-hand and the two-hand tasks share one skills package. `plan_for` picks the flow from the
  task's goal and the scene file's geometry (rule 30: never an object's name). A change for one kind is judged on
  both kinds: every pool holds both parts' starts.
- **Pools**: each part keeps its family's own pools, 3 diagnostic, 10 acceptance and 10 sealed starts per task, drawn
  with the part's own seeds, so the starts are the ones modes 1 and 2 use. The joint pools hold both: 84 diagnostic
  (60 one-hand, 24 two-hand), 280 acceptance (200, 80) and 280 sealed (200, 80; drawn only after the loop ends). Every
  batch runs the one-hand starts first, then the two-hand ones; the Reviewer reads one digest of both. The roles see
  only the diagnostic pool.
- **Gate**: as for every family: the net wins over the whole acceptance pool; the per-task regression test is
  reported, not a reason to reject. Stage 1 draws its 30 starts from every task in proportion: one per task and two
  more, 20 one-hand and 10 two-hand.
- **Stops**: the incumbent wins 95 % of the acceptance pool (266 of 280), 5 iterations, 20 h, 12 gate calls, or 2
  iterations in a row without a candidate past the gate's stage 1, whichever comes first.
- **Knowledge**: none. The run starts without a knowledge or experience library and builds none.

## 3. What exists below the skills

As the base plans' section 3, with two changes:
- The Skills row is empty at the start for both kinds, not the seed's `pick.py` or `bimanual.py`.
- The Scene row is two scenes: each part's family file names its `scene`; a task runs on its part's scene only.

The motor layer (`src/locomani/backends/scalebfm/motor.py`) for both kinds: walk_to, turn, sidestep, posture, reach
(one hand or `"both"`), grip and release (one hand or `"both"`), squeeze, hold, plus the per-tick hand interface
(`hand`, `jaw`, `tick`, `adopt_hand`) and the sensors. `squeeze` is the two-hand press (rules.md 36; `gso_bimanual.md`
section 3).

## 4. Decisions

As the base plans' section 4, with the goal of this plan's section 0 (20 cm, judged over the last 5 s). The objects,
the height and the split into parts are the user's; a role does not change them.

## 7. What the layers below deliver (measured)

As the base plans' section 7; none of it was measured on these objects at 20 cm from the empty package.

## 8. Starts that cannot be done (D13)

As the base plans' section 8.
