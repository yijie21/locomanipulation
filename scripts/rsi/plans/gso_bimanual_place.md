# Two-hand objects put into the open carton and let go, from the empty skills package: the plan the roles read (logistics_room_gso_bimanual, 2026-12-09)

This run's plan for the scene RSI inner loop's roles. Its section numbers are the ones the role prompts cite (0, 2, 3,
4, 7, 8). Everything this plan does not say is `gso_bimanual.md`'s: read that plan's sections 2, 3, 7 and 8 for the
structure, the motor layer, the measurements and the starts that cannot be done.

## 0. Goal

The robot walks to the pallet platform, lifts a wide object off it with both hands, carries it to the open carton on
the same platform, puts it in and lets go. The carton stays where it is: nobody lifts it. This run is one task family,
`gso_bimanual_place`, one task `place_X` per two-hand object of the scene `logistics_room_gso_bimanual` (user
2026-12-09, TODO 62; the scene of `gso_bimanual_lift`, unchanged): the two-hand objects the user picked by hand
(`assets/mujoco_scanned_objects/scene_picks.json`, scene `bimanual`; every one fits the carton's 0.43 x 0.30 x 0.33 m
inside, the widest with 4 cm to spare along the long side) and the 0.3 kg open carton `nor_cal_box`, placed with a
fixed seed on the 0.371 m platform. The carton is the container here, never a task object. The goal:
- `in(X, nor_cal_box)`: X's box centre inside the carton's inner box;
- `released(X)`: no hand touches X;
- `on(nor_cal_box, A)`: the carton still stands on the platform, its underside on the top and inside the footprint;
- all three checked every 0.1 s and holding at every check over the round's last 5 s (`judge_s`): the end of the plan
  and then 2 s standing still (`hold_s`). Both hands must be off X before that window begins.

How X gets in is free (user 2026-12-09): lowered into the carton and released, or let go from above the rim so it
drops in. Every round record carries `release_height_m`, X's underside above the carton's inner floor when the last
hand left it (null when no hand ever let go of it): a diagnostic, never a condition.

Each start puts X within 0.35 m of a platform edge with 0.18 m free beside the walls a hug squeezes and in front, the
carton 0.18-0.31 m in from an edge with its long side along it and nothing between it and that edge (`front_clear`),
moves every other object of the platform to a random spot clear of both (`shuffle_others`) and spawns the robot where
it can walk from, 0.5-4 m from X and turned towards it within +-80 deg, drawn uniformly.

**The progress stage.** Every round record carries `stage` (0-4) and `stage_name`, computed by the driver from the
trace: 4 `goal` -- the round succeeded; 3 `in_container` -- X was inside the carton at some moment, even if a hand
was still on it at the end or it came out again; 2 `over_opening` -- X's underside was above the rim over the carton's
inner footprint at some moment; 1 `picked` -- X rose 8 cm above its settled height; 0 `none`. A stage is what the
round *ever* reached, not its end state. The gate's win / loss on a start is the candidate's stage against the
incumbent's on that start (rules.md 25 and 32), so a change that carries starts further is accepted before any start
reaches the goal; the 95 % stop and the sealed pool count stage 4 alone.

## 2. Structure

As `gso_bimanual.md` section 2, except:
- **The seed**: this run starts from `seeds/atomic`, an empty skills package (`plan_for` covers no goal; there is no
  `bimanual.py`, no two-hand hug pick and no put-in). What `gso_bimanual.md` sections 2 and 3 say about a seed's hug
  does not apply here. Building the two-hand put-in on the motor layer is this loop's job (rules.md 24), starting from
  a plain end-to-end version: hug, lift, carry, release in the carton, hands out.
- **The gate** compares the two versions on the progress stage (section 0), not on success alone.
- **Stops**: the incumbent wins 95 % of the acceptance pool, 5 iterations, 20 h, or 3 iterations in a row without a
  candidate past the gate's stage 1 (user 2026-12-09: a put-in takes longer to appear than a lift), whichever comes
  first.
- **Knowledge**: in a run of three or more families (`alternate.py`) this family's entries carry the task
  `place`. `KNOWLEDGE.md` lists this family's own group first, then the two-hand pick family's entries (the same
  hands: the first half of a put-in is a pick), then the one-hand place family's (the same task: the carry, the
  opening, the release), then the one-hand pick family's. A repair's stages after the lift are `carry`, `place`
  and `release` (rules.md 42).

## 3. What exists below the skills

As `gso_bimanual.md` section 3, with two changes:
- The Skills row is empty at the start, not the seed's `bimanual.py`.
- The carton is the container (`container` true in the scene file, outer 0.45 x 0.32 x 0.33 m, walls 1 cm, 0.3 kg,
  free: a push moves it), not an object to lift.

## 4. Decisions

As `gso_bimanual.md` section 4, but:
- The goal is this plan's section 0 (in the carton, let go, the carton still on the platform, judged over the last
  5 s). The goal is the user's; a role does not change it.
- The failure classes (rules.md 32) are the put-in's: pick_failed (the object's own two-hand class in
  `events.pick_class`), carry_dropped, missed_opening, stuck_on_rim, and -- in the carton and still failing --
  in_not_released (a hand is still on X), container_moved (the carton left the platform) and in_not_settled (in at the
  end, not through the last 5 s).
- Rule 30 holds: the skill code reads geometry and the scene file (the carton is the object with `container` true),
  never an object's name.

## 7. What the layers below deliver (measured)

As `gso_bimanual.md` section 7; none of it was measured on a put-in from the empty package. `gso_pack.md` section 7
lists what had not been measured when the pack line began (2026-11-05), and this run has no measurement of it either:
walking with an object held in both hands by a kept squeeze; raising a hugged object until its underside clears the
0.70 m rim (jaw centres at 0.73-0.96 m by X's height); lowering or releasing it over the opening. Geometry of this
scene: the carton's rim is 0.33 m above the platform top, 0.70 m above the floor; the carton weighs 0.3 kg and is
free, so a hand or the carried object that leans on a wall moves it.

## 8. Starts that cannot be done (D13)

As `gso_bimanual.md` section 8. A start whose carton cannot be reached over its near wall is not drawn
(`front_clear`).
