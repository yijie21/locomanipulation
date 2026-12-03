# Media index

All clips are simulation recordings copied from the summary report of 2026-12-01 (`outputs/report_20261201/`).
Every `videos/<name>.mp4` has a poster frame `posters/<name>.jpg` (17 clips).
Physics is MuJoCo in every clip. The SIMPLE clips (1280 x 720) are rendered in SIMPLE's own Isaac scene; the Dex1-task clips are rendered in Isaac as well
(`outputs/targeted_20261130/films_isaac`, `films_isaac_sonic`): three panels are 1920 x 720, two panels 1600 x 900.

How the episodes were chosen (fixed rule, not hand-picked): per group, the lowest-numbered episode where the self model succeeds
and the direct command fails, plus the failure examples named below. Each clip was re-run with the code of its test and its
outcome matches the test result of that episode.

## SIMPLE (2 x 2 composites: left = direct command, right = self model; top = third person, bottom = head camera)

| file | controller | task, episode | what it shows | consistent with the numbers in this package? |
|---|---|---|---|---|
| `scalebfm_TabletopGraspMP_ep0` | ScaleBFM | TabletopGrasp, ep 0 | the straight reach hits the table edge; with the route around it the object is grasped (10.5 s) | yes (main-table pace) |
| `scalebfm_XMoveBendPickTeleop_ep6` | ScaleBFM | XMoveBendPick, ep 6 | walk, bend, pick: the direct command knocks the box over (self model: 7.1 s) | yes (main-table pace) |
| `scalebfm_BendPickMP_ep1` | ScaleBFM | BendPick, ep 1 | official limit 8 s: grasped at 7.1 s with the self model | yes (main-table pace) |
| `scalebfm_BendPickTeleop_ep1` | ScaleBFM | BendPickTeleop, ep 1 | in-place bend and pick: grasped at 13.5 s with the self model | yes (this task was only run at the earlier, slower pace; the pauses are visible) |
| `sonic_TabletopGraspMP_ep4` | SONIC | TabletopGrasp, ep 4 | SONIC also gets around the table edge | yes |
| `sonic_BendPickMP_ep1` | SONIC | BendPick, ep 1 | SONIC bend and pick (the task with SONIC's largest gain) | yes |

## The three Dex1 tasks

| file | controller | scene, setting | panels | what it shows | consistent with the numbers in this package? |
|---|---|---|---|---|---|
| `piano_15x` | ScaleBFM | piano, keys x1.5, walk-in (test episode 1) | 3: direct, palm correction, fingertip correction | only the fingertip correction presses the key | PARTLY. Recorded with the earlier self model (D2, Dex3-hand data) and the earlier piano route (tip 5 cm over the key). The episode also succeeds with the current model and route. The middle panel (palm correction) is an ablation that is out of the paper's scope |
| `piano_2x` | ScaleBFM | piano, keys x2, walk-in (test episode 30) | 3 | same layout as `piano_15x` (not used in the report) | PARTLY, as above (the episode also succeeds with the current model and route) |
| `button_5cm` | ScaleBFM | 5 cm button, walk-in (test episode 40) | 3 | the direct command does not push deep enough; the fingertip correction presses it | PARTLY: earlier self model (D2); the episode also succeeds with the current model. Middle panel out of scope |
| `button_3cm` | ScaleBFM | 3 cm button, walk-in (test episode 24) | 3 | same layout as `button_5cm` (not used in the report) | PARTLY, as above (the episode also succeeds with the current model) |
| `shelf_low` | ScaleBFM | shelf, bottom row, walk-in (test episode 3) | 2: direct, self model | squatting, the cell is out of view: the reach has to be right the first time | PARTLY: earlier self model (D2); the episode also succeeds with the current model |
| `shelf_mid` | ScaleBFM | shelf, middle row, walk-in (test episode 20) | 2 | not used in the report | PARTLY: earlier self model (D2); the episode also succeeds with the current model |
| `shelf_high` | ScaleBFM | shelf, top row, walk-in (test episode 41) | 2 | not used in the report | NO: the self model succeeds in the clip (D2), but this episode fails with the current model (D2x). Do not use it as a success of the current method |
| `shelf_fail` | ScaleBFM | shelf, bottom row, walk-in (test episode 0) | 2 | a failure: both arms miss by more than 10 cm | PARTLY: earlier self model (D2); the episode fails with the current model too |
| `sonic_piano` | SONIC | piano, in place (test episode 0) | 3 | the direct command does not press deep enough; both corrections press the key | PLACEHOLDER: SONIC's Dex3-data self model (D_S), an earlier stance. Middle panel out of scope |
| `sonic_button` | SONIC | button, in place (test episode 4) | 3 | fingertip sideways error 2.3 -> 1.6 -> 0.6 cm | PLACEHOLDER, as above |
| `sonic_shelf` | SONIC | shelf, bottom row, in place (test episode 2) | 2 | a case where the correction fails: the direct command grasps, the corrected reach knocks the carton over | PLACEHOLDER, as above |

## What is missing for the paper's scope

- No clip yet shows the current ScaleBFM self model (D2x) or the current piano route. The ScaleBFM Dex1-task clips above can be used
  as illustrations of the tasks; a figure that claims "current method" needs a re-recording (two panels: direct, self model).
- No clip yet shows SONIC with a Dex1-trained self model (that model is still being trained on another machine).
- Re-recording path on the experiment machine: `scripts/experiments/targeted_20261130/tg_test_dex1_film.sh` (ScaleBFM),
  `tg_test_dex1_sonic_stance_film.sh` (SONIC), then the Isaac render; ask the experiment session to do it.

## ScaleBFM D2x in-place PianoPress 7 cm route (`TG_KEY_PRE=0.07`, text-free 2-column Fig. 1(a) media)

Re-recorded on the frozen `piano_route_20261202` repo (`stand=0.36`, `side_off=-0.11`, `TG_START_AT_STANCE=1`, `TG_START_JITTER=0.06,8`, `TG_KEY_PRE=0.07`, `D2x` = `models_D2x_s0/E3_ensemble_f1`), bit-for-bit matched to `H7_stance_{A,RDTX}` test rows. Two columns only (`left = direct`, `right = SelfAim (D2x)`; no `aim palm` column) with zero text overlay. Full-res source recordings are archived on `vastgpu` under `outputs/piano_d2x_fig1_20261202/`.

| file | controller | scene, setting | panels | what it shows | consistent with the numbers in this package? |
|---|---|---|---|---|---|
| `piano_2x_ep45_d2x_h7` | ScaleBFM | piano, keys x2, in-place, 7 cm route (test ep 45, center white key `8/14`, `target=7`) | 2 cols x 2 rows (left: direct, right: SelfAim D2x; top: third-person, bottom: head; no text) | direct misses off-center/shallow (`target_mm=19.64`, `tip_lat=2.98 cm`); SelfAim D2x presses the single center white key cleanly (`t_ok=4.94 s`, `target_mm=68.96`, `tip_lat=0.30 cm`, all other 23 keys `0.0 mm`). Preview `.mp4` is 469,817 B (`1280x720`, `12.5 fps`, `13.12 s`) | YES (exact current ScaleBFM D2x in-place H7 test row) |
| `piano_15x_ep1_d2x_h7` | ScaleBFM | piano, keys x1.5, in-place, 7 cm route (test ep 1, middle white key `10/14`, `target=9`) | 2 cols x 2 rows (left: direct, right: SelfAim D2x; top: third-person, bottom: head; no text) | direct straddles the key gap (`target_mm=16.73`, `tip_lat=2.72 cm`); SelfAim D2x presses the middle white key cleanly (`t_ok=5.88 s`, `target_mm=69.68`, `tip_lat=0.27 cm`, `wrong=None`). Preview `.mp4` is 422,783 B (`1280x720`, `12.5 fps`, `12.48 s`) | YES (exact current ScaleBFM D2x in-place H7 test row) |

High-resolution text-free deepest-press stills (`1920x1080` per camera, Isaac Sim path-traced `spp=32, subframes=4`) in `posters/`:
- `ep 45` (`2x`, `direct` at `k=167` / `t=6.66 s`, `SelfAim D2x` at `k=127` / `t=5.06 s`): `piano_2x_ep45_d2x_h7.jpg` (2x2), `piano_2x_ep45_d2x_h7_third_2col.png` (3846x1080 1x2 third-person), `piano_2x_ep45_d2x_h7_{direct,selfaim}_{third,head}.png` (1920x1080 individual lossless PNGs).
- `ep 1` (`1.5x`, `direct` at `k=155` / `t=6.18 s`, `SelfAim D2x` at `k=150` / `t=5.98 s`): `piano_15x_ep1_d2x_h7.jpg` (2x2), `piano_15x_ep1_d2x_h7_third_2col.png` (3846x1080 1x2 third-person), `piano_15x_ep1_d2x_h7_{direct,selfaim}_{third,head}.png` (1920x1080 individual lossless PNGs).

## Updated SONIC SIMPLE clips (2026-12-02, 4090 frozen run `sonic_simple_test_20261202`, 2 x 2 Isaac Sim ray-traced)

| file | controller | task, episode | what it shows | consistent with the numbers in this package? |
|---|---|---|---|---|
| `sonic_BendPickMP_ep0` | SONIC | BendPick, ep 0 | AC_F1 direct fails (4.7 cm) vs UQC_F1 self model succeeds (0.8 cm, 14.7 s) | yes (updated Table A) |
| `sonic_XMoveBendPickTeleop_ep12` | SONIC | XMoveBendPick, ep 12 | AC_F1 direct knocks box over vs UQC_F1 self model grasps within 16 s official limit (1.0 cm, 13.8 s) | yes (updated Table A) |
| `sonic_TabletopGraspMP_ep29` | SONIC | TabletopGrasp, ep 29 | AC_F1 direct misses (3.7 cm) vs UQC_F1 self model grasps within 16 s official limit (2.0 cm, 13.8 s, no cuRobo via) | yes (updated Table A) |
| `sonic_XMovePickTeleop_ep27` | SONIC | XMovePick, ep 27 | Old AF1 baseline fails (10.2 cm) vs updated UQC_F1 self model grasps cleanly (0.3 cm, 10.4 s) | yes (updated Table A) |
