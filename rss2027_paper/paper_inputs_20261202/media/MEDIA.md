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
