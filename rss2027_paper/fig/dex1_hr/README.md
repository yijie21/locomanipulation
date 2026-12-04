# Native 1080p Path-Traced Dex1 Frames (Fig. 5 & Fig. 7)

Rendered directly from the original recorded MuJoCo traces on `vastgpu` GPU 1 via Isaac Sim (`SIMPLE_isaac62`, `1920x1080`, `64 spp`, `4 subframes`, text-free lossless PNGs), matching the exact camera poses (`head_T`, `cam3_T`) and stride-2 timestamps of `outputs/report_20261201/videos/`.

- **Fig. 5 (`shelf_low`, ScaleBFM walk-in ShelfPick test ep. 3)**:
  - Traces: `outputs/targeted_20261130/films_isaac/trace/ShelfPick_3_{A,RDT}.npz`
  - Shared walk-in start/approach (pre-reach, poses identical across arms): `shelf_low_ep3_direct_t{0p5,2p0}_{head,third}.png`
  - Paired rollout (`direct` vs. `selfaim`): `shelf_low_ep3_{direct,selfaim}_t{3p0,7p0,16p0,21p5}_{head,third}.png`
- **Fig. 7 top (`button_5cm`, ScaleBFM ButtonPress test ep. 40, `t = 14.5 s`)**:
  - Traces: `outputs/targeted_20261130/films_isaac/trace/ButtonPress_40_{A,RDT}.npz`
  - Files: `button_5cm_ep40_{direct,selfaim}_t14p5_{third,head}.png`
- **Fig. 7 bottom (`sonic_button`, SONIC ButtonPress test ep. 4, `t = 5.5 s`)**:
  - Traces: `outputs/targeted_20261130/films_isaac_sonic/trace/ButtonPress_4_{A,RDT}.npz`
  - Files: `sonic_button_ep4_{direct,selfaim}_t5p5_{third,head}.png`
