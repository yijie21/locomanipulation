# Qualitative & Rollout Frames (Fig. 5 & Fig. 7)
Frames extracted with ffmpeg from `paper_inputs_20261202/media/videos/` (header banners cropped cleanly; middle palm-correction column excluded per paper scope).
- `shelf_proc_{A,U}_{pregrasp,entry,close,lift}.jpg`: synchronized 4-stage crops (`t = 12.5, 16.0, 19.5, 21.5 s`; `604x404`) from `shelf_low.mp4` (ScaleBFM bottom-tier shelf pick, walk-in test ep. 3) used in Fig. 5 (`fig_shelf_process.pdf`).
- `shelf_head_afar.jpg` / `shelf_head_occ16.jpg`: head-camera views from `shelf_low.mp4` at `t = 0.5 s` (visible from afar) and `t = 16.0 s` (occluded by upper shelf board while squatting), embedded in Fig. 5 Col. 1.
- `button_direct.jpg` / `button_selfaim.jpg`: `button_5cm.mp4` (ScaleBFM 5 cm wall button, test ep. 40, `t = 14.5 s`; target button chroma-recolored green, emerald target shadow gripper overlaid in `build_figures.py`), used in Fig. 7 top row (`fig6_dex1_qual.pdf`).
- `sonic_tt_direct.jpg` / `sonic_tt_selfaim.jpg`: `sonic_TabletopGraspMP_ep29.mp4` (SONIC SIMPLE TabletopGrasp, test ep. 29, `t = 14.5 s`; Direct 3.7 cm miss vs. SelfAim 13.8 s grasp), used in Fig. 7 bottom row (`fig6_dex1_qual.pdf`).
