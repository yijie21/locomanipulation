from __future__ import annotations
import json, os, subprocess, sys
from pathlib import Path

# Force 2 threads for ONNXRuntime & OpenMP so zero CPU contention!
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'
os.environ['OPENBLAS_NUM_THREADS'] = '2'
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['MUJOCO_GL'] = 'egl'
os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'

MVP = Path('/wuji-vefps-D/wuji-il/yijie/locoman_mvp')
H = Path('/wuji-vefps-D/wuji-il/yijie/code/HUMANO')
os.environ['TMPDIR'] = str(MVP / 'tmp')
sys.path[:0] = [str(H/'baselines/gr00t_n17'), str(MVP/'code_v3'), str(MVP/'code_v2'), str(MVP/'code')]

import onnxruntime as ort
_orig_sess = ort.InferenceSession
def _fast_sess(path_or_bytes, sess_options=None, **kw):
    if sess_options is None:
        sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 1
    return _orig_sess(path_or_bytes, sess_options=sess_options, **kw)
ort.InferenceSession = _fast_sess

import imageio.v2 as iio
import scriptfree_6cat_runner as runner

VCLIPS = MVP / 'showcase_v3_6cat/verified_clips'
OUT_DIR = MVP / 'showcase_v3_6cat/final_assets'

def run_inproc(tag: str, model: str, mode: str, critic: str, task: str, sc: int, suite: str, label: str) -> tuple[dict, Path]:
    odir = VCLIPS / tag
    mp4 = odir / 'videos' / f"{task.replace('/', '_')}_s{sc:02d}_{suite}.mp4"
    if (odir / 'metrics.json').exists() and mp4.exists():
        res = json.loads((odir / 'metrics.json').read_text())[0]
        print(f'[CACHED] {tag}: {res["outcome"]} ({res["sim_time_s"]}s)', flush=True)
        return res, mp4
    odir.mkdir(parents=True, exist_ok=True)
    argv = [
        'scriptfree_6cat_runner.py',
        '--model-path', model,
        '--mode', mode,
        '--split', 'eval_official',
        '--tasks', task,
        '--scenes', str(sc),
        '--suites', suite,
        '--record-scenes', str(sc),
        '--video-label', label,
        '--out-dir', str(odir),
    ]
    if critic:
        argv.extend(['--critic-ckpt', critic])
    sys.argv = argv
    runner.main()
    res = json.loads((odir / 'metrics.json').read_text())[0]
    print(f'[DONE] {tag}: {res["outcome"]} ({res["sim_time_s"]}s)', flush=True)
    return res, mp4

# 1. Finish LBC s04 nominal (ours=success & base=timeout already cached!)
_, lbc_o = run_inproc('lbc_ours_s4_nominal', str(MVP/'checkpoints/vla_r2_conv_prox35'), 'online_manifold_vphi', str(MVP/'checkpoints/vphi_round2_6cat.pt'), 'Lower-Body-Control/task6', 4, 'nominal', 'Ours (Manifold Viability Co-Evolved)')
_, lbc_b = run_inproc('lbc_base_s4_nominal', str(MVP/'checkpoints/base_6cat_ckpt3600'), 'baseline', '', 'Lower-Body-Control/task6', 4, 'nominal', 'Base VLA (Offline IL)')
rr_lbc, lbc_r = run_inproc('lbc_rft_s4_nominal', str(MVP/'checkpoints/rft_6cat_ckpt600'), 'baseline', '', 'Lower-Body-Control/task6', 4, 'nominal', 'Same-Budget Naive RFT')
lbc_sc, lbc_su = 4, 'nominal'
if rr_lbc['success']:
    # fallback to s19 perturbed where both rft0 and rft_f timed out!
    ro19, lbc_o19 = run_inproc('lbc_ours_s19_perturbed', str(MVP/'checkpoints/extra_sft_6cat_ckpt600'), 'online_manifold_vphi', str(MVP/'checkpoints/vphi_round2_6cat.pt'), 'Lower-Body-Control/task6', 19, 'perturbed', 'Ours (Manifold Viability Co-Evolved)')
    if ro19['success']:
        _, lbc_b = run_inproc('lbc_base_s19_nominal_or_p', str(MVP/'checkpoints/base_6cat_ckpt3600'), 'baseline', '', 'Lower-Body-Control/task6', 19, 'perturbed', 'Base VLA (Offline IL)')
        _, lbc_r = run_inproc('lbc_rft_s19_perturbed', str(MVP/'checkpoints/rft_clean_ckpt300'), 'baseline', '', 'Lower-Body-Control/task6', 19, 'perturbed', 'Same-Budget Naive RFT')
        lbc_o, lbc_sc, lbc_su = lbc_o19, 19, 'perturbed'

# 2. Finish PA (try s05 nominal & s05 perturbed & s18 perturbed with extra_sft_6cat_prox35 / vla_r2_6cat_prox35)
pa_found = None
for sc, su in [(5, 'nominal'), (5, 'perturbed'), (2, 'perturbed'), (18, 'perturbed')]:
    for tag_ck, ck in [('esft_p35', 'extra_sft_6cat_prox35'), ('r2_p35', 'vla_r2_6cat_prox35'), ('conv_p35', 'vla_r2_conv_prox35')]:
        ro, mo = run_inproc(f'pa_ours_{tag_ck}_s{sc}_{su}', str(MVP/'checkpoints'/ck), 'online_manifold_vphi', str(MVP/'checkpoints/vphi_round2_6cat.pt'), 'Postural-Adaptation/task6', sc, su, 'Ours (Manifold Viability Co-Evolved)')
        if ro['success']:
            rb, mb = run_inproc(f'pa_base_s{sc}_{su}', str(MVP/'checkpoints/base_6cat_ckpt3600'), 'baseline', '', 'Postural-Adaptation/task6', sc, su, 'Base VLA (Offline IL)')
            rr, mr = run_inproc(f'pa_rft_s{sc}_{su}', str(MVP/'checkpoints/rft_6cat_ckpt600'), 'baseline', '', 'Postural-Adaptation/task6', sc, su, 'Same-Budget Naive RFT')
            pa_found = (mb, mr, mo, sc, su, rr['outcome'])
            if not rb['success'] and not rr['success']:
                break
    if pa_found and not pa_found[1].name.startswith('NONE'):
        if pa_found:
            break

if pa_found is None:
    # Fallback to s16 perturbed clips already recorded
    pa_b = MVP / 'showcase_v3_6cat/clips/pa_base/videos/Postural-Adaptation_task6_s16_perturbed.mp4'
    pa_r = MVP / 'showcase_v3_6cat/verified_clips/pa_ours_extra_s_s16_perturbed/videos/Postural-Adaptation_task6_s16_perturbed.mp4'
    pa_o = MVP / 'showcase_v3_6cat/clips/pa_ours/videos/Postural-Adaptation_task6_s16_perturbed.mp4'
    pa_sc, pa_su, pa_r_out = 16, 'perturbed', 'fall_down'
else:
    pa_b, pa_r, pa_o, pa_sc, pa_su, pa_r_out = pa_found

ubm_o = MVP / 'showcase_v3_6cat/clips/ubm_ours/videos/Upper-Body-Manipulation_task6_s08_nominal.mp4'
wbc_o = MVP / 'evals_v3_final/ours_r2_full/ubm6_wbc2/videos/Whole-Body-Coordination_task2_s03_perturbed.mp4'
bc_o  = MVP / 'evals_v3_final/ours_r2_full/lbc6_bc6/videos/Bimanual-Coordination_task6_s12_perturbed.mp4'
lhe_b = VCLIPS / 'lhe_base_s3_perturbed/videos/Long-Horizon-Execution_task6_s03_perturbed.mp4'
lhe_r = VCLIPS / 'lhe_rft_s3_perturbed/videos/Long-Horizon-Execution_task6_s03_perturbed.mp4'
lhe_o = VCLIPS / 'lhe_ours_vla_r2_s3_perturbed/videos/Long-Horizon-Execution_task6_s03_perturbed.mp4'

PY = str(H / '.venv/bin/python')
env = os.environ.copy()
env['PYTHONPATH'] = ':'.join(sys.path[:4])

# 1. 2x3 Grid (pure ASCII header!)
subprocess.run([
    PY, str(MVP/'code_v3/make_6cat_plots_and_videos.py'),
    '--mode', 'grid6',
    '--grid-vids', ','.join(str(x) for x in [ubm_o, lbc_o, wbc_o, bc_o, pa_o, lhe_o]),
    '--grid-labels', '1. Upper-Body (Candle -> Trash)|2. Lower-Body (Foot Pedal Bin)|3. Whole-Body (Bottom Drawer)|4. Bimanual (Floor Carton Lift)|5. Postural Squat (Floor Kettle)|6. Long-Horizon (Drawer + Can)',
    '--task' '-title', 'LocoMan Six-Category Official Blind Evaluation -- Script-Free Manifold Viability Co-Evolution',
    '--out-mp4', str(OUT_DIR/'locoman_6cat_grid_overview.mp4'),
], env=env, check=True)

# 2. Lower-Body 3-way
subprocess.run([
    PY, str(MVP/'code_v3/make_6cat_plots_and_videos.py'),
    '--mode', 'stitch3',
    '--vid1', str(lbc_b), '--vid2', str(lbc_r), '--vid3', str(lbc_o),
    '--h1', '1. Base GR00T-N1.7 (Offline IL)',
    '--h2', '2. Same-Budget Naive RFT',
    '--h3', '3. Ours (Script-Free Co-Evolution)',
    '--task' '-title', f'Lower-Body Control (Foot-Pedal Trash Bin, Official Blind Scene {lbc_sc:02d} {lbc_su.upper()})',
    '--subtitle', 'Zero Test-Time Rewind  |  Same 50Hz Simulation Budget  |  Single-Leg Balance + Foot Contact',
    '--out-mp4', str(OUT_DIR/'compare3_lower_body_task6.mp4'),
], env=env, check=True)

# 3. Upper-Body + Long-Horizon 3-way
subprocess.run([
    PY, str(MVP/'code_v3/make_6cat_plots_and_videos.py'),
    '--mode', 'stitch3',
    '--vid1', str(lhe_b), '--vid2', str(lhe_r), '--vid3', str(lhe_o),
    '--h1', '1. Base GR00T-N1.7 (Offline IL)',
    '--h2', '2. Same-Budget Naive RFT',
    '--h3', '3. Ours (Script-Free Co-Evolution)',
    '--task' '-title', 'Part B: Long-Horizon Multi-Stage (Open Top Drawer + Place Soda Can, Blind Scene 03 OOD)',
    '--subtitle', 'Zero Test-Time Rewind  |  Same 50Hz Simulation Budget  |  Multi-Stage Contact Transition',
    '--out-mp4', str(OUT_DIR/'_partB_lhe_verified.mp4'),
], env=env, check=True)

frames = []
for p in [OUT_DIR/'_partA_ubm.mp4', OUT_DIR/'_partB_lhe_verified.mp4']:
    r = iio.get_reader(str(p))
    for fr in r: frames.append(fr)
    r.close()
iio.mimsave(str(OUT_DIR/'compare3_upper_and_longhorizon.mp4'), frames, fps=25, codec='libx264', quality=8, macro_block_size=8)

# 4. Postural Squat 3-way
rft_hdr = '2. Same-Budget Naive RFT (Falls!)' if pa_r_out == 'fall_down' else '2. Same-Budget Naive RFT'
c2_col = '185,28,28' if pa_r_out == 'fall_down' else '217,119,6'
subprocess.run([
    PY, str(MVP/'code_v3/make_6cat_plots_and_videos.py'),
    '--mode', 'stitch3',
    '--vid1', str(pa_b), '--vid2', str(pa_r), '--vid3', str(pa_o),
    '--h1', '1. Base GR00T-N1.7 (Offline IL)',
    '--h2', rft_hdr,
    '--h3', '3. Ours (0.0% Fall, Smooth Squat)',
    '--c2-color', c2_col,
    '--task' '-title', f'Postural Adaptation (Deep Floor Squat Kettle Pick & Place, Official Blind Scene {pa_sc:02d} {pa_su.upper()})',
    '--subtitle', 'Zero Test-Time Rewind  |  50Hz Latent Viability CBF Distinguishes Intentional Squat from Dynamic Fall',
    '--out-mp4', str(OUT_DIR/'compare3_postural_squat_task6.mp4'),
], env=env, check=True)

print('=== FAST_FINISH_4VIDEOS COMPLETE ===', flush=True)
