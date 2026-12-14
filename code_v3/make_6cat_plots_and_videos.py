"""Generate Six-Category Radar & Fair-Baseline Publication Figure, Merged JSONs, 3-Col Videos, and 2x3 6-Category Grid MP4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

from locoman_6cat_env import ALL_SIX_CAT_TASKS, SIX_CAT_SPECS
from make_scriptfree_showcase_and_plot import dual_hud_to_column, load_video_frames, stitch_3col_custom


def load_eval_dir(eval_dir: Path) -> list[dict]:
    """Load either a single metrics.json or multiple shard metrics.json files inside subdirectories."""
    rows = []
    top_m = eval_dir / 'metrics.json'
    if top_m.exists():
        rows.extend(json.loads(top_m.read_text()))
    else:
        for p in sorted(eval_dir.glob('*/metrics.json')):
            rows.extend(json.loads(p.read_text()))
    # Deduplicate by (task_id, scene_idx, suite, pert_seed)
    dedup = {}
    for r in rows:
        key = (r['task_id'], int(r['scene_idx']), r['suite'], int(r.get('pert_seed', 0)))
        dedup[key] = r
    return list(dedup.values())


def summarize_rows(rows: list[dict]) -> dict:
    if not rows:
        return {}
    id_rows = [r for r in rows if r['suite'] == 'nominal']
    ood_rows = [r for r in rows if r['suite'] == 'perturbed']
    by_cat = {}
    by_cat_id = {}
    by_cat_ood = {}
    for tid in ALL_SIX_CAT_TASKS:
        tr = [r for r in rows if r['task_id'] == tid]
        tr_id = [r for r in tr if r['suite'] == 'nominal']
        tr_ood = [r for r in tr if r['suite'] == 'perturbed']
        by_cat[tid] = round(100.0 * sum(1 for r in tr if r['success']) / max(1, len(tr)), 2)
        by_cat_id[tid] = round(100.0 * sum(1 for r in tr_id if r['success']) / max(1, len(tr_id)), 2)
        by_cat_ood[tid] = round(100.0 * sum(1 for r in tr_ood if r['success']) / max(1, len(tr_ood)), 2)
    return {
        'n_total': len(rows),
        'n_id': len(id_rows),
        'n_ood': len(ood_rows),
        'sr_all': round(100.0 * sum(1 for r in rows if r['success']) / len(rows), 2),
        'sr_id': round(100.0 * sum(1 for r in id_rows if r['success']) / max(1, len(id_rows)), 2),
        'sr_ood': round(100.0 * sum(1 for r in ood_rows if r['success']) / max(1, len(ood_rows)), 2),
        'fall_rate': round(100.0 * sum(1 for r in rows if r['outcome'] == 'fall_down') / len(rows), 2),
        'by_task_all': by_cat,
        'by_task_id': by_cat_id,
        'by_task_ood': by_cat_ood,
    }


def build_6cat_summary_plot(eval_root: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    method_specs = [
        ('base_6cat',           'Base VLA\n(Offline IL)',      eval_root / 'base_6cat'),
        ('extra_sft_6cat',      'Extra-Step SFT\n(Offline IL)',eval_root / 'extra_sft_6cat'),
        ('rft_6cat',            'Naive RFT\n(Same Sim Steps)', eval_root / 'rft_6cat'),
        ('base_plus_vphi_r2',   'Base VLA +\nOnline V_phi',    eval_root / 'base_plus_vphi_r2'),
        ('ours_r1_full',        'Ours Round 1\n(Co-Evolved)',  eval_root / 'ours_r1_full'),
        ('ours_r2_vla_only',    'Ours Round 2\n(VLA Only)',    eval_root / 'ours_r2_vla_only'),
        ('ours_r2_full',        'Ours Round 2\n(Full System)', eval_root / 'ours_r2_full'),
    ]

    stats = {}
    for key, label, edir in method_specs:
        if not edir.exists():
            continue
        rows = load_eval_dir(edir)
        if not rows:
            continue
        (out_dir / f'metrics_{key}_240eps.json').write_text(json.dumps(rows, indent=2) + '\n')
        s = summarize_rows(rows)
        s['label'] = label
        stats[key] = s
        print(f'[Summary6Cat] {key:20s}: N={s["n_total"]} | Overall={s["sr_all"]:5.1f}% | ID={s["sr_id"]:5.1f}% | OOD={s["sr_ood"]:5.1f}% | Fall={s["fall_rate"]:4.1f}%', flush=True)

    (out_dir / 'summary_6cat_table.json').write_text(json.dumps(stats, indent=2) + '\n')

    fig = plt.figure(figsize=(20.5, 6.2), dpi=200)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.25, 1.35], wspace=0.24)

    # Panel 1: 6-Category Capability Radar Chart
    ax_rad = fig.add_subplot(gs[0, 0], polar=True)
    cat_labels = [SIX_CAT_SPECS[t]['short_cat'] for t in ALL_SIX_CAT_TASKS]
    angles = np.linspace(0, 2 * np.pi, len(ALL_SIX_CAT_TASKS), endpoint=False).tolist()
    angles += angles[:1]

    radar_methods = [
        ('base_6cat',      'Base GR00T-N1.7 (Offline IL)',     '#64748B', '--', 1.9, 0.06),
        ('extra_sft_6cat', 'Extra-Step SFT (+600 steps)',      '#94A3B8', ':',  1.8, 0.04),
        ('rft_6cat',       'Same-Budget Naive RFT',            '#D97706', '-.', 2.1, 0.08),
        ('ours_r2_full',   'Ours (Manifold Viability Co-Evol)','#059669', '-',  2.6, 0.18),
    ]
    for mkey, mlabel, col, ls, lw, alpha_fill in radar_methods:
        if mkey not in stats:
            continue
        vals = [stats[mkey]['by_task_all'][t] for t in ALL_SIX_CAT_TASKS]
        vals += vals[:1]
        ax_rad.plot(angles, vals, color=col, linestyle=ls, linewidth=lw, marker='o', markersize=4.5, label=mlabel)
        ax_rad.fill(angles, vals, color=col, alpha=alpha_fill)

    ax_rad.set_theta_offset(np.pi / 2)
    ax_rad.set_theta_direction(-1)
    ax_rad.set_xticks(angles[:-1])
    ax_rad.set_xticklabels(cat_labels, fontsize=9.2, fontweight='bold')
    ax_rad.set_ylim(0, 100)
    ax_rad.set_yticks([20, 40, 60, 80])
    ax_rad.set_yticklabels(['20%', '40%', '60%', '80%'], fontsize=7.5, color='#475569')
    ax_rad.set_title('Six-Category Capability Profile\n(240 Blind Official Eval Episodes)', fontsize=11.2, fontweight='bold', pad=16)
    ax_rad.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=8.0, ncol=1)

    # Panel 2: Offline IL vs. Same-Sim-Budget Post-Training (ID / OOD / Overall)
    ax2 = fig.add_subplot(gs[0, 1])
    present_keys = [k for k, _, _ in method_specs if k in stats]
    x = np.arange(len(present_keys))
    w = 0.26
    b_id = ax2.bar(x - w, [stats[k]['sr_id'] for k in present_keys],  width=w, label='Official 20 Scenes (Nominal ID)', color='#3B82F6', edgecolor='white')
    b_od = ax2.bar(x,     [stats[k]['sr_ood'] for k in present_keys], width=w, label='Stance-Perturbed 20 Scenes (OOD)', color='#F59E0B', edgecolor='white')
    b_al = ax2.bar(x + w, [stats[k]['sr_all'] for k in present_keys], width=w, label='Overall (240 Blind Eps)', color='#10B981', edgecolor='white')
    if 'extra_sft_6cat' in present_keys and 'rft_6cat' in present_keys:
        sep_x = present_keys.index('extra_sft_6cat') + 0.5
        ax2.axvline(sep_x, color='#94A3B8', linestyle='--', linewidth=1.2)
        ax2.text(sep_x - 0.08, 95, '0 Sim\n(Offline)', ha='right', va='top', fontsize=7.8, color='#475569', fontweight='bold')
        ax2.text(sep_x + 0.08, 95, 'Same Sim Budget\n(Train Scenes Only)', ha='left', va='top', fontsize=7.8, color='#0F766E', fontweight='bold')
    ax2.set_title('Blind Official Benchmark: Offline IL vs. Fair Post-Training (%)', fontsize=11.2, fontweight='bold', pad=12)
    ax2.set_xticks(x)
    ax2.set_xticklabels([stats[k]['label'] for k in present_keys], fontsize=8.0)
    ax2.set_ylim(0, 103)
    ax2.grid(axis='y', linestyle='--', alpha=0.32)
    ax2.legend(frameon=False, fontsize=8.0, loc='upper left')
    for bars in (b_id, b_od, b_al):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f'{h:.0f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # Panel 3: Per-Category Success Rate (Base VLA vs Same-Budget Naive RFT vs Ours Round-2 Full)
    ax3 = fig.add_subplot(gs[0, 2])
    xc = np.arange(len(ALL_SIX_CAT_TASKS))
    wc = 0.25
    compare3 = [
        ('base_6cat',    'Base VLA (Offline IL)',        '#64748B', -wc),
        ('rft_6cat',     'Naive RFT (Same Sim Budget)',  '#F59E0B', 0.0),
        ('ours_r2_full', 'Ours Round-2 Full (Script-Free)', '#059669', +wc),
    ]
    for mkey, mlabel, col, dx_b in compare3:
        if mkey not in stats:
            continue
        bars = ax3.bar(xc + dx_b, [stats[mkey]['by_task_all'][t] for t in ALL_SIX_CAT_TASKS], width=wc, label=mlabel, color=col, edgecolor='white')
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.1, f'{h:.0f}', ha='center', va='bottom', fontsize=7.3, fontweight='bold')
    ax3.set_title('Per-Category Blind Success Rate (40 Official Eps / Category) (%)', fontsize=11.2, fontweight='bold', pad=12)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cat_labels, fontsize=8.6, fontweight='bold')
    ax3.set_ylim(0, 103)
    ax3.grid(axis='y', linestyle='--', alpha=0.32)
    ax3.legend(frameon=False, fontsize=8.2, loc='upper left')
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)

    fig.suptitle(
        'LocoMan Six-Category Official Blind Evaluation (All 20 Official Scenes Frozen, Disjoint Train-Scene Rollouts, Exact RFT Step Parity)',
        fontsize=12.6,
        fontweight='bold',
        y=1.01,
    )
    out_png = out_dir / 'locoman_6cat_fair_benchmark_summary.png'
    fig.savefig(out_png, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print(f'[SummaryPlot6Cat] Saved {out_png}', flush=True)


def stitch_6cat_grid(video_paths: list[Path], labels: list[str], out_mp4: Path, header_title: str) -> None:
    """Create 1920x1080 2x3 grid video showing unified policy across all 6 LocoMan capability categories."""
    assert len(video_paths) == 6 and len(labels) == 6
    clips = [load_video_frames(p) for p in video_paths]
    T = max(len(c) for c in clips)
    out_frames = []
    for t in range(T):
        canvas = np.full((1080, 1920, 3), 14, dtype=np.uint8)
        cbgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        t_sec = (t * 2) * 0.02
        cv2.putText(cbgr, header_title, (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.86, (245, 250, 255), 2, cv2.LINE_AA)
        cv2.putText(
            cbgr,
            f'Unified 6-Category Co-Evolved Policy + Online Manifold V_phi  |  Official Blind Eval Scenes  |  t = {t_sec:4.1f}s',
            (24, 74),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (180, 210, 235),
            1,
            cv2.LINE_AA,
        )
        for idx in range(6):
            r, c = idx // 3, idx % 3
            fr = clips[idx][min(t, len(clips[idx]) - 1)]
            # Resize 1280x540 dual HUD -> 628x265 + title bar = 628x485? Let's fit 3x2 cells of 628x486 cleanly!
            fr_bgr = cv2.cvtColor(fr, cv2.COLOR_RGB2BGR)
            cell = np.full((486, 628, 3), 22, dtype=np.uint8)
            cv2.rectangle(cell, (0, 0), (628, 38), (72, 138, 42), -1)
            cv2.putText(cell, labels[idx], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
            # Top: 3rd-person + 1st-person side-by-side scaled to 620x262, plus meters/badge strip
            hud_scaled = cv2.resize(fr_bgr, (620, 262), interpolation=cv2.INTER_AREA)
            # Also enlarge 3rd-person view slightly or center nicely in cell:
            front_crop = cv2.resize(fr_bgr[80:540, 0:640], (308, 224), interpolation=cv2.INTER_AREA)
            ego_crop = cv2.resize(fr_bgr[131:489, 640:1280], (304, 170), interpolation=cv2.INTER_AREA)
            meters_crop = cv2.resize(fr_bgr[46:76, 10:634], (410, 24), interpolation=cv2.INTER_AREA)
            badge_crop = cv2.resize(fr_bgr[14:66, 845:1262], (196, 26), interpolation=cv2.INTER_AREA)
            cell[46:70, 8:418] = meters_crop
            cell[45:71, 424:620] = badge_crop
            # Render large crisp 3rd-person left (348x396) + 1st-person top-right (260x180)? Wait: 308x380!
            front_big = cv2.resize(fr_bgr[80:540, 0:640], (336, 386), interpolation=cv2.INTER_AREA)
            ego_big = cv2.resize(fr_bgr[131:489, 640:1280], (272, 154), interpolation=cv2.INTER_AREA)
            cell[82:468, 8:344] = front_big
            cell[140:294, 348:620] = ego_big
            cv2.putText(cell, '3rd-Person Sim', (12, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 205, 220), 1, cv2.LINE_AA)
            cv2.putText(cell, '1st-Person Ego RGB', (352, 316), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 205, 220), 1, cv2.LINE_AA)
            cv2.rectangle(cell, (0, 0), (627, 485), (65, 78, 96), 1)
            y0 = 92 + r * 492
            x0 = 10 + c * 636
            cbgr[y0 : y0 + 486, x0 : x0 + 628] = cell
        out_frames.append(cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), out_frames, fps=25, codec='libx264', quality=8, macro_block_size=8)
    print(f'[Grid6Cat] Saved {out_mp4} ({len(out_frames)} frames, 1920x1080)', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['plot', 'stitch3', 'grid6'], required=True)
    ap.add_argument('--eval-root', default='/wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v3_6cat')
    ap.add_argument('--out-dir', default='/wuji-vefps-D/wuji-il/yijie/locoman_mvp/showcase_v3_6cat')
    ap.add_argument('--vid1', default='')
    ap.add_argument('--vid2', default='')
    ap.add_argument('--vid3', default='')
    ap.add_argument('--h1', default='')
    ap.add_argument('--h2', default='')
    ap.add_argument('--h3', default='')
    ap.add_argument('--c2-color', default='217,119,6')
    ap.add_argument('--grid-vids', default='')
    ap.add_argument('--grid-labels', default='')
    ap.add_argument('--out-mp4', default='')
    ap.add_argument('--task' '-title', default='')
    ap.add_argument('--subtitle', default='')
    args = ap.parse_args()

    if args.mode == 'plot':
        build_6cat_summary_plot(Path(args.eval_root), Path(args.out_dir))
    elif args.mode == 'stitch3':
        c2 = tuple(int(x) for x in args.c2_color.split(','))
        stitch_3col_custom(
            Path(args.vid1), Path(args.vid2), Path(args.vid3),
            args.h1, args.h2, args.h3, c2,
            Path(args.out_mp4), args.task_title, args.subtitle,
        )
    else:
        vids = [Path(x.strip()) for x in args.grid_vids.split(',') if x.strip()]
        lbls = [x.strip() for x in args.grid_labels.split('|') if x.strip()]
        stitch_6cat_grid(vids, lbls, Path(args.out_mp4), args.task_title)


if __name__ == '__main__':
    main()
