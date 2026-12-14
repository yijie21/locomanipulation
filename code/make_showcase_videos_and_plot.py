"""Build 1920x1080 Full-HD 3-Column Before-vs-After Showcase MP4s & 4-Ablation Summary Plot for LocoMan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np


def load_video_frames(mp4_path: Path) -> list[np.ndarray]:
    reader = imageio.get_reader(str(mp4_path))
    frames = [np.asarray(f) for f in reader]
    reader.close()
    return frames


def dual_hud_to_column(
    frame_1280x540: np.ndarray,
    col_header: str,
    header_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Convert 1280x540 dual_hud RGB frame into a crisp 632x976 vertical column (Header + Meters + 3rd-Person + 1st-Person)."""
    if frame_1280x540.shape[0] != 540 or frame_1280x540.shape[1] != 1280:
        frame_1280x540 = cv2.resize(frame_1280x540, (1280, 540), interpolation=cv2.INTER_AREA)
    col = np.full((976, 632, 3), 20, dtype=np.uint8)
    bgr = cv2.cvtColor(frame_1280x540, cv2.COLOR_RGB2BGR)
    col_bgr = cv2.cvtColor(col, cv2.COLOR_RGB2BGR)

    # Top colored accent banner (632 x 46)
    hbgr = (header_rgb[2], header_rgb[1], header_rgb[0])
    cv2.rectangle(col_bgr, (0, 0), (632, 46), hbgr, -1)
    cv2.putText(col_bgr, col_header, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2, cv2.LINE_AA)

    # Extract status badge [14:66, 850:1262] (412x52) -> resize to (210x34) at top-right below header,
    # and V_phi meters [46:76, 12:640] (628x30)
    meters_crop = bgr[46:76, 10:634]
    col_bgr[54:84, 4:628] = cv2.resize(meters_crop, (624, 30), interpolation=cv2.INTER_AREA)

    badge_crop = bgr[14:66, 850:1262]
    col_bgr[88:124, 196:436] = cv2.resize(badge_crop, (240, 36), interpolation=cv2.INTER_AREA)

    # Extract time text crop [6:42, 14:840] or overlay clean border
    # 3rd-person view: bgr[80:540, 0:640] -> 640x460 -> resize to 624x448
    front_crop = bgr[80:540, 0:640]
    col_bgr[132:580, 4:628] = cv2.resize(front_crop, (624, 448), interpolation=cv2.INTER_AREA)

    # 1st-person view: bgr[131:489, 640:1280] -> 640x358 -> resize to 624x350
    ego_crop = bgr[131:489, 640:1280]
    col_bgr[590:940, 4:628] = cv2.resize(ego_crop, (624, 350), interpolation=cv2.INTER_AREA)
    cv2.putText(col_bgr, "1st-Person Ego Camera (head_camera_left)", (14, 964), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (195, 210, 225), 1, cv2.LINE_AA)

    # Subtle border around column
    cv2.rectangle(col_bgr, (0, 0), (631, 975), (65, 75, 92), 1)
    return cv2.cvtColor(col_bgr, cv2.COLOR_BGR2RGB)


def stitch_3col_video(
    vid_before: Path,
    vid_dir2: Path,
    vid_after: Path,
    out_mp4: Path,
    task_title: str,
    subtitle: str,
) -> None:
    f1 = load_video_frames(vid_before)
    f2 = load_video_frames(vid_dir2)
    f3 = load_video_frames(vid_after)
    T = max(len(f1), len(f2), len(f3))

    out_frames = []
    for t in range(T):
        c1 = dual_hud_to_column(f1[min(t, len(f1) - 1)], "1. Before: Base VLA (GR00T-N1.7)", (175, 58, 58))
        c2 = dual_hud_to_column(f2[min(t, len(f2) - 1)], "2. +Online 50Hz V_phi Shield (Zero Rewind)", (48, 112, 185))
        c3 = dual_hud_to_column(f3[min(t, len(f3) - 1)], "3. After: Co-Evolved VLA + Online V_phi", (42, 148, 92))

        canvas = np.full((1080, 1920, 3), 13, dtype=np.uint8)
        cbgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        t_sec = (t * 2) * 0.02  # 25 fps -> 0.04s per frame
        cv2.putText(cbgr, task_title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.92, (245, 250, 255), 2, cv2.LINE_AA)
        cv2.putText(cbgr, f"{subtitle}   |   Sim Time: {t_sec:4.1f} s (Zero Simulator Rewind at Test Time)", (22, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (185, 205, 230), 1, cv2.LINE_AA)

        canvas = cv2.cvtColor(cbgr, cv2.COLOR_BGR2RGB)
        # 3 columns of width 632 with 6px margins: 6 + 632 + 6 + 632 + 6 + 632 + 6 = 1920!
        canvas[96:1072, 6:638] = c1
        canvas[96:1072, 644:1276] = c2
        canvas[96:1072, 1282:1914] = c3
        out_frames.append(canvas)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_mp4), out_frames, fps=25, codec="libx264", quality=8, macro_block_size=8)
    print(f"[Stitch3Col] Saved {out_mp4} ({len(out_frames)} frames @ 25fps, 1920x1080)", flush=True)


def make_ablation_plot(eval_dirs: dict[str, Path], out_png: Path) -> dict[str, dict[str, float]]:
    """Generate clean 2-panel academic bar chart (Task Success Rate & Bipedal Fall Rate across 4 ablations)."""
    methods = list(eval_dirs.keys())
    summary: dict[str, dict[str, float]] = {}

    for m_label, d_path in eval_dirs.items():
        rows = json.loads((d_path / "metrics.json").read_text())
        nom = [r for r in rows if r["suite"] == "nominal"]
        pert = [r for r in rows if r["suite"] == "perturbed"]
        bc6 = [r for r in rows if r["task_id"] == "Bimanual-Coordination/task6"]
        wbc2 = [r for r in rows if r["task_id"] == "Whole-Body-Coordination/task2"]
        summary[m_label] = {
            "sr_all": 100.0 * sum(r["success"] for r in rows) / max(1, len(rows)),
            "fall_all": 100.0 * sum(r["outcome"] == "fall_down" for r in rows) / max(1, len(rows)),
            "sr_nom": 100.0 * sum(r["success"] for r in nom) / max(1, len(nom)),
            "sr_pert": 100.0 * sum(r["success"] for r in pert) / max(1, len(pert)),
            "fall_nom": 100.0 * sum(r["outcome"] == "fall_down" for r in nom) / max(1, len(nom)),
            "fall_pert": 100.0 * sum(r["outcome"] == "fall_down" for r in pert) / max(1, len(pert)),
            "sr_bc6": 100.0 * sum(r["success"] for r in bc6) / max(1, len(bc6)),
            "fall_bc6": 100.0 * sum(r["outcome"] == "fall_down" for r in bc6) / max(1, len(bc6)),
            "sr_wbc2": 100.0 * sum(r["success"] for r in wbc2) / max(1, len(wbc2)),
            "fall_wbc2": 100.0 * sum(r["outcome"] == "fall_down" for r in wbc2) / max(1, len(wbc2)),
        }

    plt.rcParams.update({"font.sans-serif": "DejaVu Sans", "axes.edgecolor": "#CCCCCC"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=180)
    colors = ["#8C96A5", "#4A86C5", "#E08B44", "#2E9B68"]
    short_names = ["Base VLA\n(Before)", "Base VLA +\nOnline V_phi", "Post-Trained\nVLA Only", "Post-Trained VLA\n+ Online V_phi"]

    # Panel 1: Overall Held-Out Success Rate (Nominal vs Perturbed vs Combined)
    x = np.arange(len(methods))
    w = 0.26
    ax = axes[0]
    b1 = ax.bar(x - w, [summary[m]["sr_nom"] for m in methods], width=w, label="Nominal (ID)", color="#5B8FF9", edgecolor="white")
    b2 = ax.bar(x, [summary[m]["sr_pert"] for m in methods], width=w, label="Stance-Perturbed (OOD)", color="#F6BD16", edgecolor="white")
    b3 = ax.bar(x + w, [summary[m]["sr_all"] for m in methods], width=w, label="Overall (40 eps)", color="#2E9B68", edgecolor="white")
    ax.set_title("Held-Out Task Success Rate (%) ↑", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    # Panel 2: Per-Task Success Rate (Floor Box Lift vs Workbench Hourglass-to-Drawer)
    ax = axes[1]
    b1 = ax.bar(x - 0.17, [summary[m]["sr_bc6"] for m in methods], width=0.32, label="Floor Box -> Table (bc_task6)", color="#4A86C5", edgecolor="white")
    b2 = ax.bar(x + 0.17, [summary[m]["sr_wbc2"] for m in methods], width=0.32, label="Hourglass -> Drawer (wbc_task2)", color="#2E9B68", edgecolor="white")
    ax.set_title("Per-Task Held-Out Success Rate (%) ↑", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    # Panel 3: Bipedal Fall Rate (%) Down
    ax = axes[2]
    b1 = ax.bar(x, [summary[m]["fall_all"] for m in methods], width=0.46, color=colors, edgecolor="white")
    ax.set_title("Held-Out Bipedal Fall Rate (%) ↓", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9)
    max_fall = max(25.0, max(summary[m]["fall_all"] for m in methods) * 1.25)
    ax.set_ylim(0, max_fall)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("LocoMan Held-Out Evaluation (Scenes 10-19, Zero Test-Time Rewind): Whole-Body Viability Co-Evolution", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=180)
    plt.close(fig)
    print(f"[AblationPlot] Saved {out_png}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["plot", "stitch"], required=True)
    ap.add_argument("--base-dir", default="")
    ap.add_argument("--dir2-dir", default="")
    ap.add_argument("--dir1-dir", default="")
    ap.add_argument("--full-dir", default="")
    ap.add_argument("--out-png", default="")
    ap.add_argument("--vid-before", default="")
    ap.add_argument("--vid-dir2", default="")
    ap.add_argument("--vid-after", default="")
    ap.add_argument("--out-mp4", default="")
    ap.add_argument("--task" "-title", default="")
    ap.add_argument("--subtitle", default="")
    args = ap.parse_args()

    if args.mode == "plot":
        edirs = {
            "Base VLA": Path(args.base_dir),
            "Base VLA + V_phi": Path(args.dir2_dir),
            "Post-Trained VLA": Path(args.dir1_dir),
            "Post-Trained + V_phi": Path(args.full_dir),
        }
        s = make_ablation_plot(edirs, Path(args.out_png))
        print(json.dumps(s, indent=2), flush=True)
    else:
        stitch_3col_video(
            Path(args.vid_before),
            Path(args.vid_dir2),
            Path(args.vid_after),
            Path(args.out_mp4),
            args.task_title,
            args.subtitle,
        )


if __name__ == "__main__":
    main()
