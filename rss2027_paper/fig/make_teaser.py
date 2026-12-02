"""Build Figure 1 assets for SelfAim (RSS 2027):
- fig/teaser_piano_direct.jpg, fig/teaser_piano_selfaim.jpg:
    Isaac Sim third-person renders of PianoPress test ep. 1 (direct vs SelfAim),
    tightly cropped around humanoid + gripper + keyboard, with the exact 3D-projected
    target white key (wkey9) tinted in translucent emerald.
- fig/teaser_ep1_geom.pdf:
    True-to-scale top-down geometric diagram of PianoPress ep. 1 (entry stage),
    plotting actual palm and fingertip landings for direct, aim palm, and SelfAim
    against the scaled RoboPianist keys.
"""

import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/workspace/code/locomanipulation-selfwm/outputs/targeted_20261130"
FILMS = os.path.join(OUT, "films_isaac")

OURS = "#0072B2"
PALM = "#56B4E9"
PRIOR = "#D55E00"
GREEN = "#009E73"


def project_box_faces(T_box, half_size, cam_T, W=960, H=540, hfov_deg=60.0):
    """Project the front visible top face (ahead of black keys) and front face of wkey9 into Isaac USD pixels."""
    hx, hy, hz = half_size
    # Front segment ahead of black keys: white key length = 2*hx = 22.5 cm, black keys start 9.0 cm behind front (+hx).
    # Stop highlight cleanly at x_back = hx - 0.088 so it never paints over the raised black keys!
    x_back = hx - 0.088
    top_local = np.array(
        [
            [x_back, -hy, hz, 1.0],
            [hx, -hy, hz, 1.0],
            [hx, hy, hz, 1.0],
            [x_back, hy, hz, 1.0],
        ]
    )
    front_local = np.array(
        [
            [hx, -hy, -hz, 1.0],
            [hx, hy, -hz, 1.0],
            [hx, hy, hz, 1.0],
            [hx, -hy, hz, 1.0],
        ]
    )
    # Also draw subtle side-left face (y=-hy) so depression height drop is visibly crisp!
    side_local = np.array(
        [
            [x_back, -hy, -hz, 1.0],
            [hx, -hy, -hz, 1.0],
            [hx, -hy, hz, 1.0],
            [x_back, -hy, hz, 1.0],
        ]
    )
    T_inv = np.linalg.inv(cam_T)
    fx = (W / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    fy = fx

    def proj(pts_local):
        pts_w = (T_box @ pts_local.T).T
        pts_c = (T_inv @ pts_w.T).T
        z = -pts_c[:, 2]
        u = W / 2.0 + fx * (pts_c[:, 0] / z)
        v = H / 2.0 - fy * (pts_c[:, 1] / z)
        return [(float(x), float(y)) for x, y in zip(u, v)]

    return proj(top_local), proj(front_local), proj(side_local)


def make_piano_renders():
    specs = [
        ("PianoPress_1_A", 125, "teaser_piano_direct.jpg"),
        ("PianoPress_1_RDT", 123, "teaser_piano_selfaim.jpg"),
    ]
    # Tighter crop centered on upper torso, arm, Dex1 gripper, and full piano keyboard (ratio 460 x 380 = 1.21)
    crop_box = (275, 45, 765, 430)  # 490 x 385 (w/h = 1.27) -> big, legible gripper + keys!

    for name, frame_idx, out_name in specs:
        z = np.load(os.path.join(FILMS, "trace", f"{name}.npz"), allow_pickle=True)
        fixtures = json.loads(str(z["fixtures"]))
        wk9 = [x for x in fixtures if x["name"] == "wkey9"][0]
        fnames = list(z["fix_names"])
        k9 = fnames.index("wkey9")
        trace_k = frame_idx * 2
        T_k9 = z["fix_T"][trace_k, k9]
        cam_T = z["cam3_T"]
        top_poly, front_poly, side_poly = project_box_faces(T_k9, wk9["size"], cam_T)

        img_path = os.path.join(FILMS, name, "third", f"{frame_idx:05d}.png")
        img = Image.open(img_path).convert("RGBA")
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        draw.polygon(top_poly, fill=(0, 158, 115, 95), outline=(0, 125, 90, 220))
        draw.polygon(front_poly, fill=(0, 158, 115, 130), outline=(0, 125, 90, 220))
        comp = Image.alpha_composite(img, overlay).convert("RGB")
        cropped = comp.crop(crop_box)
        out_path = os.path.join(HERE, out_name)
        cropped.save(out_path, quality=95)
        print(f"Saved {out_path} ({cropped.size})")


def make_ep1_geom():
    """True-to-scale top-down plot of PianoPress test ep. 1 (entry stage) in key-local (u, f) cm.
    Origin (0, 0) = target press point on wkey9 (tip_top).
    u = along keyboard (rightward from robot's front view: +u is wkey10, -u is wkey8).
    f = outward toward robot (+f = front of keyboard; robot stands at +f).
    """
    # Exact parameters from PianoPress ep. 1 trace & jsonl (verified):
    width = 3.375  # cm (1.5x scaled white key)
    pitch = 3.525  # cm
    key_len = 22.5  # cm (1.5x 15 cm)
    # press point is 4.5 cm behind front edge (along = b_off = 0.03 * 1.5 = 4.5 cm)
    f_front = 4.5
    f_back = f_front - key_len  # -18.0 cm
    # black keys: scale 1.5 -> bw=1.5 cm, bl=13.5 cm, front of black key is 9.0 cm behind white front -> f = 4.5 - 9.0 = -4.5 cm
    bw = 1.5
    bf_front = f_front - 9.0  # -4.5 cm

    # Nominal palm position in (u, f) cm relative to tip_top:
    # press['palm'] - press['tip_top'] = [0, +7.165 cm, +10.16 cm] -> (u=0.0, f=+7.165 cm)
    palm_nom = np.array([0.0, 7.165])

    # Actual entry landings from outputs/targeted_20261130/test_dex1/PianoPress/PianoPress_{A,RD,RDT}.jsonl ep 1:
    # A  : palm_miss (u, f) = (-1.48, -0.11), tip_miss (u, f) = (-2.52, -1.74), att = 16.53 deg
    # RD : palm_miss (u, f) = (-0.14, +0.28), tip_miss (u, f) = (-1.24, -1.29), att = 16.45 deg
    # RDT: palm_miss (u, f) = (+1.74, +1.78), tip_miss (u, f) = (+0.69, +0.18), att = 16.39 deg
    arms = {
        "direct": (palm_nom + np.array([-1.48, -0.11]), np.array([-2.52, -1.74]), PRIOR),
        "aim palm": (palm_nom + np.array([-0.14, +0.28]), np.array([-1.24, -1.29]), PALM),
        "SelfAim": (palm_nom + np.array([+1.74, +1.78]), np.array([+0.69, +0.18]), OURS),
    }

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 6.5,
            "axes.linewidth": 0.5,
        }
    )
    fig, ax = plt.subplots(figsize=(2.25, 1.48))
    ax.set_facecolor("#F8F9FA")

    # Draw 5 white keys: wkey7 (-2) to wkey11 (+2), target = wkey9 (0)
    for k in range(-2, 3):
        uc = k * pitch
        fc = "#C9EFE2" if k == 0 else "white"
        ec = GREEN if k == 0 else "#999999"
        lw = 0.9 if k == 0 else 0.45
        rect = Rectangle((uc - width / 2, -f_front), width, 11.2, facecolor=fc, edgecolor=ec, lw=lw, zorder=1)
        ax.add_patch(rect)

    # Black keys around wkey9
    for kb in (-1.5, -0.5, 1.5):
        ub = kb * pitch
        rect = Rectangle((ub - bw / 2, -bf_front), bw, 2.3, facecolor="#333333", edgecolor="none", zorder=2)
        ax.add_patch(rect)

    # Target point crosshair at (0, 0)
    ax.plot(0, 0, "+", color=GREEN, ms=5.5, mew=1.1, zorder=6)
    ax.text(
        0.0,
        2.05,
        "target\nkey",
        ha="center",
        va="bottom",
        fontsize=5.1,
        color="#007A57",
        fontweight="bold",
        linespacing=0.92,
        zorder=6,
    )

    # Nominal palm target marker
    ax.plot(0, -palm_nom[1], "x", color="#555555", ms=4.2, mew=0.9, zorder=4)
    ax.text(-0.5, -palm_nom[1] - 0.85, "nom. palm", ha="right", va="top", fontsize=4.7, color="#555555")

    # Plot arms: flip y = -f so robot is at bottom, keys at top!
    for name, (p, t, col) in arms.items():
        px, py = p[0], -p[1]
        tx, ty = t[0], -t[1]
        if name == "direct":
            ax.plot([px, tx], [py, ty], "--", color=col, lw=0.95, alpha=0.85, zorder=4)
            ax.plot(px, py, "s", color=col, ms=2.5, alpha=0.85, zorder=5)
            ax.plot(tx, ty, "o", color=col, ms=3.5, mfc="white", mew=1.0, zorder=7)
        elif name == "aim palm":
            ax.plot([px, tx], [py, ty], "-", color=col, lw=1.4, zorder=5)
            ax.plot(px, py, "s", color=col, ms=3.0, zorder=6)
            ax.plot(tx, ty, "o", color=col, ms=3.8, zorder=7)
        else:
            ax.plot([px, tx], [py, ty], "-", color=col, lw=1.8, zorder=6)
            ax.plot(px, py, "s", color=col, ms=3.2, zorder=7)
            ax.plot(tx, ty, "o", color=col, ms=4.2, zorder=8)

    # Clean non-overlapping labels!
    ax.annotate(
        "direct\n(3.1 cm)",
        xy=(-2.52, 1.74),
        xytext=(-8.5, 2.2),
        fontsize=4.9,
        color=PRIOR,
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.05,
        arrowprops=dict(arrowstyle="->", color=PRIOR, lw=0.55),
    )
    ax.annotate(
        "aim palm\npalm 0.4 cm\ntip 1.8 cm",
        xy=(-1.24, 1.29),
        xytext=(-8.5, -3.5),
        fontsize=4.8,
        color="#1877A0",
        ha="left",
        va="center",
        linespacing=1.08,
        arrowprops=dict(arrowstyle="->", color=PALM, lw=0.65),
    )
    ax.annotate(
        "SelfAim\npalm shifted\ntip 0.7 cm",
        xy=(0.69, -0.18),
        xytext=(2.5, -3.2),
        fontsize=4.9,
        color=OURS,
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.08,
        arrowprops=dict(arrowstyle="->", color=OURS, lw=0.75),
    )

    ax.text(
        0.4,
        -11.3,
        "16.5° wrist tilt × 14.3 cm lever",
        ha="center",
        va="bottom",
        fontsize=5.0,
        color="#444444",
        style="italic",
    )

    ax.set_xlim(-8.8, 9.2)
    ax.set_ylim(-11.7, 6.7)
    ax.set_aspect("equal")
    ax.set_xticks([-3.5, 0, 3.5])
    ax.set_xticklabels(["-3.5", "0", "+3.5"], fontsize=5.1)
    ax.set_yticks([])
    ax.set_xlabel("across keys (cm), true scale", fontsize=5.3, labelpad=1.2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(pad=0.15)
    out_pdf = os.path.join(HERE, "teaser_ep1_geom.pdf")
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    make_piano_renders()
    make_ep1_geom()
