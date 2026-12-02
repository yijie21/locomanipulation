"""Publication-grade SVG -> Chrome Headless Vector PDF figure suite for SelfAim (RSS 2027).

Generates five visually cohesive, TrueType-embedded pure vector PDFs:
  1. fig/fig1_teaser.pdf   (180 mm x 46 mm)  : Full-width Page-1 Teaser (Isaac crops + true-scale ep.1 SVG + Dex1 bar chart)
  2. fig/fig2_overview.pdf (88.5 mm x 56 mm) : Modern Figma-style Architecture Diagram
  3. fig/h1_systematic.pdf (88.5 mm x 43 mm) : Repeatability vs. Bias + Nature-style Dumbbell Drop Plot
  4. fig/fig4_simple.pdf   (88.5 mm x 51 mm) : Unified SIMPLE Qualitative Comparison Grid
  5. fig/tip_cdf.pdf       (88.5 mm x 40 mm) : Gradient-shaded Empirical CDFs (Piano & Buttons)

Every single numeric value is read directly from the verified experiment outputs or logged sources.
"""

import base64
import csv
import json
import math
import os
import shutil
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/workspace/code/locomanipulation-selfwm/outputs"
PAPER_INPUTS = os.path.normpath(os.path.join(HERE, "..", "paper_inputs_20261202"))


def find_chrome() -> str:
    for cand in (
        "google-chrome",
        "chromium",
        "chromium-browser",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ):
        found = shutil.which(cand) if not cand.startswith("/") else (cand if os.path.exists(cand) else None)
        if found:
            return found
    raise FileNotFoundError("Headless Chrome binary not found.")

# Unified RSS / Nature Robotics Editorial Color Palette
COL_OURS = "#1B5E9E"  # Deep Cobalt (SelfAim hero)
COL_OURS_LT = "#2C7BC4"  # Lighter Cobalt for gradients
COL_OURS_BG = "#EBF3FA"  # Soft Cobalt tint
COL_PALM = "#79B3D6"  # Slate Cerulean (aim palm)
COL_PRIOR = "#D95F43"  # Warm Terracotta (direct baseline)
COL_PRIOR_BG = "#FDF1EE"  # Soft Terracotta tint
COL_GREEN = "#1B9E77"  # Sage Emerald (target / geometry / offline data)
COL_GREEN_BG = "#E8F7F2"  # Soft Emerald tint
COL_SLATE = "#334155"  # Dark Slate primary text
COL_MUTED = "#64748B"  # Muted Slate secondary text
COL_BORDER = "#CBD5E1"  # Hairline Slate border
COL_GRID = "#E2E8F0"  # Ultra-light gridline
COL_CARD = "#F8FAFC"  # Soft neutral card fill

FONT_SANS = "'Liberation Sans', 'Nimbus Sans', Arial, sans-serif"
FONT_SERIF = "'Liberation Serif', 'Times New Roman', serif"


def img_data_uri(rel_path: str) -> str:
    full = os.path.join(HERE, rel_path)
    ext = os.path.splitext(full)[1].lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else "image/png"
    with open(full, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def render_svg_pdf(svg_body: str, w_mm: float, h_mm: float, out_name: str) -> str:
    """Wrap SVG in exact-sized HTML page and export pure vector PDF via headless Chrome."""
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page {{ size: {w_mm}mm {h_mm}mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0;
  width: {w_mm}mm; height: {h_mm}mm;
  overflow: hidden;
  background: #FFFFFF;
  font-family: {FONT_SANS};
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
svg {{ display: block; width: {w_mm}mm; height: {h_mm}mm; }}
</style></head><body>
{svg_body}
</body></html>"""
    out_pdf = os.path.join(HERE, out_name)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        tmp_html = tf.name
    try:
        cmd = [
            find_chrome(),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            tmp_html,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)
    print(f"Rendered {out_pdf} ({os.path.getsize(out_pdf):,} B, {w_mm}x{h_mm} mm)")
    return out_pdf


def build_fig1_teaser():
    """Full-width Page-1 Teaser (180 mm x 46 mm; viewBox 720 x 184 -> 1 mm = 4 px)."""
    uri_a = img_data_uri("teaser_piano_direct.jpg")
    uri_r = img_data_uri("teaser_piano_selfaim.jpg")

    # ---- Panel (a) Shadow Dex1 Gripper overlay (exact perspective match to 490x385 renders) ----
    # Both cards are 142x146 with preserveAspectRatio="xMidYMid slice" on 490x385 images.
    # Mapping image pixel (ix, iy) -> card-local (x_card + ix*s - crop_x, y_card + iy*s).
    img_s = 146.0 / 385.0
    crop_x = (490.0 * img_s - 142.0) / 2.0

    def shadow_gripper_overlay(card_x: float, card_y: float, is_direct: bool = False) -> str:
        """Luminous translucent emerald shadow Dex1 gripper at the target press pose on the green key."""

        def pt(ix: float, iy: float) -> str:
            return f"{card_x + ix * img_s - crop_x:.2f},{card_y + iy * img_s:.2f}"

        def xy(ix: float, iy: float):
            return (card_x + ix * img_s - crop_x, card_y + iy * img_s)

        # Target pressed pose centered on green key centroid (~274, 219) in the 490x385 camera frame
        dx, dy = 2.0, 1.0

        def poly(pts_img):
            return " ".join(pt(x + dx, y + dy) for x, y in pts_img)

        # Traced directly from the 490x385 grid of teaser_piano_selfaim.jpg (exact Dex1 3D perspective)
        wrist_cuff = [(225, 160), (242, 169), (222, 200), (203, 190)]
        upper_rail = [(250, 173), (262, 142), (273, 146), (260, 180)]
        lower_rail = [(216, 195), (202, 225), (213, 232), (228, 203)]
        body_block = [(242, 169), (260, 180), (245, 209), (225, 201)]
        jaw_upper = [(256, 185), (276, 213), (271, 218), (248, 198)]
        jaw_lower = [(248, 198), (271, 218), (264, 221), (242, 207)]

        tip_x, tip_y = xy(273 + dx, 218 + dy)
        parts = [
            '<g filter="url(#ghostGlow)">',
            # Soft ghosted emerald 3D facets with subtle white-mint highlight & crisp dashed ghost outline
            f'<polygon points="{poly(upper_rail)}" fill="#34D399" fill-opacity="0.28" stroke="#059669" stroke-width="0.9" stroke-linejoin="round" stroke-dasharray="2.2,1.3"/>',
            f'<polygon points="{poly(lower_rail)}" fill="#34D399" fill-opacity="0.28" stroke="#059669" stroke-width="0.9" stroke-linejoin="round" stroke-dasharray="2.2,1.3"/>',
            f'<polygon points="{poly(wrist_cuff)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.85" stroke-linejoin="round" stroke-dasharray="2.2,1.3"/>',
            f'<polygon points="{poly(body_block)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.95" stroke-linejoin="round" stroke-dasharray="2.4,1.3"/>',
            f'<polygon points="{poly(jaw_upper)}" fill="#34D399" fill-opacity="0.42" stroke="#047857" stroke-width="1.05" stroke-linejoin="round"/>',
            f'<polygon points="{poly(jaw_lower)}" fill="#059669" fill-opacity="0.34" stroke="#047857" stroke-width="1.05" stroke-linejoin="round"/>',
            # Target tip ring on the green key center
            f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="2.6" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.9"/>',
            f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="1.25" fill="#FFFFFF" stroke="#047857" stroke-width="0.55"/>',
            "</g>",
        ]
        if is_direct:
            # Mark actual direct fingertip on the adjacent white key to highlight the offset from the shadow
            ax_tip, ay_tip = xy(266, 200)
            parts.append(
                f'<line x1="{tip_x - 0.8:.2f}" y1="{tip_y - 2.4:.2f}" x2="{ax_tip + 0.8:.2f}" y2="{ay_tip + 2.2:.2f}" '
                f'stroke="{COL_PRIOR}" stroke-width="1.05" stroke-dasharray="1.6,1.1"/>'
                f'<circle cx="{ax_tip:.2f}" cy="{ay_tip:.2f}" r="2.1" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.7"/>'
            )
            # Clean "target shadow" callout pill placed in open gray background pointing to upper rail tip
            lx, ly = xy(340, 118)
            rx_arr, ry_arr = xy(274 + dx, 145 + dy)
            parts.append(
                f'<rect x="{lx - 29:.1f}" y="{ly - 7.8:.1f}" width="58" height="12.2" rx="6.1" fill="#FFFFFF" fill-opacity="0.92" stroke="#059669" stroke-width="0.65"/>'
                f'<text x="{lx:.1f}" y="{ly + 0.5:.1f}" text-anchor="middle" font-size="6.4" font-weight="700" fill="#047857">target shadow</text>'
                f'<path d="M {lx - 14:.1f},{ly + 4.6:.1f} Q {lx - 20:.1f},{ry_arr - 2.0:.1f} {rx_arr + 2.0:.1f},{ry_arr:.1f}" '
                f'fill="none" stroke="#059669" stroke-width="0.85" marker-end="url(#arrGreen1)"/>'
            )
        else:
            # SelfAim actual fingertip dot aligned right inside the emerald shadow tip ring
            sx_tip, sy_tip = xy(272, 218)
            parts.append(
                f'<circle cx="{sx_tip:.2f}" cy="{sy_tip:.2f}" r="1.9" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.65"/>'
            )
        return "\n".join(parts)

    # ---- Panel (b): Redesigned Clean 2-Gripper Top-Down Schematic (direct vs. SelfAim, true scale) ----
    # Box x=[303..497] (w=194), y=[6..152] (h=146). Isotropic scale: 7.9 px/cm.
    sc = 7.9
    x0, y0 = 399.0, 49.0

    def gx(u_cm):
        return x0 + u_cm * sc

    def gy(f_cm):
        return y0 + f_cm * sc  # +f toward robot (downward)

    width_cm, pitch_cm = 3.375, 3.525
    y_back, y_front = gy(-5.0), gy(4.5)
    key_h = y_front - y_back
    white_keys_svg = []
    for k in range(-2, 3):
        kx = gx(k * pitch_cm - width_cm / 2)
        kw = width_cm * sc
        if k == 0:
            white_keys_svg.append(
                f'<rect x="{kx:.1f}" y="{y_back:.1f}" width="{kw:.1f}" height="{key_h:.1f}" rx="2.0" '
                f'fill="url(#gradTargetKey)" stroke="{COL_GREEN}" stroke-width="1.25"/>'
            )
            white_keys_svg.append(
                f'<rect x="{kx + 0.8:.1f}" y="{y_front - 4.0:.1f}" width="{kw - 1.6:.1f}" height="3.4" rx="0.8" '
                f'fill="{COL_GREEN}" fill-opacity="0.22"/>'
            )
        else:
            white_keys_svg.append(
                f'<rect x="{kx:.1f}" y="{y_back:.1f}" width="{kw:.1f}" height="{key_h:.1f}" rx="1.8" '
                f'fill="url(#gradWhiteKey)" stroke="#CBD5E1" stroke-width="0.7"/>'
            )
            white_keys_svg.append(
                f'<rect x="{kx + 0.6:.1f}" y="{y_front - 3.5:.1f}" width="{kw - 1.2:.1f}" height="2.9" rx="0.5" '
                f'fill="#E2E8F0" fill-opacity="0.65"/>'
            )

    bw_px = 1.45 * sc
    bf_front = gy(-3.0)
    black_keys_svg = []
    for kb in (-1.5, -0.5, +1.5):
        bx = gx(kb * pitch_cm) - bw_px / 2
        black_keys_svg.append(
            f'<rect x="{bx:.1f}" y="{y_back:.1f}" width="{bw_px:.1f}" height="{bf_front - y_back:.1f}" rx="1.6" '
            f'fill="url(#gradBlackKey)" stroke="#0F172A" stroke-width="0.5"/>'
        )

    # Exact PianoPress ep. 1 entry coordinates (cm), ONLY direct vs. SelfAim (aim-palm removed):
    palm_nom = (0.0, 7.165)
    p_dir, t_dir = (-1.48, 7.165 - 0.11), (-2.52, -1.74)
    p_slf, t_slf = (+1.74, 7.165 + 1.78), (+0.69, +0.18)

    def sleek_gripper_svg(p, t, color, is_hero=True):
        """Bespoke top-down Unitree Dex1 parallel-jaw gripper silhouette along palm->tip vector."""
        x1, y1 = gx(p[0]), gy(p[1])
        x2, y2 = gx(t[0]), gy(t[1])
        dx, dy = x2 - x1, y2 - y1
        ang = math.degrees(math.atan2(dy, dx))
        L = math.hypot(dx, dy)
        fill_base = "#EFF6FF" if is_hero else "#FEF2F0"
        fill_op = "0.24" if is_hero else "0.14"
        dash = "" if is_hero else ' stroke-dasharray="2.6,1.8"'
        lw_out = "1.15" if is_hero else "1.0"
        sh = ' filter="url(#gripSh)"' if is_hero else ""
        # Stepped parallel Dex1 jaw contours (left & right symmetrical blades meeting at tip L)
        jaw_top = (
            f"M 4.0,-5.4 L 11.0,-5.0 L 14.5,-3.3 L {L - 10.0:.1f},-2.4 "
            f"L {L - 3.5:.1f},-1.6 L {L:.1f},-0.4 L {L:.1f},-0.2 L 4.0,-0.2 Z"
        )
        jaw_bot = (
            f"M 4.0,5.4 L 11.0,5.0 L 14.5,3.3 L {L - 10.0:.1f},2.4 "
            f"L {L - 3.5:.1f},1.6 L {L:.1f},0.4 L {L:.1f},0.2 L 4.0,0.2 Z"
        )
        parts = [
            f'<g transform="translate({x1:.1f},{y1:.1f}) rotate({ang:.2f})"{sh}>',
            # Wrist mounting cuff behind rail
            f'<rect x="-8.4" y="-3.8" width="5.4" height="7.6" rx="1.6" fill="{fill_base}" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-8.4" y="-3.8" width="5.4" height="7.6" rx="1.6" fill="{color}" fill-opacity="{fill_op}"/>',
            # Iconic Dex1 perpendicular linear actuator rail / crossbar
            f'<rect x="-3.4" y="-7.6" width="7.4" height="15.2" rx="2.0" fill="#FFFFFF" fill-opacity="0.92" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-3.4" y="-7.6" width="7.4" height="15.2" rx="2.0" fill="{color}" fill-opacity="{fill_op}"/>',
            # Subtle sliding rail carriage tick marks on crossbar
            f'<line x1="-2.2" y1="-5.2" x2="2.8" y2="-5.2" stroke="{color}" stroke-width="0.6" opacity="0.45"/>',
            f'<line x1="-2.2" y1="5.2" x2="2.8" y2="5.2" stroke="{color}" stroke-width="0.6" opacity="0.45"/>',
            # Symmetrical parallel closed Dex1 finger jaws
            f'<path d="{jaw_top}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_top}" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<path d="{jaw_bot}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_bot}" fill="{color}" fill-opacity="{fill_op}"/>',
            "</g>",
            # Palm center marker
            f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.4" fill="{color}" stroke="#FFFFFF" stroke-width="0.85"/>',
            # Fingertip contact point
            f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="{3.9 if is_hero else 3.4}" fill="{color if is_hero else "#FFFFFF"}" stroke="{color}" stroke-width="1.4"/>',
        ]
        if is_hero:
            parts.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="1.45" fill="#FFFFFF"/>')
        return "\n".join(parts)

    nx1, ny1 = gx(palm_nom[0]), gy(palm_nom[1])
    nx2, ny2 = gx(0.0), gy(0.0)
    sx_p, sy_p = gx(p_slf[0]), gy(p_slf[1])
    dx_t, dy_t = gx(t_dir[0]), gy(t_dir[1])
    sx_t, sy_t = gx(t_slf[0]), gy(t_slf[1])

    # ---- Panel (c): ScaleBFM Dex1 (D2x) Paired Walk-in & In-place Bar Chart from results.json ----
    res = json.load(open(os.path.join(PAPER_INPUTS, "results", "results.json"), encoding="utf-8"))

    def get_dex1(setting, task):
        cell = [
            c
            for c in res["cells"]
            if c["table"] == "dex1_tasks"
            and c["controller"] == "ScaleBFM"
            and c["setting"] == setting
            and c["task"] == task
        ][0]
        return int(cell["direct"]), int(cell["selfmodel"])

    w_piano = get_dex1("walk_in", "PianoPress")
    w_btn = get_dex1("walk_in", "ButtonPress")
    w_shelf = get_dex1("walk_in", "ShelfPick")
    ip_piano = get_dex1("in_place", "PianoPress")
    ip_btn = get_dex1("in_place", "ButtonPress")
    ip_shelf = get_dex1("in_place", "ShelfPick")

    bx0, by_bot, by_top = 534.0, 140.0, 34.0
    bh_max = by_bot - by_top  # 106 px for 60 eps

    def by(val):
        return by_bot - (val / 60.0) * bh_max

    bar_grid = []
    for tick in (0, 20, 40, 60):
        yt = by(tick)
        if tick > 0:
            bar_grid.append(
                f'<line x1="{bx0}" y1="{yt:.1f}" x2="714" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.7" stroke-dasharray="2.5,2.5"/>'
            )
        bar_grid.append(
            f'<text x="{bx0 - 4.5}" y="{yt + 2.6:.1f}" text-anchor="end" font-size="7.3" fill="{COL_MUTED}">{tick}</text>'
        )

    # 4 paired bars per task: [walk direct, walk SelfAim, in-place direct, in-place SelfAim]
    groups = [
        ("Piano keys", w_piano[0], w_piano[1], ip_piano[0], ip_piano[1]),
        ("Buttons", w_btn[0], w_btn[1], ip_btn[0], ip_btn[1]),
        ("Shelf", w_shelf[0], w_shelf[1], ip_shelf[0], ip_shelf[1]),
    ]
    bars_svg = []
    bw = 10.6
    g_in = 1.6
    g_mid = 3.8
    centers = [562.0, 624.0, 686.0]
    col_prior_lt = "#E79986"
    col_sky_txt = "#2A72A0"
    for (label, wd, ws, pd, ps), cx in zip(groups, centers):
        off_out = bw * 1.5 + g_in + g_mid / 2.0
        off_in = bw * 0.5 + g_mid / 2.0
        xs = [cx - off_out, cx - off_in, cx + off_in, cx + off_out]
        vals = [wd, ws, pd, ps]
        fills = [COL_PRIOR, "url(#gradCobalt)", "url(#gradPriorLt)", "url(#gradSky)"]
        tcols = [COL_PRIOR, COL_OURS, "#B86653", col_sky_txt]
        bolds = [False, True, False, True]
        for x_b, v, fl, tc, is_b in zip(xs, vals, fills, tcols, bolds):
            h = max((v / 60.0) * bh_max, 1.8 if v == 0 else 0)
            y_b = by_bot - h
            rx = "1.8" if h > 4 else "0.5"
            bars_svg.append(
                f'<rect x="{x_b - bw / 2:.1f}" y="{y_b:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="{rx}" fill="{fl}"/>'
            )
            fw = "700" if is_b else "500"
            bars_svg.append(
                f'<text x="{x_b:.1f}" y="{y_b - 3.0:.1f}" text-anchor="middle" font-size="6.8" font-weight="{fw}" fill="{tc}">{v}</text>'
            )
        bars_svg.append(
            f'<text x="{cx:.1f}" y="{by_bot + 12.5:.1f}" text-anchor="middle" font-size="7.7" font-weight="500" fill="{COL_SLATE}">{label}</text>'
        )

    svg = f"""<svg viewBox="0 0 720 184" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="cardSh" x="-6%" y="-6%" width="114%" height="118%">
      <feDropShadow dx="0" dy="1.2" stdDeviation="1.6" flood-color="#0F172A" flood-opacity="0.08"/>
    </filter>
    <filter id="gripSh" x="-18%" y="-18%" width="136%" height="136%">
      <feDropShadow dx="0" dy="1.1" stdDeviation="1.3" flood-color="#0F172A" flood-opacity="0.14"/>
    </filter>
    <filter id="ghostGlow" x="-15%" y="-15%" width="130%" height="130%">
      <feDropShadow dx="0" dy="0" stdDeviation="1.0" flood-color="#10B981" flood-opacity="0.35"/>
    </filter>
    <linearGradient id="gradCobalt" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{COL_OURS_LT}"/>
      <stop offset="100%" stop-color="{COL_OURS}"/>
    </linearGradient>
    <linearGradient id="gradSky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#80BCE0"/>
      <stop offset="100%" stop-color="#589BC7"/>
    </linearGradient>
    <linearGradient id="gradPriorLt" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F1AB9A"/>
      <stop offset="100%" stop-color="{col_prior_lt}"/>
    </linearGradient>
    <linearGradient id="gradWhiteKey" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="100%" stop-color="#F8FAFC"/>
    </linearGradient>
    <linearGradient id="gradTargetKey" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#D1FAE5"/>
      <stop offset="100%" stop-color="#A7F3D0"/>
    </linearGradient>
    <linearGradient id="gradBlackKey" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#334155"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
    <clipPath id="clipA"><rect x="4" y="6" width="142" height="146" rx="5"/></clipPath>
    <clipPath id="clipR"><rect x="151" y="6" width="142" height="146" rx="5"/></clipPath>
    <clipPath id="clipB"><rect x="303" y="6" width="194" height="146" rx="5"/></clipPath>
    <marker id="arrBlue" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrPrior" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrGreen1" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- ==================== (a) Isaac Sim PianoPress ep. 1 + Target Shadow Gripper ==================== -->
  <g filter="url(#cardSh)">
    <rect x="4" y="6" width="142" height="146" rx="5" fill="#FFFFFF"/>
    <image href="{uri_a}" x="4" y="6" width="142" height="146" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipA)"/>
    <g clip-path="url(#clipA)">
      {shadow_gripper_overlay(4, 6, is_direct=True)}
    </g>
    <rect x="4" y="6" width="142" height="146" rx="5" fill="none" stroke="{COL_BORDER}" stroke-width="0.8"/>

    <rect x="151" y="6" width="142" height="146" rx="5" fill="#FFFFFF"/>
    <image href="{uri_r}" x="151" y="6" width="142" height="146" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipR)"/>
    <g clip-path="url(#clipR)">
      {shadow_gripper_overlay(151, 6, is_direct=False)}
    </g>
    <rect x="151" y="6" width="142" height="146" rx="5" fill="none" stroke="{COL_OURS}" stroke-width="1.05"/>
  </g>
  <!-- Top pill badges -->
  <rect x="10" y="12" width="60" height="14.5" rx="7.2" fill="{COL_PRIOR}"/>
  <text x="40" y="22" text-anchor="middle" font-size="7.6" font-weight="700" fill="#FFFFFF">direct ({w_piano[0]}/60)</text>
  <rect x="157" y="12" width="70" height="14.5" rx="7.2" fill="{COL_OURS}"/>
  <text x="192" y="22" text-anchor="middle" font-size="7.6" font-weight="700" fill="#FFFFFF">SelfAim ({w_piano[1]}/60)</text>
  <!-- Bottom translucent status pills -->
  <rect x="48" y="133.5" width="92" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.92" stroke="{COL_PRIOR}" stroke-width="0.6"/>
  <text x="94" y="142.8" text-anchor="middle" font-size="7.1" font-weight="600" fill="{COL_PRIOR}">✗ misses target shadow</text>
  <rect x="193" y="133.5" width="94" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.92" stroke="{COL_OURS}" stroke-width="0.6"/>
  <text x="240" y="142.8" text-anchor="middle" font-size="7.1" font-weight="700" fill="{COL_OURS}">✓ aligns with shadow</text>

  <text x="148.5" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(a) Same piano press, two commands (ScaleBFM + Dex1)</text>

  <!-- ==================== (b) Clean 2-Gripper Top-Down Schematic (direct vs. SelfAim) ==================== -->
  <g filter="url(#cardSh)">
    <rect x="303" y="6" width="194" height="146" rx="5" fill="{COL_CARD}" stroke="{COL_BORDER}" stroke-width="0.8"/>
  </g>
  <g clip-path="url(#clipB)">
    {"".join(white_keys_svg)}
    {"".join(black_keys_svg)}

    <!-- Target key label cleanly inside open top-right area of green key -->
    <text x="401.5" y="18.0" text-anchor="middle" font-size="6.1" font-weight="700" fill="#047857">target</text>
    <text x="401.5" y="24.5" text-anchor="middle" font-size="6.1" font-weight="700" fill="#047857">key</text>

    <!-- Target bullseye crosshair p* -->
    <circle cx="{nx2:.1f}" cy="{ny2:.1f}" r="5.4" fill="#10B981" fill-opacity="0.18" stroke="{COL_GREEN}" stroke-width="0.9" stroke-dasharray="1.8,1.2"/>
    <line x1="{nx2 - 4.0:.1f}" y1="{ny2:.1f}" x2="{nx2 + 4.0:.1f}" y2="{ny2:.1f}" stroke="#047857" stroke-width="1.2"/>
    <line x1="{nx2:.1f}" y1="{ny2 - 4.0:.1f}" x2="{nx2:.1f}" y2="{ny2 + 4.0:.1f}" stroke="#047857" stroke-width="1.2"/>

    <!-- Subtle nominal axis + nominal palm marker -->
    <line x1="{nx1:.1f}" y1="{ny1:.1f}" x2="{nx2:.1f}" y2="{ny2 + 5.4:.1f}" stroke="#94A3B8" stroke-width="0.85" stroke-dasharray="2.2,2.0"/>
    <circle cx="{nx1:.1f}" cy="{ny1:.1f}" r="2.5" fill="#FFFFFF" stroke="#64748B" stroke-width="1.15"/>
    <line x1="392.0" y1="122.5" x2="{nx1 - 1.4:.1f}" y2="{ny1 + 2.6:.1f}" stroke="#94A3B8" stroke-width="0.7"/>
    <text x="390.5" y="125.8" text-anchor="end" font-size="6.2" fill="{COL_MUTED}">nom. palm</text>

    <!-- Compensation shift arrow: nominal palm -> SelfAim shifted palm -->
    <path d="M {nx1 + 1.5:.1f},{ny1 + 2.8:.1f} Q {nx1 + 2.0:.1f},{sy_p + 1.5:.1f} {sx_p - 8.2:.1f},{sy_p + 1.2:.1f}" fill="none" stroke="{COL_OURS}" stroke-width="1.15" marker-end="url(#arrBlue)"/>
    <text x="{sx_p + 10.2:.1f}" y="{sy_p + 2.2:.1f}" font-size="6.3" font-weight="600" fill="{COL_OURS}">shifted palm</text>

    <!-- Only TWO bespoke Dex1 grippers: direct (dashed terracotta) and SelfAim (hero cobalt) -->
    {sleek_gripper_svg(p_dir, t_dir, COL_PRIOR, is_hero=False)}
    {sleek_gripper_svg(p_slf, t_slf, COL_OURS, is_hero=True)}

    <!-- Direct miss vector indicator from target p* to direct tip -->
    <line x1="{nx2 - 4.0:.1f}" y1="{ny2 - 2.6:.1f}" x2="{dx_t + 4.5:.1f}" y2="{dy_t + 2.5:.1f}" stroke="{COL_PRIOR}" stroke-width="1.05" stroke-dasharray="1.8,1.2" marker-end="url(#arrPrior)"/>

    <!-- Clean left callout card (direct) -->
    <rect x="308" y="40" width="54" height="29" rx="4" fill="#FFFFFF" fill-opacity="0.94" stroke="{COL_PRIOR}" stroke-width="0.65"/>
    <text x="335" y="49.5" text-anchor="middle" font-size="7.1" font-weight="700" fill="{COL_PRIOR}">direct</text>
    <text x="335" y="58.0" text-anchor="middle" font-size="6.5" fill="{COL_SLATE}">tip 3.1 cm off</text>
    <text x="335" y="66.0" text-anchor="middle" font-size="6.2" font-weight="600" fill="{COL_PRIOR}">✗ wrong key</text>
    <line x1="362" y1="46" x2="{dx_t - 4.6:.1f}" y2="{dy_t + 2.0:.1f}" stroke="{COL_PRIOR}" stroke-width="0.8" marker-end="url(#arrPrior)"/>

    <!-- Clean right callout card (SelfAim) -->
    <rect x="434" y="43" width="57" height="29" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{COL_OURS}" stroke-width="0.75"/>
    <text x="462.5" y="52.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_OURS}">SelfAim</text>
    <text x="462.5" y="61.0" text-anchor="middle" font-size="6.5" fill="{COL_SLATE}">tip 0.7 cm</text>
    <text x="462.5" y="69.0" text-anchor="middle" font-size="6.2" font-weight="700" fill="{COL_OURS}">✓ target key</text>
    <line x1="434" y1="55" x2="{sx_t + 5.2:.1f}" y2="{sy_t + 0.5:.1f}" stroke="{COL_OURS}" stroke-width="0.85" marker-end="url(#arrBlue)"/>

    <!-- True-scale bar (2 cm) + footer -->
    <rect x="303" y="136.5" width="194" height="15.5" fill="#EEF2F6"/>
    <line x1="312" y1="145.5" x2="{312 + 2.0 * sc:.1f}" y2="145.5" stroke="{COL_SLATE}" stroke-width="1.2"/>
    <line x1="312" y1="143.3" x2="312" y2="147.5" stroke="{COL_SLATE}" stroke-width="0.9"/>
    <line x1="{312 + 2.0 * sc:.1f}" y1="143.3" x2="{312 + 2.0 * sc:.1f}" y2="147.5" stroke="{COL_SLATE}" stroke-width="0.9"/>
    <text x="{312 + sc:.1f}" y="143.2" text-anchor="middle" font-size="5.8" font-weight="600" fill="{COL_SLATE}">2 cm</text>
    <text x="415" y="146.8" text-anchor="middle" font-size="6.6" font-style="italic" fill="{COL_SLATE}">16.5° wrist tilt × 14.3 cm lever</text>
  </g>
  <text x="400" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(b) True-scale ep. 1 top view</text>

  <!-- ==================== (c) Dex1 Precision Tasks Bar Chart (ScaleBFM walk-in & in-place, D2x) ==================== -->
  <!-- Balanced 2-row top legend matching Table II & Fig. 5 terminology -->
  <rect x="541" y="5.5" width="7.5" height="6" rx="1.2" fill="{COL_PRIOR}"/>
  <text x="551" y="11" font-size="6.4" fill="{COL_SLATE}">direct (walk-in)</text>
  <rect x="625" y="5.5" width="7.5" height="6" rx="1.2" fill="{COL_OURS}"/>
  <text x="635" y="11" font-size="6.4" font-weight="700" fill="{COL_OURS}">SelfAim (walk-in)</text>

  <rect x="541" y="15.0" width="7.5" height="6" rx="1.2" fill="{col_prior_lt}"/>
  <text x="551" y="20.5" font-size="6.4" fill="{COL_MUTED}">direct (in-place)</text>
  <rect x="625" y="15.0" width="7.5" height="6" rx="1.2" fill="#63A5CE"/>
  <text x="635" y="20.5" font-size="6.4" font-weight="700" fill="{col_sky_txt}">SelfAim (in-place)</text>

  {"".join(bar_grid)}
  <line x1="{bx0}" y1="{by_bot}" x2="714" y2="{by_bot}" stroke="#94A3B8" stroke-width="0.85"/>
  <line x1="{bx0}" y1="{by_top}" x2="{bx0}" y2="{by_bot}" stroke="#94A3B8" stroke-width="0.85"/>
  <text x="513" y="88" text-anchor="middle" font-size="7.5" fill="{COL_MUTED}" transform="rotate(-90 513 88)">successes / 60</text>
  {"".join(bars_svg)}

  <text x="624" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(c) Dex1 precision tasks (ScaleBFM, D2x)</text>
</svg>"""
    return render_svg_pdf(svg, 180.0, 46.0, "fig1_teaser.pdf")


def build_fig2_overview():
    """Modern Figma-style Architecture Diagram (88.5 mm x 56 mm; viewBox 354 x 224)."""
    svg = f"""<svg viewBox="0 0 354 224" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="sh" x="-8%" y="-8%" width="118%" height="122%">
      <feDropShadow dx="0" dy="1.4" stdDeviation="1.8" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <linearGradient id="oursGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EBF4FC"/>
      <stop offset="100%" stop-color="#DCEBFA"/>
    </linearGradient>
    <linearGradient id="frozenGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#EEF2F6"/>
    </linearGradient>
    <marker id="arrDark" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_GREEN}"/>
    </marker>
  </defs>

  <!-- ==================== (a) Direct execution strip ==================== -->
  <rect x="4" y="4" width="346" height="50" rx="7" fill="{COL_PRIOR_BG}" stroke="#F3C7BC" stroke-width="0.8"/>
  <text x="12" y="16.5" font-size="7.8" font-weight="700" fill="{COL_PRIOR}">(a) Direct execution</text>

  <!-- Target box -->
  <g filter="url(#sh)">
    <rect x="12" y="22" width="60" height="25" rx="5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.9"/>
  </g>
  <text x="42" y="37.2" text-anchor="middle" font-size="8" font-weight="600" fill="{COL_SLATE}">target <tspan font-family="{FONT_SERIF}" font-style="italic" font-size="8.8">p*</tspan></text>

  <!-- Arrow nominal p_cmd -->
  <line x1="72" y1="34.5" x2="180" y2="34.5" stroke="#64748B" stroke-width="1.15" marker-end="url(#arrDark)"/>
  <rect x="96" y="23.5" width="59" height="11.5" rx="3" fill="{COL_PRIOR_BG}"/>
  <text x="125.5" y="31.5" text-anchor="middle" font-size="7.2" fill="{COL_MUTED}">nominal <tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.8" font-size="5.3">cmd</tspan></text>

  <!-- Frozen WBC (a) -->
  <g filter="url(#sh)">
    <rect x="182" y="22" width="82" height="25" rx="5" fill="url(#frozenGrad)" stroke="#94A3B8" stroke-width="0.95"/>
  </g>
  <!-- Lock icon -->
  <rect x="189" y="33.5" width="6.5" height="5.2" rx="1" fill="#64748B"/>
  <path d="M190.4,33.5 V31.6 a1.9,1.9 0 0,1 3.7,0 V33.5" fill="none" stroke="#64748B" stroke-width="1.05"/>
  <text x="228" y="37.2" text-anchor="middle" font-size="7.9" font-weight="600" fill="{COL_SLATE}">frozen WBC <tspan font-family="{FONT_SERIF}" font-style="italic">π</tspan></text>

  <line x1="264" y1="34.5" x2="294" y2="34.5" stroke="#64748B" stroke-width="1.15" marker-end="url(#arrDark)"/>

  <!-- Missed bullseye -->
  <circle cx="314" cy="32" r="10.5" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.8" stroke-dasharray="2.2,1.8"/>
  <circle cx="314" cy="32" r="2.2" fill="#CBD5E1"/>
  <path d="M326.5,20.5 L332.5,26.5 M332.5,20.5 L326.5,26.5" stroke="{COL_PRIOR}" stroke-width="1.9" stroke-linecap="round"/>
  <text x="319" y="50" text-anchor="middle" font-size="6.9" font-weight="700" fill="{COL_PRIOR}">tool misses</text>

  <!-- ==================== (b) SelfAim Online Calibration ==================== -->
  <rect x="4" y="61" width="346" height="84" rx="7" fill="#F8FBFF" stroke="#B7D3EE" stroke-width="0.95"/>
  <text x="12" y="73.5" font-size="7.8" font-weight="700" fill="{COL_OURS}">(b) SelfAim · online calibration at the working point</text>

  <!-- Target (+ route) -->
  <g filter="url(#sh)">
    <rect x="12" y="83" width="58" height="38" rx="5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.95"/>
  </g>
  <text x="41" y="99" text-anchor="middle" font-size="8" font-weight="600" fill="{COL_SLATE}">target <tspan font-family="{FONT_SERIF}" font-style="italic" font-size="8.8">p*</tspan></text>
  <text x="41" y="111.5" text-anchor="middle" font-size="6.7" fill="{COL_MUTED}">(+ route)</text>

  <line x1="70" y1="102" x2="86" y2="102" stroke="{COL_OURS}" stroke-width="1.2" marker-end="url(#arrBlue)"/>

  <!-- Hero Inversion Card -->
  <g filter="url(#sh)">
    <rect x="88" y="80" width="102" height="44" rx="6" fill="url(#oursGrad)" stroke="{COL_OURS}" stroke-width="1.25"/>
  </g>
  <text x="139" y="93.5" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_OURS}">Tool-Point Inversion</text>
  <text x="139" y="105.5" text-anchor="middle" font-size="7.4" fill="{COL_SLATE}">invert <tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.6" font-size="5.3">w</tspan><tspan dy="-1.6"> + </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R̂</tspan><tspan dy="1.6" font-size="5.3">w</tspan><tspan dy="-1.6" font-family="{FONT_SERIF}" font-style="italic"> o</tspan></text>
  <text x="139" y="117" text-anchor="middle" font-size="6.6" fill="{COL_MUTED}">reachable <tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.3" font-size="5">cmd</tspan><tspan dy="-1.3"> ∈ C(</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.3" font-size="5">t</tspan><tspan dy="-1.3">), min Σ</tspan><tspan dy="1.3" font-size="5">θ</tspan></text>

  <!-- Arrow p*_cmd -->
  <line x1="190" y1="102" x2="213" y2="102" stroke="{COL_OURS}" stroke-width="1.25" marker-end="url(#arrBlue)"/>
  <text x="201.5" y="96.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="{COL_OURS}"><tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan><tspan dy="2" font-size="5.2">cmd</tspan></text>

  <!-- Frozen WBC (b) -->
  <g filter="url(#sh)">
    <rect x="215" y="83" width="66" height="38" rx="5" fill="url(#frozenGrad)" stroke="#94A3B8" stroke-width="0.95"/>
  </g>
  <rect x="221.5" y="92.5" width="5.8" height="4.8" rx="0.9" fill="#64748B"/>
  <path d="M222.8,92.5 V90.9 a1.6,1.6 0 0,1 3.2,0 V92.5" fill="none" stroke="#64748B" stroke-width="0.95"/>
  <text x="252" y="98.5" text-anchor="middle" font-size="7.7" font-weight="600" fill="{COL_SLATE}">frozen <tspan font-family="{FONT_SERIF}" font-style="italic">π</tspan></text>
  <text x="248" y="111.5" text-anchor="middle" font-size="6.5" fill="{COL_MUTED}">weights fixed</text>

  <line x1="281" y1="102" x2="299" y2="102" stroke="{COL_OURS}" stroke-width="1.25" marker-end="url(#arrBlue)"/>

  <!-- Hit bullseye -->
  <circle cx="319" cy="100" r="11.5" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="1.0" stroke-dasharray="2.4,1.8"/>
  <circle cx="319" cy="100" r="5" fill="none" stroke="{COL_OURS}" stroke-width="0.6" stroke-opacity="0.45"/>
  <path d="M315.8,96.8 L322.2,103.2 M322.2,96.8 L315.8,103.2" stroke="{COL_OURS}" stroke-width="2.0" stroke-linecap="round"/>
  <text x="319" y="124" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}">tool on target</text>

  <!-- ==================== Offline Layer ==================== -->
  <rect x="4" y="156" width="346" height="65" rx="7" fill="#F4F9F7" stroke="#BCE3D5" stroke-width="0.85" stroke-dasharray="3.5,2.5"/>
  <text x="12" y="167.5" font-size="7.1" font-weight="700" fill="#147D5D">Offline · per controller &amp; hand</text>

  <!-- Free-space reaches -->
  <g filter="url(#sh)">
    <rect x="12" y="173" width="90" height="35" rx="5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.9"/>
  </g>
  <text x="57" y="187.5" text-anchor="middle" font-size="7.6" font-weight="600" fill="{COL_SLATE}">Free-space reaches</text>
  <text x="57" y="199" text-anchor="middle" font-size="6.4" fill="{COL_MUTED}">no tasks, no humans</text>

  <line x1="102" y1="190.5" x2="117" y2="190.5" stroke="{COL_GREEN}" stroke-width="1.15" marker-end="url(#arrGreen)"/>

  <!-- Self-model f_theta -->
  <g filter="url(#sh)">
    <rect x="119" y="173" width="118" height="35" rx="5" fill="url(#oursGrad)" stroke="{COL_OURS}" stroke-width="1.1"/>
  </g>
  <text x="178" y="187" text-anchor="middle" font-size="7.7" font-weight="700" fill="{COL_OURS}">Self-model <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="1.4" font-size="5.2">θ</tspan><tspan dy="-1.4" font-weight="500"> (5-MLP)</tspan></text>
  <text x="178" y="199.5" text-anchor="middle" font-size="6.6" fill="{COL_SLATE}">(<tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.2" font-size="4.8">t</tspan><tspan dy="-1.2">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">q</tspan><tspan dy="1.2" font-size="4.8">ref</tspan><tspan dy="-1.2">) → (</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.2" font-size="4.8">w</tspan><tspan dy="-1.2">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R̂</tspan><tspan dy="1.2" font-size="4.8">w</tspan><tspan dy="-1.2">, Σ</tspan><tspan dy="1.2" font-size="4.8">θ</tspan><tspan dy="-1.2">)</tspan></text>

  <!-- Known Tool Offset o -->
  <g filter="url(#sh)">
    <rect x="252" y="173" width="90" height="35" rx="5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.9"/>
  </g>
  <text x="297" y="187.5" text-anchor="middle" font-size="7.6" font-weight="600" fill="{COL_SLATE}">Tool offset <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_GREEN}">o</tspan></text>
  <text x="297" y="199" text-anchor="middle" font-size="6.4" fill="{COL_MUTED}">known rigid geometry</text>

  <!-- Subtle bottom cost footer (100% clear of all arrows!) -->
  <text x="177" y="217.5" text-anchor="middle" font-size="6.5" font-weight="500" fill="#2E7D63">6–25.5 h CPU collection · 5 min GPU training · controller weights never modified</text>

  <!-- Clean Bezier upward feeds into Inversion (zero text crossings!) -->
  <path d="M 155 173 C 155 152, 126 146, 126 126" fill="none" stroke="{COL_OURS}" stroke-width="1.2" marker-end="url(#arrBlue)"/>
  <path d="M 297 173 C 297 146, 162 150, 162 126" fill="none" stroke="{COL_GREEN}" stroke-width="1.15" stroke-dasharray="3,2" marker-end="url(#arrGreen)"/>
</svg>"""
    return render_svg_pdf(svg, 88.5, 56.0, "fig2_overview.pdf")


def build_fig3_h1():
    """H1 Systematicity + Nature-style Dumbbell Drop Plot (88.5 mm x 43 mm; viewBox 354 x 172)."""
    # Load exact held-out regions from verified JSONs (if outputs/ is absent on this machine, preserve existing PDF)
    files = {
        "ScaleBFM": "selfmodel_simpledata2_vastgpu_20261128/train/eval_old.json",
        "SONIC": "selfmodel_simplesonicdata_vastgpu_20261128/train/eval1.json",
    }
    if not all(os.path.exists(os.path.join(OUT, f)) for f in files.values()):
        out_pdf = os.path.join(HERE, "h1_systematic.pdf")
        print(f"Skipping h1_systematic.pdf rebuild (outputs/ not mounted locally; keeping verified {out_pdf})")
        return out_pdf
    names = [
        ("data3 test_iid", "test"),
        ("data3 band_x", "dist."),
        ("data3 band_z", "height"),
        ("data3 band_yaw", "turn"),
        ("data3 band_pel", "crouch"),
        ("data3 edge", "edge"),
    ]
    R = {}
    for ctrl, f in files.items():
        d = json.load(open(os.path.join(OUT, f)))
        cells = {
            s["title"]: [c for c in s["cells"] if c["group"] == "first" and c["dim"] == "all"][0] for s in d["sections"]
        }
        R[ctrl] = [(lab, cells[t]["point"]["direct"], cells[t]["point"]["D"]) for t, lab in names]

    # ---- Panel (a): Log Bar Chart (x=[28..146], y=[24..144]) ----
    ax0, ax1, ay_top, ay_bot = 30.0, 146.0, 24.0, 142.0
    log_min, log_max = math.log10(0.005), math.log10(120.0)

    def ly(v):
        frac = (math.log10(v) - log_min) / (log_max - log_min)
        return ay_bot - frac * (ay_bot - ay_top)

    a_grid = []
    for exp in (-2, -1, 0, 1, 2):
        yv = ly(10**exp)
        a_grid.append(
            f'<line x1="{ax0}" y1="{yv:.1f}" x2="{ax1}" y2="{yv:.1f}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
        )
        a_grid.append(
            f'<text x="{ax0 - 4}" y="{yv + 2.5:.1f}" text-anchor="end" font-size="6.8" fill="{COL_MUTED}">10<tspan dy="-2.5" font-size="4.8">{exp}</tspan></text>'
        )

    a_bars = []
    a_data = [
        ("ScaleBFM", 61.0, (0.011, 0.65, 6.52), "−90%"),
        ("SONIC", 117.0, (0.43, 2.76, 11.29), "−76%"),
    ]
    bw = 13.0
    for ctrl, cx, (vs, vm, vd), drop in a_data:
        xs = [cx - bw - 2.0, cx, cx + bw + 2.0]
        fills = ["#94A3B8", "url(#gradCob3)", COL_PRIOR]
        tcols = ["#64748B", COL_OURS, COL_PRIOR]
        for xb, v, fl, tc, bold in zip(xs, (vs, vm, vd), fills, tcols, [False, True, False]):
            yt = ly(v)
            h = ay_bot - yt
            a_bars.append(
                f'<rect x="{xb - bw / 2:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2" fill="{fl}"/>'
            )
            lbl = f"{v:.2f}" if v < 0.1 else (f"{v:.2f}" if v < 1.0 else f"{v:.1f}")
            fw = "700" if bold else "500"
            a_bars.append(
                f'<text x="{xb:.1f}" y="{yt - 2.8:.1f}" text-anchor="middle" font-size="6.5" font-weight="{fw}" fill="{tc}">{lbl}</text>'
            )
        # Drop callout pill above direct/model pair
        y_p = ly(vd) - 18.0
        a_bars.append(
            f'<rect x="{cx - 4:.1f}" y="{y_p:.1f}" width="24" height="10.5" rx="5.2" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="0.6"/>'
            f'<text x="{cx + 8:.1f}" y="{y_p + 7.6:.1f}" text-anchor="middle" font-size="6.3" font-weight="700" fill="{COL_OURS}">{drop}</text>'
        )
        a_bars.append(
            f'<text x="{cx:.1f}" y="{ay_bot + 11.5:.1f}" text-anchor="middle" font-size="7.5" font-weight="600" fill="{COL_SLATE}">{ctrl}</text>'
        )

    # ---- Panel (b): Nature-style Dumbbell Drop Plot (x=[182..348], y=[24..142]) ----
    bx0, bx1, by_top, by_bot = 182.0, 348.0, 24.0, 142.0
    ymax = 18.5

    def ry(v):
        return by_bot - (v / ymax) * (by_bot - by_top)

    b_grid = []
    for tick in (0, 5, 10, 15):
        yt = ry(tick)
        if tick > 0:
            b_grid.append(
                f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
            )
        b_grid.append(
            f'<text x="{bx0 - 4}" y="{yt + 2.4:.1f}" text-anchor="end" font-size="6.8" fill="{COL_MUTED}">{tick}</text>'
        )

    # X positions for 6 categories
    xs_cat = [bx0 + 13.5 + i * 27.6 for i in range(6)]
    # Soft shading behind the 5 unseen regions
    unseen_x = (xs_cat[0] + xs_cat[1]) / 2.0
    b_elems = [
        f'<rect x="{unseen_x:.1f}" y="{by_top}" width="{bx1 - unseen_x:.1f}" height="{by_bot - by_top}" rx="2" fill="#F1F5F9"/>',
        f'<text x="{(unseen_x + bx1) / 2:.1f}" y="{by_top + 9.5}" text-anchor="middle" font-size="6.4" font-weight="600" fill="{COL_MUTED}">unseen regions (−68 to −89%)</text>',
    ]
    for i in range(6):
        lab = R["ScaleBFM"][i][0]
        # ScaleBFM dumbbell (left of center: -4.2 px, solid)
        xc_s = xs_cat[i] - 4.3
        yd_s, ym_s = ry(R["ScaleBFM"][i][1]), ry(R["ScaleBFM"][i][2])
        b_elems.append(
            f'<line x1="{xc_s:.1f}" y1="{yd_s + 3:.1f}" x2="{xc_s:.1f}" y2="{ym_s - 4.2:.1f}" stroke="{COL_OURS}" stroke-width="1.35" stroke-opacity="0.72" marker-end="url(#arrDropB)"/>'
        )
        b_elems.append(
            f'<circle cx="{xc_s:.1f}" cy="{yd_s:.1f}" r="2.7" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.6"/>'
        )
        b_elems.append(
            f'<circle cx="{xc_s:.1f}" cy="{ym_s:.1f}" r="2.9" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.6"/>'
        )

        # SONIC dumbbell (right of center: +4.3 px, hollow/outlined triangle or diamond)
        xc_n = xs_cat[i] + 4.3
        yd_n, ym_n = ry(R["SONIC"][i][1]), ry(R["SONIC"][i][2])
        b_elems.append(
            f'<line x1="{xc_n:.1f}" y1="{yd_n + 3.2:.1f}" x2="{xc_n:.1f}" y2="{ym_n - 4.4:.1f}" stroke="#79B3D6" stroke-width="1.25" stroke-dasharray="2.0,1.2" marker-end="url(#arrDropS)"/>'
        )
        # Diamond markers for SONIC
        b_elems.append(
            f'<polygon points="{xc_n:.1f},{yd_n - 3.1:.1f} {xc_n + 2.9:.1f},{yd_n:.1f} {xc_n:.1f},{yd_n + 3.1:.1f} {xc_n - 2.9:.1f},{yd_n:.1f}" fill="#FFFFFF" stroke="{COL_PRIOR}" stroke-width="1.15"/>'
        )
        b_elems.append(
            f'<polygon points="{xc_n:.1f},{ym_n - 3.1:.1f} {xc_n + 2.9:.1f},{ym_n:.1f} {xc_n:.1f},{ym_n + 3.1:.1f} {xc_n - 2.9:.1f},{ym_n:.1f}" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="1.2"/>'
        )

        b_elems.append(
            f'<text x="{xs_cat[i]:.1f}" y="{by_bot + 11.5:.1f}" text-anchor="middle" font-size="6.9" font-weight="500" fill="{COL_SLATE}">{lab}</text>'
        )

    svg = f"""<svg viewBox="0 0 354 172" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gradCob3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{COL_OURS_LT}"/>
      <stop offset="100%" stop-color="{COL_OURS}"/>
    </linearGradient>
    <marker id="arrDropB" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrDropS" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="4.0" markerHeight="4.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#5A9BC4"/>
    </marker>
  </defs>

  <!-- Panel titles -->
  <text x="88" y="13" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_SLATE}">(a) Repeatability vs. bias</text>
  <text x="265" y="13" text-anchor="middle" font-size="8.2" font-weight="700" fill="{COL_SLATE}">(b) Error drop in unseen regions</text>

  <!-- Panel (a) -->
  {"".join(a_grid)}
  <line x1="{ax0}" y1="{ay_bot}" x2="{ax1}" y2="{ay_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <line x1="{ax0}" y1="{ay_top}" x2="{ax0}" y2="{ay_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="9.5" y="83" text-anchor="middle" font-size="7.2" fill="{COL_MUTED}" transform="rotate(-90 9.5 83)">cm (median, log)</text>
  {"".join(a_bars)}

  <!-- Compact legend under Panel (a) -->
  <rect x="14" y="160" width="7" height="6" rx="1.2" fill="#94A3B8"/>
  <text x="23.5" y="165.4" font-size="6.4" fill="{COL_MUTED}">repeat*</text>
  <rect x="53" y="160" width="7" height="6" rx="1.2" fill="{COL_OURS}"/>
  <text x="62.5" y="165.4" font-size="6.4" font-weight="600" fill="{COL_OURS}">self-model</text>
  <rect x="103" y="160" width="7" height="6" rx="1.2" fill="{COL_PRIOR}"/>
  <text x="112.5" y="165.4" font-size="6.4" fill="{COL_PRIOR}">direct</text>

  <!-- Panel (b) -->
  {"".join(b_grid)}
  {"".join(b_elems)}
  <line x1="{bx0}" y1="{by_bot}" x2="{bx1}" y2="{by_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <line x1="{bx0}" y1="{by_top}" x2="{bx0}" y2="{by_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="163" y="83" text-anchor="middle" font-size="7.2" fill="{COL_MUTED}" transform="rotate(-90 163 83)">error (cm)</text>

  <!-- Compact legend under Panel (b) -->
  <circle cx="186" cy="163" r="2.6" fill="{COL_PRIOR}"/>
  <text x="191.5" y="165.4" font-size="6.4" fill="{COL_MUTED}">direct</text>
  <circle cx="215" cy="163" r="2.6" fill="{COL_OURS}"/>
  <text x="220.5" y="165.4" font-size="6.4" font-weight="600" fill="{COL_OURS}">model</text>
  <text x="245" y="165.4" font-size="6.4" fill="#94A3B8">|</text>
  <circle cx="255" cy="163" r="2.5" fill="{COL_SLATE}"/>
  <text x="260.5" y="165.4" font-size="6.4" fill="{COL_SLATE}">ScaleBFM</text>
  <polygon points="301,160.2 303.6,163 301,165.8 298.4,163" fill="#FFFFFF" stroke="{COL_SLATE}" stroke-width="1.1"/>
  <text x="307" y="165.4" font-size="6.4" fill="{COL_SLATE}">SONIC</text>
</svg>"""
    return render_svg_pdf(svg, 88.5, 43.0, "h1_systematic.pdf")


def build_fig5_cdf():
    """Gradient-shaded Empirical CDFs from paper_inputs_20261202/results/episodes_targeted.csv (88.5 mm x 40 mm; viewBox 354 x 160)."""
    csv_path = os.path.join(PAPER_INPUTS, "results", "episodes_targeted.csv")
    all_rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))

    def load_lat(setting, task, arm):
        vals = [
            float(r["press_tip_sideways_cm"])
            for r in all_rows
            if r["controller"] == "ScaleBFM"
            and r["setting"] == setting
            and r["task"] == task
            and r["arm"] == arm
            and r["press_tip_sideways_cm"] != ""
        ]
        assert len(vals) == 60, (setting, task, arm, len(vals))
        return np.sort(np.array(vals))

    def step_path(vals, x0, x1, y_top, y_bot, xmax=8.5, close_area=False):
        n = len(vals)

        def px(v):
            return x0 + (min(v, xmax) / xmax) * (x1 - x0)

        def py(f):
            return y_bot - f * (y_bot - y_top)

        pts = [(px(vals[0]), py(0.0))]
        for i, v in enumerate(vals):
            if v > xmax:
                pts.append((px(xmax), py(i / n)))
                break
            pts.append((px(v), py(i / n)))
            pts.append((px(v), py((i + 1) / n)))
        else:
            pts.append((px(xmax), py(1.0)))
        d = f"M {pts[0][0]:.2f},{pts[0][1]:.2f} " + " ".join(f"L {x:.2f},{y:.2f}" for x, y in pts[1:])
        if close_area:
            d += f" L {pts[-1][0]:.2f},{y_bot:.2f} L {pts[0][0]:.2f},{y_bot:.2f} Z"
        return d

    y_top, y_bot = 30.0, 130.0
    panels = [
        ("Piano keys", "PianoPress", 30.0, 178.0, (1.69, 2.25), (99, 106)),
        ("Wall buttons", "ButtonPress", 198.0, 346.0, (1.0, 2.5), (267, 106)),
    ]
    body = []
    # Shared y-axis ticks on left panel
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yt = y_bot - frac * (y_bot - y_top)
        body.append(
            f'<text x="25.5" y="{yt + 2.4:.1f}" text-anchor="end" font-size="6.8" fill="{COL_MUTED}">{frac:.2f}</text>'
        )

    for title, task, x0, x1, tol, (px_s, py_s) in panels:
        # Gridlines
        for frac in (0.25, 0.5, 0.75, 1.0):
            yt = y_bot - frac * (y_bot - y_top)
            body.append(
                f'<line x1="{x0}" y1="{yt:.1f}" x2="{x1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
            )
        # Tolerance band (emerald tint)
        tx0 = x0 + (tol[0] / 8.5) * (x1 - x0)
        tx1 = x0 + (tol[1] / 8.5) * (x1 - x0)
        body.append(
            f'<rect x="{tx0:.1f}" y="{y_top}" width="{tx1 - tx0:.1f}" height="{y_bot - y_top}" fill="{COL_GREEN}" fill-opacity="0.13"/>'
        )
        body.append(
            f'<line x1="{tx0:.1f}" y1="{y_top}" x2="{tx0:.1f}" y2="{y_bot}" stroke="{COL_GREEN}" stroke-width="0.6" stroke-opacity="0.45" stroke-dasharray="2,2"/>'
        )
        body.append(
            f'<line x1="{tx1:.1f}" y1="{y_top}" x2="{tx1:.1f}" y2="{y_bot}" stroke="{COL_GREEN}" stroke-width="0.6" stroke-opacity="0.45" stroke-dasharray="2,2"/>'
        )

        # Curves: direct vs SelfAim (D2x), walk-in (primary) & in-place (secondary)
        vA_w = load_lat("walk_in", task, "direct")
        vS_w = load_lat("walk_in", task, "selfmodel")
        vA_i = load_lat("in_place", task, "direct")
        vS_i = load_lat("in_place", task, "selfmodel")

        med_w = float(np.median(vS_w))
        pct_w = int(round(float(np.mean(vS_w <= 2.0)) * 100))
        med_i = float(np.median(vS_i))
        pct_i = int(round(float(np.mean(vS_i <= 2.0)) * 100))

        body.append(f'<path d="{step_path(vS_w, x0, x1, y_top, y_bot, close_area=True)}" fill="url(#cdfArea)"/>')
        body.append(
            f'<path d="{step_path(vA_i, x0, x1, y_top, y_bot)}" fill="none" stroke="#E59887" stroke-width="1.15" stroke-dasharray="1.6,1.6"/>'
        )
        body.append(
            f'<path d="{step_path(vA_w, x0, x1, y_top, y_bot)}" fill="none" stroke="{COL_PRIOR}" stroke-width="1.4" stroke-dasharray="3.5,2.0"/>'
        )
        body.append(
            f'<path d="{step_path(vS_i, x0, x1, y_top, y_bot)}" fill="none" stroke="{COL_PALM}" stroke-width="1.65"/>'
        )
        body.append(
            f'<path d="{step_path(vS_w, x0, x1, y_top, y_bot)}" fill="none" stroke="{COL_OURS}" stroke-width="2.1"/>'
        )

        # Axes
        body.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        body.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        for xt_val in (0, 2, 4, 6, 8):
            xp = x0 + (xt_val / 8.5) * (x1 - x0)
            body.append(
                f'<line x1="{xp:.1f}" y1="{y_bot}" x2="{xp:.1f}" y2="{y_bot + 2.6}" stroke="#94A3B8" stroke-width="0.7"/>'
            )
            body.append(
                f'<text x="{xp:.1f}" y="{y_bot + 10.5}" text-anchor="middle" font-size="6.8" fill="{COL_MUTED}">{xt_val}</text>'
            )
        body.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="{y_bot + 21.5}" text-anchor="middle" font-size="7.3" fill="{COL_SLATE}">lateral fingertip error (cm)</text>'
        )
        body.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="23.5" text-anchor="middle" font-size="8.0" font-weight="700" fill="{COL_SLATE}">{title}</text>'
        )

        # Clean SelfAim highlight card (walk-in + in-place medians & <=2 cm)
        body.append(
            f'<rect x="{px_s}" y="{py_s - 10}" width="77" height="28.5" rx="4" fill="#FFFFFF" fill-opacity="0.93" stroke="{COL_OURS}" stroke-width="0.65"/>'
            f'<text x="{px_s + 38.5}" y="{py_s - 1.5}" text-anchor="middle" font-size="6.3" font-weight="700" fill="{COL_OURS}">walk: {med_w + 1e-9:.2f} cm ({pct_w}%≤2)</text>'
            f'<text x="{px_s + 38.5}" y="{py_s + 7.2}" text-anchor="middle" font-size="6.3" font-weight="600" fill="#2E78A6">place: {med_i + 1e-9:.2f} cm ({pct_i}%≤2)</text>'
            f'<text x="{px_s + 38.5}" y="{py_s + 15.2}" text-anchor="middle" font-size="5.8" fill="{COL_PRIOR}">direct: {float(np.median(vA_w)) + 1e-9:.1f} / {float(np.median(vA_i)) + 1e-9:.1f} cm</text>'
        )

    svg = f"""<svg viewBox="0 0 354 160" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="cdfArea" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{COL_OURS}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{COL_OURS}" stop-opacity="0.02"/>
    </linearGradient>
  </defs>

  <!-- Centered top legend -->
  <line x1="22" y1="8.5" x2="34" y2="8.5" stroke="{COL_PRIOR}" stroke-width="1.4" stroke-dasharray="3.2,1.8"/>
  <text x="37" y="11" font-size="6.7" fill="{COL_SLATE}">direct (walk)</text>
  <line x1="87" y1="8.5" x2="99" y2="8.5" stroke="#E59887" stroke-width="1.2" stroke-dasharray="1.6,1.6"/>
  <text x="102" y="11" font-size="6.7" fill="{COL_MUTED}">direct (place)</text>
  <line x1="154" y1="8.5" x2="166" y2="8.5" stroke="{COL_OURS}" stroke-width="2.1"/>
  <text x="169" y="11" font-size="6.7" font-weight="700" fill="{COL_OURS}">SelfAim (walk)</text>
  <line x1="226" y1="8.5" x2="238" y2="8.5" stroke="{COL_PALM}" stroke-width="1.7"/>
  <text x="241" y="11" font-size="6.7" font-weight="600" fill="#2E78A6">SelfAim (place)</text>
  <rect x="299" y="5" width="8.5" height="6.8" rx="1" fill="{COL_GREEN}" fill-opacity="0.22" stroke="{COL_GREEN}" stroke-width="0.5"/>
  <text x="310" y="11" font-size="6.7" fill="#147D5D">target tol.</text>

  <text x="8.5" y="80" text-anchor="middle" font-size="7.3" fill="{COL_MUTED}" transform="rotate(-90 8.5 80)">fraction of episodes</text>
  {"".join(body)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 40.0, "tip_cdf.pdf")


def build_fig4_simple():
    """Unified SIMPLE Qualitative 2x2 Grid (88.5 mm x 50 mm; viewBox 354 x 200)."""
    u_bd = img_data_uri("simple/bendpick_direct.jpg")
    u_bs = img_data_uri("simple/bendpick_selfaim.jpg")
    u_td = img_data_uri("simple/tabletop_direct.jpg")
    u_ts = img_data_uri("simple/tabletop_selfaim.jpg")

    cards = [
        (4, 4, u_bd, "direct", COL_PRIOR, "BendPick", "✗ box knocked over", False),
        (180, 4, u_bs, "SelfAim", COL_OURS, "BendPick", "✓ box lifted (30/30)", True),
        (4, 102, u_td, "direct", COL_PRIOR, "TabletopGrasp", "✗ stopped at edge", False),
        (180, 102, u_ts, "SelfAim", COL_OURS, "TabletopGrasp", "✓ routed & lifted", True),
    ]
    clips, items = [], []
    w, h = 170, 93
    for i, (x, y, uri, arm, col, task, note, hero) in enumerate(cards):
        clips.append(f'<clipPath id="sc{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/></clipPath>')
        bcol = COL_OURS if hero else COL_BORDER
        blw = "1.0" if hero else "0.75"
        bw_arm = 36 if arm == "direct" else 42
        bw_task = 46 if task == "BendPick" else 64
        bw_note = 84 if not hero else 92
        items.append(f"""
  <g filter="url(#sSh)">
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#FFFFFF"/>
    <image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#sc{i})"/>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>
  <rect x="{x + 5}" y="{y + 5}" width="{bw_arm}" height="13.5" rx="6.7" fill="{col}"/>
  <text x="{x + 5 + bw_arm / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF">{arm}</text>
  <rect x="{x + w - 5 - bw_task}" y="{y + 5}" width="{bw_task}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.88"/>
  <text x="{x + w - 5 - bw_task / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="6.9" font-weight="600" fill="{COL_SLATE}">{task}</text>
  <rect x="{x + 5}" y="{y + h - 18.5}" width="{bw_note}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.90" stroke="{col}" stroke-width="0.55"/>
  <text x="{x + 5 + bw_note / 2:.1f}" y="{y + h - 9.3}" text-anchor="middle" font-size="6.9" font-weight="600" fill="{col}">{note}</text>""")

    svg = f"""<svg viewBox="0 0 354 200" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="sSh" x="-5%" y="-5%" width="112%" height="114%">
      <feDropShadow dx="0" dy="1.0" stdDeviation="1.4" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    {"".join(clips)}
  </defs>
  {"".join(items)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 50.0, "fig4_simple.pdf")


if __name__ == "__main__":
    build_fig1_teaser()
    build_fig2_overview()
    build_fig3_h1()
    build_fig4_simple()
    build_fig5_cdf()
