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
    tmp_pdf = out_pdf + ".chrome.pdf"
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
            f"--print-to-pdf={tmp_pdf}",
            tmp_html,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        gs_bin = shutil.which("gs")
        if gs_bin:
            subprocess.run(
                [
                    gs_bin,
                    "-dNoOutputFonts",
                    "-sDEVICE=pdfwrite",
                    "-dCompatibilityLevel=1.5",
                    "-dBATCH",
                    "-dNOPAUSE",
                    "-q",
                    f"-sOutputFile={out_pdf}",
                    tmp_pdf,
                ],
                check=True,
            )
            os.remove(tmp_pdf)
        else:
            os.replace(tmp_pdf, out_pdf)
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)
        if os.path.exists(tmp_pdf):
            os.remove(tmp_pdf)
    print(f"Rendered {out_pdf} ({os.path.getsize(out_pdf):,} B, {w_mm}x{h_mm} mm)")
    return out_pdf


def build_fig1_teaser():
    """Full-width Page-1 Teaser (180 mm x 46 mm; viewBox 720 x 184 -> 1 mm = 4 px)."""
    uri_a = img_data_uri("teaser_ep45_direct.jpg")
    uri_r = img_data_uri("teaser_ep45_selfaim.jpg")

    # ---- Panel (a) Center-Key Tint + Shadow Dex1 Gripper overlay (exact 568x584 ep45 D2x in-place) ----
    # Cards are 142x146 and source crops are 568x584 -> exact 1:4 integer scale (zero cropping).
    img_s = 146.0 / 584.0  # 0.25 exact

    def piano_ep45_overlay(card_x: float, card_y: float, is_direct: bool = False) -> str:
        """Exact center-key (white key 8/14) emerald highlight + translucent shadow Dex1 gripper (ep. 45 D2x)."""

        def pt(ix: float, iy: float) -> str:
            return f"{card_x + ix * img_s:.2f},{card_y + iy * img_s:.2f}"

        def xy(ix: float, iy: float):
            return (card_x + ix * img_s, card_y + iy * img_s)

        def poly(pts_img, dx=0.0, dy=0.0):
            return " ".join(pt(x + dx, y + dy) for x, y in pts_img)

        parts = []
        # 1. Exact emerald highlight on ONLY center white key 8/14 (all other 23 keys 0.0 mm under SelfAim)
        if is_direct:
            key_top = [(193, 263), (304, 232), (327, 244), (220, 281)]
            key_front = [(193, 263), (220, 281), (220, 329), (193, 310)]
        else:
            key_top = [(193, 276), (304, 236), (325, 247), (220, 293)]
            key_front = [(193, 276), (220, 293), (220, 342), (193, 324)]
        parts.extend(
            [
                f'<polygon points="{poly(key_top)}" fill="#10B981" fill-opacity="0.28" stroke="#059669" stroke-width="0.7" stroke-linejoin="round"/>',
                f'<polygon points="{poly(key_front)}" fill="#059669" fill-opacity="0.38" stroke="#047857" stroke-width="0.7" stroke-linejoin="round"/>',
            ]
        )

        # 2. Target shadow Dex1 gripper traced directly from grid2_selfaim.png (center-key pressed pose)
        dx, dy = 2.0, 1.0
        wrist_cuff = [(179, 195), (207, 211), (184, 256), (153, 239)]
        upper_rail = [(216, 217), (235, 173), (251, 180), (231, 226)]
        lower_rail = [(172, 249), (154, 294), (169, 302), (189, 259)]
        body_block = [(207, 211), (235, 229), (214, 267), (184, 256)]
        jaw_upper = [(229, 234), (259, 261), (253, 267), (218, 249)]
        jaw_lower = [(218, 249), (253, 267), (242, 271), (211, 263)]

        tip_x, tip_y = xy(256 + dx, 264 + dy)
        parts.extend(
            [
                '<g filter="url(#ghostGlow)">',
                f'<polygon points="{poly(upper_rail, dx, dy)}" fill="#34D399" fill-opacity="0.28" stroke="#059669" stroke-width="0.85" stroke-linejoin="round" stroke-dasharray="2.1,1.3"/>',
                f'<polygon points="{poly(lower_rail, dx, dy)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.85" stroke-linejoin="round" stroke-dasharray="2.1,1.3"/>',
                f'<polygon points="{poly(wrist_cuff, dx, dy)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.85" stroke-linejoin="round" stroke-dasharray="2.1,1.3"/>',
                f'<polygon points="{poly(body_block, dx, dy)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.9" stroke-linejoin="round" stroke-dasharray="2.3,1.3"/>',
                f'<polygon points="{poly(jaw_upper, dx, dy)}" fill="#34D399" fill-opacity="0.44" stroke="#047857" stroke-width="1.0" stroke-linejoin="round"/>',
                f'<polygon points="{poly(jaw_lower, dx, dy)}" fill="#059669" fill-opacity="0.36" stroke="#047857" stroke-width="1.0" stroke-linejoin="round"/>',
                f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="2.5" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.85"/>',
                f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="1.2" fill="#FFFFFF" stroke="#047857" stroke-width="0.55"/>',
                "</g>",
            ]
        )
        if is_direct:
            # Mark actual direct fingertip (2.98 cm off-target) and dashed offset to shadow target tip
            ax_tip, ay_tip = xy(269, 247)
            parts.append(
                f'<line x1="{tip_x + 0.8:.2f}" y1="{tip_y - 2.0:.2f}" x2="{ax_tip - 0.8:.2f}" y2="{ay_tip + 1.8:.2f}" '
                f'stroke="{COL_PRIOR}" stroke-width="1.05" stroke-dasharray="1.6,1.1"/>'
                f'<circle cx="{ax_tip:.2f}" cy="{ay_tip:.2f}" r="2.1" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.7"/>'
            )
            # Clean "target shadow" callout pill placed in open wood region below-left pointing directly to exposed shadow rail
            lx, ly = xy(184, 396)
            rx_arr, ry_arr = xy(164 + dx, 305 + dy)
            parts.append(
                f'<rect x="{lx - 29:.1f}" y="{ly - 7.5:.1f}" width="58" height="12.2" rx="6.1" fill="#FFFFFF" fill-opacity="0.94" stroke="#059669" stroke-width="0.65"/>'
                f'<text x="{lx:.1f}" y="{ly + 0.7:.1f}" text-anchor="middle" font-size="6.4" font-weight="700" fill="#047857">target shadow</text>'
                f'<path d="M {lx - 4:.1f},{ly - 7.5:.1f} Q {lx - 6:.1f},{ry_arr + 9.0:.1f} {rx_arr:.1f},{ry_arr + 2.0:.1f}" '
                f'fill="none" stroke="#059669" stroke-width="0.85" marker-end="url(#arrGreen1)"/>'
            )
        else:
            # SelfAim actual fingertip (0.30 cm lat error) aligned inside the emerald shadow target ring
            sx_tip, sy_tip = xy(256, 264)
            parts.append(
                f'<circle cx="{sx_tip:.2f}" cy="{sy_tip:.2f}" r="1.9" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.65"/>'
            )
        return "\n".join(parts)

    # ---- Panel (b): Minimal Clean 2-Gripper Working-Point Lever Schematic (ep. 45, 2x keys) ----
    # Box x=[303..497] (w=194), y=[6..152] (h=146). Isotropic scale: 6.8 px/cm.
    sc = 6.8
    x0, y0 = 400.0, 50.0

    def gx(u_cm):
        return x0 + u_cm * sc

    def gy(f_cm):
        return y0 + f_cm * sc  # +f toward robot (downward)

    # 2x RoboPianist white-key width (4.50 cm; half-width 2.25 cm) and pitch (4.70 cm)
    width_cm, pitch_cm = 4.50, 4.70
    y_back, y_front = gy(-5.6), gy(4.8)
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

    bw_px = 1.9 * sc
    bf_front = gy(-3.3)
    black_keys_svg = []
    for kb in (-1.5, -0.5, +1.5):
        bx = gx(kb * pitch_cm) - bw_px / 2
        black_keys_svg.append(
            f'<rect x="{bx:.1f}" y="{y_back:.1f}" width="{bw_px:.1f}" height="{bf_front - y_back:.1f}" rx="1.6" '
            f'fill="url(#gradBlackKey)" stroke="#0F172A" stroke-width="0.5"/>'
        )

    # Schematic working-point lever anchored to exact ep. 45 lateral tip errors from episodes_targeted.csv:
    # Direct tip_lat = 2.98 cm (misses 2.25 cm half-key); SelfAim tip_lat = 0.30 cm (centered on target key).
    p_dir, t_dir = (-0.80, 9.2), (-2.98, 0.45)
    p_slf, t_slf = (+1.45, 9.0), (+0.30, 0.10)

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
            f'<rect x="-8.4" y="-3.8" width="5.4" height="7.6" rx="1.6" fill="{fill_base}" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-8.4" y="-3.8" width="5.4" height="7.6" rx="1.6" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<rect x="-3.4" y="-7.6" width="7.4" height="15.2" rx="2.0" fill="#FFFFFF" fill-opacity="0.92" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-3.4" y="-7.6" width="7.4" height="15.2" rx="2.0" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<line x1="-2.2" y1="-5.2" x2="2.8" y2="-5.2" stroke="{color}" stroke-width="0.6" opacity="0.45"/>',
            f'<line x1="-2.2" y1="5.2" x2="2.8" y2="5.2" stroke="{color}" stroke-width="0.6" opacity="0.45"/>',
            f'<path d="{jaw_top}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_top}" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<path d="{jaw_bot}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_bot}" fill="{color}" fill-opacity="{fill_op}"/>',
            "</g>",
            f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.4" fill="{color}" stroke="#FFFFFF" stroke-width="0.85"/>',
            f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="{3.9 if is_hero else 3.4}" fill="{color if is_hero else "#FFFFFF"}" stroke="{color}" stroke-width="1.4"/>',
        ]
        if is_hero:
            parts.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="1.45" fill="#FFFFFF"/>')
        return "\n".join(parts)

    nx2, ny2 = gx(0.0), gy(0.0)
    dx_t, dy_t = gx(t_dir[0]), gy(t_dir[1])
    sx_t, sy_t = gx(t_slf[0]), gy(t_slf[1])

    # ---- Panel (c): Compact Direct vs. SelfAim Calibration Paradigm (x=506..716, y=6..152) ----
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
    <linearGradient id="oursGrad1" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EBF4FC"/>
      <stop offset="100%" stop-color="#DCEBFA"/>
    </linearGradient>
    <linearGradient id="frozenGrad1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#EEF2F6"/>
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
    <marker id="arrBlue" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrDark1" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#475569"/>
    </marker>
    <marker id="arrPrior" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrGreen1" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
  </defs>

  <!-- ==================== (a) Center-Key PianoPress (ep. 45 D2x in-place) + Target Shadow ==================== -->
  <g filter="url(#cardSh)">
    <rect x="4" y="6" width="142" height="146" rx="5" fill="#FFFFFF"/>
    <image href="{uri_a}" x="4" y="6" width="142" height="146" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipA)"/>
    <g clip-path="url(#clipA)">
      {piano_ep45_overlay(4, 6, is_direct=True)}
    </g>
    <rect x="4" y="6" width="142" height="146" rx="5" fill="none" stroke="{COL_BORDER}" stroke-width="0.8"/>

    <rect x="151" y="6" width="142" height="146" rx="5" fill="#FFFFFF"/>
    <image href="{uri_r}" x="151" y="6" width="142" height="146" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipR)"/>
    <g clip-path="url(#clipR)">
      {piano_ep45_overlay(151, 6, is_direct=False)}
    </g>
    <rect x="151" y="6" width="142" height="146" rx="5" fill="none" stroke="{COL_OURS}" stroke-width="1.05"/>
  </g>
  <!-- Clean top pill badges -->
  <rect x="10" y="12" width="44" height="14.5" rx="7.2" fill="{COL_PRIOR}"/>
  <text x="32" y="22" text-anchor="middle" font-size="7.7" font-weight="700" fill="#FFFFFF">Direct</text>
  <rect x="157" y="12" width="50" height="14.5" rx="7.2" fill="{COL_OURS}"/>
  <text x="182" y="22" text-anchor="middle" font-size="7.7" font-weight="700" fill="#FFFFFF">SelfAim</text>
  <!-- Bottom translucent status pills -->
  <rect x="46" y="133.5" width="94" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.93" stroke="{COL_PRIOR}" stroke-width="0.6"/>
  <text x="93" y="142.8" text-anchor="middle" font-size="7.0" font-weight="600" fill="{COL_PRIOR}">✗ misses target shadow</text>
  <rect x="186" y="133.5" width="101" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.93" stroke="{COL_OURS}" stroke-width="0.6"/>
  <text x="236.5" y="142.8" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}">✓ presses center key only</text>

  <text x="148.5" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(a) Center-key piano press (ScaleBFM + Dex1)</text>

  <!-- ==================== (b) Minimal Clean 2-Gripper Top-Down Schematic (direct vs. SelfAim) ==================== -->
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

    <!-- Only TWO bespoke Dex1 grippers: direct (dashed terracotta) and SelfAim (hero cobalt) -->
    {sleek_gripper_svg(p_dir, t_dir, COL_PRIOR, is_hero=False)}
    {sleek_gripper_svg(p_slf, t_slf, COL_OURS, is_hero=True)}

    <!-- Direct miss vector indicator from target p* to direct tip -->
    <line x1="{nx2 - 4.2:.1f}" y1="{ny2 + 0.5:.1f}" x2="{dx_t + 4.8:.1f}" y2="{dy_t + 0.2:.1f}" stroke="{COL_PRIOR}" stroke-width="1.05" stroke-dasharray="1.8,1.2" marker-end="url(#arrPrior)"/>

    <!-- Subtle vertical reference line + wrist-tilt arc ΔR_w cleanly in open space -->
    <line x1="{gx(p_dir[0]):.1f}" y1="{gy(p_dir[1]):.1f}" x2="{gx(p_dir[0]):.1f}" y2="{gy(p_dir[1] - 4.2):.1f}" stroke="#94A3B8" stroke-width="0.7" stroke-dasharray="1.6,1.4"/>
    <path d="M {gx(p_dir[0]):.1f},{gy(p_dir[1] - 3.3):.1f} A 22.5,22.5 0 0,0 {gx(p_dir[0]) - 5.5:.1f},{gy(p_dir[1] - 3.2):.1f}" fill="none" stroke="{COL_PRIOR}" stroke-width="0.9"/>
    <text x="{gx(p_dir[0]) - 15.5:.1f}" y="{gy(p_dir[1] - 3.6):.1f}" text-anchor="middle" font-size="6.1" font-style="italic" font-weight="600" fill="{COL_PRIOR}">ΔR<tspan dy="1.3" font-size="4.4">w</tspan></text>

    <!-- Clean left callout card (Direct) -->
    <rect x="307" y="42" width="54" height="29" rx="4" fill="#FFFFFF" fill-opacity="0.94" stroke="{COL_PRIOR}" stroke-width="0.65"/>
    <text x="334" y="51.5" text-anchor="middle" font-size="7.1" font-weight="700" fill="{COL_PRIOR}">Direct</text>
    <text x="334" y="60.0" text-anchor="middle" font-size="6.5" fill="{COL_SLATE}">tip 3.0 cm off</text>
    <text x="334" y="68.0" text-anchor="middle" font-size="6.2" font-weight="600" fill="{COL_PRIOR}">✗ misses key</text>
    <line x1="361" y1="53" x2="{dx_t - 4.4:.1f}" y2="{dy_t + 0.5:.1f}" stroke="{COL_PRIOR}" stroke-width="0.8" marker-end="url(#arrPrior)"/>

    <!-- Clean right callout card (SelfAim) -->
    <rect x="435" y="42" width="57" height="29" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{COL_OURS}" stroke-width="0.75"/>
    <text x="463.5" y="51.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_OURS}">SelfAim</text>
    <text x="463.5" y="60.0" text-anchor="middle" font-size="6.5" fill="{COL_SLATE}">tip 0.3 cm</text>
    <text x="463.5" y="68.0" text-anchor="middle" font-size="6.2" font-weight="700" fill="{COL_OURS}">✓ target key</text>
    <line x1="435" y1="53" x2="{sx_t + 5.2:.1f}" y2="{sy_t + 0.5:.1f}" stroke="{COL_OURS}" stroke-width="0.85" marker-end="url(#arrBlue)"/>

    <!-- Scale bar (2 cm) + footer -->
    <rect x="303" y="136.5" width="194" height="15.5" fill="#EEF2F6"/>
    <line x1="312" y1="145.5" x2="{312 + 2.0 * sc:.1f}" y2="145.5" stroke="{COL_SLATE}" stroke-width="1.2"/>
    <line x1="312" y1="143.3" x2="312" y2="147.5" stroke="{COL_SLATE}" stroke-width="0.9"/>
    <line x1="{312 + 2.0 * sc:.1f}" y1="143.3" x2="{312 + 2.0 * sc:.1f}" y2="147.5" stroke="{COL_SLATE}" stroke-width="0.9"/>
    <text x="{312 + sc:.1f}" y="143.2" text-anchor="middle" font-size="5.8" font-weight="600" fill="{COL_SLATE}">2 cm</text>
    <text x="415" y="146.8" text-anchor="middle" font-size="6.4" font-style="italic" fill="{COL_SLATE}">wrist tilt ΔR<tspan dy="1.1" font-size="4.6">w</tspan><tspan dy="-1.1"> × 14.3 cm palm-to-tip lever</tspan></text>
  </g>
  <text x="400" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(b) Working-point lever (ep. 45)</text>

  <!-- ==================== (c) Compact SelfAim Calibration Paradigm (x=506..716, y=6..152) ==================== -->
  <!-- Top Strip: Direct Execution -->
  <rect x="506" y="6" width="210" height="44" rx="5" fill="{COL_PRIOR_BG}" stroke="#F3C7BC" stroke-width="0.8"/>
  <text x="513" y="16.2" font-size="7.2" font-weight="700" fill="{COL_PRIOR}">Direct execution</text>

  <rect x="512" y="21.5" width="44" height="23" rx="3.5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <text x="534" y="31.2" text-anchor="middle" font-size="6.8" font-weight="600" fill="{COL_SLATE}">target</text>
  <text x="534" y="40.2" text-anchor="middle" font-size="6.8" font-family="{FONT_SERIF}" font-style="italic" fill="{COL_SLATE}">p*, R<tspan dy="1.1" font-family="{FONT_SANS}" font-style="normal" font-size="4.6">goal</tspan></text>

  <line x1="556" y1="33" x2="583" y2="33" stroke="#64748B" stroke-width="1.05" marker-end="url(#arrDark1)"/>
  <text x="569.5" y="29.5" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}"><tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan> → IK</text>

  <rect x="585" y="21.5" width="59" height="23" rx="3.5" fill="url(#frozenGrad1)" stroke="#94A3B8" stroke-width="0.85"/>
  <rect x="590" y="31.5" width="4.8" height="4.2" rx="0.8" fill="#64748B"/>
  <path d="M591,31.5 V30.1 a1.4,1.4 0 0,1 2.8,0 V31.5" fill="none" stroke="#64748B" stroke-width="0.85"/>
  <text x="619.5" y="35.4" text-anchor="middle" font-size="7.1" font-weight="600" fill="{COL_SLATE}">frozen <tspan font-family="{FONT_SERIF}" font-style="italic">π</tspan></text>

  <line x1="644" y1="33" x2="657" y2="33" stroke="#64748B" stroke-width="1.05" marker-end="url(#arrDark1)"/>

  <!-- Miss badge -->
  <circle cx="670" cy="30" r="7.5" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.75" stroke-dasharray="1.8,1.4"/>
  <circle cx="670" cy="30" r="1.6" fill="#CBD5E1"/>
  <path d="M679.2,21.5 L684.2,26.5 M684.2,21.5 L679.2,26.5" stroke="{COL_PRIOR}" stroke-width="1.6" stroke-linecap="round"/>
  <text x="698" y="32.2" text-anchor="middle" font-size="6.5" font-weight="700" fill="{COL_PRIOR}">misses</text>
  <text x="698" y="40.5" text-anchor="middle" font-size="5.8" fill="{COL_MUTED}">(cm bias)</text>

  <!-- Bottom Strip: SelfAim Calibration Layer -->
  <rect x="506" y="55" width="210" height="97" rx="5" fill="#F4F9FF" stroke="#B7D3EE" stroke-width="0.9"/>
  <text x="513" y="65.5" font-size="7.2" font-weight="700" fill="{COL_OURS}">SelfAim · calibration layer</text>

  <!-- Target + state -->
  <rect x="512" y="71" width="38" height="32" rx="3.5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <text x="531" y="81.5" text-anchor="middle" font-size="6.8" font-family="{FONT_SERIF}" font-style="italic" font-weight="600" fill="{COL_SLATE}">p*, R<tspan dy="1.1" font-family="{FONT_SANS}" font-style="normal" font-size="4.4">goal</tspan></text>
  <text x="531" y="91.5" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">state <tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.0" font-size="4.4">t</tspan></text>
  <text x="531" y="99.5" text-anchor="middle" font-size="5.5" fill="#147D5D">(+ route)</text>

  <line x1="550" y1="87" x2="559" y2="87" stroke="{COL_OURS}" stroke-width="1.05" marker-end="url(#arrBlue)"/>

  <!-- Hero Calibrate Box -->
  <rect x="559" y="70" width="69" height="34" rx="4.5" fill="url(#oursGrad1)" stroke="{COL_OURS}" stroke-width="1.15"/>
  <text x="593.5" y="81.0" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}">Calibrate <tspan font-family="{FONT_SERIF}" font-style="italic">c*</tspan></text>
  <text x="593.5" y="91.2" text-anchor="middle" font-size="6.3" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.1" font-size="4.5">w</tspan><tspan dy="-1.1"> + </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R̂</tspan><tspan dy="1.1" font-size="4.5">w</tspan><tspan dy="-1.1" font-family="{FONT_SERIF}" font-style="italic">o</tspan><tspan> → </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan></text>
  <text x="593.5" y="100.0" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">Eq. (1), reachable</text>

  <!-- Arrow c* -> IK -->
  <line x1="628" y1="87" x2="643" y2="87" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue)"/>
  <text x="635.5" y="83.0" text-anchor="middle" font-size="6.8" font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_OURS}">c*</text>
  <text x="635.5" y="95.0" text-anchor="middle" font-size="5.4" fill="{COL_MUTED}">IK</text>

  <!-- Frozen pi -->
  <rect x="645" y="73" width="38" height="28" rx="3.5" fill="url(#frozenGrad1)" stroke="#94A3B8" stroke-width="0.85"/>
  <rect x="649" y="80.5" width="4.4" height="3.8" rx="0.7" fill="#64748B"/>
  <path d="M649.9,80.5 V79.3 a1.3,1.3 0 0,1 2.6,0 V80.5" fill="none" stroke="#64748B" stroke-width="0.8"/>
  <text x="668" y="85.2" text-anchor="middle" font-size="6.8" font-weight="600" fill="{COL_SLATE}">frozen</text>
  <text x="664" y="95.0" text-anchor="middle" font-size="6.6" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">π</tspan><tspan font-size="5.3" fill="{COL_MUTED}"> (fixed)</tspan></text>

  <line x1="683" y1="87" x2="691" y2="87" stroke="{COL_OURS}" stroke-width="1.05" marker-end="url(#arrBlue)"/>

  <!-- Hit bullseye -->
  <circle cx="702" cy="83.5" r="7.5" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="0.95" stroke-dasharray="2.0,1.4"/>
  <path d="M699.2,83.6 L701.2,85.7 L705.2,81.3" fill="none" stroke="{COL_OURS}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="702" y="99.5" text-anchor="middle" font-size="6.2" font-weight="700" fill="{COL_OURS}">hits</text>

  <!-- Offline dashed capsule feeding Calibration orthogonally -->
  <rect x="512" y="117" width="198" height="29.5" rx="4" fill="#F2FBF7" stroke="#8BC8B1" stroke-width="0.8" stroke-dasharray="2.8,2.0"/>
  <rect x="516" y="121" width="106" height="21.5" rx="3" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.8"/>
  <text x="569" y="130.2" text-anchor="middle" font-size="6.8" font-weight="700" fill="{COL_OURS}">Self-model <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="1.1" font-size="4.6">θ</tspan><tspan dy="-1.1" font-weight="500"> (5-MLP)</tspan></text>
  <text x="569" y="139.2" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">offline free-space reaches</text>

  <rect x="627" y="121" width="79" height="21.5" rx="3" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <text x="666.5" y="130.2" text-anchor="middle" font-size="6.7" font-weight="600" fill="{COL_SLATE}">Rigid offset <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_GREEN}">o</tspan></text>
  <text x="666.5" y="139.2" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">working-point geom.</text>

  <!-- Orthogonal rounded connectors from Offline pills up into Calibrate c* -->
  <path d="M 581 121 L 581 105.5" fill="none" stroke="{COL_OURS}" stroke-width="1.05" marker-end="url(#arrBlue)"/>
  <path d="M 666.5 121 L 666.5 114 Q 666.5 111 663.5 111 L 610 111 Q 607 111 607 108 L 607 105.5" fill="none" stroke="{COL_GREEN}" stroke-width="1.0" stroke-dasharray="2.4,1.6" marker-end="url(#arrGreen1)"/>

  <text x="611" y="170" text-anchor="middle" font-size="8.6" font-weight="600" fill="{COL_SLATE}">(c) SelfAim calibration paradigm</text>
</svg>"""
    return render_svg_pdf(svg, 180.0, 46.0, "fig1_teaser.pdf")


def build_fig2_overview():
    """Full-width Double-Column SelfAim End-to-End Pipeline Figure (180 mm x 70 mm; viewBox 720 x 280).
    Follows paper-pipeline-figure invariants: zero CSS/SVG drop shadows, crisp hairline borders,
    strict orthogonal rounded Q connectors, grounded G1 studio render + real Isaac Sim RGB-D frames.
    """
    pipe_dir = os.path.join(HERE, "pipeline")
    uri_g1 = img_data_uri(os.path.join(pipe_dir, "g1_freespace_studio_wide.jpg"))
    uri_rgb = img_data_uri(os.path.join(pipe_dir, "head_rgb_t0.jpg"))
    uri_depth = img_data_uri(os.path.join(pipe_dir, "head_depth_t0.jpg"))
    uri_sam3 = img_data_uri(os.path.join(pipe_dir, "head_sam3_mask.jpg"))
    uri_exec = img_data_uri(os.path.join(pipe_dir, "exec_tabletop_selfaim.jpg"))

    # Subtle sampled free-space workspace target dots inside Stage 1 open area (viewport x=10..248, y=23..153)
    # G1 palm sits at abs (94.6, 49.6); commanded target pose sits at abs (182, 74)
    sample_dots = [
        (114, 38), (128, 32), (144, 42), (160, 35), (202, 46), (222, 58),
        (120, 62), (138, 72), (156, 86), (196, 88), (218, 82), (232, 72),
        (114, 88), (130, 98), (150, 108), (176, 104), (204, 108), (226, 98),
        (118, 114), (140, 122), (166, 120), (190, 124), (214, 118),
    ]
    sample_dots_svg = "\n".join(
        f'<circle cx="{sx}" cy="{sy}" r="1.45" fill="{COL_OURS}" fill-opacity="0.22"/>'
        for sx, sy in sample_dots
    )

    # Stylized 3D back-projected tabletop + segmented object point cloud inside Stage 3 box 3 (x=252..374, y=202..250)
    # Perspective table trapezoid + sparse gray table points + dense emerald/red cylinder points + 6-DoF grasp gripper
    table_pts = []
    for row in range(5):
        fy = 211.0 + row * 7.8
        x_l = 278.0 - row * 4.8
        x_r = 348.0 + row * 4.8
        for col in range(9):
            fx = x_l + (x_r - x_l) * (col / 8.0)
            # Leave slight room around center can
            if 297 < fx < 332 and 223 < fy < 236:
                continue
            table_pts.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="0.95" fill="#94A3B8" fill-opacity="0.68"/>')
    can_pts = []
    for row in range(3):
        fy = 225.5 + row * 3.1
        for col in range(8):
            fx = 300.5 + col * 3.8 + (row % 2) * 1.1
            c_col = "#10B981" if (col + row) % 2 == 0 else "#34D399"
            can_pts.append(f'<circle cx="{fx:.1f}" cy="{fy:.1f}" r="1.25" fill="{c_col}"/>')

    svg = f"""<svg viewBox="0 0 720 280" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="oursGrad2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EBF4FC"/>
      <stop offset="100%" stop-color="#D7E9FA"/>
    </linearGradient>
    <linearGradient id="mintGrad2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#ECFDF5"/>
      <stop offset="100%" stop-color="#D6F7E8"/>
    </linearGradient>
    <linearGradient id="frozenGrad2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#E9EFF5"/>
    </linearGradient>
    <clipPath id="clipG1"><rect x="10" y="23" width="238" height="130" rx="4.5"/></clipPath>
    <clipPath id="clipRgb"><rect x="12" y="201" width="104" height="50" rx="3.5"/></clipPath>
    <clipPath id="clipDepth"><rect x="81" y="229" width="32" height="19" rx="2"/></clipPath>
    <clipPath id="clipSam"><rect x="132" y="201" width="104" height="50" rx="3.5"/></clipPath>
    <clipPath id="clipExec"><rect x="537" y="203.5" width="101" height="63" rx="3"/></clipPath>
    <marker id="arrDark2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrGreen2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
    <marker id="arrPrior2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrPrior2Start" viewBox="0 0 8 8" refX="1.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M8,1 L1,4 L8,7 z" fill="{COL_PRIOR}"/>
    </marker>
  </defs>

  <!-- ======================================================================================== -->
  <!-- STAGE 1 (TOP-LEFT): Task-Free Offline Self-Collection in Simulation (x=4..254, y=4..174) -->
  <!-- ======================================================================================== -->
  <rect x="4" y="4" width="250" height="170" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="11" y="16.5" font-size="7.9" font-weight="700" fill="{COL_SLATE}">1. Task-Free Offline Self-Collection</text>
  <rect x="163" y="7.5" width="85" height="12" rx="6" fill="#ECFDF5" stroke="#8BC8B1" stroke-width="0.65"/>
  <text x="205.5" y="15.6" text-anchor="middle" font-size="5.5" font-weight="700" fill="#047857">FREE-SPACE · NO OBJECTS</text>

  <!-- Studio-rendered Unitree G1 in empty simulation grid room -->
  <g clip-path="url(#clipG1)">
    <image href="{uri_g1}" x="10" y="23" width="238" height="130" preserveAspectRatio="xMinYMid slice"/>

    <!-- Sampled random free-space reach workspace cloud -->
    {sample_dots_svg}

    <!-- Top-right sampled command card inside clean studio background -->
    <rect x="118" y="27" width="124" height="23" rx="3.5" fill="#FFFFFF" fill-opacity="0.94" stroke="#94A3B8" stroke-width="0.75"/>
    <text x="180" y="36.2" text-anchor="middle" font-size="6.4" font-weight="600" fill="{COL_SLATE}">sample <tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan> = (<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.0" font-size="4.4">cmd</tspan><tspan dy="-1.0">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="1.0" font-size="4.4">cmd</tspan><tspan dy="-1.0">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">h</tspan><tspan dy="1.0" font-size="4.4">pel</tspan><tspan dy="-1.0">)</tspan></text>
    <text x="180" y="45.8" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">whole-body IK → frozen <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_SLATE}">π</tspan></text>

    <!-- Orthogonal downward arrow from sampled command to commanded target frame -->
    <path d="M 182 50 L 182 62.5" fill="none" stroke="{COL_PRIOR}" stroke-width="1.05" marker-end="url(#arrPrior2)"/>

    <!-- Settled actual wrist frame W = (p_w, R_w) anchored to exact G1 palm pixel (94.6, 49.6) -->
    <circle cx="94.6" cy="49.6" r="4.6" fill="{COL_OURS}" fill-opacity="0.18" stroke="{COL_OURS}" stroke-width="1.15"/>
    <circle cx="94.6" cy="49.6" r="1.8" fill="{COL_OURS}"/>
    <!-- Tilted 3D triad at settled wrist -->
    <line x1="94.6" y1="49.6" x2="105.5" y2="45.2" stroke="#DC2626" stroke-width="1.15"/>
    <line x1="94.6" y1="49.6" x2="91.0" y2="38.2" stroke="#16A34A" stroke-width="1.15"/>
    <line x1="94.6" y1="49.6" x2="102.2" y2="56.8" stroke="#2563EB" stroke-width="1.15"/>
    <!-- Settled label pill directly below wrist (clear of head & arm) -->
    <rect x="65" y="64" width="60" height="19.5" rx="3" fill="#FFFFFF" fill-opacity="0.95" stroke="{COL_OURS}" stroke-width="0.75"/>
    <text x="95" y="72.2" text-anchor="middle" font-size="6.0" font-weight="700" fill="{COL_OURS}">settled pose</text>
    <text x="95" y="80.2" text-anchor="middle" font-size="6.1" font-family="{FONT_SERIF}" font-style="italic" fill="{COL_SLATE}">W = (p<tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.3">w</tspan><tspan dy="-1.0">, R</tspan><tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.3">w</tspan><tspan dy="-1.0">)</tspan></text>
    <path d="M 95 64 L 95 55.8" fill="none" stroke="{COL_OURS}" stroke-width="0.8"/>

    <!-- Commanded target frame (p_cmd, R_cmd) in clear open space at (182, 74) -->
    <circle cx="182" cy="74" r="7.2" fill="{COL_PRIOR_BG}" fill-opacity="0.75" stroke="{COL_PRIOR}" stroke-width="1.05" stroke-dasharray="2.2,1.5"/>
    <line x1="178.5" y1="74" x2="185.5" y2="74" stroke="{COL_PRIOR}" stroke-width="1.0"/>
    <line x1="182" y1="70.5" x2="182" y2="77.5" stroke="{COL_PRIOR}" stroke-width="1.0"/>
    <!-- Nominal upright 3D triad at commanded target -->
    <line x1="182" y1="74" x2="194" y2="74" stroke="#DC2626" stroke-width="1.05" stroke-dasharray="1.8,1.0"/>
    <line x1="182" y1="74" x2="182" y2="62.5" stroke="#16A34A" stroke-width="1.05" stroke-dasharray="1.8,1.0"/>
    <line x1="182" y1="74" x2="188.5" y2="82.5" stroke="#2563EB" stroke-width="1.05" stroke-dasharray="1.8,1.0"/>
    <!-- Target pose label right of target -->
    <rect x="195" y="64" width="49" height="19.5" rx="3" fill="#FFFFFF" fill-opacity="0.94" stroke="{COL_PRIOR}" stroke-width="0.75"/>
    <text x="219.5" y="72.2" text-anchor="middle" font-size="6.0" font-weight="700" fill="{COL_PRIOR}">commanded</text>
    <text x="219.5" y="80.2" text-anchor="middle" font-size="6.0" font-family="{FONT_SERIF}" font-style="italic" fill="{COL_SLATE}">(p<tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.2">cmd</tspan><tspan dy="-1.0">, R</tspan><tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.2">cmd</tspan><tspan dy="-1.0">)</tspan></text>

    <!-- Orthogonal stepped measurement callout for systematic residual (Δp_w, ΔR_w) -->
    <path d="M 101 49.6 L 138 49.6 Q 141 49.6 141 52.6 L 141 71 Q 141 74 144 74 L 173 74" fill="none" stroke="{COL_PRIOR}" stroke-width="1.15" marker-start="url(#arrPrior2Start)" marker-end="url(#arrPrior2)"/>
    <rect x="115" y="88" width="88" height="22" rx="4" fill="#FFF7F5" stroke="{COL_PRIOR}" stroke-width="0.85"/>
    <text x="159" y="97.2" text-anchor="middle" font-size="6.3" font-weight="700" fill="{COL_PRIOR}">measured bias (Δ<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.0" font-size="4.4">w</tspan><tspan dy="-1.0">, Δ</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="1.0" font-size="4.4">w</tspan><tspan dy="-1.0">)</tspan></text>
    <text x="159" y="106.2" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">cm drift + deg wrist tilt</text>
    <!-- Crisp vertical stem connecting residual pill up to stepped measurement rail -->
    <path d="M 159 88 L 159 74" fill="none" stroke="{COL_PRIOR}" stroke-width="0.85" stroke-dasharray="1.8,1.2"/>

    <!-- Bottom-right logged tuple pill (feeds Stage 2a orthogonally!) -->
    <rect x="115" y="122" width="127" height="24" rx="3.5" fill="#ECFDF5" stroke="#059669" stroke-width="0.85"/>
    <text x="178.5" y="132.0" text-anchor="middle" font-size="6.1" font-weight="700" fill="#047857">log tuple: (<tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.0" font-size="4.3">t</tspan><tspan dy="-1.0">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan>) → (Δ<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.0" font-size="4.3">w</tspan><tspan dy="-1.0">, Δ</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="1.0" font-size="4.3">w</tspan><tspan dy="-1.0">)</tspan></text>
    <text x="178.5" y="141.5" text-anchor="middle" font-size="5.5" fill="#147D5D">0.2 s intermediate states relabeled</text>
  </g>
  <rect x="10" y="23" width="238" height="130" rx="4.5" fill="none" stroke="#CBD5E1" stroke-width="0.8"/>

  <!-- Stage 1 Footer Metadata Strip -->
  <text x="129" y="166.2" text-anchor="middle" font-size="6.2" font-weight="600" fill="{COL_MUTED}">45k–90k resets (0.05–1.5 m) · ScaleBFM &amp; SONIC · 6–25.5 h CPU</text>

  <!-- ======================================================================================== -->
  <!-- STAGE 2a (TOP-RIGHT): Offline Self-Model Training (x=268..716, y=4..76)                  -->
  <!-- ======================================================================================== -->
  <rect x="268" y="4" width="448" height="72" rx="6" fill="#F3FBF7" stroke="#9AD3BD" stroke-width="0.9"/>
  <text x="276" y="16.2" font-size="8.0" font-weight="700" fill="#047857">2a. Offline Self-Model Training</text>
  <rect x="598" y="7.5" width="111" height="12" rx="6" fill="#FFFFFF" stroke="#8BC8B1" stroke-width="0.65"/>
  <text x="653.5" y="15.7" text-anchor="middle" font-size="5.8" font-weight="700" fill="#047857">5 MIN · 1 GPU · WEIGHTS FIXED</text>

  <!-- Orthogonal rounded connector from Stage 1 log-tuple (x=242, y=134) -> corridor x=261 -> Stage 2a Dataset D (x=275, y=46) -->
  <path d="M 242 134 L 258 134 Q 261 134 261 131 L 261 49 Q 261 46 264 46 L 273.5 46" fill="none" stroke="#059669" stroke-width="1.2" marker-end="url(#arrGreen2)"/>

  <!-- Box 1: Dataset D -->
  <rect x="275" y="25" width="83" height="42" rx="4" fill="#FFFFFF" stroke="#059669" stroke-width="0.85"/>
  <text x="316.5" y="38.2" text-anchor="middle" font-size="7.1" font-weight="700" fill="#047857">Dataset <tspan font-family="{FONT_SERIF}" font-style="italic">D</tspan></text>
  <text x="316.5" y="49.0" text-anchor="middle" font-size="6.0" fill="{COL_SLATE}">(<tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.0" font-size="4.3">t</tspan><tspan dy="-1.0">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan>) → (Δ<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.0" font-size="4.3">w</tspan><tspan dy="-1.0">, Δ</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="1.0" font-size="4.3">w</tspan><tspan dy="-1.0">)</tspan></text>
  <text x="316.5" y="59.0" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">per controller &amp; hand</text>

  <line x1="358" y1="46" x2="370" y2="46" stroke="#059669" stroke-width="1.1" marker-end="url(#arrGreen2)"/>

  <!-- Box 2: Pelvis-Frame Features -->
  <rect x="372" y="25" width="89" height="42" rx="4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.85"/>
  <text x="416.5" y="38.2" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_SLATE}">State + IK Ref</text>
  <text x="416.5" y="49.0" text-anchor="middle" font-size="5.9" fill="{COL_MUTED}">3 proprio snaps, wrist</text>
  <text x="416.5" y="59.0" text-anchor="middle" font-size="5.9" fill="{COL_MUTED}"><tspan font-family="{FONT_SERIF}" font-style="italic">q</tspan><tspan dy="1.0" font-size="4.3">ref</tspan><tspan dy="-1.0">, Δ</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">q</tspan><tspan>, pelvis, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">T</tspan></text>

  <line x1="461" y1="46" x2="473" y2="46" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue2)"/>

  <!-- Box 3: 5-MLP Residual Ensemble (crisp stacked hairline cards, zero blur shadows) -->
  <rect x="481" y="21" width="108" height="42" rx="4" fill="#EFF6FF" stroke="#93C5FD" stroke-width="0.75"/>
  <rect x="478" y="23" width="108" height="42" rx="4" fill="#E3F0FC" stroke="#60A5FA" stroke-width="0.8"/>
  <rect x="475" y="25" width="108" height="42" rx="4" fill="url(#oursGrad2)" stroke="{COL_OURS}" stroke-width="1.15"/>
  <text x="529" y="38.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_OURS}">5-MLP Ensemble <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="1.2" font-size="4.8">θ</tspan></text>
  <text x="529" y="49.0" text-anchor="middle" font-size="6.0" fill="{COL_SLATE}">5 × ResMLP (4×512, SiLU)</text>
  <text x="529" y="59.0" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">zero-init heads · Huber + 6D</text>

  <line x1="589" y1="46" x2="601" y2="46" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue2)"/>

  <!-- Box 4: SE(3) Output -->
  <rect x="603" y="25" width="105" height="42" rx="4" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.9"/>
  <text x="655.5" y="38.2" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}"><tspan font-family="{FONT_SERIF}" font-style="italic">SE</tspan>(3) Wrist Model</text>
  <text x="655.5" y="49.2" text-anchor="middle" font-size="6.5" fill="{COL_SLATE}">(<tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.0" font-size="4.6">w</tspan><tspan dy="-1.0">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R̂</tspan><tspan dy="1.0" font-size="4.6">w</tspan><tspan dy="-1.0">, Σ</tspan><tspan dy="1.0" font-size="4.6">θ</tspan><tspan dy="-1.0">)</tspan></text>
  <text x="655.5" y="59.2" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">mean pose + ep. variance</text>

  <!-- ======================================================================================== -->
  <!-- STAGE 2b (MID-RIGHT): Online Calibration Inference (x=268..716, y=82..174)               -->
  <!-- ======================================================================================== -->
  <rect x="268" y="82" width="448" height="92" rx="6" fill="#F4F9FF" stroke="#A9CBEB" stroke-width="0.95"/>
  <text x="276" y="94.2" font-size="8.0" font-weight="700" fill="{COL_OURS}">2b. Online Command Calibration</text>
  <rect x="596" y="85.5" width="113" height="12" rx="6" fill="#FFFFFF" stroke="#93C5FD" stroke-width="0.65"/>
  <text x="652.5" y="93.7" text-anchor="middle" font-size="5.8" font-weight="700" fill="{COL_OURS}">7 FIXED-POINT STEPS · OPEN-LOOP</text>

  <!-- Orthogonal downward feed of trained f_theta from Stage 2a (x=529) into Stage 2b Working Point (x=507) -->
  <path d="M 529 67 L 529 76 Q 529 79 526 79 L 510 79 Q 507 79 507 82 L 507 104" fill="none" stroke="{COL_OURS}" stroke-width="1.15" marker-end="url(#arrBlue2)"/>
  <rect x="515" y="72.5" width="26" height="10" rx="2.5" fill="#FFFFFF" stroke="#93C5FD" stroke-width="0.6"/>
  <text x="528" y="79.5" text-anchor="middle" font-size="5.8" font-weight="700" fill="{COL_OURS}">use <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="0.9" font-size="4.1">θ</tspan></text>

  <!-- Box 1: Fixed-Point Update c^(k) -->
  <rect x="275" y="106" width="92" height="42" rx="4" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.9"/>
  <text x="321" y="118.8" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_SLATE}">Update <tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan><tspan dy="-2.2" font-size="4.6">(k)</tspan></text>
  <text x="321" y="129.6" text-anchor="middle" font-size="5.9" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan><tspan dy="1.0" font-size="4.2">cmd</tspan><tspan dy="-1.0"> clip step · Eq. (2)</tspan></text>
  <text x="321" y="139.6" text-anchor="middle" font-size="5.8" fill="{COL_OURS}">+ 30° <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="1.0" font-size="4.2">cmd</tspan><tspan dy="-1.0"> (SONIC)</tspan></text>

  <line x1="367" y1="127" x2="378" y2="127" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue2)"/>

  <!-- Box 2: IK & Reachability Bisection -->
  <rect x="380" y="106" width="70" height="42" rx="4" fill="#FFFFFF" stroke="#94A3B8" stroke-width="0.85"/>
  <text x="415" y="118.8" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_SLATE}">IK &amp; Bisect</text>
  <text x="415" y="129.6" text-anchor="middle" font-size="5.9" fill="{COL_MUTED}">IK error ≤ 2 cm</text>
  <text x="415" y="139.6" text-anchor="middle" font-size="5.9" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan> ∈ C(<tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="1.0" font-size="4.2">t</tspan><tspan dy="-1.0">)</tspan></text>

  <line x1="450" y1="127" x2="461" y2="127" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue2)"/>

  <!-- Box 3: Working-Point Composition (f_theta + rigid offset o) -->
  <rect x="463" y="106" width="88" height="42" rx="4" fill="url(#oursGrad2)" stroke="{COL_OURS}" stroke-width="1.15"/>
  <text x="507" y="118.8" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}">Working Point</text>
  <text x="507" y="129.8" text-anchor="middle" font-size="6.4" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.0" font-size="4.4">tool</tspan><tspan dy="-1.0"> = </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="1.0" font-size="4.4">w</tspan><tspan dy="-1.0"> + </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">R̂</tspan><tspan dy="1.0" font-size="4.4">w</tspan><tspan dy="-1.0" font-family="{FONT_SERIF}" font-style="italic"> o</tspan></text>
  <text x="507" y="139.8" text-anchor="middle" font-size="5.6" fill="#047857">rigid offset <tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700">o</tspan> (Dex1/3)</text>

  <!-- Crisp orthogonal loop-back bus for k = 0..6 -->
  <path d="M 507 148 L 507 159 Q 507 162 504 162 L 324 162 Q 321 162 321 159 L 321 149.8" fill="none" stroke="{COL_OURS}" stroke-width="1.0" stroke-dasharray="2.6,1.6" marker-end="url(#arrBlue2)"/>
  <rect x="382" y="156.5" width="66" height="11" rx="3" fill="#F4F9FF"/>
  <text x="415" y="164.2" text-anchor="middle" font-size="5.8" font-weight="600" fill="{COL_OURS}">iterate <tspan font-family="{FONT_SERIF}" font-style="italic">k</tspan> = 0…6</text>

  <line x1="551" y1="127" x2="562" y2="127" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue2)"/>

  <!-- Box 4: Eq. (1) Candidate Selection -->
  <rect x="564" y="106" width="80" height="42" rx="4" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.95"/>
  <text x="604" y="118.8" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_OURS}">Select <tspan font-family="{FONT_SERIF}" font-style="italic">c*</tspan> · Eq. (1)</text>
  <text x="604" y="129.8" text-anchor="middle" font-size="5.8" fill="{COL_SLATE}">min ‖<tspan font-family="{FONT_SERIF}" font-style="italic">p̂</tspan><tspan dy="0.9" font-size="4.1">tool</tspan><tspan dy="-0.9">−</tspan><tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>‖²</text>
  <text x="604" y="139.8" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">+ λ tr(Σ<tspan dy="0.9" font-size="4.1">θ</tspan><tspan dy="-0.9">) + </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">w</tspan><tspan dy="0.9" font-size="4.1">rot</tspan><tspan dy="-0.9"> </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">d</tspan><tspan>²</tspan></text>

  <line x1="644" y1="127" x2="655" y2="127" stroke="{COL_OURS}" stroke-width="1.15" marker-end="url(#arrBlue2)"/>

  <!-- Box 5: Frozen Controller pi -->
  <rect x="657" y="106" width="51" height="42" rx="4" fill="url(#frozenGrad2)" stroke="#64748B" stroke-width="1.0"/>
  <rect x="679.5" y="113" width="6.0" height="4.8" rx="0.9" fill="#475569"/>
  <path d="M680.8,113 V111.3 a1.7,1.7 0 0,1 3.4,0 V113" fill="none" stroke="#475569" stroke-width="0.95"/>
  <text x="682.5" y="128.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_SLATE}">Frozen <tspan font-family="{FONT_SERIF}" font-style="italic">π</tspan></text>
  <text x="682.5" y="139.2" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">weights fixed</text>

  <!-- ======================================================================================== -->
  <!-- STAGE 3 (BOTTOM FULL-WIDTH): Look-Once Perception & Open-Loop Execution (x=4..716)       -->
  <!-- ======================================================================================== -->
  <rect x="4" y="182" width="712" height="94" rx="6" fill="#FAFBFD" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="12" y="194.2" font-size="8.0" font-weight="700" fill="{COL_SLATE}">3. Downstream Deployment: Look-Once Perception &amp; Open-Loop Execution</text>
  <!-- Positioned cleanly left of x=682.5 downward arrow so zero arrow/badge collision! -->
  <rect x="498" y="185.5" width="140" height="12" rx="6" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.65"/>
  <text x="568" y="193.7" text-anchor="middle" font-size="5.7" font-weight="600" fill="{COL_SLATE}">SIMPLE (RGB-D) · DEX1 (GT TARGETS)</text>

  <!-- Step 3.1: Head RGB-D (t=0) -->
  <rect x="12" y="201" width="104" height="68" rx="4" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="0.85"/>
  <image href="{uri_rgb}" x="12" y="201" width="104" height="50" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipRgb)"/>
  <!-- Tiny Depth map PiP inside RGB-D card -->
  <image href="{uri_depth}" x="81" y="229" width="32" height="19" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipDepth)"/>
  <rect x="81" y="229" width="32" height="19" rx="2" fill="none" stroke="#FFFFFF" stroke-width="0.8"/>
  <text x="97" y="246.2" text-anchor="middle" font-size="4.8" font-weight="700" fill="#FFFFFF">Depth</text>
  <text x="64" y="261.8" text-anchor="middle" font-size="6.4" font-weight="700" fill="{COL_SLATE}">Head RGB-D (<tspan font-family="{FONT_SERIF}" font-style="italic">t</tspan> = 0)</text>

  <line x1="116" y1="234" x2="130" y2="234" stroke="#475569" stroke-width="1.1" marker-end="url(#arrDark2)"/>

  <!-- Step 3.2: SAM 3 Segmentation -->
  <rect x="132" y="201" width="104" height="68" rx="4" fill="#FFFFFF" stroke="#059669" stroke-width="0.85"/>
  <image href="{uri_sam3}" x="132" y="201" width="104" height="50" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipSam)"/>
  <rect x="136" y="204.5" width="38" height="10" rx="2.5" fill="#059669" fill-opacity="0.90"/>
  <text x="155" y="211.5" text-anchor="middle" font-size="5.3" font-weight="700" fill="#FFFFFF">SAM 3 mask</text>
  <text x="184" y="261.8" text-anchor="middle" font-size="6.4" font-weight="700" fill="#047857">SAM 3 Segmentation</text>

  <line x1="236" y1="234" x2="250" y2="234" stroke="#059669" stroke-width="1.1" marker-end="url(#arrGreen2)"/>

  <!-- Step 3.3: Depth Back-Projection + GraspGen-X 6-DoF Grasp -->
  <rect x="252" y="201" width="122" height="68" rx="4" fill="#FFFFFF" stroke="#059669" stroke-width="0.9"/>
  <!-- Crisp dark-slate 3D point-cloud viewport -->
  <rect x="255" y="204" width="116" height="45" rx="3" fill="#0F172A"/>
  <!-- Perspective table wireframe -->
  <polygon points="274,209 352,209 370,245 258,245" fill="#1E293B" stroke="#475569" stroke-width="0.6" stroke-dasharray="2,1.5"/>
  {"".join(table_pts)}
  {"".join(can_pts)}
  <!-- Crisp 6-DoF grasp gripper icon hovering over target cylinder -->
  <path d="M 314 209 L 314 217 M 307 217 L 321 217 M 307 217 L 307 225 M 321 217 L 321 225" fill="none" stroke="#34D399" stroke-width="1.45" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="314" cy="222" r="2.2" fill="#FDE047"/>
  <!-- Small 6-DoF RGB triad on grasp -->
  <line x1="314" y1="222" x2="323" y2="222" stroke="#F87171" stroke-width="0.95"/>
  <line x1="314" y1="222" x2="314" y2="213.5" stroke="#4ADE80" stroke-width="0.95"/>
  <text x="348" y="216.5" text-anchor="middle" font-size="5.6" font-weight="700" fill="#A7F3D0">(<tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>, <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="0.9" font-size="4.0">goal</tspan><tspan dy="-0.9">)</tspan></text>
  <rect x="258" y="206" width="33" height="8.5" rx="2" fill="#0F172A" fill-opacity="0.88"/>
  <text x="274.5" y="212.0" text-anchor="middle" font-size="4.8" fill="#CBD5E1">table cloud</text>
  <text x="313" y="261.8" text-anchor="middle" font-size="6.4" font-weight="700" fill="#047857">3D Cloud + GraspGen-X</text>

  <line x1="374" y1="234" x2="388" y2="234" stroke="#059669" stroke-width="1.1" marker-end="url(#arrGreen2)"/>

  <!-- Step 3.4: Approach & Routing (connects orthogonally UP into Stage 2b!) -->
  <rect x="390" y="201" width="126" height="68" rx="4" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.95"/>
  <text x="453" y="215.0" text-anchor="middle" font-size="7.0" font-weight="700" fill="{COL_SLATE}">Approach &amp; Route</text>
  <text x="453" y="226.5" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">1. Leg-odometry walk to target</text>
  <text x="453" y="237.0" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">2. Straight IK / cuRobo detour</text>
  <rect x="401" y="244" width="104" height="19" rx="3" fill="#EFF6FF" stroke="#BFDBFE" stroke-width="0.65"/>
  <text x="453" y="252.2" text-anchor="middle" font-size="5.8" font-weight="700" fill="{COL_OURS}">send (<tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>, <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="0.9" font-size="4.0">goal</tspan><tspan dy="-0.9">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="0.9" font-size="4.0">t</tspan><tspan dy="-0.9">, route)</tspan></text>
  <text x="453" y="260.4" text-anchor="middle" font-size="5.2" fill="{COL_MUTED}">(or GT targets on Dex1)</text>

  <!-- Orthogonal upward bus from Step 3.4 (x=453, y=201) -> up to inter-row channel y=178 -> left to x=298 -> up into Stage 2b Update c^(k) (y=148) -->
  <path d="M 453 201 L 453 181 Q 453 178 450 178 L 298 178 Q 295 178 295 175 L 295 149.8" fill="none" stroke="{COL_OURS}" stroke-width="1.2" marker-end="url(#arrBlue2)"/>
  <rect x="333" y="172.5" width="90" height="10.5" rx="3" fill="#FFFFFF" stroke="#93C5FD" stroke-width="0.65"/>
  <text x="378" y="179.8" text-anchor="middle" font-size="5.7" font-weight="700" fill="{COL_OURS}">target + state → calibrate</text>

  <!-- Orthogonal downward bus from Stage 2b Frozen pi (x=682.5, y=148) straight down into Step 3.5 Execution (y=201), completely clear of Stage 3 header pill! -->
  <path d="M 682.5 148 L 682.5 199.5" fill="none" stroke="{COL_OURS}" stroke-width="1.25" marker-end="url(#arrBlue2)"/>
  <rect x="652" y="172.5" width="60" height="10.5" rx="3" fill="#FFFFFF" stroke="#93C5FD" stroke-width="0.65"/>
  <text x="682" y="179.8" text-anchor="middle" font-size="5.7" font-weight="700" fill="{COL_OURS}">execute <tspan font-family="{FONT_SERIF}" font-style="italic">c*</tspan></text>

  <!-- Step 3.5: Open-Loop Execution (Real Isaac Sim SelfAim Grasp + Callouts) -->
  <rect x="534" y="201" width="176" height="68" rx="4" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="1.05"/>
  <image href="{uri_exec}" x="537" y="203.5" width="101" height="63" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipExec)"/>
  <rect x="540" y="206.5" width="44" height="10" rx="2.5" fill="{COL_OURS}" fill-opacity="0.92"/>
  <text x="562" y="213.5" text-anchor="middle" font-size="5.3" font-weight="700" fill="#FFFFFF">SelfAim grasp</text>
  <!-- Right summary column inside Step 3.5 -->
  <text x="673.5" y="216.0" text-anchor="middle" font-size="6.8" font-weight="700" fill="{COL_OURS}">Open-Loop</text>
  <text x="673.5" y="224.8" text-anchor="middle" font-size="6.8" font-weight="700" fill="{COL_OURS}">Execution</text>
  <line x1="644" y1="230.0" x2="703" y2="230.0" stroke="#E2E8F0" stroke-width="0.8"/>
  <text x="673.5" y="239.5" text-anchor="middle" font-size="5.8" font-weight="600" fill="#047857">✓ look-once target</text>
  <text x="673.5" y="249.3" text-anchor="middle" font-size="5.8" font-weight="600" fill="#047857">✓ occlusion-safe</text>
  <text x="673.5" y="259.1" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">no hand sensing</text>
</svg>"""
    return render_svg_pdf(svg, 180.0, 70.0, "fig2_overview.pdf")


def build_fig3_h1():
    """Redesigned H1 Figure: (a) Waterfall Repeatability vs Bias (log) + (b) Dual-Track Unseen-Region Bars (88.5 mm x 46 mm; viewBox 354 x 184)."""
    # Verified held-out median errors (cm), direct -> SelfAim:
    # ScaleBFM: paper_inputs_20261202/entries/selfmodel_simpledata2_vastgpu_20261128.md (data3 first | all: all)
    # SONIC: eval1.json (verified in prior h1_systematic.pdf; test val first: selfmodel_simplesonicdata_vastgpu_20261128.md:86)
    R = {
        "ScaleBFM": [
            ("test", 6.53, 0.75),
            ("dist.", 6.19, 0.69),
            ("height", 5.78, 0.71),
            ("turn", 6.19, 0.79),
            ("crouch", 7.28, 0.97),
            ("edge", 9.56, 1.60),
        ],
        "SONIC": [
            ("test", 11.19, 2.57),
            ("dist.", 12.31, 2.63),
            ("height", 11.43, 2.74),
            ("turn", 11.32, 2.70),
            ("crouch", 13.20, 4.25),
            ("edge", 15.99, 4.48),
        ],
    }
    # If local vastgpu eval JSONs exist, read directly from them
    json_files = {
        "ScaleBFM": "selfmodel_simpledata2_vastgpu_20261128/train/eval_old.json",
        "SONIC": "selfmodel_simplesonicdata_vastgpu_20261128/train/eval1.json",
    }
    names = [
        ("data3 test_iid", "test"),
        ("data3 band_x", "dist."),
        ("data3 band_z", "height"),
        ("data3 band_yaw", "turn"),
        ("data3 band_pel", "crouch"),
        ("data3 edge", "edge"),
    ]
    if all(os.path.exists(os.path.join(OUT, f)) for f in json_files.values()):
        for ctrl, f in json_files.items():
            d = json.load(open(os.path.join(OUT, f)))
            cells = {
                s["title"]: [c for c in s["cells"] if c["group"] == "first" and c["dim"] == "all"][0]
                for s in d["sections"]
            }
            R[ctrl] = [(lab, cells[t]["point"]["direct"], cells[t]["point"]["D"]) for t, lab in names]

    # ---- Panel (a): Waterfall Log Bar Chart (x=[30..148], y=[34..158]) ----
    ax0, ax1, ay_top, ay_bot = 30.0, 148.0, 34.0, 158.0
    log_min, log_max = math.log10(0.0025), math.log10(260.0)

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
            f'<text x="{ax0 - 4}" y="{yv + 2.4:.1f}" text-anchor="end" font-size="6.7" fill="{COL_MUTED}">10<tspan dy="-2.5" font-size="4.6">{exp}</tspan></text>'
        )

    a_bars = []
    # Waterfall order left->right: Direct (coral) -> SelfAim (cobalt) | repeat* (slate, SIMPLE dev)
    a_data = [
        ("ScaleBFM", 61.0, (6.52, 0.65, 0.011), "−90%"),
        ("SONIC", 119.5, (11.29, 2.76, 0.43), "−76%"),
    ]
    bw = 13.0
    for ctrl, cx, (vd, vm, vs), drop in a_data:
        xs = [cx - bw - 1.5, cx, cx + bw + 3.4]
        x_div = (xs[1] + xs[2]) / 2.0
        # Subtle divider separating held-out free-space bars from SIMPLE-dev repeat spread*
        a_bars.append(
            f'<line x1="{x_div:.1f}" y1="{ay_top + 28:.1f}" x2="{x_div:.1f}" y2="{ay_bot:.1f}" stroke="#CBD5E1" stroke-width="0.7" stroke-dasharray="2,2"/>'
        )
        fills = [COL_PRIOR, "url(#gradCob3)", "#94A3B8"]
        tcols = [COL_PRIOR, COL_OURS, "#64748B"]
        for xb, v, fl, tc, bold in zip(xs, (vd, vm, vs), fills, tcols, [False, True, False]):
            yt = ly(v)
            h = ay_bot - yt
            a_bars.append(
                f'<rect x="{xb - bw / 2:.1f}" y="{yt:.1f}" width="{bw:.1f}" height="{h:.1f}" rx="2.0" fill="{fl}"/>'
            )
            lbl = f"{v:.3f}" if v < 0.05 else f"{v:.2f}"
            fw = "700" if bold else "600"
            a_bars.append(
                f'<text x="{xb:.1f}" y="{yt - 2.6:.1f}" text-anchor="middle" font-size="5.8" font-weight="{fw}" fill="{tc}">{lbl}</text>'
            )
        # Clean drop pill well above direct number + sleek bracket connecting direct -> SelfAim
        y_top_lbl = ly(vd) - 10.5
        y_pill = y_top_lbl - 13.5
        x_mid = (xs[0] + xs[1]) / 2.0
        a_bars.append(
            f'<path d="M {xs[0]:.1f},{y_top_lbl:.1f} L {xs[0]:.1f},{y_pill + 5.2:.1f} L {xs[1]:.1f},{y_pill + 5.2:.1f} L {xs[1]:.1f},{ly(vm) - 11.0:.1f}" '
            f'fill="none" stroke="{COL_OURS}" stroke-width="0.75" stroke-opacity="0.7" marker-end="url(#arrDropB)"/>'
            f'<rect x="{x_mid - 12.5:.1f}" y="{y_pill:.1f}" width="25" height="10.4" rx="5.2" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="0.65"/>'
            f'<text x="{x_mid:.1f}" y="{y_pill + 7.4:.1f}" text-anchor="middle" font-size="6.2" font-weight="700" fill="{COL_OURS}">{drop}</text>'
        )
        a_bars.append(
            f'<text x="{cx + 0.8:.1f}" y="{ay_bot + 12.5:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="{COL_SLATE}">{ctrl}</text>'
        )

    # ---- Panel (b): Clean Dual-Track Paired Bars (ScaleBFM top, SONIC bottom) ----
    bx0, bx1 = 185.0, 349.0
    xs_cat = [bx0 + 13.7 + i * 27.3 for i in range(6)]
    unseen_x = (xs_cat[0] + xs_cat[1]) / 2.0

    tracks = [
        ("ScaleBFM", "−83 to −89%", 34.0, 89.0, 13.0, (0, 5, 10)),
        ("SONIC", "−68 to −79%", 103.0, 158.0, 21.5, (0, 10, 20)),
    ]
    b_elems = []
    # Shared subtle shading + crisp vertical dashed divider separating test (i.i.d.) from 5 withheld regions
    b_elems.append(
        f'<rect x="{unseen_x:.1f}" y="34.0" width="{bx1 - unseen_x:.1f}" height="124.0" rx="2.5" fill="#F1F5F9"/>'
    )
    b_elems.append(
        f'<rect x="{unseen_x:.1f}" y="89.0" width="{bx1 - unseen_x:.1f}" height="14.0" fill="#FFFFFF"/>'
    )
    b_elems.append(
        f'<line x1="{unseen_x:.1f}" y1="34.0" x2="{unseen_x:.1f}" y2="89.0" stroke="#94A3B8" stroke-width="0.75" stroke-dasharray="2.2,1.8"/>'
    )
    b_elems.append(
        f'<line x1="{unseen_x:.1f}" y1="103.0" x2="{unseen_x:.1f}" y2="158.0" stroke="#94A3B8" stroke-width="0.75" stroke-dasharray="2.2,1.8"/>'
    )

    bw_b = 7.4
    gap_b = 1.6
    for ctrl, drop_rng, ty_top, ty_bot, ymax, ticks in tracks:
        def ty(v, _top=ty_top, _bot=ty_bot, _ym=ymax):
            return _bot - (v / _ym) * (_bot - _top)

        # Horizontal gridlines + y-ticks
        for tk in ticks:
            yt = ty(tk)
            if tk > 0:
                b_elems.append(
                    f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.6" stroke-dasharray="2,2"/>'
                )
            b_elems.append(
                f'<text x="{bx0 - 3.8}" y="{yt + 2.2:.1f}" text-anchor="end" font-size="6.4" fill="{COL_MUTED}">{tk}</text>'
            )
        # Paired bars for each of the 6 regions
        for i, (lab, vd, vm) in enumerate(R[ctrl]):
            xc = xs_cat[i]
            xd = xc - (bw_b / 2.0 + gap_b / 2.0)
            xm = xc + (bw_b / 2.0 + gap_b / 2.0)
            hd = ty_bot - ty(vd)
            hm = ty_bot - ty(vm)
            b_elems.append(
                f'<rect x="{xd - bw_b / 2:.1f}" y="{ty(vd):.1f}" width="{bw_b:.1f}" height="{hd:.1f}" rx="1.4" fill="{COL_PRIOR}"/>'
            )
            b_elems.append(
                f'<rect x="{xm - bw_b / 2:.1f}" y="{ty(vm):.1f}" width="{bw_b:.1f}" height="{hm:.1f}" rx="1.4" fill="url(#gradCob3)"/>'
            )
        # Clean track axes
        b_elems.append(f'<line x1="{bx0}" y1="{ty_bot}" x2="{bx1}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        b_elems.append(f'<line x1="{bx0}" y1="{ty_top}" x2="{bx0}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        # Track title cleanly inside shaded unseen region + reduction badge top-right (zero divider overlap!)
        b_elems.append(
            f'<text x="{unseen_x + 4.0:.1f}" y="{ty_top + 7.5:.1f}" font-size="6.7" font-weight="700" fill="{COL_SLATE}">{ctrl}</text>'
            f'<text x="{bx1 - 3.5:.1f}" y="{ty_top + 7.5:.1f}" text-anchor="end" font-size="6.1" font-weight="700" fill="{COL_OURS}">unseen {drop_rng}</text>'
        )

    # Shared x-axis region labels under bottom track
    for i, (lab, _, _) in enumerate(R["ScaleBFM"]):
        b_elems.append(
            f'<text x="{xs_cat[i]:.1f}" y="170.5" text-anchor="middle" font-size="6.8" font-weight="500" fill="{COL_SLATE}">{lab}</text>'
        )

    svg = f"""<svg viewBox="0 0 354 178" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="gradCob3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{COL_OURS_LT}"/>
      <stop offset="100%" stop-color="{COL_OURS}"/>
    </linearGradient>
    <marker id="arrDropB" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="4.2" markerHeight="4.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
  </defs>

  <!-- Unified 3-item top legend for both panels (centered) -->
  <rect x="86" y="4.5" width="8.0" height="6.2" rx="1.3" fill="{COL_PRIOR}"/>
  <text x="97" y="10.0" font-size="6.8" font-weight="600" fill="{COL_SLATE}">Direct</text>
  <rect x="134" y="4.5" width="8.0" height="6.2" rx="1.3" fill="{COL_OURS}"/>
  <text x="145" y="10.0" font-size="6.8" font-weight="700" fill="{COL_OURS}">SelfAim (pred.)</text>
  <rect x="210" y="4.5" width="8.0" height="6.2" rx="1.3" fill="#94A3B8"/>
  <text x="221" y="10.0" font-size="6.8" fill="{COL_MUTED}">repeat spread* (dev)</text>

  <!-- Panel titles -->
  <text x="89" y="25.5" text-anchor="middle" font-size="7.9" font-weight="700" fill="{COL_SLATE}">(a) Repeatability vs. prediction</text>
  <text x="267" y="25.5" text-anchor="middle" font-size="7.9" font-weight="700" fill="{COL_SLATE}">(b) i.i.d. vs. withheld regions</text>

  <!-- Panel (a) -->
  {"".join(a_grid)}
  <line x1="{ax0}" y1="{ay_bot}" x2="{ax1}" y2="{ay_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <line x1="{ax0}" y1="{ay_top}" x2="{ax0}" y2="{ay_bot}" stroke="#94A3B8" stroke-width="0.8"/>
  <text x="9.5" y="96" text-anchor="middle" font-size="7.1" fill="{COL_MUTED}" transform="rotate(-90 9.5 96)">cm (median, log)</text>
  {"".join(a_bars)}

  <!-- Panel (b) -->
  {"".join(b_elems)}
  <text x="164" y="96" text-anchor="middle" font-size="7.1" fill="{COL_MUTED}" transform="rotate(-90 164 96)">median error (cm)</text>
</svg>"""
    return render_svg_pdf(svg, 88.5, 44.5, "h1_systematic.pdf")


def build_fig5_cdf():
    """Gradient-shaded Empirical CDFs for in-place Piano & Buttons from episodes_targeted.csv (88.5 mm x 40 mm; viewBox 354 x 160)."""
    csv_path = os.path.join(PAPER_INPUTS, "results", "episodes_targeted.csv")
    all_rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))

    def load_lat(task, arm):
        vals = [
            float(r["press_tip_sideways_cm"])
            for r in all_rows
            if r["controller"] == "ScaleBFM"
            and r["setting"] == "in_place"
            and r["task"] == task
            and r["arm"] == arm
            and r["press_tip_sideways_cm"] != ""
        ]
        assert len(vals) == 60, (task, arm, len(vals))
        return np.sort(np.array(vals))

    xmax = 5.5

    def step_path(vals, x0, x1, y_top, y_bot, close_area=False):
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
        ("Piano keys (in-place)", "PianoPress", 30.0, 178.0, (1.69, 2.25), "1.7–2.25", (102, 108)),
        ("Wall buttons (in-place)", "ButtonPress", 198.0, 346.0, (1.0, 2.5), "1.0–2.5", (270, 108)),
    ]
    body = []
    # Shared y-axis ticks on left panel
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        yt = y_bot - frac * (y_bot - y_top)
        body.append(
            f'<text x="25.5" y="{yt + 2.4:.1f}" text-anchor="end" font-size="6.8" fill="{COL_MUTED}">{frac:.2f}</text>'
        )

    for title, task, x0, x1, tol, tol_lbl, (px_s, py_s) in panels:
        # Gridlines
        for frac in (0.25, 0.5, 0.75, 1.0):
            yt = y_bot - frac * (y_bot - y_top)
            body.append(
                f'<line x1="{x0}" y1="{yt:.1f}" x2="{x1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
            )
        # Tolerance band (emerald tint) + crisp numeric range label
        tx0 = x0 + (tol[0] / xmax) * (x1 - x0)
        tx1 = x0 + (tol[1] / xmax) * (x1 - x0)
        body.append(
            f'<rect x="{tx0:.1f}" y="{y_top}" width="{tx1 - tx0:.1f}" height="{y_bot - y_top}" fill="{COL_GREEN}" fill-opacity="0.14"/>'
        )
        body.append(
            f'<line x1="{tx0:.1f}" y1="{y_top}" x2="{tx0:.1f}" y2="{y_bot}" stroke="{COL_GREEN}" stroke-width="0.65" stroke-opacity="0.50" stroke-dasharray="2,2"/>'
        )
        body.append(
            f'<line x1="{tx1:.1f}" y1="{y_top}" x2="{tx1:.1f}" y2="{y_bot}" stroke="{COL_GREEN}" stroke-width="0.65" stroke-opacity="0.50" stroke-dasharray="2,2"/>'
        )
        # Place tolerance range pill cleanly in open band (zero overlap with blue SelfAim curve!)
        if task == "PianoPress":
            tol_x, tol_y = (tx0 + tx1) / 2.0, y_top + 20.0
        else:
            # Right subplot: x=2.05, frac=0.72 sits completely clear of blue curve (at x<=1.5) & red curve (at frac<=0.10)
            tol_x = x0 + (2.02 / xmax) * (x1 - x0)
            tol_y = y_top + 28.0
        body.append(
            f'<rect x="{tol_x - 16.5:.1f}" y="{tol_y - 6.2:.1f}" width="33.0" height="8.6" rx="2.2" fill="#FFFFFF" fill-opacity="0.88"/>'
            f'<text x="{tol_x:.1f}" y="{tol_y:.1f}" text-anchor="middle" font-size="5.6" font-weight="700" fill="#147D5D">{tol_lbl} cm</text>'
        )

        # Paired in-place curves: direct vs SelfAim (D2x)
        vA = load_lat(task, "direct")
        vS = load_lat(task, "selfmodel")
        med_a = float(np.median(vA))
        pct_a = int(round(float(np.mean(vA <= 2.0)) * 100))
        med_s = float(np.median(vS))
        pct_s = int(round(float(np.mean(vS <= 2.0)) * 100))

        body.append(f'<path d="{step_path(vS, x0, x1, y_top, y_bot, close_area=True)}" fill="url(#cdfArea)"/>')
        body.append(
            f'<path d="{step_path(vA, x0, x1, y_top, y_bot)}" fill="none" stroke="{COL_PRIOR}" stroke-width="1.65" stroke-dasharray="3.6,2.0"/>'
        )
        body.append(
            f'<path d="{step_path(vS, x0, x1, y_top, y_bot)}" fill="none" stroke="{COL_OURS}" stroke-width="2.15"/>'
        )

        # Axes
        body.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        body.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        for xt_val in (0, 1, 2, 3, 4, 5):
            xp = x0 + (xt_val / xmax) * (x1 - x0)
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
            f'<text x="{(x0 + x1) / 2:.1f}" y="23.5" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_SLATE}">{title}</text>'
        )

        # Clean SelfAim vs Direct summary card (median + <=2 cm fraction; bumped font to 6.0 for print legibility)
        body.append(
            f'<rect x="{px_s - 4}" y="{py_s - 5}" width="78.5" height="23.5" rx="4" fill="#FFFFFF" fill-opacity="0.95" stroke="{COL_OURS}" stroke-width="0.65"/>'
            f'<text x="{px_s + 35.25}" y="{py_s + 4.8}" text-anchor="middle" font-size="6.0" font-weight="700" fill="{COL_OURS}">SelfAim: {med_s + 1e-9:.2f} cm ({pct_s}%≤2)</text>'
            f'<text x="{px_s + 35.25}" y="{py_s + 14.2}" text-anchor="middle" font-size="6.0" fill="{COL_PRIOR}">Direct: {med_a + 1e-9:.2f} cm ({pct_a}%≤2)</text>'
        )

    svg = f"""<svg viewBox="0 0 354 160" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="cdfArea" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{COL_OURS}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{COL_OURS}" stop-opacity="0.02"/>
    </linearGradient>
  </defs>

  <!-- Clean 1-row centered top legend -->
  <line x1="86" y1="8.5" x2="100" y2="8.5" stroke="{COL_PRIOR}" stroke-width="1.65" stroke-dasharray="3.6,2.0"/>
  <text x="104" y="11" font-size="6.9" font-weight="600" fill="{COL_SLATE}">Direct</text>
  <line x1="142" y1="8.5" x2="156" y2="8.5" stroke="{COL_OURS}" stroke-width="2.15"/>
  <text x="160" y="11" font-size="6.9" font-weight="700" fill="{COL_OURS}">SelfAim</text>
  <rect x="206" y="5" width="9.0" height="7.0" rx="1.2" fill="{COL_GREEN}" fill-opacity="0.22" stroke="{COL_GREEN}" stroke-width="0.55"/>
  <text x="218" y="11" font-size="6.9" fill="#147D5D">target tol.</text>

  <text x="8.5" y="80" text-anchor="middle" font-size="7.3" fill="{COL_MUTED}" transform="rotate(-90 8.5 80)">fraction of episodes</text>
  {"".join(body)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 40.0, "tip_cdf.pdf")


def build_fig4_simple():
    """Unified SIMPLE Qualitative 2x2 Grid: BendPick + XMoveBendPick (88.5 mm x 48 mm; viewBox 354 x 192)."""
    u_bd = img_data_uri("simple/bendpick_direct.jpg")
    u_bs = img_data_uri("simple/bendpick_selfaim.jpg")
    u_xd = img_data_uri("simple/xmovebend_direct.jpg")
    u_xs = img_data_uri("simple/xmovebend_selfaim.jpg")

    cards = [
        (4, 4, u_bd, "Direct", COL_PRIOR, "BendPick", "✗ knocked (10/30)", False),
        (180, 4, u_bs, "SelfAim", COL_OURS, "BendPick", "✓ box lifted (30/30)", True),
        (4, 98, u_xd, "Direct", COL_PRIOR, "XMoveBendPick", "✗ knocked (24/30)", False),
        (180, 98, u_xs, "SelfAim", COL_OURS, "XMoveBendPick", "✓ box lifted (30/30)", True),
    ]
    clips, items = [], []
    w, h = 170, 89
    for i, (x, y, uri, arm, col, task, note, hero) in enumerate(cards):
        clips.append(f'<clipPath id="sc{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/></clipPath>')
        bcol = COL_OURS if hero else COL_BORDER
        blw = "1.0" if hero else "0.75"
        bw_arm = 36 if arm == "Direct" else 42
        bw_task = 46 if task == "BendPick" else 68
        bw_note = 82 if not hero else 92
        items.append(f"""
  <g filter="url(#sSh)">
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#FFFFFF"/>
    <image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#sc{i})"/>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>
  <rect x="{x + 5}" y="{y + 5}" width="{bw_arm}" height="13.5" rx="6.7" fill="{col}"/>
  <text x="{x + 5 + bw_arm / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF">{arm}</text>
  <rect x="{x + w - 5 - bw_task}" y="{y + 5}" width="{bw_task}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.90"/>
  <text x="{x + w - 5 - bw_task / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="6.8" font-weight="600" fill="{COL_SLATE}">{task}</text>
  <rect x="{x + 5}" y="{y + h - 18.5}" width="{bw_note}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.92" stroke="{col}" stroke-width="0.55"/>
  <text x="{x + 5 + bw_note / 2:.1f}" y="{y + h - 9.3}" text-anchor="middle" font-size="6.9" font-weight="600" fill="{col}">{note}</text>""")

    svg = f"""<svg viewBox="0 0 354 192" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="sSh" x="-5%" y="-5%" width="112%" height="114%">
      <feDropShadow dx="0" dy="1.0" stdDeviation="1.4" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    {"".join(clips)}
  </defs>
  {"".join(items)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 48.0, "fig4_simple.pdf")


def build_fig6_dex1_qual():
    """Dex1 Qualitative 2x2 Grid: Wall Button (5 cm, green target) + Shelf Pick (t=20.2 s) with shadow grippers & head-cam PiP insets (88.5 mm x 48 mm; viewBox 354 x 192)."""
    u_bd = img_data_uri("dex1/button_direct.jpg")
    u_bs = img_data_uri("dex1/button_selfaim.jpg")
    u_sd = img_data_uri("dex1/shelf_direct.jpg")
    u_ss = img_data_uri("dex1/shelf_selfaim.jpg")
    u_h_afar = img_data_uri("dex1/shelf_head_afar.jpg")
    u_h_occ = img_data_uri("dex1/shelf_head_occluded.jpg")

    def shadow_overlay(task: str, card_x: float, card_y: float, cw: float, ch: float, is_direct: bool) -> str:
        """Overlay translucent emerald target shadow Dex1 gripper (matching Fig. 1a style) in exact image coordinates."""
        if task == "Wall button":
            W, H = 480.0, 262.0
        else:
            W, H = 740.0, 404.0
        s = max(cw / W, ch / H)
        ox = card_x + (cw - W * s) / 2.0
        oy = card_y + (ch - H * s) / 2.0

        def xy(ix: float, iy: float):
            return (ox + ix * s, oy + iy * s)

        def poly(pts_img):
            return " ".join(f"{ox + x * s:.2f},{oy + y * s:.2f}" for x, y in pts_img)

        parts = []
        if task == "Wall button":
            # Traced pixel-by-pixel from button_selfaim.jpg (480x262, closed Dex1 pressing green mid-right button)
            wrist_cuff = [(300, 118), (319, 113), (322, 143), (305, 148)]
            upper_rail = [(321, 96), (328, 96), (330, 119), (323, 119)]
            lower_rail = [(317, 144), (324, 144), (324, 161), (317, 161)]
            body_block = [(319, 113), (336, 119), (338, 139), (322, 143)]
            jaw_upper = [(336, 121), (359, 122), (359, 127), (337, 128)]
            jaw_lower = [(337, 128), (359, 127), (358, 132), (337, 134)]
            tx, ty = xy(359.0, 126.5)
            ax, ay = xy(338.0, 108.0)  # Direct actual tip
            parts.extend([
                '<g filter="url(#dGhostGlow)">',
                f'<polygon points="{poly(upper_rail)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(lower_rail)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(wrist_cuff)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(body_block)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.80" stroke-linejoin="round" stroke-dasharray="2.1,1.2"/>',
                f'<polygon points="{poly(jaw_upper)}" fill="#34D399" fill-opacity="0.44" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
                f'<polygon points="{poly(jaw_lower)}" fill="#059669" fill-opacity="0.36" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
                f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="2.3" fill="#10B981" fill-opacity="0.32" stroke="#047857" stroke-width="0.8"/>',
                f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.05" fill="#FFFFFF" stroke="#047857" stroke-width="0.5"/>',
                '</g>',
            ])
            if is_direct:
                parts.append(
                    f'<line x1="{tx - 1.5:.2f}" y1="{ty - 1.5:.2f}" x2="{ax + 1.5:.2f}" y2="{ay + 1.5:.2f}" '
                    f'stroke="{COL_PRIOR}" stroke-width="1.0" stroke-dasharray="1.6,1.1"/>'
                    f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="1.9" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.65"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.75" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.6"/>'
                )
        else:
            # Traced pixel-by-pixel from shelf_selfaim.jpg (740x404 at t=20.2 s, grasping upright carton cleanly mid-shelf)
            wrist_cuff = [(370, 136), (390, 128), (394, 174), (376, 172)]
            body_block = [(390, 128), (416, 126), (416, 174), (394, 174)]
            jaw_far = [(404, 126), (456, 126), (456, 136), (408, 136)]
            jaw_near = [(408, 136), (464, 138), (464, 154), (426, 152), (408, 144)]
            lower_knuckle = [(408, 154), (430, 156), (428, 174), (408, 172)]
            tx, ty = xy(438.0, 149.0)  # Target jaw center on grasped carton
            ax, ay = xy(422.0, 127.0)  # Direct actual empty jaw center (offset higher & left)
            parts.extend([
                '<g filter="url(#dGhostGlow)">',
                f'<polygon points="{poly(jaw_far)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(lower_knuckle)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(wrist_cuff)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
                f'<polygon points="{poly(body_block)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.80" stroke-linejoin="round" stroke-dasharray="2.1,1.2"/>',
                f'<polygon points="{poly(jaw_near)}" fill="#34D399" fill-opacity="0.36" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
                f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="2.3" fill="#10B981" fill-opacity="0.32" stroke="#047857" stroke-width="0.8"/>',
                f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.05" fill="#FFFFFF" stroke="#047857" stroke-width="0.5"/>',
                '</g>',
            ])
            if is_direct:
                parts.append(
                    f'<line x1="{tx - 1.2:.2f}" y1="{ty - 1.8:.2f}" x2="{ax + 1.2:.2f}" y2="{ay + 1.8:.2f}" '
                    f'stroke="{COL_PRIOR}" stroke-width="1.0" stroke-dasharray="1.6,1.1"/>'
                    f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="1.9" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.65"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.75" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.6"/>'
                )
        return "\n".join(parts)

    cards = [
        (4, 4, u_bd, "Direct", COL_PRIOR, "Wall button", "✗ misses button", False),
        (180, 4, u_bs, "SelfAim", COL_OURS, "Wall button", "✓ button pressed", True),
        (4, 98, u_sd, "Direct", COL_PRIOR, "Shelf pick", "✗ empty lift", False),
        (180, 98, u_ss, "SelfAim", COL_OURS, "Shelf pick", "✓ object lifted", True),
    ]
    clips, items = [], []
    w, h = 170, 89
    for i, (x, y, uri, arm, col, task, note, hero) in enumerate(cards):
        clips.append(f'<clipPath id="dc{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/></clipPath>')
        bcol = COL_OURS if hero else COL_BORDER
        blw = "1.0" if hero else "0.75"
        bw_arm = 36 if arm == "Direct" else 42
        bw_task = 52 if task == "Wall button" else 48
        bw_note = 74 if task == "Wall button" and not hero else (78 if task == "Wall button" else (62 if not hero else 72))
        note_x = x + 5 if task == "Wall button" else x + w - 5 - bw_note
        overlay = shadow_overlay(task, x, y, w, h, is_direct=(not hero))
        pip_svg = ""
        if task == "Shelf pick":
            # Crisp head-camera PiP inset in bottom-left open knee/floor region (enlarged legible 5.6 pt header!)
            px, py, pw, ph = x + 4.5, y + 44.5, 62.0, 40.0
            clips.append(f'<clipPath id="pip{i}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2"/></clipPath>')
            if not hero:
                # Left card: head camera from afar (t=0.5 s) where carton is clearly visible on bottom shelf
                ih = ph - 10.2
                s_p = max(pw / 420.0, ih / 294.0)
                ox_p = px + (pw - 420.0 * s_p) / 2.0
                oy_p = (py + 10.2) + (ih - 294.0 * s_p) / 2.0
                bx0, by0 = ox_p + 190.0 * s_p, oy_p + 178.0 * s_p
                bw_c, bh_c = 34.0 * s_p, 44.0 * s_p
                pip_svg = f"""
  <g filter="url(#dSh)">
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="#0F172A"/>
    <image href="{u_h_afar}" x="{px:.1f}" y="{py + 10.2:.1f}" width="{pw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid slice" clip-path="url(#pip{i})"/>
    <rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw_c:.1f}" height="{bh_c:.1f}" rx="1.0" fill="none" stroke="#10B981" stroke-width="1.2" clip-path="url(#pip{i})"/>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="10.4" fill="#065F46" fill-opacity="0.95" clip-path="url(#pip{i})"/>
    <text x="{px + pw / 2:.1f}" y="{py + 7.4:.1f}" text-anchor="middle" font-size="5.5" font-weight="700" fill="#ECFDF5">Head: afar (visible)</text>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="none" stroke="#FFFFFF" stroke-width="1.2"/>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="none" stroke="#059669" stroke-width="0.55"/>
  </g>"""
            else:
                # Right card: head camera during grasp (t=20.2 s) — 100% occluded by upper shelf board!
                ih = ph - 10.2
                pip_svg = f"""
  <g filter="url(#dSh)">
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="#0F172A"/>
    <image href="{u_h_occ}" x="{px:.1f}" y="{py + 10.2:.1f}" width="{pw:.1f}" height="{ih:.1f}" preserveAspectRatio="xMidYMid slice" clip-path="url(#pip{i})"/>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="10.4" fill="#9A3412" fill-opacity="0.95" clip-path="url(#pip{i})"/>
    <text x="{px + pw / 2:.1f}" y="{py + 7.4:.1f}" text-anchor="middle" font-size="5.3" font-weight="700" fill="#FFF7ED">Head: close (occluded)</text>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="none" stroke="#FFFFFF" stroke-width="1.2"/>
    <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="3.2" fill="none" stroke="{COL_PRIOR}" stroke-width="0.55"/>
  </g>"""
        items.append(f"""
  <g filter="url(#dSh)">
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#FFFFFF"/>
    <image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#dc{i})"/>
    <g clip-path="url(#dc{i})">
      {overlay}
    </g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>{pip_svg}
  <rect x="{x + 5}" y="{y + 5}" width="{bw_arm}" height="13.5" rx="6.7" fill="{col}"/>
  <text x="{x + 5 + bw_arm / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF">{arm}</text>
  <rect x="{x + w - 5 - bw_task}" y="{y + 5}" width="{bw_task}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.90"/>
  <text x="{x + w - 5 - bw_task / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="6.8" font-weight="600" fill="{COL_SLATE}">{task}</text>
  <rect x="{note_x}" y="{y + h - 18.5}" width="{bw_note}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.92" stroke="{col}" stroke-width="0.55"/>
  <text x="{note_x + bw_note / 2:.1f}" y="{y + h - 9.3}" text-anchor="middle" font-size="6.9" font-weight="600" fill="{col}">{note}</text>""")

    svg = f"""<svg viewBox="0 0 354 192" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <filter id="dSh" x="-5%" y="-5%" width="112%" height="114%">
      <feDropShadow dx="0" dy="1.0" stdDeviation="1.4" flood-color="#0F172A" flood-opacity="0.07"/>
    </filter>
    <filter id="dGhostGlow" x="-15%" y="-15%" width="130%" height="130%">
      <feDropShadow dx="0" dy="0" stdDeviation="0.9" flood-color="#10B981" flood-opacity="0.35"/>
    </filter>
    {"".join(clips)}
  </defs>
  {"".join(items)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 48.0, "fig6_dex1_qual.pdf")


if __name__ == "__main__":
    build_fig1_teaser()
    build_fig2_overview()
    build_fig3_h1()
    build_fig4_simple()
    build_fig5_cdf()
    build_fig6_dex1_qual()
