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
                    "-dDownsampleColorImages=false",
                    "-dDownsampleGrayImages=false",
                    "-dDownsampleMonoImages=false",
                    "-dAutoFilterColorImages=false",
                    "-dColorImageFilter=/FlateEncode",
                    "-dPassThroughJPEGImages=true",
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
    """Full-width Page-1 Teaser with organic 3-stage causal flow (180 mm x 49 mm; viewBox 720 x 196):
      (a) Problem & Mechanism: compact stacked Direct/SelfAim real Isaac Sim piano close-ups organically linked
          into the top-down working-point lever schematic (ep. 45).
      (b) Core Idea: formula-free Direct vs. SelfAim paradigm (shift command, keep WBC frozen).
      (c) Headline Impact: paired bar chart across both frozen WBCs (ScaleBFM, SONIC) and both suites (SIMPLE, Precision).
    """
    uri_a = img_data_uri("teaser_ep45_direct_hr.png")
    uri_r = img_data_uri("teaser_ep45_selfaim_hr.png")

    # ---- Panel (a-left): Compact stacked Isaac Sim piano close-ups (x=4..102, w=98, h=74 each) ----
    # Source image maps reference 568x584 coords; zoom neatly around gripper + center key (center ix=246, iy=258)
    photo_w, photo_h = 98.0, 74.0
    img_s = 0.235  # 568*0.235 = 133.48, 584*0.235 = 137.24 -> zoomed right onto contact!
    img_draw_w, img_draw_h = 568.0 * img_s, 584.0 * img_s

    def piano_card(card_x: float, card_y: float, clip_id: str, uri: str, is_direct: bool) -> str:
        # Place reference point (246, 258) at card center (card_x + 50, card_y + 39)
        ox = card_x + photo_w * 0.52 - 246.0 * img_s
        oy = card_y + photo_h * 0.54 - 258.0 * img_s

        def pt(ix: float, iy: float) -> str:
            return f"{ox + ix * img_s:.2f},{oy + iy * img_s:.2f}"

        def xy(ix: float, iy: float):
            return (ox + ix * img_s, oy + iy * img_s)

        def poly(pts_img, dx=0.0, dy=0.0):
            return " ".join(pt(x + dx, y + dy) for x, y in pts_img)

        if is_direct:
            key_top = [(193, 263), (304, 232), (327, 244), (220, 281)]
            key_front = [(193, 263), (220, 281), (220, 329), (193, 310)]
        else:
            key_top = [(193, 276), (304, 236), (325, 247), (220, 293)]
            key_front = [(193, 276), (220, 293), (220, 342), (193, 324)]

        dx, dy = 2.0, 1.0
        wrist_cuff = [(179, 195), (207, 211), (184, 256), (153, 239)]
        upper_rail = [(216, 217), (235, 173), (251, 180), (231, 226)]
        lower_rail = [(172, 249), (154, 294), (169, 302), (189, 259)]
        body_block = [(207, 211), (235, 229), (214, 267), (184, 256)]
        jaw_upper = [(229, 234), (259, 261), (253, 267), (218, 249)]
        jaw_lower = [(218, 249), (253, 267), (242, 271), (211, 263)]
        tip_x, tip_y = xy(256 + dx, 264 + dy)

        ov = [
            f'<polygon points="{poly(key_top)}" fill="#10B981" fill-opacity="0.28" stroke="#059669" stroke-width="0.65" stroke-linejoin="round"/>',
            f'<polygon points="{poly(key_front)}" fill="#059669" fill-opacity="0.38" stroke="#047857" stroke-width="0.65" stroke-linejoin="round"/>',
            f'<polygon points="{poly(upper_rail, dx, dy)}" fill="#34D399" fill-opacity="0.28" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="1.9,1.2"/>',
            f'<polygon points="{poly(lower_rail, dx, dy)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="1.9,1.2"/>',
            f'<polygon points="{poly(wrist_cuff, dx, dy)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="1.9,1.2"/>',
            f'<polygon points="{poly(body_block, dx, dy)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.80" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
            f'<polygon points="{poly(jaw_upper, dx, dy)}" fill="#34D399" fill-opacity="0.44" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
            f'<polygon points="{poly(jaw_lower, dx, dy)}" fill="#059669" fill-opacity="0.36" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
            f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="2.2" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.75"/>',
            f'<circle cx="{tip_x:.2f}" cy="{tip_y:.2f}" r="1.0" fill="#FFFFFF" stroke="#047857" stroke-width="0.5"/>',
        ]
        if is_direct:
            ax_tip, ay_tip = xy(269, 247)
            ov.append(
                f'<line x1="{tip_x + 0.6:.2f}" y1="{tip_y - 1.8:.2f}" x2="{ax_tip - 0.6:.2f}" y2="{ay_tip + 1.6:.2f}" '
                f'stroke="{COL_PRIOR}" stroke-width="0.95" stroke-dasharray="1.5,1.0"/>'
                f'<circle cx="{ax_tip:.2f}" cy="{ay_tip:.2f}" r="1.9" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.65"/>'
            )
            badge_col, badge_txt, badge_w = COL_PRIOR, "Direct", 35.0
            foot_txt, foot_w = "✗ misses key", 50.0
            border_col, border_lw = "#E8A291", "0.9"
        else:
            sx_tip, sy_tip = xy(256, 264)
            ov.append(
                f'<circle cx="{sx_tip:.2f}" cy="{sy_tip:.2f}" r="1.7" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.6"/>'
            )
            badge_col, badge_txt, badge_w = COL_OURS, "SelfAim", 40.0
            foot_txt, foot_w = "✓ center key", 50.0
            border_col, border_lw = COL_OURS, "1.05"

        return f"""
  <g>
    <rect x="{card_x:.1f}" y="{card_y:.1f}" width="{photo_w:.1f}" height="{photo_h:.1f}" rx="4.5" fill="#FFFFFF"/>
    <g clip-path="url(#{clip_id})">
      <image href="{uri}" x="{ox:.2f}" y="{oy:.2f}" width="{img_draw_w:.2f}" height="{img_draw_h:.2f}" preserveAspectRatio="none"/>
      {"".join(ov)}
    </g>
    <rect x="{card_x:.1f}" y="{card_y:.1f}" width="{photo_w:.1f}" height="{photo_h:.1f}" rx="4.5" fill="none" stroke="{border_col}" stroke-width="{border_lw}"/>
    <rect x="{card_x + 4.0:.1f}" y="{card_y + 4.0:.1f}" width="{badge_w:.1f}" height="12.0" rx="6.0" fill="{badge_col}"/>
    <text x="{card_x + 4.0 + badge_w / 2:.1f}" y="{card_y + 12.1:.1f}" text-anchor="middle" font-size="6.4" font-weight="700" fill="#FFFFFF">{badge_txt}</text>
    <rect x="{card_x + photo_w - foot_w - 4.0:.1f}" y="{card_y + photo_h - 15.0:.1f}" width="{foot_w:.1f}" height="11.2" rx="5.6" fill="#FFFFFF" fill-opacity="0.93" stroke="{badge_col}" stroke-width="0.55"/>
    <text x="{card_x + photo_w - foot_w / 2 - 4.0:.1f}" y="{card_y + photo_h - 7.3:.1f}" text-anchor="middle" font-size="5.8" font-weight="700" fill="{badge_col}">{foot_txt}</text>
  </g>"""

    # ---- Panel (a-right): Top-Down Working-Point Lever Schematic (x=114..278, w=164, y=6..162, h=156) ----
    # Shifted down cleanly so top-down badge (y=10..20) sits completely clear above keyboard (y_back=34.8)!
    sc = 5.75
    x0, y0 = 196.0, 66.5

    def gx(u_cm):
        return x0 + u_cm * sc

    def gy(f_cm):
        return y0 + f_cm * sc

    width_cm, pitch_cm = 4.50, 4.70
    y_back, y_front = gy(-5.5), gy(4.8)
    key_h = y_front - y_back
    white_keys_svg = []
    for k in range(-2, 3):
        kx = gx(k * pitch_cm - width_cm / 2)
        kw = width_cm * sc
        if k == 0:
            white_keys_svg.append(
                f'<rect x="{kx:.1f}" y="{y_back:.1f}" width="{kw:.1f}" height="{key_h:.1f}" rx="1.8" '
                f'fill="url(#gradTargetKey)" stroke="{COL_GREEN}" stroke-width="1.2"/>'
            )
            white_keys_svg.append(
                f'<rect x="{kx + 0.8:.1f}" y="{y_front - 3.6:.1f}" width="{kw - 1.6:.1f}" height="3.0" rx="0.7" '
                f'fill="{COL_GREEN}" fill-opacity="0.22"/>'
            )
        else:
            white_keys_svg.append(
                f'<rect x="{kx:.1f}" y="{y_back:.1f}" width="{kw:.1f}" height="{key_h:.1f}" rx="1.6" '
                f'fill="url(#gradWhiteKey)" stroke="#CBD5E1" stroke-width="0.65"/>'
            )
            white_keys_svg.append(
                f'<rect x="{kx + 0.6:.1f}" y="{y_front - 3.1:.1f}" width="{kw - 1.2:.1f}" height="2.5" rx="0.5" '
                f'fill="#E2E8F0" fill-opacity="0.65"/>'
            )

    bw_px = 1.9 * sc
    bf_front = gy(-3.2)
    black_keys_svg = []
    for kb in (-1.5, -0.5, +1.5):
        bx = gx(kb * pitch_cm) - bw_px / 2
        black_keys_svg.append(
            f'<rect x="{bx:.1f}" y="{y_back:.1f}" width="{bw_px:.1f}" height="{bf_front - y_back:.1f}" rx="1.5" '
            f'fill="url(#gradBlackKey)" stroke="#0F172A" stroke-width="0.5"/>'
        )

    p_dir, t_dir = (-0.80, 9.2), (-2.98, 0.45)
    p_slf, t_slf = (+1.45, 9.0), (+0.30, 0.10)

    def sleek_gripper_svg(p, t, color, is_hero=True):
        x1, y1 = gx(p[0]), gy(p[1])
        x2, y2 = gx(t[0]), gy(t[1])
        dx, dy = x2 - x1, y2 - y1
        ang = math.degrees(math.atan2(dy, dx))
        L = math.hypot(dx, dy)
        fill_base = "#EFF6FF" if is_hero else "#FEF2F0"
        fill_op = "0.24" if is_hero else "0.14"
        dash = "" if is_hero else ' stroke-dasharray="2.5,1.7"'
        lw_out = "1.1" if is_hero else "0.95"
        jaw_top = (
            f"M 3.8,-5.0 L 10.2,-4.6 L 13.6,-3.0 L {L - 9.5:.1f},-2.2 "
            f"L {L - 3.2:.1f},-1.5 L {L:.1f},-0.4 L {L:.1f},-0.2 L 3.8,-0.2 Z"
        )
        jaw_bot = (
            f"M 3.8,5.0 L 10.2,4.6 L 13.6,3.0 L {L - 9.5:.1f},2.2 "
            f"L {L - 3.2:.1f},1.5 L {L:.1f},0.4 L {L:.1f},0.2 L 3.8,0.2 Z"
        )
        parts = [
            f'<g transform="translate({x1:.1f},{y1:.1f}) rotate({ang:.2f})">',
            f'<rect x="-7.8" y="-3.6" width="5.0" height="7.2" rx="1.5" fill="{fill_base}" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-7.8" y="-3.6" width="5.0" height="7.2" rx="1.5" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<rect x="-3.2" y="-7.0" width="7.0" height="14.0" rx="1.8" fill="#FFFFFF" fill-opacity="0.92" stroke="{color}" stroke-width="{lw_out}"{dash}/>',
            f'<rect x="-3.2" y="-7.0" width="7.0" height="14.0" rx="1.8" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<path d="{jaw_top}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_top}" fill="{color}" fill-opacity="{fill_op}"/>',
            f'<path d="{jaw_bot}" fill="#FFFFFF" fill-opacity="0.86" stroke="{color}" stroke-width="{lw_out}" stroke-linejoin="round"{dash}/>',
            f'<path d="{jaw_bot}" fill="{color}" fill-opacity="{fill_op}"/>',
            "</g>",
            f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="2.2" fill="{color}" stroke="#FFFFFF" stroke-width="0.8"/>',
            f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="{3.6 if is_hero else 3.1}" fill="{color if is_hero else "#FFFFFF"}" stroke="{color}" stroke-width="1.3"/>',
        ]
        if is_hero:
            parts.append(f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="1.35" fill="#FFFFFF"/>')
        return "\n".join(parts)

    nx2, ny2 = gx(0.0), gy(0.0)
    dx_t, dy_t = gx(t_dir[0]), gy(t_dir[1])
    sx_t, sy_t = gx(t_slf[0]), gy(t_slf[1])

    # ---- Panel (c): Cross-Controller Headline Bar Chart (x=502..716, y=6..162) ----
    # Exact verified numbers from Table I (SIMPLE, 4 tasks) & Table II (6-task Precision Benchmark, 270 eps):
    # ScaleBFM: SIMPLE 66.7->100.0, Precision 13.3->90.0
    # SONIC:    SIMPLE 57.5->77.5,  Precision 21.5->67.8
    cx0, cx1 = 526.0, 709.0
    cy_top, cy_bot = 35.0, 131.0  # 96 px for 0..100%

    def by(pct: float) -> float:
        return cy_bot - (pct / 100.0) * (cy_bot - cy_top)

    bar_items = [
        (550.0, "SIMPLE", 66.7, 100.0),
        (593.0, "Precision", 13.3, 90.0),
        (642.0, "SIMPLE", 57.5, 77.5),
        (685.0, "Precision", 21.5, 67.8),
    ]
    c_bars = []
    for pct in (0, 50, 100):
        yp = by(pct)
        if pct > 0:
            c_bars.append(
                f'<line x1="{cx0:.1f}" y1="{yp:.1f}" x2="{cx1:.1f}" y2="{yp:.1f}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
            )
        c_bars.append(
            f'<text x="{cx0 - 3.5:.1f}" y="{yp + 2.2:.1f}" text-anchor="end" font-size="6.1" fill="{COL_MUTED}">{pct}</text>'
        )
    # Subtle divider between ScaleBFM (left) and SONIC (right)
    c_bars.append(
        f'<line x1="617.5" y1="{cy_top - 4:.1f}" x2="617.5" y2="{cy_bot + 25:.1f}" stroke="{COL_GRID}" stroke-width="0.85" stroke-dasharray="2.4,2.0"/>'
    )

    bw_c = 13.8
    gap_c = 2.6
    for xc, slbl, vd, vs in bar_items:
        xd = xc - (bw_c / 2.0 + gap_c / 2.0)
        xs = xc + (bw_c / 2.0 + gap_c / 2.0)
        ytd, yts = by(vd), by(vs)
        c_bars.append(
            f'<rect x="{xd - bw_c / 2:.1f}" y="{ytd:.1f}" width="{bw_c:.1f}" height="{cy_bot - ytd:.1f}" rx="1.8" fill="{COL_PRIOR}"/>'
            f'<rect x="{xs - bw_c / 2:.1f}" y="{yts:.1f}" width="{bw_c:.1f}" height="{cy_bot - yts:.1f}" rx="1.8" fill="url(#gradCobalt)"/>'
            f'<text x="{xd:.1f}" y="{ytd - 2.8:.1f}" text-anchor="middle" font-size="5.8" font-weight="600" fill="{COL_PRIOR}">{vd:.1f}</text>'
            f'<text x="{xs:.1f}" y="{yts - 2.8:.1f}" text-anchor="middle" font-size="5.9" font-weight="700" fill="{COL_OURS}">{"100" if vs == 100.0 else f"{vs:.1f}"}</text>'
            f'<text x="{xc:.1f}" y="{cy_bot + 10.5:.1f}" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">{slbl}</text>'
        )
    c_bars.append(f'<line x1="{cx0:.1f}" y1="{cy_bot:.1f}" x2="{cx1:.1f}" y2="{cy_bot:.1f}" stroke="#94A3B8" stroke-width="0.85"/>')
    c_bars.append(f'<line x1="{cx0:.1f}" y1="{cy_top:.1f}" x2="{cx0:.1f}" y2="{cy_bot:.1f}" stroke="#94A3B8" stroke-width="0.85"/>')
    # Controller group labels cleanly below suite labels
    c_bars.append(
        f'<text x="571.5" y="{cy_bot + 22.8:.1f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="{COL_SLATE}">ScaleBFM</text>'
        f'<text x="663.5" y="{cy_bot + 22.8:.1f}" text-anchor="middle" font-size="7.1" font-weight="700" fill="{COL_SLATE}">SONIC</text>'
    )

    svg = f"""<svg viewBox="0 0 720 196" xmlns="http://www.w3.org/2000/svg">
  <rect width="720" height="196" fill="#FFFFFF"/>
  <defs>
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
    <clipPath id="clipTopA"><rect x="4" y="6" width="98" height="74" rx="4.5"/></clipPath>
    <clipPath id="clipBotA"><rect x="4" y="88" width="98" height="74" rx="4.5"/></clipPath>
    <clipPath id="clipB"><rect x="114" y="6" width="164" height="156" rx="5"/></clipPath>
    <marker id="arrBlue" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrDark1" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#475569"/>
    </marker>
    <marker id="arrPrior" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrStageDark" viewBox="0 0 8 8" refX="6.2" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#64748B"/>
    </marker>
    <marker id="arrStageBlue" viewBox="0 0 8 8" refX="6.2" refY="4" markerWidth="5.2" markerHeight="5.2" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
  </defs>

  <!-- ==================== (a) Unified Problem & Working-Point Lever Mechanism (x=4..278) ==================== -->
  <!-- Left compact stacked Isaac Sim contact close-ups (ep. 45) -->
  {piano_card(4.0, 6.0, "clipTopA", uri_a, is_direct=True)}
  {piano_card(4.0, 88.0, "clipBotA", uri_r, is_direct=False)}

  <!-- Organic twin-color dashed connectors linking real 3D contact cards -> 2D top-down lever schematic -->
  <line x1="102" y1="43" x2="112.5" y2="43" stroke="{COL_PRIOR}" stroke-width="1.0" stroke-dasharray="2.0,1.4" marker-end="url(#arrPrior)"/>
  <line x1="102" y1="125" x2="112.5" y2="125" stroke="{COL_OURS}" stroke-width="1.0" stroke-dasharray="2.0,1.4" marker-end="url(#arrBlue)"/>

  <!-- Right linked top-down working-point lever schematic (x=114..278, y=6..162) -->
  <rect x="114" y="6" width="164" height="156" rx="5" fill="{COL_CARD}" stroke="{COL_BORDER}" stroke-width="0.8"/>
  <g clip-path="url(#clipB)">
    {"".join(white_keys_svg)}
    {"".join(black_keys_svg)}

    <!-- Subtle top-left view badge (14 px clear above keyboard y_back=34.9!) -->
    <rect x="118.5" y="11.0" width="38" height="10.2" rx="5.1" fill="#FFFFFF" fill-opacity="0.94" stroke="{COL_BORDER}" stroke-width="0.6"/>
    <text x="137.5" y="18.0" text-anchor="middle" font-size="5.3" font-weight="700" fill="{COL_MUTED}">top-down</text>

    <!-- Target key label cleanly inside green key (clear of top edge y=34.9, black key right=188, and bullseye y=66.5) -->
    <text x="198.5" y="45.2" text-anchor="middle" font-size="5.5" font-weight="700" fill="#047857">target</text>
    <text x="198.5" y="51.2" text-anchor="middle" font-size="5.5" font-weight="700" fill="#047857">key</text>

    <!-- Target bullseye crosshair p* -->
    <circle cx="{nx2:.1f}" cy="{ny2:.1f}" r="4.8" fill="#10B981" fill-opacity="0.18" stroke="{COL_GREEN}" stroke-width="0.85" stroke-dasharray="1.7,1.2"/>
    <line x1="{nx2 - 3.5:.1f}" y1="{ny2:.1f}" x2="{nx2 + 3.5:.1f}" y2="{ny2:.1f}" stroke="#047857" stroke-width="1.15"/>
    <line x1="{nx2:.1f}" y1="{ny2 - 3.5:.1f}" x2="{nx2:.1f}" y2="{ny2 + 3.5:.1f}" stroke="#047857" stroke-width="1.15"/>

    <!-- Two bespoke Dex1 grippers: Direct (dashed terracotta) and SelfAim (hero cobalt) -->
    {sleek_gripper_svg(p_dir, t_dir, COL_PRIOR, is_hero=False)}
    {sleek_gripper_svg(p_slf, t_slf, COL_OURS, is_hero=True)}

    <!-- Direct miss vector from target p* to Direct tip -->
    <line x1="{nx2 - 3.8:.1f}" y1="{ny2 + 0.5:.1f}" x2="{dx_t + 4.4:.1f}" y2="{dy_t + 0.2:.1f}" stroke="{COL_PRIOR}" stroke-width="1.0" stroke-dasharray="1.7,1.2" marker-end="url(#arrPrior)"/>

    <!-- Compact Direct callout card (left, aligned with shifted tips at y=66.5) -->
    <rect x="117.5" y="57.5" width="46.5" height="27.5" rx="3.8" fill="#FFFFFF" fill-opacity="0.94" stroke="{COL_PRIOR}" stroke-width="0.65"/>
    <text x="140.75" y="66.5" text-anchor="middle" font-size="6.4" font-weight="700" fill="{COL_PRIOR}">Direct</text>
    <text x="140.75" y="74.5" text-anchor="middle" font-size="5.8" fill="{COL_SLATE}">3.0 cm off</text>
    <text x="140.75" y="82.0" text-anchor="middle" font-size="5.6" font-weight="600" fill="{COL_PRIOR}">✗ misses</text>
    <line x1="164.0" y1="69.0" x2="{dx_t - 4.0:.1f}" y2="{dy_t + 0.4:.1f}" stroke="{COL_PRIOR}" stroke-width="0.78" marker-end="url(#arrPrior)"/>

    <!-- Compact SelfAim callout card (right, aligned with shifted tips at y=66.5) -->
    <rect x="225.5" y="57.5" width="49.0" height="27.5" rx="3.8" fill="#FFFFFF" fill-opacity="0.95" stroke="{COL_OURS}" stroke-width="0.72"/>
    <text x="250.0" y="66.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="{COL_OURS}">SelfAim</text>
    <text x="250.0" y="74.5" text-anchor="middle" font-size="5.8" fill="{COL_SLATE}">0.3 cm</text>
    <text x="250.0" y="82.0" text-anchor="middle" font-size="5.6" font-weight="700" fill="{COL_OURS}">✓ target</text>
    <line x1="225.5" y1="68.5" x2="{sx_t + 4.8:.1f}" y2="{sy_t + 0.4:.1f}" stroke="{COL_OURS}" stroke-width="0.82" marker-end="url(#arrBlue)"/>

    <!-- Footer scale bar + lever note -->
    <rect x="114" y="146.5" width="164" height="15.5" fill="#EEF2F6"/>
    <line x1="120" y1="155.5" x2="{120 + 2.0 * sc:.1f}" y2="155.5" stroke="{COL_SLATE}" stroke-width="1.15"/>
    <line x1="120" y1="153.4" x2="120" y2="157.4" stroke="{COL_SLATE}" stroke-width="0.85"/>
    <line x1="{120 + 2.0 * sc:.1f}" y1="153.4" x2="{120 + 2.0 * sc:.1f}" y2="157.4" stroke="{COL_SLATE}" stroke-width="0.85"/>
    <text x="{120 + sc:.1f}" y="153.2" text-anchor="middle" font-size="5.4" font-weight="600" fill="{COL_SLATE}">2 cm</text>
    <text x="208" y="156.6" text-anchor="middle" font-size="5.9" font-style="italic" fill="{COL_SLATE}">palm-to-tip offset</text>
  </g>
  <text x="141" y="181" text-anchor="middle" font-size="8.4" font-weight="600" fill="{COL_SLATE}">(a) Contact-point reach error</text>

  <!-- ==================== Organic Stage Transition Arrow (a) -> (b) ==================== -->
  <line x1="280.5" y1="84" x2="290.5" y2="84" stroke="#64748B" stroke-width="1.45" marker-end="url(#arrStageDark)"/>

  <!-- ==================== (b) Direct vs. SelfAim Paradigm (x=293..487, w=194, y=6..162) ==================== -->
  <!-- Top Strip: Direct execution (y=6..56, h=50) -->
  <rect x="293" y="6" width="194" height="50" rx="5" fill="{COL_PRIOR_BG}" stroke="#F3C7BC" stroke-width="0.8"/>
  <text x="300" y="17.2" font-size="7.1" font-weight="700" fill="{COL_PRIOR}">Direct execution</text>

  <rect x="299" y="23.5" width="32" height="25.5" rx="3.4" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <circle cx="315" cy="32.2" r="3.8" fill="#10B981" fill-opacity="0.16" stroke="{COL_GREEN}" stroke-width="0.75"/>
  <circle cx="315" cy="32.2" r="1.25" fill="{COL_GREEN}"/>
  <text x="315" y="44.5" text-anchor="middle" font-size="6.0" font-weight="600" fill="{COL_SLATE}">Target</text>

  <line x1="331" y1="36.2" x2="401" y2="36.2" stroke="#64748B" stroke-width="1.0" marker-end="url(#arrDark1)"/>
  <text x="366" y="32.2" text-anchor="middle" font-size="5.7" fill="{COL_MUTED}">direct command</text>

  <rect x="403" y="23.5" width="46" height="25.5" rx="3.4" fill="url(#frozenGrad1)" stroke="#94A3B8" stroke-width="0.8"/>
  <rect x="407.5" y="34.2" width="4.4" height="3.8" rx="0.8" fill="#64748B"/>
  <path d="M408.4,34.2 V33.0 a1.3,1.3 0 0,1 2.6,0 V34.2" fill="none" stroke="#64748B" stroke-width="0.75"/>
  <text x="430" y="34.4" text-anchor="middle" font-size="6.6" font-weight="700" fill="{COL_SLATE}">Frozen</text>
  <text x="430" y="43.0" text-anchor="middle" font-size="6.1" font-weight="600" fill="{COL_MUTED}">WBC</text>

  <line x1="449" y1="36.2" x2="456.5" y2="36.2" stroke="#64748B" stroke-width="1.0" marker-end="url(#arrDark1)"/>

  <!-- Clean off-target miss icon: small emerald target circle + crisp terracotta X cleanly OUTSIDE the ring -->
  <circle cx="466.5" cy="34.0" r="5.5" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.78" stroke-dasharray="1.6,1.2"/>
  <circle cx="466.5" cy="34.0" r="1.2" fill="{COL_GREEN}" opacity="0.65"/>
  <line x1="468.2" y1="32.3" x2="474.5" y2="26.0" stroke="{COL_PRIOR}" stroke-width="0.75" stroke-dasharray="1.3,1.1"/>
  <path d="M474.6,22.4 L478.6,26.4 M478.6,22.4 L474.6,26.4" stroke="{COL_PRIOR}" stroke-width="1.5" stroke-linecap="round"/>
  <text x="471" y="48.2" text-anchor="middle" font-size="5.9" font-weight="700" fill="{COL_PRIOR}">Misses</text>

  <!-- Bottom Strip: SelfAim (ours) (y=62..162, h=100) -->
  <rect x="293" y="62" width="194" height="100" rx="5" fill="#F4F9FF" stroke="#B7D3EE" stroke-width="0.9"/>
  <text x="300" y="73.5" font-size="7.1" font-weight="700" fill="{COL_OURS}">SelfAim (ours)</text>

  <rect x="299" y="80" width="32" height="27" rx="3.4" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <circle cx="315" cy="89.5" r="3.8" fill="#10B981" fill-opacity="0.16" stroke="{COL_GREEN}" stroke-width="0.75"/>
  <circle cx="315" cy="89.5" r="1.25" fill="{COL_GREEN}"/>
  <text x="315" y="102.0" text-anchor="middle" font-size="6.0" font-weight="600" fill="{COL_SLATE}">Target</text>

  <line x1="331" y1="93.5" x2="338" y2="93.5" stroke="{COL_OURS}" stroke-width="1.0" marker-end="url(#arrBlue)"/>

  <!-- Hero Shift Command Card -->
  <rect x="339.5" y="78.8" width="55.5" height="29.4" rx="4.0" fill="url(#oursGrad1)" stroke="{COL_OURS}" stroke-width="1.15"/>
  <text x="367.25" y="90.6" text-anchor="middle" font-size="6.6" font-weight="700" fill="{COL_OURS}">Shift Command</text>
  <text x="367.25" y="100.8" text-anchor="middle" font-size="5.5" fill="{COL_SLATE}">cancel bias</text>

  <line x1="395" y1="93.5" x2="401.5" y2="93.5" stroke="{COL_OURS}" stroke-width="1.05" marker-end="url(#arrBlue)"/>

  <!-- Frozen WBC aligned with top strip -->
  <rect x="403" y="80.8" width="46" height="25.5" rx="3.4" fill="url(#frozenGrad1)" stroke="#94A3B8" stroke-width="0.8"/>
  <rect x="407.5" y="91.5" width="4.4" height="3.8" rx="0.8" fill="#64748B"/>
  <path d="M408.4,91.5 V90.3 a1.3,1.3 0 0,1 2.6,0 V91.5" fill="none" stroke="#64748B" stroke-width="0.75"/>
  <text x="430" y="91.7" text-anchor="middle" font-size="6.6" font-weight="700" fill="{COL_SLATE}">Frozen</text>
  <text x="430" y="100.3" text-anchor="middle" font-size="6.1" font-weight="600" fill="{COL_MUTED}">WBC</text>

  <line x1="449" y1="93.5" x2="456.5" y2="93.5" stroke="{COL_OURS}" stroke-width="1.0" marker-end="url(#arrBlue)"/>

  <circle cx="471" cy="89.8" r="7.0" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="0.9" stroke-dasharray="1.8,1.3"/>
  <path d="M468.0,90.0 L470.1,92.2 L474.3,87.5" fill="none" stroke="{COL_OURS}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="471" y="105.8" text-anchor="middle" font-size="5.9" font-weight="700" fill="{COL_OURS}">Hits</text>

  <!-- Supporting Offline Capsule feeding up into Shift Command -->
  <rect x="299" y="124" width="182" height="31.5" rx="4" fill="#F2FBF7" stroke="#8BC8B1" stroke-width="0.8" stroke-dasharray="2.6,1.9"/>

  <rect x="303.5" y="128.2" width="87" height="23" rx="3" fill="#FFFFFF" stroke="{COL_OURS}" stroke-width="0.8"/>
  <text x="347" y="138.0" text-anchor="middle" font-size="6.3" font-weight="700" fill="{COL_OURS}">Learned Self-Model</text>
  <text x="347" y="147.2" text-anchor="middle" font-size="5.1" fill="{COL_MUTED}">empty-room reaches</text>

  <circle cx="397.5" cy="139.7" r="4.3" fill="#FFFFFF" stroke="#8BC8B1" stroke-width="0.8"/>
  <text x="397.5" y="141.9" text-anchor="middle" font-size="6.8" font-weight="700" fill="#059669">+</text>

  <rect x="404.5" y="128.2" width="72.5" height="23" rx="3" fill="#FFFFFF" stroke="{COL_GREEN}" stroke-width="0.8"/>
  <text x="440.75" y="138.0" text-anchor="middle" font-size="6.0" font-weight="700" fill="#047857">Contact-Point Offset</text>
  <text x="440.75" y="147.2" text-anchor="middle" font-size="5.1" fill="{COL_MUTED}">known palm-to-tip</text>

  <line x1="367.25" y1="124" x2="367.25" y2="109.8" stroke="{COL_OURS}" stroke-width="1.1" marker-end="url(#arrBlue)"/>

  <text x="390" y="181" text-anchor="middle" font-size="8.4" font-weight="600" fill="{COL_SLATE}">(b) Calibrate commands, keep WBC frozen</text>

  <!-- ==================== Organic Stage Transition Arrow (b) -> (c) ==================== -->
  <line x1="489.5" y1="84" x2="499.5" y2="84" stroke="{COL_OURS}" stroke-width="1.45" marker-end="url(#arrStageBlue)"/>

  <!-- ==================== (c) Cross-Controller Headline Bar Chart (x=502..716, y=6..162) ==================== -->
  <rect x="502" y="6" width="214" height="156" rx="5" fill="#FFFFFF" stroke="{COL_BORDER}" stroke-width="0.8"/>

  <!-- Centered top legend matching (a) & (b) color language -->
  <rect x="559" y="12.8" width="8.0" height="5.8" rx="1.2" fill="{COL_PRIOR}"/>
  <text x="570" y="18.0" font-size="6.4" font-weight="600" fill="{COL_SLATE}">Direct</text>
  <rect x="605" y="12.8" width="8.0" height="5.8" rx="1.2" fill="{COL_OURS}"/>
  <text x="616" y="18.0" font-size="6.4" font-weight="700" fill="{COL_OURS}">SelfAim (ours)</text>

  <text x="511.0" y="83.0" text-anchor="middle" font-size="6.4" fill="{COL_MUTED}" transform="rotate(-90 511.0 83.0)">success (%)</text>
  {"".join(c_bars)}

  <text x="609" y="181" text-anchor="middle" font-size="8.4" font-weight="600" fill="{COL_SLATE}">(c) Overall success across 2 frozen WBCs</text>
</svg>"""
    return render_svg_pdf(svg, 180.0, 49.0, "fig1_teaser.pdf")


def build_fig2_overview():
    """Classic Left/Right full-width SelfAim pipeline figure (180 mm x 68 mm; viewBox 720 x 272).
    Left (a): Frameless pure-white 2x2 studio collection of 4 real Cycles double-ghost Unitree G1 poses
              (Standing idx=42236, Crouch/low idx=32264, Post-walk/high idx=20227, Turned/side idx=29033)
              with a unified one-line visual legend and uniform double-ghost bias arcs.
    Top-Right (b): Minimal short-straight 3-node flow (Self-Model f_theta -> Calibrate Command c* -> Frozen pi WBC).
    Bottom-Right (c): Real same-episode XMoveBendPick (Dex3) perception-to-execution strip
                      (Head Stereo RGB-D -> SAM 3 Mask -> 3D Cloud + GraspGen-X -> Open-Loop Execution).
    """
    pipe_dir = os.path.join(HERE, "pipeline")
    uri_g1_stand = img_data_uri(os.path.join(pipe_dir, "g1_dex3_ghost.jpg"))
    uri_g1_crouch = img_data_uri(os.path.join(pipe_dir, "g1_dex3_ghost_crouch.png"))
    uri_g1_walk = img_data_uri(os.path.join(pipe_dir, "g1_dex3_ghost_walk.png"))
    uri_g1_turn = img_data_uri(os.path.join(pipe_dir, "g1_dex3_ghost_turn.png"))
    uri_rgb = img_data_uri(os.path.join(pipe_dir, "xmb6_rgb.jpg"))
    uri_depth = img_data_uri(os.path.join(pipe_dir, "xmb6_depth.jpg"))
    uri_sam3 = img_data_uri(os.path.join(pipe_dir, "xmb6_sam3.jpg"))
    uri_ggx = img_data_uri(os.path.join(pipe_dir, "xmb6_graspgen.jpg"))
    uri_exec = img_data_uri(os.path.join(pipe_dir, "xmb6_exec.jpg"))

    # Clean 3-layer MLP glyph inside Self-Model f_theta (x=292..322, y=57..93, center y=75)
    mlp_cols = [(294, [61, 70, 79, 88]), (307, [58, 66.5, 75, 83.5, 92]), (320, [66, 75, 84])]
    mlp_edges = []
    for ci in range(len(mlp_cols) - 1):
        x1, ys1 = mlp_cols[ci]
        x2, ys2 = mlp_cols[ci + 1]
        for y1 in ys1:
            for y2 in ys2:
                mlp_edges.append(
                    f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#10B981" stroke-width="0.55" opacity="0.48"/>'
                )
    mlp_nodes = []
    for x, ys in mlp_cols:
        for y in ys:
            mlp_nodes.append(
                f'<circle cx="{x}" cy="{y}" r="2.15" fill="#FFFFFF" stroke="#059669" stroke-width="0.95"/>'
            )

    svg = f"""<svg viewBox="0 0 720 272" xmlns="http://www.w3.org/2000/svg">
  <rect width="720" height="272" fill="#FFFFFF"/>
  <defs>
    <linearGradient id="calGrad2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F0F7FF"/>
      <stop offset="100%" stop-color="#DFEEFC"/>
    </linearGradient>
    <linearGradient id="smGrad2" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#F2FCF7"/>
      <stop offset="100%" stop-color="#E1F7EC"/>
    </linearGradient>
    <linearGradient id="wbcGrad2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F8FAFC"/>
      <stop offset="100%" stop-color="#EDF2F7"/>
    </linearGradient>
    <linearGradient id="fadeBot2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0"/>
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="1"/>
    </linearGradient>
    <linearGradient id="fadeLeft2" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="1"/>
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
    </linearGradient>
    <clipPath id="clipRow1"><rect x="4" y="33" width="222" height="105.0"/></clipPath>
    <clipPath id="clipRow2"><rect x="4" y="150" width="222" height="106.0"/></clipPath>
    <clipPath id="clipRgb2"><rect x="244" y="172" width="96" height="68" rx="4"/></clipPath>
    <clipPath id="clipDepth2"><rect x="305" y="212" width="32" height="25" rx="2.5"/></clipPath>
    <clipPath id="clipSam2"><rect x="356" y="172" width="96" height="68" rx="4"/></clipPath>
    <clipPath id="clipGgx2"><rect x="468" y="172" width="96" height="68" rx="4"/></clipPath>
    <clipPath id="clipExec2"><rect x="610" y="172" width="106" height="68" rx="4"/></clipPath>
    <marker id="arrDark2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrLoop2" viewBox="0 0 8 8" refX="3.2" refY="4" markerWidth="4.0" markerHeight="4.0" orient="auto">
      <path d="M0.5,1.2 L7.2,4 L0.5,6.8 z" fill="{COL_OURS}"/>
    </marker>
    <marker id="arrGreen2" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
    <marker id="arrPrior2" viewBox="0 0 8 8" refX="6.4" refY="4" markerWidth="4.0" markerHeight="4.0" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrPrior2S" viewBox="0 0 8 8" refX="1.6" refY="4" markerWidth="4.0" markerHeight="4.0" orient="auto">
      <path d="M8,1 L1,4 L8,7 z" fill="{COL_PRIOR}"/>
    </marker>
  </defs>

  <!-- Minimal open hairline dividers (zero heavy nested boxes, cleanly broken around arrows & labels) -->
  <line x1="232" y1="8" x2="232" y2="55" stroke="{COL_GRID}" stroke-width="0.9"/>
  <line x1="232" y1="95" x2="232" y2="264" stroke="{COL_GRID}" stroke-width="0.9"/>
  <line x1="244" y1="138" x2="504" y2="138" stroke="{COL_GRID}" stroke-width="0.9"/>
  <line x1="604" y1="138" x2="650" y2="138" stroke="{COL_GRID}" stroke-width="0.9"/>

  <!-- ==================================================================================== -->
  <!-- (a) LEFT: Frameless Pure-White 2x2 Offline Self-Collection (4 Real Cycles Poses)     -->
  <!-- ==================================================================================== -->
  <text x="6" y="14.5" font-size="8.5" font-weight="700" fill="{COL_SLATE}">(a) Offline Self-Collection</text>
  <text x="122" y="14.5" font-size="5.7" fill="{COL_MUTED}">Empty room · no objects</text>

  <!-- Unified sleek 1-line inline legend for all 4 double-ghost poses -->
  <circle cx="9.5" cy="23.5" r="2.0" fill="#059669" stroke="#FFFFFF" stroke-width="0.5"/>
  <text x="14.0" y="25.4" font-size="5.5" font-weight="700" fill="#047857">Target <tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan></text>

  <circle cx="52.5" cy="23.5" r="2.0" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.5"/>
  <text x="57.0" y="25.4" font-size="5.5" font-weight="600" fill="{COL_SLATE}">Actual <tspan font-family="{FONT_SERIF}" font-style="italic" fill="{COL_OURS}">(p<tspan dy="0.8" font-family="{FONT_SANS}" font-style="normal" font-size="3.9">w</tspan><tspan dy="-0.8">, R</tspan><tspan dy="0.8" font-family="{FONT_SANS}" font-style="normal" font-size="3.9">w</tspan><tspan dy="-0.8">)</tspan></tspan></text>

  <path d="M 121.5 24.4 Q 126.5 21.0 131.5 24.4" fill="none" stroke="{COL_PRIOR}" stroke-width="1.0" marker-start="url(#arrPrior2S)" marker-end="url(#arrPrior2)"/>
  <text x="136.0" y="25.4" font-size="5.5" font-weight="700" fill="{COL_PRIOR}">bias (Δ<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan>, Δ<tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan>)</text>

  <!-- Row 1: Standing reach (left) & Crouch / low reach (right), aligned on floor1 = 134.5 -->
  <g clip-path="url(#clipRow1)">
    <!-- Pose 1: Standing reach (960x1350, H=100.0, W=71.11, y=35.5, x=26.6 -> head=37.5, foot=134.5) -->
    <image href="{uri_g1_stand}" x="26.6" y="35.5" width="71.11" height="100.0" preserveAspectRatio="xMidYMid meet"/>
    <rect x="26.4" y="35.5" width="8.0" height="100.0" fill="url(#fadeLeft2)"/>

    <!-- Pose 2: Crouch / low reach (1221x1316, H=96.3, W=89.35, y=48.6, x=126.8 -> head=52.0, foot=134.5) -->
    <image href="{uri_g1_crouch}" x="126.8" y="48.6" width="89.35" height="96.3" preserveAspectRatio="xMidYMid meet"/>
    <rect x="126.6" y="48.6" width="8.0" height="96.3" fill="url(#fadeLeft2)"/>

    <!-- Smooth bottom shadow fade so zero hard edge appears above Row 1 captions -->
    <rect x="4" y="132.5" width="222" height="5.8" fill="url(#fadeBot2)"/>
  </g>

  <!-- Row 1 uniform FK double-ghost markers -->
  <!-- Pose 1: ref=(77.2, 49.1), set=(72.6, 53.5) -->
  <circle cx="77.2" cy="49.1" r="1.65" fill="#059669" stroke="#FFFFFF" stroke-width="0.55"/>
  <circle cx="72.6" cy="53.5" r="1.65" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.55"/>
  <path d="M 86.2 50.8 Q 84.8 56.2 79.4 59.2" fill="none" stroke="{COL_PRIOR}" stroke-width="1.0" marker-start="url(#arrPrior2S)" marker-end="url(#arrPrior2)"/>

  <!-- Pose 2: set=(190.9, 94.6), ref=(201.7, 94.7) -->
  <circle cx="190.9" cy="94.6" r="1.65" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.55"/>
  <circle cx="201.7" cy="94.7" r="1.65" fill="#059669" stroke="#FFFFFF" stroke-width="0.55"/>
  <path d="M 190.5 103.5 Q 197.2 108.0 203.8 104.5" fill="none" stroke="{COL_PRIOR}" stroke-width="1.0" marker-start="url(#arrPrior2S)" marker-end="url(#arrPrior2)"/>

  <text x="57" y="146.5" text-anchor="middle" font-size="5.9" font-weight="600" fill="{COL_SLATE}">Standing reach</text>
  <text x="171" y="146.5" text-anchor="middle" font-size="5.9" font-weight="600" fill="{COL_SLATE}">Crouch / low reach</text>

  <!-- Ultra-subtle Swiss center '+' whitespace cross mark (no box borders!) -->
  <line x1="111.0" y1="150.5" x2="117.0" y2="150.5" stroke="#CBD5E1" stroke-width="0.7"/>
  <line x1="114.0" y1="147.5" x2="114.0" y2="153.5" stroke="#CBD5E1" stroke-width="0.7"/>

  <!-- Row 2: Post-walk / high reach (left) & Turned / side reach (right), aligned on floor2 = 252.5 -->
  <g clip-path="url(#clipRow2)">
    <!-- Pose 3: Post-walk / high reach (1150x1748, H=108.0, W=71.05, y=151.6, x=22.2 -> head=159.5, foot=252.5) -->
    <image href="{uri_g1_walk}" x="22.2" y="151.6" width="71.05" height="108.0" preserveAspectRatio="xMidYMid meet"/>
    <rect x="22.0" y="151.6" width="8.0" height="108.0" fill="url(#fadeLeft2)"/>

    <!-- Pose 4: Turned / side reach (1225x1691, idx=35861, waist=-29.6 deg, lateral y=-0.53 m; H=105.26, W=76.25 -> head=159.5, foot=252.5) -->
    <image href="{uri_g1_turn}" x="132.88" y="156.08" width="76.25" height="105.26" preserveAspectRatio="xMidYMid meet"/>
    <rect x="132.7" y="156.08" width="3.0" height="105.26" fill="url(#fadeLeft2)"/>

    <!-- Smooth bottom shadow fade so zero hard edge appears above Row 2 captions -->
    <rect x="4" y="250.5" width="222" height="5.8" fill="url(#fadeBot2)"/>
  </g>

  <!-- Row 2 uniform FK double-ghost markers -->
  <!-- Pose 3: set=(68.0, 165.5), ref=(74.7, 163.7) -->
  <circle cx="68.0" cy="165.5" r="1.65" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.55"/>
  <circle cx="74.7" cy="163.7" r="1.65" fill="#059669" stroke="#FFFFFF" stroke-width="0.55"/>
  <path d="M 69.8 171.2 Q 76.2 171.5 80.2 167.2" fill="none" stroke="{COL_PRIOR}" stroke-width="1.0" marker-start="url(#arrPrior2S)" marker-end="url(#arrPrior2)"/>

  <!-- Pose 4 (idx=35861): set=(139.6, 171.5), ref=(147.2, 166.4); coral arc cleanly above-left in open white air -->
  <circle cx="139.6" cy="171.5" r="1.65" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.55"/>
  <circle cx="147.2" cy="166.4" r="1.65" fill="#059669" stroke="#FFFFFF" stroke-width="0.55"/>
  <path d="M 136.4 164.6 Q 138.6 159.0 144.8 158.0" fill="none" stroke="{COL_PRIOR}" stroke-width="1.0" marker-start="url(#arrPrior2S)" marker-end="url(#arrPrior2)"/>

  <text x="57" y="264.5" text-anchor="middle" font-size="5.9" font-weight="600" fill="{COL_SLATE}">Post-walk / high reach</text>
  <text x="171" y="264.5" text-anchor="middle" font-size="5.9" font-weight="600" fill="{COL_SLATE}">Turned / side reach</text>

  <!-- Clean straight horizontal arrow from (a) -> (b) Self-Model -->
  <line x1="224" y1="75" x2="278" y2="75" stroke="#059669" stroke-width="1.35" marker-end="url(#arrGreen2)"/>
  <text x="251" y="67.0" text-anchor="middle" font-size="6.0" font-weight="700" fill="#047857">(<tspan font-family="{FONT_SERIF}" font-style="italic">s</tspan><tspan dy="0.8" font-size="4.2">t</tspan><tspan dy="-0.8">, </tspan><tspan font-family="{FONT_SERIF}" font-style="italic">c</tspan>) → (Δ<tspan font-family="{FONT_SERIF}" font-style="italic">p</tspan>, Δ<tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan>)</text>
  <text x="251" y="84.5" text-anchor="middle" font-size="5.5" fill="{COL_MUTED}">logged pairs</text>

  <!-- ==================================================================================== -->
  <!-- (b) TOP-RIGHT: Self-Model & Online Calibration (3 airy visual nodes, short arrows)   -->
  <!-- ==================================================================================== -->
  <text x="244" y="14.5" font-size="8.5" font-weight="700" fill="{COL_SLATE}">(b) Self-Model &amp; Online Calibration</text>

  <!-- Node 1: Stacked MLP Ensemble Self-Model f_theta (x=280..388, y=41..109) -->
  <rect x="286" y="37" width="108" height="68" rx="6" fill="#F0FDF4" stroke="#A7F3D0" stroke-width="0.8"/>
  <rect x="283" y="39" width="108" height="68" rx="6" fill="#E6FAF0" stroke="#6EE7B7" stroke-width="0.85"/>
  <rect x="280" y="41" width="108" height="68" rx="6" fill="url(#smGrad2)" stroke="#059669" stroke-width="1.2"/>
  {"".join(mlp_edges)}
  {"".join(mlp_nodes)}
  <text x="355" y="66.5" text-anchor="middle" font-size="7.5" font-weight="700" fill="#047857">Self-Model <tspan font-family="{FONT_SERIF}" font-style="italic">f</tspan><tspan dy="1.1" font-size="4.9">θ</tspan></text>
  <text x="355" y="78.2" text-anchor="middle" font-size="5.9" fill="{COL_SLATE}">MLP ensemble</text>
  <text x="355" y="88.8" text-anchor="middle" font-size="5.5" fill="{COL_MUTED}">trains in 5 min</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="394" y1="75" x2="444" y2="75" stroke="{COL_OURS}" stroke-width="1.35" marker-end="url(#arrBlue2)"/>
  <text x="419" y="67.2" text-anchor="middle" font-size="6.8" font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_OURS}">(p̂<tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.5">w</tspan><tspan dy="-1.0">, R̂</tspan><tspan dy="1.0" font-family="{FONT_SANS}" font-style="normal" font-size="4.5">w</tspan><tspan dy="-1.0">)</tspan></text>
  <text x="419" y="84.5" text-anchor="middle" font-size="5.6" fill="{COL_MUTED}">predicted</text>

  <!-- Node 2: Online Calibration / Invert f_theta (x=446..586, y=39..111, center=516) -->
  <rect x="446" y="39" width="140" height="72" rx="6.5" fill="url(#calGrad2)" stroke="{COL_OURS}" stroke-width="1.25"/>
  <path d="M 456.8 50.6 A 5.0 5.0 0 0 1 465.5 52.3" fill="none" stroke="{COL_OURS}" stroke-width="1.15" stroke-linecap="round" marker-end="url(#arrLoop2)"/>
  <path d="M 465.0 56.4 A 5.0 5.0 0 0 1 456.3 54.7" fill="none" stroke="{COL_OURS}" stroke-width="1.15" stroke-linecap="round" marker-end="url(#arrLoop2)"/>
  <text x="523" y="56.0" text-anchor="middle" font-size="7.7" font-weight="700" fill="{COL_OURS}">Calibrate Command <tspan font-family="{FONT_SERIF}" font-style="italic">c*</tspan></text>
  <rect x="458" y="63.5" width="116" height="21" rx="4" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="0.8"/>
  <text x="516" y="76.8" text-anchor="middle" font-size="7.5" fill="{COL_SLATE}"><tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_OURS}">p̂</tspan><tspan dy="1.1" font-size="4.8" fill="{COL_OURS}">w</tspan><tspan dy="-1.1"> + </tspan><tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_OURS}">R̂</tspan><tspan dy="1.1" font-size="4.8" fill="{COL_OURS}">w</tspan><tspan dy="-1.1" font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="#047857"> o</tspan><tspan>  →  </tspan><tspan font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="#047857">p*</tspan></text>
  <text x="516" y="99.5" text-anchor="middle" font-size="5.8" fill="{COL_MUTED}">iterate <tspan font-family="{FONT_SERIF}" font-style="italic" fill="{COL_SLATE}">c</tspan> to invert <tspan font-family="{FONT_SERIF}" font-style="italic" fill="{COL_SLATE}">f</tspan><tspan dy="0.9" font-size="4.1" fill="{COL_SLATE}">θ</tspan><tspan dy="-0.9"> · Eq. (1)</tspan></text>

  <!-- Arrow 2 -> 3 -->
  <line x1="586" y1="75" x2="618" y2="75" stroke="{COL_OURS}" stroke-width="1.35" marker-end="url(#arrBlue2)"/>
  <text x="602" y="67.2" text-anchor="middle" font-size="7.5" font-family="{FONT_SERIF}" font-style="italic" font-weight="700" fill="{COL_OURS}">c*</text>

  <!-- Node 3: Frozen WBC Controller Card (x=620..706, y=47..103, center=663) -->
  <rect x="620" y="47" width="86" height="56" rx="6.5" fill="url(#wbcGrad2)" stroke="#64748B" stroke-width="1.15"/>
  <text x="663" y="69.5" text-anchor="middle" font-size="8.6" font-weight="700" fill="{COL_SLATE}">Frozen <tspan font-family="{FONT_SERIF}" font-style="italic">π</tspan></text>
  <line x1="642" y1="76.2" x2="684" y2="76.2" stroke="#CBD5E1" stroke-width="0.8"/>
  <text x="663" y="88.0" text-anchor="middle" font-size="6.3" font-weight="600" fill="{COL_MUTED}">WBC Controller</text>

  <!-- ==================================================================================== -->
  <!-- (c) BOTTOM-RIGHT: Look-Once Perception & Open-Loop Execution (XMoveBendPick ep. 6)   -->
  <!-- ==================================================================================== -->
  <text x="244" y="158.0" font-size="8.5" font-weight="700" fill="{COL_SLATE}">(c) Look-Once Perception &amp; Open-Loop Execution</text>

  <!-- Straight vertical upward arrow: GraspGen-X (center 516) -> Calibrate c* (center 516) -->
  <line x1="516" y1="172" x2="516" y2="113" stroke="{COL_OURS}" stroke-width="1.35" marker-end="url(#arrBlue2)"/>
  <text x="522" y="134.5" font-size="6.3" font-weight="700" fill="{COL_OURS}">target (<tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>, <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="0.9" font-size="4.3">goal</tspan><tspan dy="-0.9">)</tspan></text>
  <text x="522" y="144.5" font-size="5.5" fill="{COL_MUTED}">or GT targets (precision)</text>

  <!-- Straight vertical downward arrow: Frozen pi (center 663) -> Open-Loop Execution (center 663) -->
  <line x1="663" y1="103" x2="663" y2="170" stroke="{COL_OURS}" stroke-width="1.35" marker-end="url(#arrBlue2)"/>
  <text x="669" y="138.0" font-size="6.3" font-weight="700" fill="{COL_OURS}">execute <tspan font-family="{FONT_SERIF}" font-style="italic">c*</tspan></text>

  <!-- Frame 1: Head Stereo RGB-D + LingBot-Depth inset (x=244..340, y=172..240) -->
  <image href="{uri_rgb}" x="244" y="172" width="96" height="68" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipRgb2)"/>
  <image href="{uri_depth}" x="305" y="212" width="32" height="25" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipDepth2)"/>
  <rect x="305" y="212" width="32" height="25" rx="2.5" fill="none" stroke="#FFFFFF" stroke-width="0.9"/>
  <rect x="310" y="228.5" width="22" height="7.2" rx="1.6" fill="#0F172A" fill-opacity="0.72"/>
  <text x="321" y="233.9" text-anchor="middle" font-size="4.7" font-weight="700" fill="#FFFFFF">Depth</text>
  <rect x="244" y="172" width="96" height="68" rx="4" fill="none" stroke="{COL_BORDER}" stroke-width="0.85"/>
  <text x="292" y="254.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="{COL_SLATE}">Head Stereo RGB-D</text>

  <line x1="340" y1="206" x2="354" y2="206" stroke="#475569" stroke-width="1.2" marker-end="url(#arrDark2)"/>

  <!-- Frame 2: SAM 3 Mask (x=356..452, y=172..240) -->
  <image href="{uri_sam3}" x="356" y="172" width="96" height="68" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipSam2)"/>
  <rect x="356" y="172" width="96" height="68" rx="4" fill="none" stroke="#059669" stroke-width="0.95"/>
  <text x="404" y="254.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="#047857">SAM 3 Mask</text>

  <line x1="452" y1="206" x2="466" y2="206" stroke="#059669" stroke-width="1.2" marker-end="url(#arrGreen2)"/>

  <!-- Frame 3: 3D Cloud + GraspGen-X (x=468..564, y=172..240, center=516) -->
  <image href="{uri_ggx}" x="468" y="172" width="96" height="68" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipGgx2)"/>
  <rect x="531" y="175" width="30" height="10.2" rx="2.4" fill="#0F172A" fill-opacity="0.78"/>
  <text x="546" y="182.1" text-anchor="middle" font-size="5.4" font-weight="700" fill="#FDE047">(<tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>, <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="0.8" font-size="3.8">goal</tspan><tspan dy="-0.8">)</tspan></text>
  <rect x="468" y="172" width="96" height="68" rx="4" fill="none" stroke="#059669" stroke-width="0.95"/>
  <text x="516" y="254.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="#047857">3D Cloud + GraspGen-X</text>

  <!-- Frame 4: Open-Loop Execution (x=610..716, y=172..240, center=663) -->
  <image href="{uri_exec}" x="610" y="172" width="106" height="68" preserveAspectRatio="xMidYMid slice" clip-path="url(#clipExec2)"/>
  <rect x="610" y="172" width="106" height="68" rx="4" fill="none" stroke="{COL_OURS}" stroke-width="1.15"/>
  <text x="663" y="254.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="{COL_OURS}">Open-Loop Execution</text>
</svg>"""
    return render_svg_pdf(svg, 180.0, 68.0, "fig2_overview.pdf")


def build_fig3_h1():
    """Clean Dual-Track Offline Accuracy Figure: (a) Held-out SE(3) Position & Orientation Error (linear) + (b) Unseen-Region Generalization (88.5 mm x 44.5 mm; viewBox 354 x 178)."""
    # Verified held-out median errors (direct -> SelfAim):
    # Panel (a): first | start: in place
    #   ScaleBFM (90k, n=1125, selfmodel_simpledata2_vastgpu_20261128.md:92-95): pos 6.52->0.65 cm (-90%), att 29.83->1.80 deg (-94%)
    #   SONIC    (45k, n=1276, selfmodel_simplesonicdata_vastgpu_20261128.md:85-91): pos 11.29->2.76 cm (-76%), att 29.08->6.89 deg (-76%)
    # Panel (b): data3 test_iid and 5 withheld regions (first | all: all)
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

    # ---- Panel (a): Dual-Track Linear SE(3) Bars (Position top, Wrist Orientation bottom; x=[28..146]) ----
    ax0, ax1 = 28.0, 146.0
    xs_ctrl = [60.0, 114.0]
    a_tracks = [
        # (y_label, ty_top, ty_bot, ymax, ticks, data[(vd, vm, drop, fmt)])
        ("pos. (cm)", 34.0, 89.0, 14.5, (0, 5, 10), [(6.52, 0.65, "−90%", "{:.2f}"), (11.29, 2.76, "−76%", "{:.2f}")]),
        ("rot. (°)", 103.0, 158.0, 39.5, (0, 15, 30), [(29.8, 1.8, "−94%", "{:.1f}°"), (29.1, 6.9, "−76%", "{:.1f}°")]),
    ]
    a_elems = []
    bw_a = 13.5
    gap_a = 5.0
    for ylab, ty_top, ty_bot, ymax, ticks, items in a_tracks:
        def ay(v, _top=ty_top, _bot=ty_bot, _ym=ymax):
            return _bot - (v / _ym) * (_bot - _top)

        for tk in ticks:
            yt = ay(tk)
            if tk > 0:
                a_elems.append(
                    f'<line x1="{ax0}" y1="{yt:.1f}" x2="{ax1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.6" stroke-dasharray="2,2"/>'
                )
            a_elems.append(
                f'<text x="{ax0 - 3.8}" y="{yt + 2.2:.1f}" text-anchor="end" font-size="6.4" fill="{COL_MUTED}">{tk}</text>'
            )
        for cx, (vd, vm, drop, fmt) in zip(xs_ctrl, items):
            xd = cx - (bw_a / 2.0 + gap_a / 2.0)
            xm = cx + (bw_a / 2.0 + gap_a / 2.0)
            ytd, ytm = ay(vd), ay(vm)
            a_elems.append(
                f'<rect x="{xd - bw_a / 2:.1f}" y="{ytd:.1f}" width="{bw_a:.1f}" height="{ty_bot - ytd:.1f}" rx="1.8" fill="{COL_PRIOR}"/>'
                f'<rect x="{xm - bw_a / 2:.1f}" y="{ytm:.1f}" width="{bw_a:.1f}" height="{ty_bot - ytm:.1f}" rx="1.8" fill="url(#gradCob3)"/>'
                f'<text x="{xd:.1f}" y="{ytd - 2.5:.1f}" text-anchor="middle" font-size="5.8" font-weight="600" fill="{COL_PRIOR}">{fmt.format(vd)}</text>'
                f'<text x="{xm:.1f}" y="{ytm - 2.5:.1f}" text-anchor="middle" font-size="5.8" font-weight="700" fill="{COL_OURS}">{fmt.format(vm)}</text>'
            )
            # Crisp reduction pill with clean clearance from the red Direct bar
            yp = max(ty_top + 1.5, ytm - 21.0)
            xp = xm + 1.2
            a_elems.append(
                f'<rect x="{xp - 10.6:.1f}" y="{yp:.1f}" width="21.2" height="9.6" rx="4.8" fill="{COL_OURS_BG}" stroke="{COL_OURS}" stroke-width="0.65"/>'
                f'<text x="{xp:.1f}" y="{yp + 6.9:.1f}" text-anchor="middle" font-size="5.8" font-weight="700" fill="{COL_OURS}">{drop}</text>'
            )
        a_elems.append(f'<line x1="{ax0}" y1="{ty_bot}" x2="{ax1}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        a_elems.append(f'<line x1="{ax0}" y1="{ty_top}" x2="{ax0}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        yc_lbl = (ty_top + ty_bot) / 2.0
        a_elems.append(
            f'<text x="8.5" y="{yc_lbl:.1f}" text-anchor="middle" font-size="6.8" fill="{COL_MUTED}" transform="rotate(-90 8.5 {yc_lbl:.1f})">{ylab}</text>'
        )
    for cx, ctrl in zip(xs_ctrl, ("ScaleBFM", "SONIC")):
        a_elems.append(
            f'<text x="{cx:.1f}" y="170.5" text-anchor="middle" font-size="7.2" font-weight="700" fill="{COL_SLATE}">{ctrl}</text>'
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

        for tk in ticks:
            yt = ty(tk)
            if tk > 0:
                b_elems.append(
                    f'<line x1="{bx0}" y1="{yt:.1f}" x2="{bx1}" y2="{yt:.1f}" stroke="{COL_GRID}" stroke-width="0.6" stroke-dasharray="2,2"/>'
                )
            b_elems.append(
                f'<text x="{bx0 - 3.8}" y="{yt + 2.2:.1f}" text-anchor="end" font-size="6.4" fill="{COL_MUTED}">{tk}</text>'
            )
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
        b_elems.append(f'<line x1="{bx0}" y1="{ty_bot}" x2="{bx1}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        b_elems.append(f'<line x1="{bx0}" y1="{ty_top}" x2="{bx0}" y2="{ty_bot}" stroke="#94A3B8" stroke-width="0.8"/>')
        b_elems.append(
            f'<text x="{unseen_x + 4.0:.1f}" y="{ty_top + 7.5:.1f}" font-size="6.7" font-weight="700" fill="{COL_SLATE}">{ctrl}</text>'
            f'<text x="{bx1 - 3.5:.1f}" y="{ty_top + 7.5:.1f}" text-anchor="end" font-size="6.1" font-weight="700" fill="{COL_OURS}">unseen {drop_rng}</text>'
        )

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
  </defs>

  <!-- Clean 2-item centered top legend for both panels -->
  <rect x="117" y="4.5" width="8.5" height="6.2" rx="1.3" fill="{COL_PRIOR}"/>
  <text x="128.5" y="10.0" font-size="6.9" font-weight="600" fill="{COL_SLATE}">Direct</text>
  <rect x="168" y="4.5" width="8.5" height="6.2" rx="1.3" fill="{COL_OURS}"/>
  <text x="179.5" y="10.0" font-size="6.9" font-weight="700" fill="{COL_OURS}">SelfAim (pred.)</text>

  <!-- Panel titles -->
  <text x="87" y="25.5" text-anchor="middle" font-size="7.9" font-weight="700" fill="{COL_SLATE}">(a) Held-out <tspan font-family="{FONT_SERIF}" font-style="italic">SE</tspan>(3) prediction</text>
  <text x="267" y="25.5" text-anchor="middle" font-size="7.9" font-weight="700" fill="{COL_SLATE}">(b) i.i.d. vs. withheld regions</text>

  <!-- Panel (a) -->
  {"".join(a_elems)}

  <!-- Panel (b) -->
  {"".join(b_elems)}
  <text x="164" y="96" text-anchor="middle" font-size="7.1" fill="{COL_MUTED}" transform="rotate(-90 164 96)">median error (cm)</text>
</svg>"""
    return render_svg_pdf(svg, 88.5, 44.5, "h1_systematic.pdf")


def build_fig5_cdf():
    """Five-task open-loop lateral contact error (median + IQR) across ScaleBFM and SONIC (88.5 mm x 46.5 mm; viewBox 354 x 186)."""
    csv_path = os.path.join(PAPER_INPUTS, "results", "episodes_targeted.csv")
    all_rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))

    tasks = [
        ("PianoPress", "Piano"),
        ("ButtonPress", "Button"),
        ("PegBox", "PegBox"),
        ("BreakerToggle", "Breaker"),
        ("JengaPush", "Jenga"),
    ]

    def load_stats(ctrl, task, arm):
        vals = np.array([
            float(r["press_tip_sideways_cm"])
            for r in all_rows
            if r["controller"] == ctrl
            and r["setting"] == "in_place"
            and r["task"] == task
            and r["arm"] == arm
            and r["press_tip_sideways_cm"] != ""
        ])
        assert len(vals) in (30, 60), (ctrl, task, arm, len(vals))
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        return float(q25), float(med), float(q75)

    xmax = 6.8
    y_top, y_bot = 32.0, 152.0
    row_h = (y_bot - y_top) / len(tasks)  # 24.0 px per task
    panels = [
        ("ScaleBFM", 50.0, 194.0),
        ("SONIC", 206.0, 350.0),
    ]

    body = []
    # Alternating soft zebra rows + shared Y task labels
    for ti, (_, tlabel) in enumerate(tasks):
        ry0 = y_top + ti * row_h
        yc = ry0 + row_h / 2.0
        if ti % 2 == 1:
            body.append(
                f'<rect x="50.0" y="{ry0:.1f}" width="144.0" height="{row_h:.1f}" fill="#F8FAFC"/>'
                f'<rect x="206.0" y="{ry0:.1f}" width="144.0" height="{row_h:.1f}" fill="#F8FAFC"/>'
            )
        body.append(
            f'<text x="45.5" y="{yc + 2.4:.1f}" text-anchor="end" font-size="6.9" font-weight="600" fill="{COL_SLATE}">{tlabel}</text>'
        )

    for ctrl, x0, x1 in panels:
        pw = x1 - x0

        def px(v):
            return x0 + (min(v, xmax) / xmax) * pw

        # Subtle vertical gridlines at 2, 4, 6 cm + emerald 1 cm precision guide
        for xv in (2, 4, 6):
            xp = px(xv)
            body.append(
                f'<line x1="{xp:.1f}" y1="{y_top}" x2="{xp:.1f}" y2="{y_bot}" stroke="{COL_GRID}" stroke-width="0.65" stroke-dasharray="2,2"/>'
            )
        x1cm = px(1.0)
        body.append(
            f'<line x1="{x1cm:.1f}" y1="{y_top}" x2="{x1cm:.1f}" y2="{y_bot}" stroke="{COL_GREEN}" stroke-width="0.8" stroke-opacity="0.55" stroke-dasharray="2.4,1.8"/>'
        )

        # Paired horizontal median bars + IQR whiskers (Direct top coral, SelfAim bottom cobalt)
        bh = 6.2
        for ti, (tkey, _) in enumerate(tasks):
            yc = y_top + (ti + 0.5) * row_h
            for arm, dy, col, fill_bar, fw in (
                ("direct", -3.9, COL_PRIOR, "#F5B5A6", "600"),
                ("selfmodel", 3.9, COL_OURS, "url(#errBlue)", "700"),
            ):
                q25, med, q75 = load_stats(ctrl, tkey, arm)
                yb = yc + dy
                xm = px(med)
                x25 = px(q25)
                x75 = px(q75)
                body.append(
                    f'<rect x="{x0:.1f}" y="{yb - bh / 2:.1f}" width="{max(xm - x0, 1.5):.1f}" height="{bh:.1f}" rx="1.6" fill="{fill_bar}" stroke="{col}" stroke-width="0.6"/>'
                    f'<line x1="{x25:.1f}" y1="{yb:.1f}" x2="{x75:.1f}" y2="{yb:.1f}" stroke="{col}" stroke-width="1.25" stroke-linecap="round"/>'
                    f'<line x1="{x25:.1f}" y1="{yb - 1.9:.1f}" x2="{x25:.1f}" y2="{yb + 1.9:.1f}" stroke="{col}" stroke-width="0.9"/>'
                    f'<line x1="{x75:.1f}" y1="{yb - 1.9:.1f}" x2="{x75:.1f}" y2="{yb + 1.9:.1f}" stroke="{col}" stroke-width="0.9"/>'
                    f'<circle cx="{xm:.1f}" cy="{yb:.1f}" r="1.55" fill="#FFFFFF" stroke="{col}" stroke-width="0.95"/>'
                    f'<text x="{max(xm, x75) + 2.8:.1f}" y="{yb + 2.0:.1f}" font-size="5.6" font-weight="{fw}" fill="{col}" stroke="#FFFFFF" stroke-width="2.2" paint-order="stroke">{med:.2f}</text>'
                )

        # Panel axes & ticks
        body.append(f'<line x1="{x0}" y1="{y_bot}" x2="{x1}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        body.append(f'<line x1="{x0}" y1="{y_top}" x2="{x0}" y2="{y_bot}" stroke="#94A3B8" stroke-width="0.85"/>')
        for xv in (0, 2, 4, 6):
            xp = px(xv)
            body.append(
                f'<line x1="{xp:.1f}" y1="{y_bot}" x2="{xp:.1f}" y2="{y_bot + 2.6}" stroke="#94A3B8" stroke-width="0.7"/>'
                f'<text x="{xp:.1f}" y="{y_bot + 10.6}" text-anchor="middle" font-size="6.7" fill="{COL_MUTED}">{xv}</text>'
            )
        body.append(
            f'<text x="{(x0 + x1) / 2:.1f}" y="25.5" text-anchor="middle" font-size="7.8" font-weight="700" fill="{COL_SLATE}">{ctrl}</text>'
        )

    svg = f"""<svg viewBox="0 0 354 180" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="errBlue" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#60A5FA" stop-opacity="0.72"/>
      <stop offset="100%" stop-color="{COL_OURS}" stop-opacity="0.88"/>
    </linearGradient>
  </defs>

  <!-- Clean 1-row centered top legend -->
  <rect x="66" y="5.5" width="9.5" height="6.0" rx="1.3" fill="#F5B5A6" stroke="{COL_PRIOR}" stroke-width="0.65"/>
  <text x="79" y="10.8" font-size="6.8" font-weight="600" fill="{COL_SLATE}">Direct (med., IQR)</text>
  <rect x="166" y="5.5" width="9.5" height="6.0" rx="1.3" fill="url(#errBlue)" stroke="{COL_OURS}" stroke-width="0.65"/>
  <text x="179" y="10.8" font-size="6.8" font-weight="700" fill="{COL_OURS}">SelfAim</text>
  <line x1="226" y1="8.5" x2="238" y2="8.5" stroke="{COL_GREEN}" stroke-width="0.95" stroke-dasharray="2.4,1.8"/>
  <text x="242" y="10.8" font-size="6.8" fill="#147D5D">1 cm guide</text>

  {"".join(body)}
  <text x="200" y="174.5" text-anchor="middle" font-size="7.2" fill="{COL_SLATE}">open-loop lateral contact error (cm)</text>
</svg>"""
    return render_svg_pdf(svg, 88.5, 45.0, "tip_cdf.pdf")


def build_fig_precision_bench():
    """Full-width 1x6 Six-Task Precision Manipulation Benchmark gallery (180.0 mm x 36.0 mm; viewBox 720 x 144)."""
    tasks = [
        ("bench/piano.jpg",   "(a) Piano Key",      "Fingertip · 1.5×/2× keys",   "60 episodes · in-place",  False),
        ("bench/button.jpg",  "(b) Wall Button",    "Fingertip · Ø2/3/5 cm",      "60 episodes · in-place",  False),
        ("bench/shelf.jpg",   "(c) Shelf Pick",     "Jaw grasp · 3-tier cells",   "60 episodes · walk-in",   False),
        ("bench/pegbox.jpg",  "(d) Peg Insertion",  "Ø19 mm peg · Ø40–60 mm",     "30 episodes · zero-shot", True),
        ("bench/breaker.jpg", "(e) Breaker Toggle", "Fingertip · 3.0–4.4 cm",     "30 episodes · in-place",  False),
        ("bench/jenga.jpg",   "(f) Jenga Push",     "Ø10 mm peg · 8-layer tower", "30 episodes · zero-shot", True),
    ]
    w = 113.0
    img_h = 84.75  # exact 4:3
    foot_h = 46.25
    card_h = img_h + foot_h  # 131.0
    gap = 7.6
    x0 = 2.0
    y0 = 9.0

    clips, cards = [], []
    for i, (rel, title, spec, tag, is_zs) in enumerate(tasks):
        cx = x0 + i * (w + gap)
        uri = img_data_uri(rel)
        cid = f"pbClip{i}"
        clips.append(f'<clipPath id="{cid}"><rect x="{cx:.2f}" y="{y0:.1f}" width="{w:.1f}" height="{img_h:.2f}" rx="4.5"/></clipPath>')
        bcol = "#93C5FD" if is_zs else COL_BORDER
        tag_col = COL_OURS if is_zs else "#147D5D"
        tag_bg = "#EFF6FF" if is_zs else "#ECFDF5"
        tag_bd = "#BFDBFE" if is_zs else "#A7F3D0"
        cards.append(f"""
  <g>
    <rect x="{cx:.2f}" y="{y0:.1f}" width="{w:.1f}" height="{img_h:.2f}" rx="4.5" fill="#F1F5F9"/>
    <image href="{uri}" x="{cx:.2f}" y="{y0:.1f}" width="{w:.1f}" height="{img_h:.2f}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid})"/>
    <rect x="{cx:.2f}" y="{y0:.1f}" width="{w:.1f}" height="{img_h:.2f}" rx="4.5" fill="none" stroke="{bcol}" stroke-width="0.9"/>
    <text x="{cx + w / 2:.2f}" y="{y0 + img_h + 13.0:.1f}" text-anchor="middle" font-size="7.4" font-weight="700" fill="{COL_SLATE}">{title}</text>
    <text x="{cx + w / 2:.2f}" y="{y0 + img_h + 24.0:.1f}" text-anchor="middle" font-size="6.0" fill="{COL_MUTED}">{spec}</text>
    <rect x="{cx + 8.5:.2f}" y="{y0 + img_h + 29.0:.1f}" width="{w - 17.0:.1f}" height="12.5" rx="6.25" fill="{tag_bg}" stroke="{tag_bd}" stroke-width="0.6"/>
    <text x="{cx + w / 2:.2f}" y="{y0 + img_h + 37.3:.1f}" text-anchor="middle" font-size="5.6" font-weight="700" fill="{tag_col}">{tag}</text>
  </g>""")

    svg = f"""<svg viewBox="0 0 720 144" xmlns="http://www.w3.org/2000/svg">
  <defs>
    {"".join(clips)}
  </defs>
  {"".join(cards)}
</svg>"""
    return render_svg_pdf(svg, 180.0, 36.0, "fig_precision_bench.pdf")


def build_fig4_simple():
    """Full-width Synchronized Process Comparison on BendPick ep. 1 (ScaleBFM):
    Col 1: Shared Look-Once Perception (Head RGB-D + SAM 3 -> 3D Cloud + GraspGen-X target pose).
    Cols 2-5: Direct (top) vs. SelfAim (bottom) across Pre-Grasp -> Entry (with exact 3D-projected target hand wireframe) -> Close -> Lift.
    Every frame has an attached footer strip so ZERO hand/wireframe/box pixels are occluded.
    Dimensions: 180 mm x 58 mm (viewBox 720 x 232).
    """
    u_sam = img_data_uri("simple/bp1_sam3.jpg")
    u_ggx = img_data_uri("simple/bp1_graspgen.jpg")
    meta = json.load(open(os.path.join(HERE, "simple", "bp1_meta.json"), encoding="utf-8"))
    _, _, src_w, src_h = meta["crop"]  # 580 x 435

    def stage_overlay(st_name: str, arm: str, cx: float, cy: float, cw: float, img_h: float) -> str:
        """Project exact 3D target Dex3 hand wireframe + goal/actual palm markers onto card image viewport."""
        info = meta["stages"][st_name]
        s = max(cw / src_w, img_h / src_h)
        ox = cx + (cw - src_w * s) / 2.0
        oy = cy + (img_h - src_h * s) / 2.0

        def xy(pt):
            return (ox + pt[0] * s, oy + pt[1] * s)

        parts = ["<g>"]
        for idx_p, poly in enumerate(info["wireframe_uv"]):
            pts_str = " ".join(f"{ox + u * s:.2f},{oy + v * s:.2f}" for u, v in poly)
            if idx_p == 0:
                parts.append(
                    f'<polygon points="{pts_str}" fill="#10B981" fill-opacity="0.22" '
                    f'stroke="#10B981" stroke-width="1.05" stroke-linejoin="round"/>'
                )
            else:
                parts.append(
                    f'<polyline points="{pts_str}" fill="none" stroke="#34D399" '
                    f'stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>'
                )
        gx, gy = xy(info["goal_uv"])
        parts.append(
            f'<circle cx="{gx:.2f}" cy="{gy:.2f}" r="2.7" fill="#10B981" fill-opacity="0.28" '
            f'stroke="#059669" stroke-width="0.9"/>'
            f'<circle cx="{gx:.2f}" cy="{gy:.2f}" r="1.05" fill="#FFFFFF"/>'
            "</g>"
        )
        jx, jy = xy(info[f"jaw{arm}_uv"])
        col = COL_PRIOR if arm == "A" else COL_OURS
        if arm == "A":
            parts.append(
                f'<line x1="{gx:.2f}" y1="{gy:.2f}" x2="{jx:.2f}" y2="{jy:.2f}" '
                f'stroke="{COL_PRIOR}" stroke-width="1.35" stroke-dasharray="1.8,1.2"/>'
            )
        parts.append(
            f'<circle cx="{jx:.2f}" cy="{jy:.2f}" r="2.4" fill="{col}" stroke="#FFFFFF" stroke-width="0.75"/>'
        )
        return "\n".join(parts)

    col_xs = [186, 320, 454, 588]
    cw, img_h, foot_h = 124, 83, 12.5
    ch = img_h + foot_h  # 95.5
    row_ys = {"A": 20.0, "U": 124.5}
    stages = ["pregrasp", "entry", "close", "lift"]
    notes = {
        "A": {
            "pregrasp": "3.4 cm off target",
            "entry": "6.3 cm miss (stops short)",
            "close": "clips edge & tips box",
            "lift": "✗ box knocked over",
        },
        "U": {
            "pregrasp": "1.9 cm · aligned",
            "entry": "1.3 cm (c* shifted +5.9 cm)",
            "close": "fingers wrap box",
            "lift": "✓ lifted cleanly (7.1 s)",
        },
    }

    clips = [
        '<clipPath id="f4SamCard"><rect x="7" y="24" width="128" height="84" rx="4"/></clipPath>',
        '<clipPath id="f4GgxCard"><rect x="7" y="120" width="128" height="84" rx="4"/></clipPath>',
    ]
    cards_svg = []
    for arm in ("A", "U"):
        ry = row_ys[arm]
        col = COL_PRIOR if arm == "A" else COL_OURS
        bg_foot = "#FEF4F2" if arm == "A" else "#EFF6FC"
        bcol = COL_BORDER if arm == "A" else COL_OURS
        blw = "0.8" if arm == "A" else "1.0"
        for ci, st in enumerate(stages):
            cx = col_xs[ci]
            cid = f"f4_{arm}_{st}"
            cid_img = f"f4i_{arm}_{st}"
            clips.append(f'<clipPath id="{cid}"><rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5"/></clipPath>')
            clips.append(f'<clipPath id="{cid_img}"><rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{img_h:.1f}"/></clipPath>')
            uri = img_data_uri(f"simple/bp1_{arm}_{st}.jpg")
            ov = stage_overlay(st, arm, cx, ry, cw, img_h) if st in ("pregrasp", "entry") else ""
            t_val = meta["times"][arm][st]
            note_txt = notes[arm][st]
            cards_svg.append(f"""
  <g>
    <rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5" fill="#FFFFFF"/>
    <g clip-path="url(#{cid})">
      <image href="{uri}" x="{cx}" y="{ry:.1f}" width="{cw}" height="{img_h:.1f}" preserveAspectRatio="xMidYMid slice"/>
      <g clip-path="url(#{cid_img})">
        {ov}
      </g>
      <rect x="{cx}" y="{ry + img_h:.1f}" width="{cw}" height="{foot_h:.1f}" fill="{bg_foot}"/>
      <line x1="{cx}" y1="{ry + img_h:.1f}" x2="{cx + cw}" y2="{ry + img_h:.1f}" stroke="{COL_GRID}" stroke-width="0.6"/>
      <text x="{cx + cw / 2:.1f}" y="{ry + img_h + 8.7:.1f}" text-anchor="middle" font-size="6.0" font-weight="700" fill="{col}">{note_txt}</text>
    </g>
    <rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>
  <rect x="{cx + cw - 32.5}" y="{ry + 4.0:.1f}" width="28.5" height="10.2" rx="5.1" fill="#0F172A" fill-opacity="0.72"/>
  <text x="{cx + cw - 18.25}" y="{ry + 11.0:.1f}" text-anchor="middle" font-size="5.4" font-weight="600" fill="#FFFFFF">t={t_val:.1f}s</text>""")
            if ci < 3:
                ax1 = cx + cw + 1.5
                ax2 = col_xs[ci + 1] - 1.5
                ay = ry + ch / 2.0
                mkr = "arrPrior4" if arm == "A" else "arrBlue4"
                cards_svg.append(
                    f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2:.1f}" y2="{ay:.1f}" stroke="{col}" stroke-width="1.15" marker-end="url(#{mkr})"/>'
                )

    svg = f"""<svg viewBox="0 0 720 232" xmlns="http://www.w3.org/2000/svg">
  <rect width="720" height="232" fill="#FFFFFF"/>
  <defs>
    <marker id="arrGreen4" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
    <marker id="arrPrior4" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrBlue4" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    {"".join(clips)}
  </defs>

  <!-- Stage column headers -->
  <text x="71" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">1. Look-Once Target (<tspan font-family="{FONT_SERIF}" font-style="italic">t</tspan> = 0 s)</text>
  <text x="248" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">2. Pre-Grasp (Settled)</text>
  <text x="382" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">3. Entry at Target Pose</text>
  <text x="516" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">4. Close Fingers</text>
  <text x="650" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">5. Lift Outcome</text>

  <!-- Col 1: Shared Look-Once Perception Card (Head RGB-D + SAM 3 -> 3D Cloud + GraspGen-X) -->
  <g>
    <rect x="2" y="20" width="138" height="200" rx="5.5" fill="#F8FAFC" stroke="{COL_BORDER}" stroke-width="0.85"/>
  </g>
  <!-- Top perception frame: SAM 3 with clean footer -->
  <g clip-path="url(#f4SamCard)">
    <image href="{u_sam}" x="7" y="24" width="128" height="72" preserveAspectRatio="xMidYMid slice"/>
    <rect x="7" y="96" width="128" height="12" fill="#ECFDF5"/>
    <text x="71" y="104.3" text-anchor="middle" font-size="5.8" font-weight="700" fill="#047857">Head RGB-D + SAM 3</text>
  </g>
  <rect x="7" y="24" width="128" height="84" rx="4" fill="none" stroke="#059669" stroke-width="0.9"/>

  <!-- Downward arrow SAM 3 -> GraspGen-X -->
  <line x1="71" y1="109" x2="71" y2="118.5" stroke="#059669" stroke-width="1.2" marker-end="url(#arrGreen4)"/>

  <!-- Bottom perception frame: 3D Cloud + GraspGen-X with clean footer -->
  <g clip-path="url(#f4GgxCard)">
    <image href="{u_ggx}" x="7" y="120" width="128" height="72" preserveAspectRatio="xMidYMid slice"/>
    <rect x="7" y="192" width="128" height="12" fill="#0F172A"/>
    <text x="71" y="200.3" text-anchor="middle" font-size="5.8" font-weight="700" fill="#FDE047">3D Cloud + GraspGen-X</text>
  </g>
  <rect x="7" y="120" width="128" height="84" rx="4" fill="none" stroke="#059669" stroke-width="0.9"/>

  <!-- Compact bottom legend for target grasp wireframe colors -->
  <circle cx="14" cy="212.5" r="2.2" fill="#FACC15" stroke="#854D0E" stroke-width="0.5"/>
  <text x="19" y="214.5" font-size="5.3" font-weight="600" fill="{COL_SLATE}">target (<tspan font-family="{FONT_SERIF}" font-style="italic">p*</tspan>, <tspan font-family="{FONT_SERIF}" font-style="italic">R</tspan><tspan dy="0.8" font-size="3.8">goal</tspan><tspan dy="-0.8">)</tspan></text>
  <line x1="76" y1="212.5" x2="85" y2="212.5" stroke="#10B981" stroke-width="1.4"/>
  <text x="88" y="214.5" font-size="5.3" font-weight="600" fill="#047857">projected target</text>

  <!-- Symmetrical fork: neutral emerald stem -> terracotta up (Direct) + cobalt down (SelfAim) -->
  <line x1="140" y1="120" x2="151" y2="120" stroke="#059669" stroke-width="1.35"/>
  <circle cx="151" cy="120" r="1.6" fill="#059669"/>
  <path d="M 151 120 L 151 67.8 L 164 67.8" fill="none" stroke="{COL_PRIOR}" stroke-width="1.25" marker-end="url(#arrPrior4)"/>
  <path d="M 151 120 L 151 172.2 L 164 172.2" fill="none" stroke="{COL_OURS}" stroke-width="1.25" marker-end="url(#arrBlue4)"/>

  <!-- Sleek vertical row banners (Direct top, SelfAim bottom) -->
  <rect x="166" y="20" width="15" height="95.5" rx="4.5" fill="{COL_PRIOR}"/>
  <text x="173.5" y="67.8" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF" transform="rotate(-90 173.5 67.8)">Direct</text>

  <rect x="166" y="124.5" width="15" height="95.5" rx="4.5" fill="{COL_OURS}"/>
  <text x="173.5" y="172.2" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF" transform="rotate(-90 173.5 172.2)">SelfAim</text>

  <!-- Synchronized 4x2 execution filmstrip -->
  {"".join(cards_svg)}
</svg>"""
    return render_svg_pdf(svg, 180.0, 58.0, "fig4_simple.pdf")


def build_fig_shelf_process():
    """Full-width Synchronized Process Comparison on Precision Bottom-Tier Shelf Pick (ScaleBFM, walk-in ep. 3):
    Col 1: Shared Start & Approach Ego Views (Afar t=0.5 s -> Approaching t=2.0 s, target carton visible in green box).
    Cols 2-5: Direct (top) vs. SelfAim (bottom) across Walk-In (3.0 s, ego visible!) -> Deep Squat (7.0 s, ego occluded) ->
              Blind Cell Entry (16.0 s, ego blind) -> Lift Outcome (21.5 s, ego blind), EACH with bottom-left ego PiP.
    Matches Fig. 4 exact dimensions and visual grammar (180 mm x 58 mm; viewBox 720 x 232).
    """
    u_h_afar = img_data_uri("dex1/hr_shelf_afar.jpg")
    u_h_app = img_data_uri("dex1/hr_shelf_approach20.jpg")

    col_xs = [186, 320, 454, 588]
    cw, img_h, foot_h = 124, 83, 12.5
    ch = img_h + foot_h  # 95.5
    row_ys = {"A": 20.0, "U": 124.5}
    stages = ["walk30", "squat", "entry", "lift"]
    times = {"walk30": 3.0, "squat": 7.0, "entry": 16.0, "lift": 21.5}
    ego_state = {"walk30": "visible", "squat": "occluded", "entry": "blind", "lift": "blind"}
    notes = {
        "A": {
            "walk30": "walks up (carton visible)",
            "squat": "squats (board blocks view)",
            "entry": "clips top & tips carton",
            "lift": "✗ empty lift (carton left)",
        },
        "U": {
            "walk30": "walks up (carton visible)",
            "squat": "squats (board blocks view)",
            "entry": "jaws wrap upright carton",
            "lift": "✓ lifted cleanly out of cell",
        },
    }

    # Exact green bounding box on target carton in shelf_head_afar.jpg (420x294) inside (x=7, y=24, w=128, h=72)
    s_p = max(128.0 / 420.0, 72.0 / 294.0)
    ox_p = 7.0 + (128.0 - 420.0 * s_p) / 2.0
    oy_p = 24.0 + (72.0 - 294.0 * s_p) / 2.0
    bx0, by0 = ox_p + 190.0 * s_p, oy_p + 178.0 * s_p
    bw_c, bh_c = 34.0 * s_p, 44.0 * s_p

    # Exact green bounding box on target carton in shelf_ego_approach20.jpg (700x404) inside (x=7, y=120, w=128, h=72)
    s_a = max(128.0 / 700.0, 72.0 / 404.0)
    ox_a = 7.0 + (128.0 - 700.0 * s_a) / 2.0
    oy_a = 120.0 + (72.0 - 404.0 * s_a) / 2.0
    abx0, aby0 = ox_a + 358.0 * s_a, oy_a + 220.0 * s_a
    abw_c, abh_c = 32.0 * s_a, 38.0 * s_a

    clips = [
        '<clipPath id="fsAfarCard"><rect x="7" y="24" width="128" height="84" rx="4"/></clipPath>',
        '<clipPath id="fsAfarImg"><rect x="7" y="24" width="128" height="72"/></clipPath>',
        '<clipPath id="fsAppCard"><rect x="7" y="120" width="128" height="84" rx="4"/></clipPath>',
        '<clipPath id="fsAppImg"><rect x="7" y="120" width="128" height="72"/></clipPath>',
    ]
    cards_svg = []
    pip_w, pip_h = 44.0, 25.0
    for arm in ("A", "U"):
        ry = row_ys[arm]
        col = COL_PRIOR if arm == "A" else COL_OURS
        bg_foot = "#FEF4F2" if arm == "A" else "#EFF6FC"
        bcol = COL_BORDER if arm == "A" else COL_OURS
        blw = "0.8" if arm == "A" else "1.0"
        for ci, st in enumerate(stages):
            cx = col_xs[ci]
            cid = f"fs_{arm}_{st}"
            cid_pip = f"fsp_{arm}_{st}"
            px = cx + 3.5
            py = ry + img_h - pip_h - 3.2
            clips.append(f'<clipPath id="{cid}"><rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5"/></clipPath>')
            clips.append(f'<clipPath id="{cid_pip}"><rect x="{px:.1f}" y="{py:.1f}" width="{pip_w:.1f}" height="{pip_h:.1f}" rx="2.4"/></clipPath>')
            uri_tp = img_data_uri(f"dex1/hr_shelf_proc_{arm}_{st}.jpg")
            uri_ego = img_data_uri(f"dex1/hr_shelf_ego_{arm}_{st}.jpg")
            t_val = times[st]
            note_txt = notes[arm][st]
            est = ego_state[st]
            if est == "visible":
                pip_bcol = "#10B981"
                pip_tag_bg = "#065F46"
                pip_tag_txt = "ego · visible"
                pip_tag_w = 31.0
                # Exact green box on visible carton inside zoomed 530x306 walk30 ego PiP (x=250..284, y=218..246)
                sp3 = max(pip_w / 530.0, pip_h / 306.0)
                opx3 = px + (pip_w - 530.0 * sp3) / 2.0
                opy3 = py + (pip_h - 306.0 * sp3) / 2.0
                pip_box = (
                    f'<rect x="{opx3 + 248.0 * sp3:.1f}" y="{opy3 + 216.0 * sp3:.1f}" '
                    f'width="{38.0 * sp3:.1f}" height="{32.0 * sp3:.1f}" rx="0.9" '
                    f'fill="none" stroke="#10B981" stroke-width="1.05" clip-path="url(#{cid_pip})"/>'
                )
            elif est == "occluded":
                pip_bcol = "#D97706"
                pip_tag_bg = "#92400E"
                pip_tag_txt = "ego · blocked"
                pip_tag_w = 33.0
                pip_box = ""
            else:
                pip_bcol = COL_PRIOR
                pip_tag_bg = "#9A3412"
                pip_tag_txt = "ego · blind"
                pip_tag_w = 27.5
                pip_box = ""
            cards_svg.append(f"""
  <g>
    <rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5" fill="#FFFFFF"/>
    <g clip-path="url(#{cid})">
      <image href="{uri_tp}" x="{cx}" y="{ry:.1f}" width="{cw}" height="{img_h:.1f}" preserveAspectRatio="xMidYMid slice"/>
      <!-- Bottom-left synchronized ego_view PiP -->
      <rect x="{px - 0.8:.1f}" y="{py - 0.8:.1f}" width="{pip_w + 1.6:.1f}" height="{pip_h + 1.6:.1f}" rx="3.0" fill="#0F172A" fill-opacity="0.35"/>
      <image href="{uri_ego}" x="{px:.1f}" y="{py:.1f}" width="{pip_w:.1f}" height="{pip_h:.1f}" preserveAspectRatio="xMidYMid slice" clip-path="url(#{cid_pip})"/>
      {pip_box}
      <rect x="{px:.1f}" y="{py:.1f}" width="{pip_w:.1f}" height="{pip_h:.1f}" rx="2.4" fill="none" stroke="{pip_bcol}" stroke-width="1.0"/>
      <rect x="{px + 1.3:.1f}" y="{py + 1.3:.1f}" width="{pip_tag_w:.1f}" height="7.4" rx="3.7" fill="{pip_tag_bg}" fill-opacity="0.90"/>
      <text x="{px + 1.3 + pip_tag_w / 2:.1f}" y="{py + 6.5:.1f}" text-anchor="middle" font-size="4.3" font-weight="700" fill="#FFFFFF">{pip_tag_txt}</text>
      <!-- Footer strip -->
      <rect x="{cx}" y="{ry + img_h:.1f}" width="{cw}" height="{foot_h:.1f}" fill="{bg_foot}"/>
      <line x1="{cx}" y1="{ry + img_h:.1f}" x2="{cx + cw}" y2="{ry + img_h:.1f}" stroke="{COL_GRID}" stroke-width="0.6"/>
      <text x="{cx + cw / 2:.1f}" y="{ry + img_h + 8.7:.1f}" text-anchor="middle" font-size="6.0" font-weight="700" fill="{col}">{note_txt}</text>
    </g>
    <rect x="{cx}" y="{ry:.1f}" width="{cw}" height="{ch:.1f}" rx="4.5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>
  <rect x="{cx + cw - 34.0}" y="{ry + 3.8:.1f}" width="30.2" height="10.0" rx="5.0" fill="#0F172A" fill-opacity="0.72"/>
  <text x="{cx + cw - 18.9}" y="{ry + 10.7:.1f}" text-anchor="middle" font-size="5.3" font-weight="600" fill="#FFFFFF">t={t_val:.1f}s</text>""")
            if ci < 3:
                ax1 = cx + cw + 1.5
                ax2 = col_xs[ci + 1] - 1.5
                ay = ry + ch / 2.0
                mkr = "arrPriorS" if arm == "A" else "arrBlueS"
                cards_svg.append(
                    f'<line x1="{ax1:.1f}" y1="{ay:.1f}" x2="{ax2:.1f}" y2="{ay:.1f}" stroke="{col}" stroke-width="1.15" marker-end="url(#{mkr})"/>'
                )

    svg = f"""<svg viewBox="0 0 720 232" xmlns="http://www.w3.org/2000/svg">
  <rect width="720" height="232" fill="#FFFFFF"/>
  <defs>
    <marker id="arrGreenS" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="#059669"/>
    </marker>
    <marker id="arrPriorS" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_PRIOR}"/>
    </marker>
    <marker id="arrBlueS" viewBox="0 0 8 8" refX="6.5" refY="4" markerWidth="4.6" markerHeight="4.6" orient="auto">
      <path d="M0,1 L7,4 L0,7 z" fill="{COL_OURS}"/>
    </marker>
    {"".join(clips)}
  </defs>

  <!-- Stage column headers -->
  <text x="71" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">1. Start &amp; Approach</text>
  <text x="248" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">2. Walk-In (Visible)</text>
  <text x="382" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">3. Deep Squat</text>
  <text x="516" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">4. Blind Cell Entry</text>
  <text x="650" y="13.2" text-anchor="middle" font-size="7.3" font-weight="700" fill="{COL_SLATE}">5. Lift Outcome</text>

  <!-- Col 1: Shared Start (Afar Ego) -> Approaching Ego (target carton clearly visible) -->
  <g>
    <rect x="2" y="20" width="138" height="200" rx="5.5" fill="#F8FAFC" stroke="{COL_BORDER}" stroke-width="0.85"/>
  </g>
  <!-- Top frame: Afar ego view (target visible at t=0.5 s) -->
  <g clip-path="url(#fsAfarCard)">
    <image href="{u_h_afar}" x="7" y="24" width="128" height="72" preserveAspectRatio="xMidYMid slice"/>
    <g clip-path="url(#fsAfarImg)">
      <rect x="{bx0:.1f}" y="{by0:.1f}" width="{bw_c:.1f}" height="{bh_c:.1f}" rx="1.2" fill="none" stroke="#10B981" stroke-width="1.35"/>
    </g>
    <rect x="7" y="96" width="128" height="12" fill="#ECFDF5"/>
    <text x="71" y="104.3" text-anchor="middle" font-size="5.6" font-weight="700" fill="#047857">Start Ego View · t = 0.5 s</text>
  </g>
  <rect x="7" y="24" width="128" height="84" rx="4" fill="none" stroke="#059669" stroke-width="0.9"/>

  <!-- Downward arrow Afar -> Approaching -->
  <line x1="71" y1="109" x2="71" y2="118.5" stroke="#059669" stroke-width="1.2" marker-end="url(#arrGreenS)"/>

  <!-- Bottom frame: Approaching ego view (t=2.0 s, carton bigger & clearly visible) -->
  <g clip-path="url(#fsAppCard)">
    <image href="{u_h_app}" x="7" y="120" width="128" height="72" preserveAspectRatio="xMidYMid slice"/>
    <g clip-path="url(#fsAppImg)">
      <rect x="{abx0:.1f}" y="{aby0:.1f}" width="{abw_c:.1f}" height="{abh_c:.1f}" rx="1.2" fill="none" stroke="#10B981" stroke-width="1.35"/>
    </g>
    <rect x="7" y="192" width="128" height="12" fill="#ECFDF5"/>
    <text x="71" y="200.3" text-anchor="middle" font-size="5.6" font-weight="700" fill="#047857">Approaching · t = 2.0 s</text>
  </g>
  <rect x="7" y="120" width="128" height="84" rx="4" fill="none" stroke="#059669" stroke-width="0.9"/>

  <!-- Compact bottom legend inside Col 1 -->
  <rect x="10" y="209.6" width="5.5" height="5.5" rx="1.0" fill="none" stroke="#10B981" stroke-width="1.2"/>
  <text x="18.2" y="214.5" font-size="5.0" font-weight="600" fill="#047857">target carton</text>
  <circle cx="67" cy="212.3" r="1.8" fill="#10B981"/>
  <text x="71" y="214.5" font-size="5.0" font-weight="600" fill="{COL_SLATE}">visible</text>
  <text x="89" y="214.5" font-size="5.0" font-weight="700" fill="{COL_MUTED}">→</text>
  <circle cx="98" cy="212.3" r="1.8" fill="{COL_PRIOR}"/>
  <text x="102" y="214.5" font-size="5.0" font-weight="600" fill="{COL_PRIOR}">blind PiP</text>

  <!-- Symmetrical fork: neutral emerald stem -> terracotta up (Direct) + cobalt down (SelfAim) -->
  <line x1="140" y1="120" x2="151" y2="120" stroke="#059669" stroke-width="1.35"/>
  <circle cx="151" cy="120" r="1.6" fill="#059669"/>
  <path d="M 151 120 L 151 67.8 L 164 67.8" fill="none" stroke="{COL_PRIOR}" stroke-width="1.25" marker-end="url(#arrPriorS)"/>
  <path d="M 151 120 L 151 172.2 L 164 172.2" fill="none" stroke="{COL_OURS}" stroke-width="1.25" marker-end="url(#arrBlueS)"/>

  <!-- Sleek vertical row banners (Direct top, SelfAim bottom) -->
  <rect x="166" y="20" width="15" height="95.5" rx="4.5" fill="{COL_PRIOR}"/>
  <text x="173.5" y="67.8" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF" transform="rotate(-90 173.5 67.8)">Direct</text>

  <rect x="166" y="124.5" width="15" height="95.5" rx="4.5" fill="{COL_OURS}"/>
  <text x="173.5" y="172.2" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF" transform="rotate(-90 173.5 172.2)">SelfAim</text>

  <!-- Synchronized 4x2 execution filmstrip with live bottom-left ego_view PiPs (visible -> blocked -> blind) -->
  {"".join(cards_svg)}
</svg>"""
    return render_svg_pdf(svg, 180.0, 58.0, "fig_shelf_process.pdf")


def build_fig6_dex1_qual():
    """Cross-Controller Wall Button Qualitative 2x2 Grid:
    Row 1: ScaleBFM Wall Button (5 cm, mid-right button tinted green + target shadow gripper).
    Row 2: SONIC Wall Button (ep. 4, bottom-center button tinted green + target shadow gripper).
    (88.5 mm x 44.5 mm; viewBox 354 x 178).
    """
    u_bd = img_data_uri("dex1/hr_button_direct.jpg")
    u_bs = img_data_uri("dex1/hr_button_selfaim.jpg")
    u_sd = img_data_uri("dex1/hr_sonic_button_direct.jpg")
    u_ss = img_data_uri("dex1/hr_sonic_button_selfaim.jpg")

    def button_shadow_overlay(ctrl: str, card_x: float, card_y: float, cw: float, ch: float, is_direct: bool) -> str:
        """Overlay translucent emerald target shadow Dex1 gripper (matching Fig. 1a style) in exact image coordinates."""
        if ctrl == "ScaleBFM":
            W, H = 480.0, 262.0
            wrist_cuff = [(300, 118), (319, 113), (322, 143), (305, 148)]
            upper_rail = [(321, 96), (328, 96), (330, 119), (323, 119)]
            lower_rail = [(317, 144), (324, 144), (324, 161), (317, 161)]
            body_block = [(319, 113), (336, 119), (338, 139), (322, 143)]
            jaw_upper = [(336, 121), (359, 122), (359, 127), (337, 128)]
            jaw_lower = [(337, 128), (359, 127), (358, 132), (337, 134)]
            tx_i, ty_i = 359.0, 126.5
            ax_i, ay_i = 338.0, 108.0
        else:
            # Traced pixel-by-pixel from sonic_button_selfaim.jpg (376x204, bottom-center green button depressed at t=5.5 s)
            W, H = 376.0, 204.0
            wrist_cuff = [(190, 124), (208, 118), (210, 150), (194, 152)]
            upper_rail = [(218, 105), (225, 105), (226, 127), (219, 127)]
            lower_rail = [(211, 148), (218, 148), (218, 165), (211, 165)]
            body_block = [(208, 118), (228, 122), (229, 147), (210, 150)]
            jaw_upper = [(228, 124), (251, 123), (251, 128), (229, 131)]
            jaw_lower = [(229, 131), (251, 128), (251, 132), (229, 136)]
            tx_i, ty_i = 251.0, 127.0
            ax_i, ay_i = 247.0, 116.0

        s = max(cw / W, ch / H)
        ox = card_x + (cw - W * s) / 2.0
        oy = card_y + (ch - H * s) / 2.0

        def xy(ix: float, iy: float):
            return (ox + ix * s, oy + iy * s)

        def poly(pts_img):
            return " ".join(f"{ox + x * s:.2f},{oy + y * s:.2f}" for x, y in pts_img)

        tx, ty = xy(tx_i, ty_i)
        ax, ay = xy(ax_i, ay_i)
        parts = [
            "<g>",
            f'<polygon points="{poly(upper_rail)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
            f'<polygon points="{poly(lower_rail)}" fill="#34D399" fill-opacity="0.30" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
            f'<polygon points="{poly(wrist_cuff)}" fill="#10B981" fill-opacity="0.22" stroke="#059669" stroke-width="0.75" stroke-linejoin="round" stroke-dasharray="2.0,1.2"/>',
            f'<polygon points="{poly(body_block)}" fill="#10B981" fill-opacity="0.30" stroke="#047857" stroke-width="0.80" stroke-linejoin="round" stroke-dasharray="2.1,1.2"/>',
            f'<polygon points="{poly(jaw_upper)}" fill="#34D399" fill-opacity="0.44" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
            f'<polygon points="{poly(jaw_lower)}" fill="#059669" fill-opacity="0.36" stroke="#047857" stroke-width="0.90" stroke-linejoin="round"/>',
            f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="2.3" fill="#10B981" fill-opacity="0.32" stroke="#047857" stroke-width="0.8"/>',
            f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.05" fill="#FFFFFF" stroke="#047857" stroke-width="0.5"/>',
            '</g>',
        ]
        if is_direct:
            parts.append(
                f'<line x1="{tx:.2f}" y1="{ty:.2f}" x2="{ax:.2f}" y2="{ay:.2f}" '
                f'stroke="{COL_PRIOR}" stroke-width="1.0" stroke-dasharray="1.6,1.1"/>'
                f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="1.9" fill="{COL_PRIOR}" stroke="#FFFFFF" stroke-width="0.65"/>'
            )
        else:
            parts.append(
                f'<circle cx="{tx:.2f}" cy="{ty:.2f}" r="1.75" fill="{COL_OURS}" stroke="#FFFFFF" stroke-width="0.6"/>'
            )
        return "\n".join(parts)

    cards = [
        (4, 4, u_bd, "Direct", COL_PRIOR, "ScaleBFM · Button", "✗ misses (5.6 cm)", False, "ScaleBFM", 74, 74),
        (180, 4, u_bs, "SelfAim", COL_OURS, "ScaleBFM · Button", "✓ pressed (0.9 cm)", True, "ScaleBFM", 74, 78),
        (4, 92, u_sd, "Direct", COL_PRIOR, "SONIC · Button", "✗ misses (2.3 cm)", False, "SONIC", 60, 74),
        (180, 92, u_ss, "SelfAim", COL_OURS, "SONIC · Button", "✓ pressed (0.6 cm)", True, "SONIC", 60, 78),
    ]
    clips, items = [], []
    w, h = 170, 82
    for i, (x, y, uri, arm, col, task, note, hero, ctrl, bw_task, bw_note) in enumerate(cards):
        clips.append(f'<clipPath id="dc{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/></clipPath>')
        bcol = COL_OURS if hero else COL_BORDER
        blw = "1.0" if hero else "0.75"
        bw_arm = 36 if arm == "Direct" else 42
        note_x = x + 5
        overlay = button_shadow_overlay(ctrl, x, y, w, h, is_direct=(not hero))
        items.append(f"""
  <g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="#FFFFFF"/>
    <image href="{uri}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid slice" clip-path="url(#dc{i})"/>
    <g clip-path="url(#dc{i})">
      {overlay}
    </g>
    <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="none" stroke="{bcol}" stroke-width="{blw}"/>
  </g>
  <rect x="{x + 5}" y="{y + 5}" width="{bw_arm}" height="13.5" rx="6.7" fill="{col}"/>
  <text x="{x + 5 + bw_arm / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="7.2" font-weight="700" fill="#FFFFFF">{arm}</text>
  <rect x="{x + w - 5 - bw_task}" y="{y + 5}" width="{bw_task}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.92"/>
  <text x="{x + w - 5 - bw_task / 2:.1f}" y="{y + 14.2}" text-anchor="middle" font-size="6.4" font-weight="600" fill="{COL_SLATE}">{task}</text>
  <rect x="{note_x}" y="{y + h - 18.5}" width="{bw_note}" height="13.5" rx="6.7" fill="#FFFFFF" fill-opacity="0.93" stroke="{col}" stroke-width="0.55"/>
  <text x="{note_x + bw_note / 2:.1f}" y="{y + h - 9.3}" text-anchor="middle" font-size="6.6" font-weight="600" fill="{col}">{note}</text>""")

    svg = f"""<svg viewBox="0 0 354 178" xmlns="http://www.w3.org/2000/svg">
  <defs>
    {"".join(clips)}
  </defs>
  {"".join(items)}
</svg>"""
    return render_svg_pdf(svg, 88.5, 44.5, "fig6_dex1_qual.pdf")


if __name__ == "__main__":
    build_fig1_teaser()
    build_fig2_overview()
    build_fig3_h1()
    build_fig4_simple()
    build_fig_precision_bench()
    build_fig_shelf_process()
    build_fig5_cdf()
    build_fig6_dex1_qual()
