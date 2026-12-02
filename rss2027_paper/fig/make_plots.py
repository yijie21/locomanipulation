"""Result plots for the SelfAim RSS paper (run: python3 fig/make_plots.py from rss2027_paper/).

Every value is read from the experiment outputs or copied, with its source, from the experiment notes.
fig/h1_systematic.pdf : (a) same-state repeatability (SIMPLE dev) + held-out first-reach accuracy (free-space);
                        (b) held-out workspace regions.
fig/tip_cdf.pdf       : lateral fingertip error 5 cm above the target, before contact, piano and buttons.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/workspace/code/locomanipulation-selfwm/outputs"
HERE = os.path.dirname(os.path.abspath(__file__))
COL = 3.45  # IEEEtran conference column width in inches
PRIOR, OURS, LIGHT, GRAY = "#D55E00", "#0072B2", "#56B4E9", "#7F7F7F"


def use_style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 6.5,
            "axes.titlesize": 6.5,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
        }
    )


def held_out_regions():
    """First-reach median errors (cm) per evaluation split, command (direct) vs self-model (D)."""
    files = {
        "ScaleBFM": "selfmodel_simpledata2_vastgpu_20261128/train/eval_old.json",
        "SONIC": "selfmodel_simplesonicdata_vastgpu_20261128/train/eval1.json",
    }
    names = [
        ("data3 test_iid", "test"),
        ("data3 band_x", "distance"),
        ("data3 band_z", "height"),
        ("data3 band_yaw", "turn"),
        ("data3 band_pel", "crouch"),
        ("data3 edge", "edge"),
    ]
    out = {}
    for ctrl, f in files.items():
        d = json.load(open(os.path.join(OUT, f)))
        cells = {
            s["title"]: [c for c in s["cells"] if c["group"] == "first" and c["dim"] == "all"][0] for s in d["sections"]
        }
        out[ctrl] = [(lab, cells[t]["point"]["direct"], cells[t]["point"]["D"]) for t, lab in names]
    return out


def tip_errors(task, arm):
    """Fingertip lateral error (cm, perpendicular to the push) at pregrasp, 5 cm before contact."""
    f = os.path.join(OUT, "targeted_20261130/test_dex1", task, f"{task}_{arm}.jsonl")
    rows = [json.loads(line) for line in open(f)]
    return np.array([r["stages"][0]["tip_lat_cm"] for r in rows]), sum(bool(r["success_45"]) for r in rows)


def fig_h1():
    use_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.58), gridspec_kw=dict(width_ratios=[1.15, 1.75], wspace=0.34))
    # (a) Cleanly separate SIMPLE dev repeatability (repeat spread vs same-task direct miss)
    # and held-out free-space first reaches (self-model error vs direct miss).
    # Sources:
    # - repeat spread (20 SIMPLE dev eps x 10 repeats, D-perturbation): ScaleBFM 0.011 cm, SONIC 0.43 cm
    #   (selfmodel_sonic_noisefloor_20261130:60-67); same-task direct miss: ScaleBFM 2.64-3.12 (mid 2.88), SONIC 2.68-4.08
    # - held-out first reaches: ScaleBFM direct 6.52 -> model 0.65 cm (simpledata2_vastgpu:93);
    #   SONIC direct 11.29 -> model 2.76 cm (simplesonicdata_vastgpu:86).
    vals = {
        "ScaleBFM": (0.011, 0.65, 6.52),
        "SONIC": (0.43, 2.76, 11.29),
    }
    labs = ("repeat spread*", "self-model", "direct cmd.")
    cols = (GRAY, OURS, PRIOR)
    x = np.arange(2)
    for i in range(3):
        v = [vals[k][i] for k in vals]
        bars = a.bar(x + (i - 1) * 0.26, v, 0.24, color=cols[i], label=labs[i])
        for bx, bv in zip(x + (i - 1) * 0.26, v):
            txt = f"{bv:.2f}" if bv < 0.1 else (f"{bv:.1f}" if bv >= 1.0 else f"{bv:.2f}")
            a.text(
                bx,
                bv * 1.18,
                txt,
                ha="center",
                va="bottom",
                fontsize=4.3,
                color=cols[i],
                fontweight="bold" if i != 0 else "normal",
            )
    a.set_yscale("log")
    a.set_ylim(0.004, 320)
    a.set_xticks(x, list(vals), fontsize=5.6)
    a.set_ylabel("cm (median, log)")
    a.legend(
        fontsize=4.6, frameon=False, loc="upper left", handlelength=0.85, borderaxespad=0.1, ncol=1, labelspacing=0.18
    )
    a.set_title("(a) Repeatability vs. bias", fontsize=6.1)

    # (b) held-out workspace regions
    R = held_out_regions()
    xs = np.arange(len(R["ScaleBFM"]))
    for ctrl, mk in (("ScaleBFM", "o"), ("SONIC", "^")):
        lab, cmd, mod = zip(*R[ctrl])
        b.plot(
            xs, cmd, mk, color=PRIOR, ms=3.3, mfc="white" if ctrl == "SONIC" else PRIOR, lw=0, label=f"direct, {ctrl}"
        )
        b.plot(xs, mod, mk, color=OURS, ms=3.3, mfc="white" if ctrl == "SONIC" else OURS, lw=0, label=f"model, {ctrl}")
    b.set_xticks(xs, [l for l, _, _ in R["ScaleBFM"]], fontsize=5.2, rotation=28, ha="right")
    b.set_ylim(0, 22)
    b.set_ylabel("error (cm)")
    b.axvspan(0.5, len(xs) - 0.5, color="#EFEFEF", zorder=0, lw=0)
    b.text(3.0, 21.4, "unseen workspace regions", ha="center", va="top", fontsize=4.9, color="#555555")
    b.legend(
        fontsize=4.4,
        frameon=False,
        ncol=2,
        loc="upper left",
        bbox_to_anchor=(0.0, 0.90),
        handletextpad=0.15,
        columnspacing=0.45,
        labelspacing=0.18,
    )
    b.set_title("(b) Held-out regions (first reach)", fontsize=6.1)
    fig.savefig(os.path.join(HERE, "h1_systematic.pdf"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return R


def fig_cdf():
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.48), sharey=True, gridspec_kw=dict(wspace=0.14))
    arms = (("A", "direct", PRIOR, 1.05), ("RD", "aim palm", LIGHT, 1.25), ("RDT", "SelfAim (tool)", OURS, 1.85))
    # tolerance: half white-key width 1.7 / 2.25 cm at 1.5x / 2x; button radius 1.0 / 1.5 / 2.5 cm
    for ax, task, title, tol in (
        (axes[0], "PianoPress", "piano keys", (1.7, 2.25)),
        (axes[1], "ButtonPress", "buttons", (1.0, 2.5)),
    ):
        ax.axvspan(*tol, color="#EAEAEA", zorder=0, lw=0)
        for arm, lab, c, lw in arms:
            e, n_succ = tip_errors(task, arm)
            s = np.sort(e)
            ax.step(s, np.arange(1, len(s) + 1) / len(s), where="post", color=c, lw=lw, label=f"{lab}")
        ax.set_xlim(0, 8.5)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("lateral fingertip error (cm)")
        ax.set_title(title, fontsize=6.2)
    axes[0].set_ylabel("fraction of episodes")
    # Crisp non-overlapping median annotations
    axes[0].text(2.85, 0.72, "1.3 cm\n(70% ≤ 2 cm)", fontsize=4.5, color=OURS, fontweight="bold")
    axes[0].text(1.55, 0.36, "4.0 cm", fontsize=4.5, color="#1877A0")
    axes[1].text(3.35, 0.78, "1.9 cm\n(58% ≤ 2 cm)", fontsize=4.5, color=OURS, fontweight="bold")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        fontsize=5.2,
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.99),
        handlelength=1.2,
        columnspacing=1.0,
    )
    fig.savefig(os.path.join(HERE, "tip_cdf.pdf"), bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    for task in ("PianoPress", "ButtonPress"):
        for arm, *_ in arms:
            e, n = tip_errors(task, arm)
            print(f"{task} {arm}: median {np.median(e):.2f} cm, within 2 cm {np.mean(e <= 2.0):.2f}, success {n}/60")


if __name__ == "__main__":
    R = fig_h1()
    for k, v in R.items():
        print(k, [(l, round(c, 2), round(m, 2)) for l, c, m in v])
    fig_cdf()
