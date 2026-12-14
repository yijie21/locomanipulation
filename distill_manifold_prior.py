"""Round-1 branch statistics, grouped by task, stage and action family."""
import json
from collections import Counter, defaultdict
from pathlib import Path

families = {
    "bend_delay": ("wb_bend_",),
    "deep_bend": ("wb_deep_bend_", "wb_mid_bend_"),
    "tperp_fine": ("wb_tperp_fine", "wb_poststage_tperp"),
    "empirical_reach_fwd": ("wb_empirical_reach_fwd",),
    "empirical_push_close": ("wb_empirical_push_",),
    "leg_kick": ("wb_leg_kick_",),
    "step_align": ("wb_planar_step", "wb_poststage_step", "wb_upright_walk", "wb_alt_planar", "wb_sonic_step"),
}


def family(label):
    return next(k for k, prefixes in families.items() if label.startswith(prefixes))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    hands = json.loads((root / "locoman_70k_step3_dataset_summary.json").read_text())["hand_counts"]
    tasks = {}
    stats = defaultdict(Counter)
    episodes = 0
    for folder in ("rsi_70k_step2_20261214", "rsi_70k_step3_full_20261214"):
        for path in sorted((root.parent / folder).glob("harvest_*/metrics.jsonl")):
            for r in map(json.loads, path.open()):
                episodes += 1
                tid = r["task_id"]
                tasks.setdefault(tid, {"stages": {}})
                attempts = r["interventions"]
                for i, a in enumerate(attempts):
                    stage = str(a["anchor_stage"])
                    c = stats[tid, stage, family(a["label"])]
                    c["attempts"] += 1
                    if r["rescued_success"] and i == len(attempts)-1:
                        assert a["label"] == r["win_label"]
                        c["wins"] += 1
                        if a["try"] >= 2:
                            prev = attempts[i-1]
                            assert (prev["anchor_stage"], prev["anchor_step"], prev["try"]+1) == (
                                a["anchor_stage"], a["anchor_step"], a["try"])
                            c["contrastive_wins"] += 1
    assert episodes == 572
    for (tid, stage, mode), c in stats.items():
        rate = (c["wins"]+1) / (c["attempts"]+2)
        tasks[tid]["stages"].setdefault(stage, {})[mode] = dict(
            attempts=c["attempts"], wins=c["wins"], contrastive_wins=c["contrastive_wins"],
            rate=rate, score=rate + .25*c["contrastive_wins"])
    for tid, counts in hands.items():
        base, strict = Counter(counts["base_sample"]), Counter(counts["strict"])
        # Task 5 is an explicit exploration target despite only 3/24 left-hand base samples.
        if min(base["L"], base["R"]) >= .2*sum(base.values()) or tid == "Postural-Adaptation/task5":
            if strict["L"] != strict["R"]:
                tasks[tid]["prefer_hand_deficit"] = "L" if strict["L"] < strict["R"] else "R"
    (root / "manifold_prior_r1.json").write_text(json.dumps(tasks, indent=2, sort_keys=True) + "\n")
    print(episodes, {t: v["prefer_hand_deficit"] for t, v in tasks.items() if "prefer_hand_deficit" in v})
