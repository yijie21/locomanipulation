import argparse
from copy import deepcopy
import json
from pathlib import Path
from urllib.request import Request, urlopen

from .repair_primitives import RepairSpec, skill_score


def init_empty_library():
    return dict(version=0, rules=[], skills=[])


def matches(trigger, context):
    return (trigger["stage_min"] <= context["stage"] <= trigger["stage_max"]
            and all(trigger[k] == context[k] for k in ("category", "alert_source", "phys_reason", "visual_cue")))


def match_library(library, context, top_k=4):
    rules = [r for r in library["rules"] if matches(r["trigger"], context)]
    skills = [s for s in library["skills"] if s["active"] and matches(s["trigger"], context)]
    return (sorted(rules, key=lambda r: r["contrastive_wins"], reverse=True)[:top_k],
            sorted(skills, key=skill_score, reverse=True)[:top_k])


def sibling_pairs(tree):
    pairs = []
    for node in tree["nodes"]:
        siblings = [e for e in tree["edges"] if e["parent_id"] == node["node_id"] and e["spec"]]
        for win in siblings:
            if win["outcome"] not in ("solved", "partial"):
                continue
            for loss in siblings:
                if loss["outcome"] in ("failed", "rollback"):
                    pairs.append(dict(parent_context=node["context"], winning_edge=win, failed_edge=loss))
    return pairs


def extract_contrastive_pairs_from_trees(tree_paths):
    return [pair for path in tree_paths for pair in sibling_pairs(json.loads(path.read_text()))]


def revise_library(library, pairs, *, backend="deterministic", vlm_url=None, snapshot_verifier=None,
                   retire_min_uses=5, retire_max_rate=.15):
    updated = deepcopy(library)
    updated["version"] += 1
    report = dict(version=updated["version"], pairs=len(pairs), admitted=0, rejected=0, retired=0)
    skills = updated["skills"]
    rules = updated["rules"]
    seen = set()
    for pair in pairs:
        ctx = pair["parent_context"]
        trigger = {k: ctx[k] for k in ("category", "alert_source", "phys_reason", "visual_cue")}
        trigger.update(stage_min=ctx["stage"], stage_max=ctx["stage"])
        win, loss = pair["winning_edge"], pair["failed_edge"]
        for success, edge in ((1, win), (0, loss)):
            spec = RepairSpec(**edge["spec"])
            key = (spec.family, spec.basis_key, spec.hand_delay_ticks)
            skill = next((s for s in skills if s["trigger"] == trigger and
                          tuple(s["repair_spec"][k] for k in ("family", "basis_key", "hand_delay_ticks")) == key), None)
            if (skill is None and not success) or (skill and not skill["active"]):
                continue
            if skill is None:
                rate, trials = 0., 0
                if snapshot_verifier is not None:
                    rate, trials = snapshot_verifier(spec)
                    if rate <= 0:
                        report["rejected"] += 1
                        continue
                guidance = f"Prefer {spec.family} over {loss['spec']['family']} for {ctx['visual_cue']}."
                if backend == "cosmos":
                    prompt = ('Return JSON {"guidance":"short object-independent advice"}. '
                              f"Stage {ctx['stage']}, cue {ctx['visual_cue']}. {guidance}")
                    payload = dict(txt_prompt=prompt, anc_b64=ctx["anc_b64"], fail_b64=ctx["fail_b64"])
                    req = Request(vlm_url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
                    with urlopen(req, timeout=30) as response:
                        reply = json.load(response)
                    if not reply["ok"]:
                        raise RuntimeError(reply["error"])
                    guidance = reply["result"]["guidance"]
                uid = f"skill_{updated['version']}_{len(skills)}"
                shared = dict(trigger=trigger, uses=0, wins=0, contrastive_wins=0)
                skill = dict(**shared, skill_id=uid, repair_spec=dict(edge["spec"], skill_id=uid),
                             verified_pass_rate=rate, verified_trials=trials, active=True)
                skills.append(skill)
                rules.append(dict(**shared, rule_id=uid, preferred_families=[spec.family],
                                  preferred_basis_keys=[spec.basis_key] if spec.basis_key else [],
                                  handback_ticks=spec.handback_ticks, guidance=guidance))
                report["admitted"] += 1
            rule = next(r for r in rules if r["rule_id"] == skill["skill_id"])
            # A single edge can participate in several sibling comparisons.
            skill["contrastive_wins"] += success
            rule["contrastive_wins"] += success
            if id(edge) in seen:
                continue
            seen.add(id(edge))
            for entry in (skill, rule):
                entry["uses"] += 1
                entry["wins"] += success
            if snapshot_verifier is None:
                n = skill["verified_trials"]
                skill["verified_pass_rate"] = (skill["verified_pass_rate"]*n + int(edge["verified"])) / (n+1)
                skill["verified_trials"] += 1
    for skill in skills:
        if skill["active"] and skill["uses"] >= retire_min_uses and skill["verified_pass_rate"] < retire_max_rate:
            skill["active"] = False
            report["retired"] += 1
    active = {s["skill_id"] for s in skills if s["active"]}
    updated["rules"] = [r for r in rules if r["rule_id"] in active]
    return updated, report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--library-in", type=Path)
    p.add_argument("--library-out", type=Path, required=True)
    p.add_argument("--trees-dir", type=Path, required=True)
    p.add_argument("--backend", choices=("deterministic", "cosmos"), default="deterministic")
    p.add_argument("--vlm-url", default="http://127.0.0.1:18833/diagnose")
    args = p.parse_args()
    library = json.loads(args.library_in.read_text()) if args.library_in else init_empty_library()
    paths = sorted(args.trees_dir.glob("*.json"))
    assert paths, args.trees_dir
    pairs = extract_contrastive_pairs_from_trees(paths)
    revised, report = revise_library(library, pairs, backend=args.backend, vlm_url=args.vlm_url)
    args.library_out.write_text(json.dumps(revised, indent=2) + "\n")
    args.library_out.with_suffix(".revision.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
