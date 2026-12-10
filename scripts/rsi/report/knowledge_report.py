"""What the families of one alternating run shared (user 2026-11-25; mode 3's two families, mode 6's three or more,
TODO 62.8): one English HTML page in run_report.py's style, from the run's own records. Next to rsi_report.html,
which has the per-object, time and token tables.

* Table 1: both families' incumbents per iteration, acceptance and sealed pools, and how each version came in.
* Table 2: the two channels -- the knowledge library and the code sync -- and where each one is stored.
* Table 3: the library's entries with their standing, citations (also by the other family) and whether the change
  that carried each one passed its own family's gate.
* Table 4: every citation of one family's entry by the other family's Reviewer, and how the citing hypothesis ended.
* One case per citing hypothesis: the entry's mechanism and repair, what the hypothesis proposed, the sentence that
  names the entry, the Prober's verdict, the Manager's picks, the drafts and the Composer, and that iteration's gate.
* Table 5: every code sync -- the files merged and copied, the verdict, and the first error of a failed test log.
  A run made without `alternate.py init --sync` (the default since 2026-12-03, TODO 60) has none, and the page
  says the sync was off in the summary and in Tables 2 and 5.
* Table 6 (TODO 61): every transfer test -- the entry, the family it was ported into, the rounds, fixed and broken,
  the verdict and whether the port's draft passed the gate (loop.py port_step); then the design notes, route by
  route. Table 3 shows each entry's kind (thin, design), stages and motor calls.
* Table 7 (three or more families, TODO 62.8): the knowledge flow -- a row per family that read, a column per family
  that wrote: citations, how many of them shipped in a candidate that passed the gate, transfer tests and how many
  transferred. With two families the page is as it was: the summary's two arrows say the same.

    python3 scripts/rsi/report/knowledge_report.py <run dir> [--out FILE]

The run directory is an alternate.py run (alternate.json, sandboxes a/, b/, ... in the families' order, knowledge/).
The page goes to
<run>/rsi_knowledge_sharing.html unless --out says otherwise. Nothing is simulated and no model is called. Sources:
knowledge/knowledge.jsonl, usage.jsonl and sync.jsonl, logs/NN_<side>_<family>_sync_tests.log, and per family the
loop's ledger and iter_NN/{hypotheses,candidates}.json; Table 1 is run_report.collect's. A citation's outcome is
knowledge.py's (usage_rows): helped when the Prober verified the hypothesis or its code passed the gate, failed when
the Prober refuted it, else unclear -- so a verified hypothesis that was never built counts as helped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import knowledge as KN  # noqa: E402
import run_report as RR  # noqa: E402

e = RR.e
OUT_NAME = "rsi_knowledge_sharing.html"
SIDES = RR.SIDE_NAMES  # alternate.py sides(): the first family's sandbox, the second's, ...
TEXT_FIELDS = ("claim", "evidence", "instead", "needs_code")  # a hypothesis's fields searched for the cited entry
READS_AS_N, CLAIM_N = 160, 320  # characters of an entry's reads_as and a hypothesis's claim shown (whole sentences)
CSS = (
    RR.CSS
    + """
th{white-space:normal}td.text{white-space:normal;min-width:380px;max-width:600px}
.case{border-top:1px solid var(--line);padding-top:12px;display:flex;flex-direction:column;gap:8px}
blockquote{margin:0;padding:4px 12px;border-left:3px solid var(--accent);color:var(--muted);max-width:110ch}
"""
)


def c(x) -> str:
    return f"<code>{e(x)}</code>"


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(])", str(text or "").strip()) if s]


def first(text: str) -> str:
    s = sentences(text)
    return s[0] if s else ""


def lead(text: str, n: int) -> str:
    """The text's first sentences, up to the first that brings it to `n` characters."""
    out = ""
    for s in sentences(text):
        out = f"{out} {s}".strip()
        if len(out) >= n:
            break
    return out


def table(head: list[str], rows: list[list[str]], left=frozenset(), text=frozenset(), narrow=frozenset()) -> str:
    """Cells are HTML already; `left` columns align left, `text` ones wrap, `narrow` ones wrap in run_report's
    name width."""

    def cls(j):
        names = " ".join([x for x, on in (("l", j in left), ("text", j in text), ("name", j in narrow)) if on])
        return f' class="{names}"' if names else ""

    th = "".join(f"<th{cls(j)}>{h}</th>" for j, h in enumerate(head))
    body = "".join("<tr>" + "".join(f"<td{cls(j)}>{x}</td>" for j, x in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def section(title: str, *parts: str) -> str:
    return f"<section><h2>{title}</h2>{''.join(parts)}</section>"


def muted(text: str) -> str:
    return f'<p class="muted">{text}</p>'


def ul(items: list[str]) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


def dl(pairs: list[tuple[str, str]]) -> str:
    return "<dl>" + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in pairs) + "</dl>"


def fam_of(entry_id: str) -> str:
    return entry_id.split("/", 1)[0]


def name_of(entry_id: str) -> str:
    return entry_id.split("/", 1)[-1]


# -- records ------------------------------------------------------------------------------------------------------------


def own_gate(entry: dict) -> str:
    """Whether the change that carried the entry passed its own family's gate (the entry's source.gate)."""
    g = (entry.get("source") or {}).get("gate")
    if not g:
        return "never reached a gate"
    via = f" ({g['via']})" if g.get("via") else ""
    return f"accepted{via}" if g.get("accepted") else f"not accepted{via}"


def loop_dir(run: Path, side: str, family: str) -> Path:
    return run / side / RR.OUT_REL / family / "loop"


def jload(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def case(run: Path, side: str, family: str, it: int, hyp: str, refs: list[dict], ledger: list[dict]) -> dict:
    """One citing hypothesis: its record, the Manager's picks, its drafts, the Composer and the iteration's gate."""
    d = loop_dir(run, side, family) / f"iter_{it:02d}"
    hyps = (jload(d / "hypotheses.json", {}) or {}).get("hypotheses") or []
    h = next((x for x in hyps if isinstance(x, dict) and x.get("id") == hyp), {})
    rows = [r for r in ledger if r.get("iter") == it]
    picks = []
    for r in rows:
        if r.get("step") == "manager" and not r.get("void"):
            picks += [x for x in [r.get("hypothesis"), *(r.get("hypotheses") or [])] if x]
    drafts = [x.get("number") for x in jload(d / "candidates.json", []) or [] if isinstance(x, dict)
              and x.get("hypothesis") == hyp]  # fmt: skip
    comp = next((r for r in reversed(rows) if r.get("step") == "compose" and not r.get("void")), None)
    quotes = []
    for ref in refs:
        for f in TEXT_FIELDS:
            quotes += [s for s in sentences(h.get(f)) if ref["entry"] in s or name_of(ref["entry"]) in s]
    return dict(family=family, iter=it, hyp=hyp, refs=refs, h=h, picks=list(dict.fromkeys(picks)), drafts=drafts,
                compose=comp, gate=RR.notes(dict(rows=rows, label=it + 1), [], family),
                quotes=list(dict.fromkeys(quotes)))  # fmt: skip


def first_error(log: Path) -> str:
    """The first pytest error line (`E   ...`) of a sync's test log, else its last line."""
    if not log.exists():
        return ""
    lines = [x for x in log.read_text(errors="replace").splitlines() if x.strip()]
    err = next((x for x in lines if x.startswith("E ")), None)
    return (err[1:].strip() if err else (lines[-1] if lines else ""))[:240]


def collect(run: Path) -> dict:
    alt_p = run / "alternate.json"
    if not alt_p.exists():
        raise SystemExit(f"{run}: no alternate.json -- knowledge sharing needs an alternating run (alternate.py)")
    alt = json.loads(alt_p.read_text())
    lib = run / "knowledge"
    side = dict(zip(alt["families"], SIDES))
    usage = RR.jl(lib / KN.USAGE)
    stats = KN.entry_stats(usage)
    ents = KN.entries(lib)
    cites = [u for u in usage if u.get("kind") != "port"]  # transfer tests are Table 6's (TODO 61)
    cross = [u for u in cites if fam_of(u["entry"]) != u["family"]]
    by_other = {}
    for u in cross:
        by_other[u["entry"]] = by_other.get(u["entry"], 0) + 1
    groups: dict[tuple, list[dict]] = {}
    for u in sorted(cross, key=lambda u: (u["iter"], alt["families"].index(u["family"]), u["hypothesis"])):
        groups.setdefault((u["family"], u["iter"], u["hypothesis"]), []).append(u)
    ledgers = {f: RR.jl(loop_dir(run, side[f], f) / "ledger.jsonl") for f in alt["families"]}
    cases = [case(run, side[f], f, it, hyp, refs, ledgers[f]) for (f, it, hyp), refs in groups.items()]
    ports = [p for f in alt["families"] for p in port_tests(loop_dir(run, side[f], f), f, ledgers[f])]
    syncs = RR.jl(lib / KN.SYNCS)
    for s in syncs:
        s["error"] = first_error(
            run / "logs" / f"{s['iter']:02d}_{side.get(s['from'], '?')}_{s['from']}_sync_tests.log"
        )
    return dict(run=run, alt=alt, side=side, report=RR.collect(run, None), entries=ents, stats=stats, usage=cites,
                cross=cross, by_other=by_other, cases=cases, syncs=syncs, ports=ports,
                flow=flow(alt["families"], cites, ports))  # fmt: skip


def flow(fams: list[str], usage: list[dict], ports: list[dict]) -> dict:
    """Table 7 (TODO 62.8): {(the family that read, the family that wrote): dict(cites, accepted, ports, transfers)}
    -- the citations of the writer's entries by the reader's hypotheses, how many of those shipped in a candidate that
    passed the reader's gate, the reader's transfer tests of the writer's entries and how many transferred. Only the
    run's families read; a pair with nothing has no key."""
    out: dict[tuple[str, str], dict] = {}

    def cell(reader: str, entry: str) -> dict:
        return out.setdefault((reader, fam_of(entry)), dict(cites=0, accepted=0, ports=0, transfers=0))

    for u in usage:
        if u.get("family") in fams:
            x = cell(u["family"], u["entry"])
            x["cites"] += 1
            x["accepted"] += bool(u.get("accepted"))
    for p in ports:
        if p.get("family") in fams:
            x = cell(p["family"], p["entry"])
            x["ports"] += 1
            x["transfers"] += p.get("verdict") == "transfers"
    return out


def port_tests(loop: Path, family: str, ledger: list[dict]) -> list[dict]:
    """One family's transfer tests (TODO 61): its `port` ledger rows with what became of each port's draft
    (`port_draft` rows; knowledge.port_rows for its gate verdict)."""
    acc = {(r["iter"], r["entry"]): r.get("accepted") for r in KN.port_rows(loop, family, "", ledger)}
    drafts = {(r.get("iter"), r.get("entry")): r for r in ledger if r.get("step") == "port_draft"}
    out = []
    for r in ledger:
        if r.get("step") != "port" or not r.get("entry"):
            continue
        d = drafts.get((r.get("iter"), r["entry"]))
        draft = ("no draft" if r.get("verdict") != "transfers" else "not run (the Manager built nothing)" if d is None
                 else f"skipped: {d['skipped']}" if d.get("skipped")
                 else f"draft {d.get('candidate')}: " + (f"passed the gate ({acc.get((r['iter'], r['entry']))})"
                                                         if acc.get((r["iter"], r["entry"])) else "did not pass"))  # fmt: skip
        out.append(dict(entry=r["entry"], family=family, iter=r.get("iter"), rounds=len(r.get("labels") or []),
                        failed_rounds=r.get("failed_rounds"), fixed=len(r.get("fixed") or []),
                        broken=len(r.get("broken") or []), verdict=r.get("verdict"), why=r.get("why", ""),
                        draft=draft, cost_usd=r.get("cost_usd")))  # fmt: skip
    return out


# -- HTML ---------------------------------------------------------------------------------------------------------------


def rate(per: dict) -> str:
    w, n = RR.pool_sum(per)
    return f"{w}/{n} ({100 * w / n:.1f} %)" if n else "&mdash;"


def results_table(data: dict) -> str:
    reps = data["report"]["families"]
    stopped = data["alt"].get("stopped") or {}
    if len(reps) > 2:  # TODO 62.8: three or more families, one block each, not side by side
        blocks = []
        for r in reps:
            rows = [[e(col["label"]), rate(col["acc"]), rate(col["seal"]),
                     f"{RR.how_tags(col['how'])} {c(col['name'])}" if col["name"] else RR.how_tags(col["how"])]
                    for col in r["cols"]]  # fmt: skip
            why = stopped.get(r["family"])
            blocks.append(f"<h3>{c(r['family'])}</h3>" + table(["Iteration", "acceptance", "sealed", "version"], rows,
                                                                 left={0, 3})
                          + (muted(f"stopped: {e(why)}") if why else ""))  # fmt: skip
        return "".join(blocks)
    head, rows = ["Iteration"], []
    for r in reps:
        head += [f"{c(r['family'])}<br>acceptance", "sealed", "version"]
    for k in range(max(len(r["cols"]) for r in reps)):
        row = [e(next(r["cols"][k]["label"] for r in reps if k < len(r["cols"])))]
        for r in reps:
            if k >= len(r["cols"]):
                row += [
                    "&mdash;",
                    "&mdash;",
                    f'<span class="muted">stopped: {e(stopped.get(r["family"], "no half"))}</span>',
                ]
                continue
            col = r["cols"][k]
            tag = RR.how_tags(col["how"])
            row += [rate(col["acc"]), rate(col["seal"]), f"{tag} {c(col['name'])}" if col["name"] else tag]
        rows.append(row)
    left = {0} | {3 * j + 3 for j in range(len(reps))}
    return table(head, rows, left=left)


def synced(alt: dict) -> bool:
    """The run synced code: alternate.json's `sync` (TODO 60); a run from before the switch has none and synced."""
    return bool(alt.get("sync", True))


def channels_table(sync: bool = True, n: int = 2) -> str:
    """`n` families: two keep the page's first wording; three or more never sync code (alternate.py)."""
    off = "Off in this run (made without alternate.py init --sync): the two skills packages were never merged."
    half, halves, reach = "half", "halves", "How it reaches the other family"
    tagged = "tagged by the kind of task"
    if n > 2:
        off = "None: a run of three or more families shares the knowledge library only."
        half, halves, reach = "turn", "turns", "How it reaches the other families"
        tagged = "carry their task (pick, place) and hand type"
    return table(
        ["Channel", "What is shared", "Where it is stored", reach],
        [
            ["Knowledge library",
             "One entry per failure mechanism: its condition, what it looks like (reads as), the repair, the evidence "
             "per object and the gate result of the change that carried it. A family's entries are rebuilt after each "
             f"of its {halves} (knowledge.py build) and {tagged}.",
             f"{c('knowledge/knowledge.jsonl')} (the entries), {c('knowledge/INDEX.md')} (an overview), "
             f"{c('knowledge/usage.jsonl')} (every citation and how it ended)",
             f"Before each {half} the library is copied into the sandbox ({c('scripts/rsi/knowledge/')}). Before the "
             f"Reviewer the loop writes {c('KNOWLEDGE.md')} there: the whole library, each entry marked with the "
             f"incumbent's rounds it holds on ({c('loop/iter_NN/knowledge_hits.json')}). A hypothesis that builds on "
             f"an entry names it in {c('knowledge_refs')} ({c('loop/iter_NN/hypotheses.json')})."],
            ["Code sync",
             "The skills package: one family's incumbent merged three-way into the other's.",
             f"{c('sync/NN_<from>_to_<to>/cand/skills/')} (each merge), {c('sync/base/skills/')} (the merge base), "
             f"{c('knowledge/sync.jsonl')} (the verdicts), {c('logs/NN_<side>_<from>_sync_tests.log')}"
             if sync else "&mdash;",
             f"After each {half}. The merged package's own tests must pass; then the receiving family's gate judges it "
             "as non-inferior (no more starts lost than won)." if sync else off],
        ],
        left={0, 1, 2, 3}, text={1, 2, 3},
    )  # fmt: skip


def stage_text(en: dict) -> str:
    """An entry's stages and motor calls (TODO 61); an older entry's `where`."""
    rep = en.get("repair") or {}
    if rep.get("stage") or rep.get("calls"):
        return ", ".join(rep.get("stage") or []) + (" / " + ", ".join(rep["calls"]) if rep.get("calls") else "")
    return rep.get("where") or ""


def library_table(data: dict) -> str:
    rows = []
    for en in data["entries"]:
        st = data["stats"].get(en["id"])
        cited = f"{st['uses']} ({st['helped']} / {st['failed']} / {st['unclear']})" if st and st["uses"] else "0"
        ports = [p for p in data["ports"] if p["entry"] == en["id"]]
        tested = e(", ".join(f"{p['verdict']} in {p['family']}" for p in ports)) or "&mdash;"
        rows.append([c(name_of(en["id"])), c(fam_of(en["id"])), e(en.get("generality", "")), e(KN.status_of(st)), cited,
                     str(data["by_other"].get(en["id"], 0)), tested, str(len((en.get("evidence") or {}).get("by_object") or {})),
                     e(stage_text(en)), e(own_gate(en) if en.get("kind") != "design" else "accepted (the note's package)"),
                     e(lead((en.get("signature") or {}).get("reads_as"), READS_AS_N))])  # fmt: skip
    by = "By the other family" if len(data["alt"].get("families") or []) <= 2 else "By another family"
    return table(["Entry", "From", "Kind", "Standing", "Cited (helped / no effect / unclear)", by,
                  "Transfer tests", "Objects", "Stages / motor calls", "Its own family's gate",
                  "Reads as (its first sentences)"], rows,
                 left={0, 1, 2, 3, 6, 8, 9, 10}, text={10})  # fmt: skip


def ports_table(data: dict) -> str:
    rows = [[str((p["iter"] or 0) + 1), c(name_of(p["entry"])), c(fam_of(p["entry"])), c(p["family"]),
             f"{p['rounds']} ({p['failed_rounds']} failed)", str(p["fixed"]), str(p["broken"]), e(p["verdict"]),
             e(p["why"]), e(p["draft"])]
            for p in sorted(data["ports"], key=lambda p: (p["iter"] or 0, p["family"]))]  # fmt: skip
    return table(["Iteration", "Entry", "From", "Ported into", "Rounds (of them failed)", "Fixed", "Broken", "Verdict",
                  "Why", "The port's draft"], rows, left={1, 2, 3, 7, 8, 9}, text={8})  # fmt: skip


def flow_table(data: dict) -> str:
    """Table 7: rows the family that read, columns the family that wrote (the run's families, then any other writer
    in the library); a pair with nothing is a dash."""
    fams, fl = data["alt"]["families"], data["flow"]
    writers = [*fams, *sorted({w for _, w in fl} - set(fams))]
    rows = []
    for r in fams:
        row = [c(r)]
        for w in writers:
            x = fl.get((r, w))
            bits = []
            if x and x["cites"]:
                bits.append(f"{x['cites']} cited, {x['accepted']} shipped")
            if x and x["ports"]:
                bits.append(f"{x['ports']} ported, {x['transfers']} transfer")
            row.append("<br>".join(bits) or '<span class="muted">&mdash;</span>')
        rows.append(row)
    return table(["Read by &darr; / written by &rarr;", *(c(w) for w in writers)], rows, left={0})


def design_html(data: dict) -> str:
    notes = [en for en in data["entries"] if en.get("kind") == "design"]
    out = []
    for en in notes:
        acc = (en.get("evidence") or {}).get("acceptance") or {}
        routes = [f"chosen by {e(r.get('chooses_by', ''))}; stages {e(', '.join(r.get('stages') or []))}; calls "
                  f"{e(', '.join(r.get('calls') or []))}; checks: {e(r.get('checks', ''))}; result: {e(r.get('result', ''))}"
                  for r in en.get("routes") or []]  # fmt: skip
        out.append(f'<div class="case"><h3>{c(en["id"])}</h3>'
                   + muted(f"Accepted at {acc.get('ok')} of {acc.get('n')} acceptance rounds, from an incumbent with none.")
                   + f"<p>{e((en.get('repair') or {}).get('works') or '')}</p>{ul(routes)}</div>")  # fmt: skip
    return "".join(out) or muted("No design note: no family's gate accepted a package over an incumbent with no win.")


def citations_table(data: dict) -> str:
    rows = [[str(u["iter"] + 1), c(u["family"]), c(u["hypothesis"]), c(name_of(u["entry"])), c(fam_of(u["entry"])),
             "yes" if u.get("picked") else "no", e(u.get("accepted") or "no"), e(u.get("status")), e(u.get("outcome"))]
            for u in sorted(data["cross"], key=lambda u: (u["iter"], u["family"], u["hypothesis"]))]  # fmt: skip
    return table(["Iteration", "Citing family", "Its hypothesis", "Entry cited", "Entry from", "Built", "Shipped",
                  "Prober", "Outcome"], rows, left={1, 2, 3, 4, 6, 7, 8})  # fmt: skip


def composer_text(cs: dict) -> str:
    comp, drafts = cs["compose"], cs["drafts"]
    if not drafts:
        return "no draft of this hypothesis"
    mine = ", ".join(str(n) for n in drafts)
    if not comp:
        return f"draft {mine}; no Composer call"
    dec, merged, adopted = comp.get("decision"), comp.get("merged") or [], comp.get("adopted")
    if dec == "merge":
        how = (f"merged drafts {', '.join(map(str, merged))}" + (" (this one included)" if set(drafts) & set(merged)
               else " (not this one)")) if merged else "merged"  # fmt: skip
    elif dec == "adopt":
        how = f"adopted draft {adopted}" + (" (this one)" if adopted in drafts else "")
    else:
        how = str(dec or "no decision")
    mech = first(comp.get("mechanism"))
    return f"draft {mine}; the Composer {e(how)}" + (f": <i>{e(mech)}</i>" if mech else "")


def case_html(data: dict, cs: dict) -> str:
    ents = {en["id"]: en for en in data["entries"]}
    h = cs["h"]
    cited = []
    for ref in cs["refs"]:
        en = ents.get(ref["entry"], {})
        cited.append(f"{c(ref['entry'])}, its own family's gate: {e(own_gate(en))}.<br>Reads as: "
                     f"{e(lead((en.get('signature') or {}).get('reads_as'), READS_AS_N))}<br>Repair: "
                     f"{e((en.get('repair') or {}).get('works') or '')}")  # fmt: skip
    pairs = [("Cites", "<br><br>".join(cited)), ("Claim", e(lead(h.get("claim"), CLAIM_N) or "(no hypotheses.json)"))]
    if h.get("instead"):
        pairs.append(("Proposes", e(h["instead"])))
    pairs += [("Prober", e(cs["refs"][0].get("status"))),
              ("Manager", ("built it" if cs["refs"][0].get("picked") else "did not build it") + "; picked "
               + (", ".join(c(x) for x in cs["picks"]) or "nothing")),
              ("Drafts, Composer", composer_text(cs)),
              ("Gate", e("; ".join(cs["gate"]) or "no gate call")),
              ("Recorded", f"shipped: {e(cs['refs'][0].get('accepted') or 'no')}; outcome: "
               f"{e(cs['refs'][0].get('outcome'))}")]  # fmt: skip
    quote = "".join(f"<blockquote>{e(q)}</blockquote>" for q in cs["quotes"])
    where = (muted("Where the hypothesis names the entry:") + quote if quote
             else muted("The hypothesis names the entry only in its knowledge_refs."))  # fmt: skip
    return (f'<div class="case"><h3>Iteration {cs["iter"] + 1}: {c(cs["family"])} hypothesis {c(cs["hyp"])}</h3>'
            f"{dl(pairs)}{where}</div>")  # fmt: skip


def sync_table(data: dict) -> str:
    rows = []
    for s in data["syncs"]:
        res = s.get("result") or {}
        if s.get("accepted"):
            same = res.get("candidate_ok") == res.get("incumbent_ok") and not res.get("b") and not res.get("c")
            out = (f'<span class="tag accepted">{e(s.get("reason") or "accepted")}</span> {res.get("incumbent_ok")} '
                   f"&rarr; {res.get('candidate_ok')} / {res.get('n')} (won {res.get('b')}, lost {res.get('c')})"
                   + (" &mdash; no start changed" if same else ""))  # fmt: skip
        else:
            why = s.get("skipped") or s.get("reason") or "rejected"
            out = f'<span class="warn">{e(why)}</span>' if "fails" in why else e(why)
        rows.append([str(s["iter"]), f"{c(s['from'])} &rarr;<br>{c(s['to'])}",
                     ", ".join(c(x) for x in s.get("merged") or []) or "&mdash;",
                     ", ".join(c(x) for x in s.get("copied") or []) or "&mdash;", out,
                     c(s["error"]) if s.get("error") and not s.get("accepted") else ""])  # fmt: skip
    return table(["Iteration", "From &rarr; to", "Merged", "Copied", "Verdict", "First test error"], rows,
                 left={1, 2, 3, 4, 5}, text={5}, narrow={2, 3, 4})  # fmt: skip


def summary(data: dict) -> list[str]:
    fams = data["alt"]["families"]
    many = len(fams) > 2
    out = []
    n_by = {f: sum(1 for en in data["entries"] if fam_of(en["id"]) == f) for f in fams}
    out.append(f"<b>Library:</b> {len(data['entries'])} entries ("
               + ", ".join(f"{n_by[f]} from {c(f)}" for f in fams) + f"); {len(data['usage'])} citations, "
               f"{len(data['cross'])} of them by {'another' if many else 'the other'} family.")  # fmt: skip
    for src in fams:
        for dst in fams:
            rows = [u for u in data["cross"] if fam_of(u["entry"]) == src and u["family"] == dst]
            if src == dst or not rows:
                continue
            hyps = {(u["iter"], u["hypothesis"]) for u in rows}
            built = {(u["iter"], u["hypothesis"]) for u in rows if u.get("picked")}
            shipped = {(u["iter"], u["hypothesis"]) for u in rows if u.get("accepted")}
            helped = sum(u.get("outcome") == "helped" for u in rows)
            out.append(f"<b>{c(src)} &rarr; {c(dst)}:</b> {len(rows)} citation(s) by {len(hyps)} hypothesis(es); "
                       f"{len(built)} built, {len(shipped)} shipped in a candidate that passed the gate; outcome helped "
                       f"{helped}, other {len(rows) - helped}.")  # fmt: skip
    if not data["cross"]:
        out.append("<b>No citation crossed between the families.</b>")
    ports = data["ports"]
    if ports:
        by = {v: sum(p["verdict"] == v for p in ports) for v in ("transfers", "not_transferable", "port_failed")}
        out.append(f"<b>Transfer tests:</b> {len(ports)}; transfers {by['transfers']}, not transferable "
                   f"{by['not_transferable']}, port failed {by['port_failed']}; "
                   f"{sum('passed the gate' in p['draft'] for p in ports)} port draft(s) passed the gate.")  # fmt: skip
    syncs = data["syncs"]
    acc = [s for s in syncs if s.get("accepted")]
    fails = sum("fails its tests" in (s.get("skipped") or "") for s in syncs)
    nothing = sum("changes nothing" in (s.get("skipped") or "") for s in syncs)
    if many:
        out.append("<b>Code sync:</b> none (a run of three or more families): only the knowledge library was shared.")
    elif not synced(data["alt"]):
        out.append(
            "<b>Code sync:</b> off in this run (alternate.py init without --sync): the two skills packages were "
            "never merged; only the knowledge library was shared."
        )
    else:
        out.append(f"<b>Code sync:</b> {len(syncs)} attempts; {len(acc)} accepted, {fails} skipped because the merged "
                   f"package failed its tests, {nothing} with nothing to merge, "
                   f"{len(syncs) - len(acc) - fails - nothing} rejected otherwise.")  # fmt: skip
    for r in data["report"]["families"]:
        col = r["cols"][-1]
        out.append(f"<b>Final, {c(r['family'])}:</b> {c(col['name'] or 'seed')}, {e(col['rate'])}.")
    return out


def render(data: dict) -> str:
    run, alt = data["run"], data["alt"]
    n = len(alt["families"])
    many = n > 2  # mode 6 (TODO 62): three or more families, no code sync; two keep the page's first wording
    mode = (f"alternating, {n} families (mode 6), one turn of each family per iteration" if many
            else "alternating (mode 3), one half of each family per iteration")  # fmt: skip
    no_sync = ("A run of three or more families has no code sync: nothing was merged." if many
               else "Off in this run (alternate.py init without --sync): nothing was merged.")  # fmt: skip
    info = [("Run directory", c(run)), ("Mode", mode),
            ("Families", ", ".join(f"{c(f)} (sandbox {c(s + '/')})" for f, s in data["side"].items())),
            ("Code ref", c(alt.get("ref", ""))), ("Seed package", e(alt.get("seed") or "main library")),
            ("End", e(next((x.get("why") for x in alt.get("events", [])[::-1] if x.get("step") == "end"), "not ended"))),
            ("Companion page", f"{c('rsi_report.html')} in the run directory (scripts/rsi/report/run_report.py)")]  # fmt: skip
    cases = "".join(case_html(data, cs) for cs in data["cases"]) or muted("No citation crossed between the families.")
    parts = [
        f"<h1>RSI knowledge sharing: {e(run.name)}</h1>{dl(info)}",
        section("Summary", ul(summary(data))),
        section("Table 1: the families per iteration" if many else "Table 1: both families per iteration",
                muted("Each iteration's incumbent on the acceptance pool and on the sealed pool (sealed.py --all; "
                      "&mdash; when a version has no sealed rounds). "
                      + ("One table per family. kept: nothing was accepted in that iteration." if many else
                         "synced: the version came from the other family "
                         "by the code sync; kept: nothing was accepted in that iteration. An iteration that accepted "
                         "both is marked with both in the order they happened, and shows the later version.")),
                results_table(data)),
        section("Table 2: what is shared and where",
                muted(f"Paths are relative to the run directory. {c('alternate.py publish')} copies the run's "
                      f"library into the repository's {c('scripts/rsi/knowledge/')}."),
                channels_table(synced(data["alt"]) and not many, n)),
        section(f"Table 3: the library at the end of the run ({len(data['entries'])} entries)",
                muted("Kind: the entry's generality; thin rests on one fixed round, design is a design note "
                      "(TODO 61). Standing from every citation and transfer test (knowledge.py: tested -- helped at "
                      "least once and at least as often as not; doubtful; else candidate). "
                      + ("By another family: citations by a family that did not write the entry. " if many else
                         "By the other family: citations by the family that did not write the entry. ")
                      + "Transfer tests: Table 6. Objects: the "
                      "objects in the entry's evidence. Stages / motor calls: where the repair changes the skill. Its "
                      "own family's gate: whether the change that carried the entry was accepted there."),
                library_table(data)),
        section("Table 4: citations across the families",
                muted("Built: the Manager picked the hypothesis for an Engineer. Shipped: a draft of it was in a "
                      "candidate that passed the gate (draft alone, or merged by the Composer). Prober: verified, refuted, "
                      "mixed, or hypothesis (not probed). Outcome: helped when "
                      "the Prober verified it or it shipped, failed when refuted, else unclear."),
                citations_table(data)),
        section("The cases: each citing hypothesis",
                muted("Iteration is alternate.py's. The gate line is that iteration's gate in the citing family."),
                cases),
        section("Table 5: every code sync",
                muted("The files the three-way merge combined and the files only the source had (copied); the "
                      "verdict from knowledge/sync.jsonl; for a failed test run, the first error line of "
                      "logs/NN_&lt;side&gt;_&lt;from&gt;_sync_tests.log."),
                sync_table(data) if synced(data["alt"]) and not many else muted(no_sync)),
        section("Table 6: transfer tests",
                muted(f"Once per iteration a family may port one of {'another' if many else 'the other'} family's "
                      "entries whose condition holds "
                      "on at least two of its incumbent's failed diagnostic rounds (loop.py port_step, rules.md 42): "
                      "the Porter writes the repair into a copy of the incumbent, which plays the rounds the condition "
                      "holds on. Transfers: more fixed than broken. A port that transfers joins the Composer's drafts "
                      "when the Engineers start from the incumbent."),
                ports_table(data) if data["ports"] else muted("No transfer test in this run.")),
        *([section("Table 7: knowledge flow between the families",
                   muted("A row is the family that read, a column the family that wrote the entries; the diagonal is "
                         "a family's own entries. cited: citations by the reader's hypotheses (Table 4 lists the ones "
                         "across families); shipped: of them, in a candidate that passed the reader's gate. ported: "
                         "the reader's transfer tests of the writer's entries (Table 6); transfer: of them, more "
                         "rounds fixed than broken. A dash: the reader never used that family's entries."),
                   flow_table(data))] if many else []),
        section("Design notes", muted("How a family built its first accepted package from an incumbent that won "
                                      "nothing (knowledge.py design_entry)."), design_html(data)),
        section("Sources", muted(
            f"All under {c(run)}: {c('alternate.json')}; {c('knowledge/')} (knowledge.jsonl, usage.jsonl, sync.jsonl); "
            f"{c('logs/*_sync_tests.log')}; per sandbox {c(str(RR.OUT_REL) + '/<family>/loop/')} (ledger.jsonl, "
            f"iter_NN/hypotheses.json, iter_NN/candidates.json) and {c(str(RR.HIDDEN_REL) + '/<family>/')} (gate and "
            "sealed rounds). Made by scripts/rsi/report/knowledge_report.py; no model call.")),
    ]  # fmt: skip
    return (f"<title>RSI knowledge sharing {e(run.name)}</title><meta name=\"viewport\" content=\"width=device-width,"
            f'initial-scale=1"><style>{CSS}</style><main>{"".join(parts)}</main>')  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="an alternate.py run directory")
    ap.add_argument("--out", type=Path, help=f"default: <run>/{OUT_NAME}")
    a = ap.parse_args(argv)
    data = collect(a.run.resolve())
    out = a.out or a.run / OUT_NAME
    out.write_text('<!doctype html><meta charset="utf-8">' + render(data))
    print(f"{len(data['entries'])} entries, {len(data['usage'])} citations ({len(data['cross'])} across), "
          f"{len(data['syncs'])} syncs")  # fmt: skip
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
