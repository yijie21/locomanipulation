# 多族 RSI 第二期（N 族驱动、知识库、报告、runbook 模式 6、四族桩冒烟）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `alternate.py` 从两族改成 N 族轮流进化、共享一个知识库；知识库条目带任务类型并按“离读者的远近”分节；两个报告页支持 N 族；runbook 加“模式 6”；四族桩冒烟跑通。

**Architecture:** 驱动的状态机不变（`loop` → `build` → `next`），只把“另一族”换成“其余各族”，沙盒名从 `a`、`b` 扩成 `a`、`b`、`c`、`d`…；两族时每条路径和现在一样。知识库给条目加 `task` 字段，特征列标记从“对方有没有”扩成“其余各族里哪些有”。报告页的数据收集按族循环，新增两张表。

**Tech Stack:** Python 3（`scripts/rsi/`，标准库），pytest / unittest（`.venv_sim`），HTML 报告（无依赖）。

**Spec:** [docs/handoff/multi-family-rsi-plan-20261209.md](../../handoff/multi-family-rsi-plan-20261209.md) 第 4–8 节（用户 2026-12-09 确认；第 12 节是第一期的结果）。对应 TODO 62.6–62.9。

**Status（2026-12-10）:** 六个任务都做完了，结果在设计文档第 13 节。和计划不同的地方：`INDEX.md` 的 `task` 列在最前面；`tests/test_rsi_knowledge_transfer.py` 改了三条测试而不是一条（都是把当作非法阶段的 `carry` 换成 `fly`）；报告多做了一处（三族以上时并排的表改成每族一张，设计第 6 节有、计划漏了）；`status` 在三族以上写 turn；补跑了一次带旧库的冒烟。

## Global Constraints

- **两族时行为不变**：`tests/test_rsi_alternate.py` 一行不改、全部通过；`tests/test_rsi_run_report.py`、`tests/test_rsi_knowledge_report.py` 现有断言全部通过。
- `--sync` 只支持两族；三族以上给 `--sync` 报错。
- 沙盒名按参数顺序 `a`、`b`、`c`、`d`…；参数顺序就是轮转顺序；同一族写两次报错；至少两族。
- 条目的 `task` 取族文件的 `knowledge_task`，没有就是 `grasp`；旧条目读成 `grasp`。
- `STAGES` 加 `carry`、`place`、`release`；`FORMAT` 2 → 3。
- 迁移测试每个迭代仍然一条，没有 `--port-max`。
- 不跑真实 RSI（62.10、62.11 由用户定）；只做桩冒烟。
- 每个任务的测试通过后在 `henry-dev` 本地提交，只提交这次改的文件，不推送。提交信息英文，用 `git commit -F - <<'MSG'`。
- 不动别的会话的改动：`STATE.md`、`TODO.md` 里 57.7 那一段、`docs/handoff/sealed-test-*.html`。

## 文件

| 文件 | 改什么 |
|---|---|
| `scripts/rsi/alternate.py` | `sides(n)`；`init` 收族的列表；`step` / `done` / `collect` / `status` 按 N 族；CLI |
| `tests/test_rsi_alternate_multi.py`（新） | 三族、四族的驱动测试 |
| `scripts/rsi/knowledge.py` | `TASKS`、`HANDS`、`task_of`、`entry_task`、`Shared`、`shared_of`；`column_mark`、`build`、`evidence_key`、`design_entry`、`index`、`render_library`、`write_hits`、CLI |
| `scripts/rsi/prompts/consolidator.md`、`designer.md` | 阶段表加三个阶段；特征列标记的 N 族写法 |
| `scripts/rsi/loop.py` | `KNOWLEDGE_NOTE` 一句话 |
| `scripts/rsi/rules.md` | 版本 36：规则 40、42 |
| `tests/test_rsi_knowledge_multi.py`（新） | 知识库的 N 族测试 |
| `tests/test_rsi_knowledge_transfer.py` | 一个用 `carry` 当“非法阶段”的旧测试换成别的词；`port_pick` 的三族测试 |
| `scripts/rsi/report/run_report.py` | N 个沙盒；模式名；逐件物体 grasp 对 place 表 |
| `scripts/rsi/report/knowledge_report.py` | N 个沙盒；措辞；知识流向表 |
| `tests/test_rsi_report_multi.py`（新） | 四族的两个报告页 |
| `scripts/rsi/plans/gso_single_place.md`、`gso_bimanual_place.md` | 第 2 节加一条 Knowledge |
| `docs/rsi_logistic_room_1030_single_bimanual.md` | 7.9 节模式 6、第 5 节、现状、62.5a 那一句 |
| `docs/handoff/multi-family-rsi-plan-20261209.md` | 第 13 节：第二期的结果 |
| `TODO.md` | 62.6–62.9 |

---

### Task 1: `alternate.py` N 族

**Files:**
- Modify: `scripts/rsi/alternate.py`
- Test: `tests/test_rsi_alternate_multi.py`（新）；`tests/test_rsi_alternate.py` 不改

**Interfaces:**
- Consumes（Task 2 提供，本任务先用 `getattr` 兜底）：`KN.task_of(sandbox: Path, family: str) -> str`。
- Produces：
  - `AL.sides(n: int) -> tuple[str, ...]`：`("a", "b", ...)`；`n < 2` 或 `n > 26` 抛 `SystemExit`。`AL.SIDES` 保留为 `("a", "b")`。
  - `AL.init(run: Path, families: list[str], ref="HEAD", seed=None, sync=False) -> dict`；状态多一个 `tasks` 列表。
  - `runner.build(sb, fam, other)`：只有一个别的族时 `other` 是 `(Path, str)`（和现在一样），多个时是 `[(Path, str), ...]`，按族的顺序。
  - `done()`：两族全停时仍是 `"both families have stopped: ..."`，N 族是 `"all N families have stopped: ..."`。
  - CLI：`alternate.py init <run> <family> <family> [<family> ...] [--ref] [--seed] [--sync]`。

- [ ] **Step 1: 写失败的测试** `tests/test_rsi_alternate_multi.py`

自带 `_load`、`write`、`git_init`、`fake_run(root, fams, tasks=None)`（用 `AL.sides` 建 N 个 git 沙盒、空库、状态）和 `FakeRunner`（记 `("loop", fam)`、`("build", fam)`、`("sealed", fam, sb.name)`，`build` 记下 `other`，`loop` 往账本写一行 `gate`，族在 `stops` 里时再写一行 `stop`）。测试：

```python
class Turns(unittest.TestCase):
    def test_sides_are_letters_in_order(self):
        self.assertEqual(AL.sides(2), AL.SIDES)
        self.assertEqual(AL.sides(4), ("a", "b", "c", "d"))
        for n in (1, 27):
            with self.assertRaises(SystemExit):
                AL.sides(n)

    def test_four_families_take_one_turn_each_in_the_order_given(self):
        run, r = self.run_of(F4), None
        r = FakeRunner(run)
        self.assertEqual(AL.run_all(run, 1, r), "1 iterations done")
        want = [(s, f) for f in F4 for s in ("loop", "build")] + [("sealed", f, side) for f, side in zip(F4, "abcd")]
        self.assertEqual(r.calls, want)
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual((st["iter"], st["turn"], st["phase"]), (1, 0, "loop"))

    def test_build_gets_every_other_familys_sandbox_in_order(self):
        run = self.run_of(F3)
        r = FakeRunner(run)
        AL.run_all(run, 1, r)
        self.assertEqual(r.others[1], [(run / "a", "f1"), (run / "c", "f3")])

    def test_a_stopped_family_is_skipped_and_the_others_go_on(self):
        run = self.run_of(F3)
        r = FakeRunner(run, stops={"f2": "the incumbent wins 19/20 >= 95%"})
        self.assertEqual(AL.run_all(run, 2, r), "2 iterations done")
        self.assertEqual([c for c in r.calls if c[0] == "loop"],
                         [("loop", "f1"), ("loop", "f2"), ("loop", "f3"), ("loop", "f1"), ("loop", "f3")])
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertIn(dict(family="f2", step="skip"), [dict(family=e.get("family"), step=e["step"]) for e in st["events"]])
        self.assertIn("f2/m", [e["id"] for e in KN.entries(run / "knowledge")])  # its entries stay

    def test_the_run_ends_when_every_family_has_stopped(self):
        run = self.run_of(F3)
        why = AL.run_all(run, 5, FakeRunner(run, stops=dict.fromkeys(F3, "no progress: 2 iterations")))
        self.assertTrue(why.startswith("all 3 families have stopped: f1: no progress"), why)

    def test_a_run_resumes_at_the_family_whose_turn_it_was(self):
        run = self.run_of(F4)
        st = json.loads((run / AL.STATE_FILE).read_text())
        AL.jdump(run / AL.STATE_FILE, dict(st, turn=2))
        r = FakeRunner(run)
        AL.run_all(run, 1, r)
        self.assertEqual([c[1] for c in r.calls if c[0] == "loop"], ["f3", "f4"])

    def test_a_two_family_state_from_before_has_no_tasks_and_still_runs(self):
        run = self.run_of(("fa", "fb"), tasks=False)
        r = FakeRunner(run)
        self.assertEqual(AL.run_all(run, 1, r), "1 iterations done")
        self.assertEqual(r.others, [(run / "b", "fb"), (run / "a", "fa")])  # one other family: a tuple, as before
        self.assertIn("families ['fa', 'fb']", AL.status(run))
```

`Init` 类（`mock.patch.object(AL.SB, "build", build)`、`mock.patch.object(AL.KN, "tag_of", ...)`，同旧测试的做法）：

```python
    def test_three_families_get_sandboxes_a_b_c_and_the_state_keeps_tags_and_tasks(self):
        run = self.init("fa", "fb", "fc")
        st = json.loads((run / AL.STATE_FILE).read_text())
        self.assertEqual((st["families"], st["tags"], st["tasks"], st["sync"]),
                         (["fa", "fb", "fc"], ["single", "bimanual", "single"], ["grasp", "grasp", "place"], False))
        self.assertTrue(all((run / s / AL.SKILLS_REL).is_dir() for s in "abc"))

    def test_sync_is_for_two_families_only(self):          # SystemExit 的文字里有 "--sync"，运行目录没有建
    def test_a_family_named_twice_or_alone_is_refused(self) # ("fa", "fb", "fa") 和 ("fa",)
    def test_every_sandbox_must_start_from_the_first_ones_package(self)  # fc 的包不同：文字里有 fa 和 fc
```

- [ ] **Step 2: 跑，确认失败**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_alternate_multi.py -p no:cacheprovider -o addopts="" -q`
Expected: FAIL（`module ... has no attribute 'sides'`）

- [ ] **Step 3: 实现**

```python
SIDES = ("a", "b")  # a two-family run's sandboxes; sides(n) for any run


def sides(n: int) -> tuple[str, ...]:
    """The sandbox names of an n-family run, in the families' order: a, b, c, ... (TODO 62.6, user 2026-12-09)."""
    if not 2 <= n <= 26:
        raise SystemExit(f"{n} families: an alternating run takes 2 to 26")
    return tuple("abcdefghijklmnopqrstuvwxyz"[:n])
```

`init(run, families, ref, seed, sync)`：先查（目录已存在、少于两族、有重复、三族以上给 `sync`），再建目录；每个沙盒 `SB.build`；其余每个沙盒的技能包和第一个比（`merge_trees(first, first, other)["texts"]` 非空就报错，文字 `f"{fams[0]} and {fam} start from different skills packages (a family `sandbox.seed`?)"`）；`tags` 用 `KN.tag_of`，`tasks` 用 `KN.task_of`；状态 `dict(families=fams, tags=tags, tasks=tasks, ...)`。两族重复时的文字仍是 `"two different families"`。

`step`：`names = sides(len(fams))`；`others = [(run / names[j], fams[j]) for j in range(n) if j != i]`；`other = fams[1 - i] if n == 2 else None`；`runner.build(sb, fam, others[0] if len(others) == 1 else others)`；`st["phase"] = "sync" if n == 2 and sync_on(st) else "next"`；`st["turn"] = (i + 1) % n`，回到 0 时 `iter += 1`。同步那一段里的 `SIDES[1 - i]` 换成 `names[1 - i]`。

`done`：全停时 `"both families have stopped: "` 或 `f"all {n} families have stopped: "`。`collect`、`status`：`SIDES[i]` 换成 `sides(n)[i]`；`status` 第一行有 `tasks` 时加 `, tasks [...]`。CLI：`i.add_argument("families", nargs="+", metavar="family")`，打印的键加 `tasks`。模块 docstring 改成“two or more families”，写清 N 族的一圈、沙盒名、`--sync` 只限两族。

- [ ] **Step 4: 跑，确认通过；旧测试不变**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_alternate_multi.py tests/test_rsi_alternate.py -p no:cacheprovider -o addopts="" -q`
Expected: 全部通过；`git diff --stat tests/test_rsi_alternate.py` 为空。

- [ ] **Step 5: ruff、提交**

```bash
git add scripts/rsi/alternate.py tests/test_rsi_alternate_multi.py
git commit -F - <<'MSG'
rsi alternate: two or more families take turns (user 2026-12-09, TODO 62.6)
MSG
```

---

### Task 2: `knowledge.py`：任务字段、分节、N 族特征列、阶段表

**Files:**
- Modify: `scripts/rsi/knowledge.py`、`scripts/rsi/prompts/consolidator.md`、`scripts/rsi/prompts/designer.md`、`scripts/rsi/loop.py`（`KNOWLEDGE_NOTE`）、`scripts/rsi/rules.md`
- Test: `tests/test_rsi_knowledge_multi.py`（新）；`tests/test_rsi_knowledge_transfer.py`（两处）

**Interfaces:**
- Produces：
  - `KN.TASKS = {"grasp": "pick", "place": "place"}`，`KN.HANDS = {"single": "one-hand", "bimanual": "two-hand", "mixed": "mixed-hand"}`。
  - `KN.task_of(sandbox, family) -> str`（族文件 `knowledge_task`，默认 `"grasp"`）；`KN.entry_task(e) -> str`（`e["task"]`，默认 `"grasp"`）。
  - `class KN.Shared(dict)`：`{列: 取值集合或 None}`，是其余各族 `shared_columns` 的并集；属性 `families: list[str]`、`owners: dict[str, list[str]]`。`KN.shared_of(others: list[tuple[Path, str]]) -> Shared`。
  - `KN.column_mark(col, shared)`：`shared` 是普通 dict 或只有一个别的族时和现在一样（`" both ..."` / `" own"`）；两个以上：`" all"`、`" some: f1, f2"`、`" own"`，分类列后面加 `" (their values: ...)"`。
  - `KN.build(..., other=None)`：`other` 是 `(Path, str)` 或它们的列表；返回的 dict 多 `task`。
  - `KN.render_library(ents, hs, syncs=None, usage=None, reader=None, reader_tag=None, reader_task=None)`。
  - CLI：`build --other SANDBOX FAMILY` 可重复。

**分节规则（`render_library`）：** 库里的条目和读者都是 `grasp` 时，版式和现在一字不差（按 `single`、`bimanual`、`mixed` 排，标题 `## One-hand pick (tag single): N entries`）。只要有一条 `place` 条目或读者是 `place` 族，就按 (任务, 手型) 分节，按离读者的远近排：同任务同手型 0，同手型不同任务 1，同任务不同手型 2，其余 3；不知道读者时按任务、手型的固定顺序。标题 `## One-hand place (task place, tag single): N entries`，标题下一行说明远近（`This family's own kind of task.` / `The same hands on another task.` / `The same task with the other hands.` / `Another task with the other hands.`）。节内的排序和短行规则不变。

**同一条件只算本族独有（`own_only`）：** 用并集判断：其余各族都没有这一列，或 `==` 的值其余各族都不取。逻辑不改，改的是传进去的 `shared`。

- [ ] **Step 1: 写失败的测试** `tests/test_rsi_knowledge_multi.py`

```python
class Vocabulary(unittest.TestCase):
    def test_the_stages_cover_the_put_in_and_the_format_moved(self):
        self.assertEqual(KN.STAGES[KN.STAGES.index("hold_still") + 1:], ("carry", "place", "release", "recover"))
        self.assertEqual(KN.FORMAT, 3)

    def test_task_of_reads_the_family_file_and_an_old_entry_is_a_grasp(self):  # knowledge_task place / 没有 / 没有族文件
        ...
        self.assertEqual((KN.entry_task({}), KN.entry_task(dict(task="place"))), ("grasp", "place"))


class Columns(unittest.TestCase):
    ROWS = {"fa": [dict(label="a", **{"start.obj_min_width_m": 0.03, "failure_class": "fell"})],
            "fc": [dict(label="c", **{"start.obj_min_width_m": 0.05, "failure_class": "slip", "posture.ok": 1})]}

    def shared(self, *fams):  # mock.patch.object(KN, "diag_rows", lambda sb, f: self.ROWS[f])
        ...

    def test_three_families_mark_all_some_and_own(self):
        s = self.shared("fa", "fc")
        self.assertEqual((s.families, s.owners["posture.ok"]), (["fa", "fc"], ["fc"]))
        self.assertEqual(KN.column_mark("start.obj_min_width_m", s), " all")
        self.assertEqual(KN.column_mark("failure_class", s), " all (their values: fell, slip)")
        self.assertEqual(KN.column_mark("posture.ok", s), " some: fc")
        self.assertEqual(KN.column_mark("walk.blocking.role", s), " own")

    def test_a_clause_is_own_only_when_no_other_family_can_meet_it(self):
        s = self.shared("fa", "fc")
        cond = {"all": [{"feature": "failure_class", "op": "==", "value": "slip"},      # fc takes it
                        {"feature": "posture.ok", "op": ">", "value": 0},               # fc has it
                        {"feature": "failure_class", "op": "==", "value": "tipped"},    # nobody takes it
                        {"feature": "walk.blocking.role", "op": "==", "value": "x"}]}   # nobody has it
        self.assertEqual(KN.own_only(cond, s), ["failure_class == tipped", "walk.blocking.role == x"])

    def test_one_other_family_keeps_both_and_own(self):
        s = self.shared("fa")
        self.assertEqual(KN.column_mark("failure_class", s), " both (other family's values: fell)")
        self.assertEqual(KN.column_mark("posture.ok", s), " own")

    def test_the_evidence_key_follows_the_task_and_the_owners(self):  # 同样的输入，task 或 owners 变了，键就变


class Build(unittest.TestCase):
    def test_entries_carry_the_familys_task_and_the_build_reads_every_other_family(self):
        # 族文件 knowledge_task = place；mechanisms / evidence_table / rank_columns / render_evidence / consolidate /
        # validate / design_gates / diag_rows / usage_rows 用 mock；other = [(sb_a, "fa"), (sb_c, "fc")]
        ...
        self.assertEqual((summary["task"], entry["task"]), ("place", "place"))
        self.assertEqual(seen["shared"].families, ["fa", "fc"])
        self.assertIn("| id | task | tag |", (out / "INDEX.md").read_text())

    def test_the_cli_takes_other_more_than_once(self):  # mock KN.build：other == [(a, "fa"), (c, "fc")]


class Sections(unittest.TestCase):
    ENTS = [E("gs/x", "single", None), E("gb/x", "bimanual", None), E("ps/x", "single", "place"),
            E("pb/x", "bimanual", "place")]

    def order(self, md):  # "## " 标题里 "(task T, tag G)" 的 (T, G) 列表
        ...

    def test_the_readers_own_group_comes_first_then_its_hands_then_its_task(self):
        md = KN.render_library(self.ENTS, [], reader="ps", reader_tag="single", reader_task="place")
        self.assertEqual(self.order(md), [("place", "single"), ("grasp", "single"), ("place", "bimanual"),
                                          ("grasp", "bimanual")])
        self.assertIn("## One-hand place (task place, tag single): 1 entry", md)
        self.assertIn("The same hands on another task.", md)
        md = KN.render_library(self.ENTS, [], reader="gb", reader_tag="bimanual", reader_task="grasp")
        self.assertEqual(self.order(md)[:2], [("grasp", "bimanual"), ("place", "bimanual")])

    def test_a_library_of_grasp_entries_read_by_a_grasp_family_keeps_todays_layout(self):
        md = KN.render_library(self.ENTS[:2], [], reader="gb", reader_tag="bimanual", reader_task="grasp")
        self.assertLess(md.index("## One-hand pick (tag single): 1 entry"), md.index("## Two-hand pick (tag bimanual)"))
        self.assertNotIn("(task ", md)

    def test_a_place_reader_sees_groups_even_when_the_library_has_only_grasp_entries(self):
        md = KN.render_library(self.ENTS[:2], [], reader="ps", reader_tag="single", reader_task="place")
        self.assertEqual(self.order(md), [("grasp", "single"), ("grasp", "bimanual")])
```

`tests/test_rsi_knowledge_transfer.py`：
- `test_the_last_attempt_is_cleaned_and_kept_with_warnings` 里当“非法阶段”用的 `carry` 现在是合法阶段，换成 `fly`（两处：`stage=["fly", "grip"]`、`any("fly" in w ...)`）。
- `PortStep` 加：

```python
    def test_with_three_families_the_entry_with_the_most_failed_rounds_wins_whichever_family_wrote_it(self):
        narrow = dict(ENTRY, id="fc/narrow", source=dict(family="fc"),
                      condition={"all": [{"feature": "start.obj_min_width_m", "op": "<=", "value": 0.011}]})
        wide = dict(ENTRY, id="fc/wide", source=dict(family="fc"))
        own = dict(ENTRY, id="fb/own", source=dict(family="fb"))
        KN.save_entries(self.lib, [ENTRY, narrow, wide, own])
        self.hits([ENTRY, narrow, wide, own])
        e, h = LP.port_pick(self.it, dict(hypotheses=[]))
        self.assertEqual((e["id"], h["failed"]), ("fa/thin_grip", 2))  # fa's and fc's wide both hold on 2: the lower id
        e, _ = LP.port_pick(self.it, dict(hypotheses=[dict(id="H1", knowledge_refs=["fa/thin_grip"])]))
        self.assertEqual(e["id"], "fc/wide")  # fa's is cited: the next family's
```

- [ ] **Step 2: 跑，确认失败**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_knowledge_multi.py tests/test_rsi_knowledge_transfer.py -p no:cacheprovider -o addopts="" -q`
Expected: 新文件全部 FAIL（`FORMAT`、`task_of`、`shared_of` 等）；`port_pick` 的新测试 PASS（`port_pick` 本来就在所有别的族的条目里选，这条测试是把它钉住）。

- [ ] **Step 3: 实现 `knowledge.py`**

```python
TASKS = {"grasp": "pick", "place": "place"}  # an entry's `task` (the family file's knowledge_task, TODO 62.7)
HANDS = {"single": "one-hand", "bimanual": "two-hand", "mixed": "mixed-hand"}
FORMAT = 3
STAGES = ("stance", "walk", "pregrasp", "entry", "grip", "lift", "hold_still", "carry", "place", "release", "recover")


class Shared(dict):
    """The condition columns the other families' rounds have (TODO 62.7): {column: the values they take, united, or
    None for a numeric column}, so a clause is own-only when no other family can meet it; `families`, the others in
    order, and `owners`, {column: the families that have it}."""

    def __init__(self, per: dict[str, dict]):
        super().__init__()
        self.families, self.owners = list(per), {}
        for fam, cols in per.items():
            for col, vals in cols.items():
                self.owners.setdefault(col, []).append(fam)
                self[col] = None if vals is None or self.get(col, set()) is None else self.get(col, set()) | vals


def shared_of(others: list[tuple[Path, str]]) -> Shared:
    return Shared({fam: shared_columns(diag_rows(sb, fam)) for sb, fam in others})
```

`column_mark`：`fams = getattr(shared, "families", None)`；没有或只有一个时走现在的文字；否则 `owners` 全有 → `" all"`，部分 → `" some: " + ", ".join(owners)`，没有 → `" own"`，分类列加 `f" (their values: {...})"`。

`build`：`others = [other] if other and isinstance(other[1], str) else list(other or [])`；`shared = shared_of(others) if others else None`；`task = task_of(sandbox, family)`；条目 `entry.update(..., tag=tag, task=task, ...)`；`evidence_key(..., shared, task=task)`（blob 加 `task` 和 `owners`）；`design_entry(..., task=task)`（blob 和条目都带 `task`）；返回值加 `task`。`index`：表头和每行在 `tag` 前加 `task`。`render_library` 按上面的分节规则；引言在分组版式下把“tagged by the kind of task: one-hand pick (single) and two-hand pick (bimanual)”换成按任务和手型分组、先近后远的说明。`write_hits`：`render_library(..., reader=family, reader_tag=tag_of(root, family), reader_task=task_of(root, family))`。CLI：`--other` 加 `action="append"`。

- [ ] **Step 4: 提示词、规则**

- `consolidator.md` 第 3 段：`columns.txt` 的标记在“两族”之外补上三族以上的写法（`all` / `some: <families>` / `own`）；第 8 段：先用 `both` 或 `all` 的列，其次 `some` 的列（有它的族越多越好），`own` 的列或别的族都不取的值只在别的列分不开时用，并写 `own_only_why`；第 16 段和 `designer.md` 第 10 行的阶段表在 `hold_still` 后面加 `carry (walking or turning with the object held, to where it is put down)`、`place (bringing the object over the opening or the surface and lowering it)`、`release (opening the hand or hands and taking them off the object)`。
- `loop.py` `KNOWLEDGE_NOTE`：`tagged one-hand pick (single) or two-hand pick (bimanual)` 换成 `grouped by the task (pick, place) and the hands (single: one hand, bimanual: two hands)`；`between the two families` 换成 `between two families`。
- `rules.md` 版本 36（2026-12-10）：规则 40 开头补一句“三族以上轮流时只共享知识库，没有代码同步”；规则 42 的阶段表加三个阶段，“columns both families' rounds have” 换成 “columns the other families' rounds have, those every one of them has first”。

- [ ] **Step 5: 跑，确认通过**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_knowledge_multi.py tests/test_rsi_knowledge_transfer.py tests/test_rsi_knowledge.py tests/test_rsi_alternate.py tests/test_rsi_alternate_multi.py tests/test_rsi_sandbox_fixes.py -p no:cacheprovider -o addopts="" -q`
Expected: 全部通过。

- [ ] **Step 6: ruff、提交**

```bash
git add scripts/rsi/knowledge.py scripts/rsi/prompts/consolidator.md scripts/rsi/prompts/designer.md scripts/rsi/loop.py scripts/rsi/rules.md tests/test_rsi_knowledge_multi.py tests/test_rsi_knowledge_transfer.py
git commit -F - <<'MSG'
rsi knowledge: entries carry their task, sections by distance from the reader, columns of N families (user 2026-12-09, TODO 62.7)
MSG
```

---

### Task 3: 两个报告页

**Files:**
- Modify: `scripts/rsi/report/run_report.py`、`scripts/rsi/report/knowledge_report.py`
- Test: `tests/test_rsi_report_multi.py`（新）；`tests/test_rsi_run_report.py`、`tests/test_rsi_knowledge_report.py` 不改

**Interfaces:**
- Produces（`run_report.py`）：
  - `RR.SIDE_NAMES = "abcdefghijklmnopqrstuvwxyz"`；`collect` 用它配沙盒。
  - 模式名：两族仍是 `"alternating (mode 3)"`（加 `", code sync off"`）；三族以上 `f"alternating, {n} families (mode 6)"`。
  - `RR.object_key(task: str) -> str`：去掉 `pick_` / `lift_` / `place_` 前缀。
  - `RR.stage_tally(rounds: Path) -> dict[str, list[int]]`：`{任务: [none, picked, over_opening, in_container, goal 的局数]}`，只数带 `stage` 的局。
  - `RR.grasp_place(reps: list[dict], alt: dict | None) -> list[dict]`：每个手型一组 `dict(tag, grasp=<族名或 None>, place=<族名或 None>, rows=[dict(key, object, grasp=(w, n) | None, place=(w, n) | None, stages=[5 个数] | None)])`；没有 place 族时是 `[]`。`collect` 的返回值多 `grasp_place`。
  - `RR.grasp_place_table(data) -> str`；`render` 在有数据时加一节 `Table 5: grasp and place per object`。
- Produces（`knowledge_report.py`）：
  - `collect` 用 `RR.SIDE_NAMES`；返回值多 `flow`。
  - `KR.flow(fams, usage, ports) -> dict[tuple[str, str], dict]`：键 `(读的族, 写的族)`，值 `dict(cites, accepted, ports, transfers)`。
  - `KR.flow_table(data) -> str`；三族以上时 `render` 加一节 `Table 7: knowledge flow between the families`。
  - 两族时每个标题和现在一样；三族以上 `both families` 换成 `the families`，`the other family` 换成 `another family`。

- [ ] **Step 1: 写失败的测试** `tests/test_rsi_report_multi.py`

四族的合成运行目录（`fa` 单手 grasp `pick_o1`、`pick_o2`；`fb` 双手 grasp `lift_o3`、`lift_carton`；`fc` 单手 place `place_o1`；`fd` 双手 place `place_o3`），沙盒 `a`–`d`，每族一个迭代、一次通过的验收门，`alternate.json` 带 `tags`、`tasks`、`sync: false`；place 族的验收局带 `stage`。库里每族一条条目，`usage.jsonl`：`fc` 引用 `fa` 的条目（通过）、`fd` 引用 `fc` 的（没通过）、`fc` 引用自己的；`fc` 的账本有一行 `port`（`fb` 的条目，`not_transferable`）。

```python
    def test_the_run_report_reads_four_sandboxes(self):
        self.assertEqual(self.data["mode"], "alternating, 4 families (mode 6)")
        self.assertEqual([r["sandbox"].name for r in self.data["families"]], ["a", "b", "c", "d"])

    def test_grasp_and_place_per_object_by_hand_type(self):
        single, bimanual = self.data["grasp_place"]
        self.assertEqual((single["tag"], single["grasp"], single["place"]), ("single", "fa", "fc"))
        rows = {r["key"]: r for r in single["rows"]}
        self.assertEqual((rows["o1"]["grasp"], rows["o1"]["place"], rows["o1"]["stages"]), ([2, 2], [1, 2], [0, 1, 0, 0, 1]))
        self.assertEqual((rows["o2"]["place"], rows["o2"]["stages"]), (None, None))  # not in the place scene
        self.assertIsNone({r["key"]: r for r in bimanual["rows"]}["carton"]["place"])  # the carton is never put in
        page = RR.render(self.data)
        self.assertIn("Table 5: grasp and place per object", page)

    def test_a_run_without_a_place_family_has_no_such_table(self):  # 去掉 fc、fd：grasp_place == []，页面没有 Table 5

    def test_knowledge_flow_between_the_families(self):
        f = self.kdata["flow"]
        self.assertEqual(f[("fc", "fa")], dict(cites=1, accepted=1, ports=0, transfers=0))
        self.assertEqual(f[("fd", "fc")], dict(cites=1, accepted=0, ports=0, transfers=0))
        self.assertEqual(f[("fc", "fb")], dict(cites=0, accepted=0, ports=1, transfers=0))
        self.assertEqual(f[("fc", "fc")]["cites"], 1)
        page = KR.render(self.kdata)
        self.assertIn("Table 7: knowledge flow between the families", page)
        self.assertIn("Table 1: the families per iteration", page)
        self.assertIn("sandbox <code>d/</code>", page)
```

再加一条：两族的数据（用 `tests/test_rsi_knowledge_report.py` 那样的两族目录的最小版）渲染出来没有 `Table 7`，标题仍是 `Table 1: both families per iteration`。

- [ ] **Step 2: 跑，确认失败**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_report_multi.py -p no:cacheprovider -o addopts="" -q`
Expected: FAIL（四族时 `collect` 只配到 `a`、`b`；没有 `grasp_place`、`flow`）

- [ ] **Step 3: 实现**

`run_report.py`：`collect` 里 `pairs = list(zip(SIDE_NAMES, alt["families"]))`；模式名按族数；`grasp_place(reps, alt)` 用 `alt["tags"]`、`alt.get("tasks")` 把族分到 (手型, 任务)，每个手型取第一个 grasp 族和第一个 place 族，行是两族任务的物体键的并集（排序），成绩取 `cols[-1]["acc"]`，阶段取 `stage_tally(cols[-1]["accept"])`；`grasp_place_table` 每个手型一张表（物体键、物体名、grasp 的 Wins / Rate、place 的 Wins / Rate、五个阶段的局数），空格子用 `&mdash;`。Table 4 下面“mode 3 的两个半轮先后跑”那句在三族以上换成“各族的回合先后跑”。docstring 加 Table 5 和模式 6。

`knowledge_report.py`：`SIDES` 换成 `RR.SIDE_NAMES`；`flow`、`flow_table`；`render` 里按 `len(fams) == 2` 选措辞，三族以上加 Table 7；模式那一行三族以上写 `alternating, N families (mode 6), one turn of each family per iteration`。docstring 加 Table 7。

- [ ] **Step 4: 跑，确认通过；旧测试不变**

Run: `"$VENV_SIM_PY" -m pytest tests/test_rsi_report_multi.py tests/test_rsi_run_report.py tests/test_rsi_knowledge_report.py tests/test_rsi_report_card.py -p no:cacheprovider -o addopts="" -q`
Expected: 全部通过。

- [ ] **Step 5: ruff、提交**

```bash
git add scripts/rsi/report/run_report.py scripts/rsi/report/knowledge_report.py tests/test_rsi_report_multi.py
git commit -F - <<'MSG'
rsi reports: N families, grasp against place per object, the knowledge flow table (user 2026-12-09, TODO 62.8)
MSG
```

---

### Task 4: 方案文件、runbook

**Files:**
- Modify: `scripts/rsi/plans/gso_single_place.md`、`scripts/rsi/plans/gso_bimanual_place.md`、`docs/rsi_logistic_room_1030_single_bimanual.md`

- [ ] **Step 1: 两份 place 方案第 2 节各加一条 Knowledge**

单手：

```markdown
- **Knowledge**: in a run of several families (`alternate.py` with three or more) this family's entries carry the
  task `place`. `KNOWLEDGE.md` lists this family's own group first, then the one-hand pick family's entries (the same
  hand: the first half of a put-in is a pick), then the two-hand place family's (the same task: the carry, the
  opening, the release), then the two-hand pick family's. A repair's stages after the lift are `carry`, `place` and
  `release`.
```

双手的同一条，把两处 one-hand / two-hand 对调。

- [ ] **Step 2: runbook**

- 页首“现状”那一条改成：四族驱动、知识库、报告已写完并做过桩冒烟，没有跑过真实的四族 RSI。
- 第 5 节测试清单加 `tests/test_rsi_alternate_multi.py tests/test_rsi_knowledge_multi.py tests/test_rsi_report_multi.py`，说明里加“N 族”。
- 第 6 节最后一条：62.5a 的错已修（`a87d99ce`），表里的数字是修之前跑的。
- 第 7 节标题“六种模式”，表里加模式 6 一行；知识库那一段加 `task` 字段和分节顺序。
- 新增 **7.9 模式 6：四个任务族轮流、共享知识库**：桩冒烟命令、正式运行命令（`init $R gso_single_grasp gso_bimanual_lift gso_single_place gso_bimanual_place --seed scripts/rsi/seeds/atomic`，`run $R --iters 8 --max-hours 40`）、做什么、得到什么、封存集和报告怎么看（7.4、7.6 的命令换成四个沙盒）、估计的时间和费用（每个迭代 3–4 小时、80–100 美元；8 个迭代上限 24–32 小时、640–800 美元；是从两族的实测推的，没有量过）、已知的一处不准（前两个族的说明和方案仍写“主库技能”）。
- 7.4、7.6 开头“五种模式”改“六种模式”，补一句模式 6 是四个沙盒。

- [ ] **Step 3: 检查**

Run: `python3 scripts/lint_repository.py --navigation-only --changed-docs` → PASS；`make test TESTS="tests/test_gso_place.py tests/test_gso_family.py tests/test_repository_rules.py"` → 退出码 0。

- [ ] **Step 4: 提交**

```bash
git add scripts/rsi/plans/gso_single_place.md scripts/rsi/plans/gso_bimanual_place.md docs/rsi_logistic_room_1030_single_bimanual.md
git commit -F - <<'MSG'
docs: mode 6 in the single / bimanual runbook; the place plans say how the library is grouped (user 2026-12-09, TODO 62.9)
MSG
```

---

### Task 5: 四族桩冒烟

不改代码（冒烟里发现的错另开提交修）。运行目录放在草稿目录下，跑完删掉（只删这一个目录）。

- [ ] **Step 1: 从含有新代码的提交建四个沙盒**

```bash
export LOCOMANI_WORKSPACE=$HOME/workspace; . scripts/paths.sh
R0=/tmp/claude-1317669/s/062085050556/scratchpad/gso-four-smoke
python3 scripts/rsi/alternate.py init $R0 gso_single_grasp gso_bimanual_lift gso_single_place gso_bimanual_place --seed scripts/rsi/seeds/atomic
```

Expected: 打印 `families` 四个、`tags` `["single", "bimanual", "single", "bimanual"]`、`tasks` `["grasp", "grasp", "place", "place"]`；`$R0/a` … `$R0/d`。

- [ ] **Step 2: 跑三个迭代的桩**（gso 族在第 3 个迭代开头以 `no progress:` 停，所以 `--iters 3` 才看得到“全停”）

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 $VENV_SIM_PY scripts/rsi/alternate.py run $R0 --iters 3 --loop-args "--stub" --stub-knowledge > $R0/run.log 2>&1
$VENV_SIM_PY scripts/rsi/alternate.py status $R0
```

Expected: `blocked: no`；事件里四族各有 `loop`、`build`；place 族 `stop_no_progress` 是 3，所以结束原因是 `3 iterations done` 或四族全停；封存集四条都是 `skipped: stub`，顺序 a、b、c、d；`$R0/knowledge/knowledge.jsonl` 里 place 族的条目（如果桩建出了条目）带 `"task": "place"`；`$R0/c/scripts/rsi/knowledge/KNOWLEDGE.md` 存在时第一个 `## ` 标题是 `(task place, tag single)`。

- [ ] **Step 3: 两个报告页**

```bash
python3 scripts/rsi/report/run_report.py $R0
python3 scripts/rsi/report/knowledge_report.py $R0
```

Expected: 两条都退出码 0；`rsi_report.html` 的 Mode 是 `alternating, 4 families (mode 6)`，有 Table 5；`rsi_knowledge_sharing.html` 有 Table 7。

- [ ] **Step 4: 清理**：`rm -rf $R0`（只这一个目录）。

---

### Task 6: 收尾

- [ ] 设计文档加“第 13 节 第二期的结果”，并把第 12 节“没有修”那一条改成已修（`a87d99ce`）；三个抓取工具（`choose_check.py`、`capability_write.py`、`report/grasp_backtest.py`）写明不改：它们是抓取任务专用的离线工具，四族运行和两个报告页都不用。
- [ ] `TODO.md` 62.6–62.9 打勾（只暂存自己的那一段），62.10、62.11 留给用户。
- [ ] 第一期计划文件里“第二期”那一段指向本文件。
- [ ] `python3 scripts/lint_repository.py --navigation-only --changed-docs` → PASS；第 5 节的整条 `make test` → 退出码 0。
- [ ] 提交，不推送；向用户汇报。

## 自查

- 设计第 4 节（驱动）→ Task 1；第 5 节（知识库）→ Task 2；第 6 节（报告）→ Task 3；第 7 节（runbook）→ Task 4；第 8 节（桩冒烟）→ Task 5；第 9 节第 15 步 → Task 6。
- 设计里“两族时每条路径和现在一样”由 Global Constraints 的第一条和每个任务的“旧测试不变”那一步保证。
- 第一期留下的四件事：place 方案的 Knowledge 一条 → Task 4；`clearance.sweep` → 已修（`a87d99ce`）；前两个族的“主库技能”说明 → 不改代码，写进 runbook 7.9 和汇报，由用户定；三个抓取工具 → 不改，写进设计文档第 13 节。
