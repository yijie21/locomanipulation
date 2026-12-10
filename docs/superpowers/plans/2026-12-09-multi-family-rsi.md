# 四个任务族一起进化：实施计划（第一期，place 任务）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在物流间手挑 GSO 物体上加两个任务族 `gso_single_place` 和 `gso_bimanual_place`（放进纸箱、松手、纸箱还在平台上），建好新场景，量出起点数和主库放入的水平，然后停下汇报。

**Architecture:** 目标多一个谓词 `released(X)`；起点采样多一个条件 `front_clear`；`gso_family.py` 从“一个场景一个族”改成“一个场景一组族”，place 的任务行和族文件由它生成。进度阶段和验收门现成。第二期（N 族驱动、知识库、报告）在用户确认第一期之后另写一份计划 `2026-12-09-multi-family-rsi-phase2.md`：第一期的结果（箱口够不够得到）可能改变它。

**Tech Stack:** Python 3，`unittest` / `pytest`（`make test TESTS=...`，解释器是 `.venv_sim`），MuJoCo 场景构建脚本，Unreal 关卡脚本。

**Spec:** [docs/handoff/multi-family-rsi-plan-20261209.md](../../handoff/multi-family-rsi-plan-20261209.md)

**Status（2026-12-09）:** 第一期的 10 个任务都做完了，结果在设计文档第 12 节。Task 9 实际多做了两处：`scripts/gso_pack_check.py` 的记录加了 `failure_class`、`stage_name`、`release_height_m`（计划写的是不改代码）；冒烟跑了 61 局而不是 9 局。下面“第二期”第 5 条的前提不成立：`sandbox.py --seed` 不改族说明和计划，见设计 3.4。

## Global Constraints

- 前两个族（`gso_single_grasp`、`gso_bimanual_lift`）的族文件、任务文件、场景、池种子逐字节不变。
- 不跑真实 RSI，不调用模型。只做单元测试、建场景、起点检查、主库放入冒烟。
- 每个任务的测试通过后在 `henry-dev` 本地提交；只暂存这次改的文件（`git add <路径>`）；不推送。提交信息用 `git commit -F - <<'MSG'`，英文，结尾 `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`。
- 别的会话留下的未提交改动（`STATE.md`、`TODO.md` 的一处、两个 `docs/handoff/sealed-test-*.html`）不动、不提交。
- 每个终端先执行 `export LOCOMANI_WORKSPACE=$HOME/workspace; . scripts/paths.sh`；GPU 命令带 `CUDA_VISIBLE_DEVICES=0`。
- 验证时不碰共享路径；跑脚本前先 `grep -n "rm \|rmtree\|mv " <脚本>`。
- 代码注释和提交信息用英文；文档用中文。
- 箱口够不到时停下汇报，不改纸箱的摆法。双手场景不删物体。

## 文件一览

| 文件 | 改动 |
|---|---|
| `src/locomani/scene_discovery/predicates.py` | 谓词 `released` |
| `src/locomani/tasks/scene/episode.py` | 松手高度 `ReleaseHeight`，写进每局的 `release_height_m` |
| `scripts/rsi/scene_round.py` | 把 `release_height_m` 抄进每局记录 |
| `src/locomani/tasks/scene/start.py` | 起点条件 `front_clear`，函数 `front_strip` |
| `scripts/rsi/failure_class.py`、`scripts/rsi/loop.py`、`scripts/rsi/rules.md` | place 目标的三个失败类和提示，规则第 35 版 |
| `src/locomani/tasks/scene/skills/__init__.py` | `plan_for` 对 place 的三条目标走放入 |
| `src/locomani/sim/gso_objects.py`、`scripts/gso_scene_pick.py`、`assets/mujoco_scanned_objects/scene_picks.json` | `PICK_SCENES["single_place"]`、挑选页第三个标签页、清单 |
| `scripts/rsi/gso_family.py` | `PICKED` 一个场景一组族，`place_rows`，补上手工加进族文件的三项 |
| `scripts/rsi/plans/gso_single_place.md`、`gso_bimanual_place.md` | 两份计划 |
| `scripts/rsi/families/gso_single_place*.json*`、`gso_bimanual_place*.json*` | 生成的族文件和任务文件 |
| `tests/test_gso_place.py`（新） | 谓词、松手高度、`front_strip`、place 的任务行 |
| `tests/test_gso_family.py`、`tests/test_gso_scene_pick.py`、`tests/test_rsi_failure_class.py`、`src/locomani/tasks/scene/skills/test_plan_for.py` | 各自补测试 |
| `docs/rsi_logistic_room_1030_single_bimanual.md` | 第 2–4、6、8 节加新场景和 place 族 |

---

### Task 1: 谓词 `released(X)`

**Files:**
- Modify: `src/locomani/scene_discovery/predicates.py`（`ARITY`、`compile_goal`）
- Test: `tests/test_gso_place.py`（新建）

**Interfaces:**
- Produces: 目标字符串 `released(<物体键>)`；`compile_goal` 认识它；不成立时的说明形如 `[goal] released(X): the right hand touches it`。

- [x] **Step 1: 写失败的测试**

```python
"""TODO 62: the place tasks' pieces -- the `released` predicate, the release height, the carton's clear front, the
place rows of the hand-picked scenes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "rsi"))

from locomani.scene_discovery.predicates import compile_goal, parse  # noqa: E402

BOX = {"half_extent": [0.225, 0.16, 0.165], "centre": [0.0, 0.0, 0.0], "wall": 0.01}
META = {
    "surfaces": {"A": {"xy": [0.0, 0.0], "half_extent": [0.6, 0.45], "yaw": 0.0, "top": 0.371}},
    "objects": {
        "X": {"box": {"half_extent": [0.03, 0.03, 0.05]}, "surface": "A"},
        "C": {"box": BOX, "container": True, "surface": "A"},
    },
}
IDENT = [1.0, 0.0, 0.0, 0.0]


def state(x_pos, touching=(), c_pos=(0.0, 0.0, 0.371 + 0.165)):
    return {"objects": {"X": {"pos": list(x_pos), "quat": IDENT, "touching": list(touching), "gripped": []},
                        "C": {"pos": list(c_pos), "quat": IDENT, "touching": [], "gripped": []}}}  # fmt: skip


def test_released_holds_when_no_hand_touches_the_object():
    assert parse("released(X)").args == ("X",)
    check = compile_goal(["released(X)"], META)
    assert check(state((0.0, 0.0, 0.5))) == (True, "")
    ok, why = check(state((0.0, 0.0, 0.5), touching=["right"]))
    assert not ok and why == "[goal] released(X): the right hand touches it"
    ok, why = check(state((0.0, 0.0, 0.5), touching=["left", "right"]))
    assert not ok and "left and right hand" in why
    with pytest.raises(ValueError):
        compile_goal(["released(Nope)"], META)  # the key is checked against the scene file
    with pytest.raises(ValueError):
        parse("released(X, C)")


def test_the_place_goal_is_in_released_and_the_carton_still_on_the_platform():
    goal = ["in(X, C)", "released(X)", "on(C, A)"]
    check = compile_goal(goal, META)
    inside = (0.0, 0.0, 0.371 + 0.01 + 0.05)  # resting on the carton's inner floor
    assert check(state(inside)) == (True, "")
    assert check(state(inside, touching=["left"]))[1].startswith("[goal] released(X)")
    assert check(state((0.5, 0.0, 0.42)))[1].startswith("[goal] in(X, C)")
    fallen = (0.0, 0.0, 0.165)  # the carton on the floor, X in it
    ok, why = check(state((0.0, 0.0, 0.01 + 0.05), c_pos=fallen))
    assert not ok and why.startswith("[goal] on(C, A)")
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_gso_place.py"`
Expected: FAIL，`unknown predicate 'released'`。

- [x] **Step 3: 实现**

`ARITY` 加 `"released": 1`。`_held` 后面加：

```python
def _released(scene: _Scene, obj: str, state: dict) -> tuple[bool, str]:
    """TODO 62 (user 2026-12-09, the place tasks): no hand touches the object -- the same `touching` set `held` reads."""
    touching = sorted(state["objects"][obj].get("touching") or ())
    return (True, "") if not touching else (False, f"the {' and '.join(touching)} hand touches it")
```

`compile_goal` 里 `elif p.name in ("held", "upright", "lifted"):` 改成 `("held", "upright", "lifted", "released")`，`rules` 加 `"released": _released`。模块文档字符串不用改。

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_gso_place.py tests/test_scene_discovery.py tests/test_strict_box_goal.py"`
Expected: PASS。

- [x] **Step 5: 提交**

```bash
git add src/locomani/scene_discovery/predicates.py tests/test_gso_place.py
git commit -F - <<'MSG'
scene goal: predicate released(X), no hand touches the object (user 2026-12-09, TODO 62.1)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 2: 松手高度 `release_height_m`

轨迹数组里没有逐帧的接触，接触只在回合的判定采样（每 0.1 s 一次 `world.state`）里有，所以在 `episode.py` 里算，不在 `scene_round.py` 里算（设计文档 2.4 已改）。

**Files:**
- Modify: `src/locomani/tasks/scene/episode.py`（新类 `ReleaseHeight`，`run_episode` 的 `limited()` 和 `execution`）
- Modify: `scripts/rsi/scene_round.py`（`rec` 里抄一个字段）
- Test: `tests/test_gso_place.py`

**Interfaces:**
- Produces: `episode.ReleaseHeight(goal: list[str], meta: dict)`，方法 `feed(t: float, state: dict) -> None`，属性 `key`（没有 `released` + `in` 的目标是 `None`）、`value`（m 或 `None`）、`t`。每局记录的 `release_height_m`：只有目标里有 `released(X)` 和 `in(X, C)` 时才有这个键。

- [x] **Step 1: 写失败的测试**（接在 `tests/test_gso_place.py` 后面）

```python
def test_the_release_height_is_the_underside_above_the_cartons_floor_when_the_last_hand_left():
    from locomani.tasks.scene.episode import ReleaseHeight

    floor = 0.371 + 0.01  # the carton stands on the platform: its inner floor is one wall above the top
    rel = ReleaseHeight(["in(X, C)", "released(X)", "on(C, A)"], META)
    assert (rel.key, rel.box, rel.value) == ("X", "C", None)
    rel.feed(1.0, state((0.5, 0.0, 0.42)))  # never touched yet
    rel.feed(2.0, state((0.5, 0.0, 0.60), touching=["right"]))
    rel.feed(3.0, state((0.0, 0.0, floor + 0.30 + 0.05), touching=["right"]))  # 30 cm above the floor, still held
    assert rel.value is None
    rel.feed(3.1, state((0.0, 0.0, floor + 0.20 + 0.05)))  # let go: the height is the last touched sample's
    assert rel.t == 3.0 and rel.value == pytest.approx(0.30, abs=1e-6)
    rel.feed(5.0, state((0.0, 0.0, floor + 0.05), touching=["left"]))  # touched again and let go again: the last one
    rel.feed(5.1, state((0.0, 0.0, floor + 0.05)))
    assert rel.t == 5.0 and rel.value == pytest.approx(0.0, abs=1e-6)
    other = ReleaseHeight(["held(X)", "lifted(X, 0.20, 60)"], META)  # not a place goal: nothing recorded
    other.feed(1.0, state((0.0, 0.0, 0.5), touching=["right"]))
    assert other.key is None and other.value is None
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_gso_place.py"`
Expected: FAIL，`cannot import name 'ReleaseHeight'`。

- [x] **Step 3: 实现**

`episode.py`（`judge_window` 后面；`parse`、`_Scene`、`_rotate` 从 `locomani.scene_discovery.predicates` 导入）：

```python
class ReleaseHeight:
    """TODO 62 (user 2026-12-09, Q5: the put-in is free, the drop is only recorded): for a goal with `released(X)` and
    `in(X, C)`, X's underside above C's inner floor at the last judged sample a hand touched X before none did. The
    samples are JUDGE_DT apart, so up to that much of a free fall is inside the number. `key` is None for any other
    goal; `value` stays None while X was never let go."""

    def __init__(self, goal, meta: dict):
        preds = [parse(g) for g in goal]
        freed = {p.args[0] for p in preds if p.name == "released"}
        pair = next((p.args for p in preds if p.name == "in" and p.args[0] in freed), None)
        self.key, self.box = pair if pair else (None, None)
        self.scene, self.value, self.t, self._last = _Scene(meta), None, None, None

    def feed(self, t: float, state: dict) -> None:
        if self.key is None:
            return
        if state["objects"][self.key].get("touching"):
            half, centre, wall = self.scene.box(self.box)
            c = state["objects"][self.box]
            floor = float(c["pos"][2]) + float(_rotate(c["quat"], centre)[2]) - float(half[2]) + wall
            self._last = (round(float(t), 2), round(self.scene.underside(self.key, state)[1] - floor, 4))
        elif self._last is not None:
            (self.t, self.value), self._last = self._last, None
```

`run_episode`：`check, every, samples = ...` 之后加 `release = ReleaseHeight(task.goal, world.meta)`；`limited()` 里把

```python
            ok_now, why_now = check(world.state(keys))
            samples.append((m.t, bool(ok_now), why_now))
```

改成

```python
            st = world.state(keys)
            ok_now, why_now = check(st)
            samples.append((m.t, bool(ok_now), why_now))
            release.feed(m.t, st)
```

`execution = dict(...)` 之后加：

```python
    if release.key is not None:
        execution["release_height_m"] = release.value
```

`scene_round.py`，`if ex.get("judge") is not None:` 那两行后面加：

```python
        if "release_height_m" in ex:  # TODO 62: a place round's drop into the container, a diagnostic only
            rec["release_height_m"] = ex["release_height_m"]
```

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_gso_place.py tests/test_scene_task_runner.py"`
Expected: PASS。

- [x] **Step 5: 提交**

```bash
git add src/locomani/tasks/scene/episode.py scripts/rsi/scene_round.py tests/test_gso_place.py
git commit -F - <<'MSG'
scene round: a place round records the height the object was let go at (user 2026-12-09, TODO 62.4)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 3: 起点条件 `front_clear`

**Files:**
- Modify: `src/locomani/tasks/scene/start.py`（`front_strip`、`place_on_surface`、`sample_start`）
- Test: `tests/test_gso_place.py`

**Interfaces:**
- Produces: `start.front_strip(surf: dict, fp, edge: str | None = None) -> list[tuple]`（0 或 1 个 `footprint()` 形状的矩形）；任务行 `placement.objects.<键>` 里允许 `"front_clear": true`。

- [x] **Step 1: 写失败的测试**

```python
SURF = {"xy": [0.0, 0.0], "half_extent": [0.6, 0.45], "flat_half_extent": [0.6, 0.45], "yaw": 0.0, "top": 0.371}
CARTON = {"surface": "A", "box": BOX, "init_pos": [0.0, 0.0, 0.536], "init_quat": IDENT, "free": True}
MUG = {"surface": "A", "box": {"half_extent": [0.04, 0.04, 0.05]}, "init_pos": [0.0, 0.3, 0.42], "init_quat": IDENT,
       "free": True}  # fmt: skip
START_META = {"surfaces": {"A": SURF}, "objects": {"C": CARTON, "M": MUG}}
WANT = {"depth_m": [0.18, 0.31], "yaw_deg": [85, 90], "edge": "-y", "front_clear": True}


def test_the_front_strip_runs_from_the_cartons_near_face_to_its_edge_as_wide_as_the_carton():
    from locomani.tasks.scene import start as S

    fp = (np.array([0.1, -0.20]), np.array([0.225, 0.16]), 0.0)  # long side along the -y edge, centre 0.25 m in
    (c, half, yaw), = S.front_strip(SURF, fp)
    assert np.allclose(c, [0.1, -0.405]) and np.allclose(sorted(half), [0.045, 0.225])  # 9 cm deep, 45 cm wide
    assert S.front_strip(SURF, (np.array([0.1, -0.29]), np.array([0.225, 0.16]), 0.0)) == []  # flush with the edge


def test_a_carton_with_front_clear_is_never_placed_behind_an_object_that_stays():
    from locomani.tasks.scene import start as S

    blocker = (np.array([0.0, -0.42]), np.array([0.6, 0.02]), 0.0)  # a bar along the whole -y edge
    for seed in range(5):
        rng = np.random.default_rng(seed)
        assert S.place_on_surface(START_META, "C", rng, [], WANT, fixed=[blocker]) is None
        rng = np.random.default_rng(seed)
        spot = S.place_on_surface(START_META, "C", rng, [], WANT, fixed=[])
        assert spot is not None
        rng = np.random.default_rng(seed)
        plain = S.place_on_surface(START_META, "C", rng, [], {k: v for k, v in WANT.items() if k != "front_clear"},
                                   fixed=[blocker])  # fmt: skip
        assert plain is not None  # without the option the bar does not matter


def test_the_sampler_takes_front_clear_only_as_an_objects_own_condition():
    from locomani.tasks.scene import start as S

    with pytest.raises(KeyError):
        S.sample_start(START_META, None, None, ["C"], np.random.default_rng(0), seed=0,
                       placement={"front_clear": True})  # fmt: skip
    with pytest.raises(KeyError):
        S.sample_start(START_META, None, None, ["C"], np.random.default_rng(0), seed=0,
                       placement={"objects": {"C": {"front": True}}})  # fmt: skip
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_gso_place.py"`
Expected: FAIL，`module ... has no attribute 'front_strip'`。

- [x] **Step 3: 实现**

`hand_corridors` 后面加：

```python
def front_strip(surf: dict, fp, edge: str | None = None) -> list[tuple]:
    """TODO 62 (user 2026-12-09: "the carton stands where the robot can reach it"): the strip between a box's near
    face and its edge -- `edge` when named, else the nearest approach edge -- as wide as the box: `hand_corridors`
    without the side strips. Empty when the box stands flush with the edge."""
    return hand_corridors(surf, fp, 0.0, edge)[2:]
```

`place_on_surface`：`clear = ...` 后加 `front = bool((placement or {}).get("front_clear"))`，循环里 `if clear and any(...)` 那一段后面加：

```python
        if front and any(overlap(h, t, 0.0) for h in front_strip(surf, fp, edge)
                         for t in (taken if fixed is None else fixed)):  # fmt: skip
            continue
```

文档字符串补一句 `front_clear`。

`sample_start`：每个物体自己的键集合 `{"depth_m", "yaw_deg", "edge", "hands_clear_m"}` 加 `"front_clear"`；放完任务物体后，`if want_k.get("hands_clear_m"):` 那段后面加：

```python
        if want_k.get("front_clear"):
            surf = meta["surfaces"][meta["objects"][k]["surface"]]
            corridors += front_strip(surf, taken[-1], want_k.get("edge"))
```

文档字符串补：`{"front_clear": true}`（只作某个物体自己的条件）让这个物体和它的台沿之间不放留下来的物体，后摆的物体也不落进去。

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_gso_place.py tests/test_gso_family.py tests/test_scene_task_runner.py tests/test_box_bimanual_family.py"`
Expected: PASS。

- [x] **Step 5: 提交**

```bash
git add src/locomani/tasks/scene/start.py tests/test_gso_place.py
git commit -F - <<'MSG'
scene start: front_clear keeps the strip between a task object and its edge free (user 2026-12-09, TODO 62.2)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 4: place 目标的失败类

`_classify_pack` 在“物体在箱里、目标仍失败”时返回 `in_but_not_lifted` 并去分析抬箱，这对 place 目标是错的。

**Files:**
- Modify: `scripts/rsi/failure_class.py`（`place_goal`、`_classify_pack`、`classify`、模块文档字符串）
- Modify: `scripts/rsi/loop.py`（失败类提示表，`in_but_not_lifted` 那一项旁边）
- Modify: `scripts/rsi/rules.md`（第 32 条，标题行版本 35、2026-12-09）
- Test: `tests/test_rsi_failure_class.py`（`Pack` 类后面加 `Place` 类）

**Interfaces:**
- Produces: `failure_class.place_goal(goal: list[str] | None, key: str | None) -> bool`；失败类 `in_not_released`、`container_moved`、`in_not_settled`。

- [x] **Step 1: 写失败的测试**

```python
PLACE_GOAL = ["in(X, C)", "released(X)", "on(C, A)"]


class Place(unittest.TestCase):
    """TODO 62: a place goal (in + released + the container still on its surface) keeps the put-in's classes up to
    the container; in it and still failing is named by the predicate that failed, not by a lift of the container."""

    IN = [(5.0, 0.5, 0.5, TOP + 0.05), (8.0, 0.5, 0.0, TOP + 0.45), (10.0, 0.5, 0.0, TOP + 0.06)]

    def classify(self, keys, **kw):
        return FC.classify(rec(steps=[WALK, reach(1.0)], **kw), packtrace(keys), pack_scene(), "X", goal=PLACE_GOAL)

    def test_a_place_goal_is_one_that_releases_the_object_it_puts_in(self):
        self.assertTrue(FC.place_goal(PLACE_GOAL, "X"))
        self.assertFalse(FC.place_goal(PACK_GOAL, "X"))
        self.assertFalse(FC.place_goal(None, "X"))

    def test_in_the_carton_with_a_hand_still_on_it_is_in_not_released(self):
        cls, ev = self.classify(self.IN, why="[goal] released(X): the right hand touches it")
        self.assertEqual(cls, "in_not_released")
        self.assertNotIn("lift_class", ev)
        self.assertEqual(FC.stage(rec(), ev), (3, "in_container"))

    def test_in_the_carton_and_the_carton_off_its_surface_is_container_moved(self):
        cls, _ = self.classify(self.IN, why="[goal] on(C, A): 0.31 m outside A's footprint")
        self.assertEqual(cls, "container_moved")

    def test_in_at_the_end_but_not_through_the_judged_window_is_in_not_settled(self):
        cls, _ = self.classify(self.IN, why="[judge] [goal] in(X, C): outside at t 11.2 s (the last 5 s must all hold)")
        self.assertEqual(cls, "in_not_settled")

    def test_before_the_container_the_put_ins_classes_stay(self):
        cls, _ = self.classify([(5.0, 0.5, 0.5, TOP + 0.05), (8.0, 0.5, 0.5, TOP + 0.09), (10.0, 0.5, 0.5, TOP + 0.05)])
        self.assertEqual(cls, "pick_failed")
        cls, _ = self.classify([(5.0, 0.5, 0.5, TOP + 0.05), (8.0, 0.5, 0.25, TOP + 0.45), (10.0, 0.5, 0.25, TOP + 0.05)])
        self.assertEqual(cls, "missed_opening")
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_rsi_failure_class.py"`
Expected: FAIL，`module 'failure_class' has no attribute 'place_goal'`。

- [x] **Step 3: 实现**

`container_of` 后面加：

```python
def place_goal(goal: list[str] | None, key: str | None) -> bool:
    """TODO 62 (user 2026-12-09): the goal lets `key` go (`released(key)`) -- the put-in is the whole task and the
    container is not lifted after it."""
    from locomani.scene_discovery.predicates import parse

    return bool(goal) and key is not None and any(
        (p := parse(g)).name == "released" and p.args[0] == key for g in goal
    )
```

`_classify_pack` 加参数 `place: bool = False`，`if ev["x_in_end"]:` 的开头加：

```python
        if place:  # TODO 62: in the container and still failing -- the predicate that failed says which
            why = rec.get("why") or ""
            return ("in_not_released" if "released(" in why else "container_moved" if f"on({box}," in why
                    else "in_not_settled")  # fmt: skip
```

文档字符串补这三类。`classify` 末尾改成 `return _classify_pack(rec, z, world, key, box, ev, place_goal(goal, key)), ev`。模块文档字符串里列失败类的那句补上三个名字。

`loop.py` 的提示表，`"in_but_not_lifted"` 后面加：

```python
    "in_not_released": "the object is in the container and a hand is still on it: open the hand fully and pull it "
    "straight up out of the opening before the round's last 5 s",
    "container_moved": "the object is in the container but the container left its surface: it was pushed or dragged; "
    "come in from above the rim, do not lean on a wall, and withdraw the hand upwards",
    "in_not_settled": "in the container at the end but not through the last 5 s: it was still falling or the hand was "
    "still inside; let go earlier and hold still after",
```

`rules.md`：标题行改成 `version 35, 2026-12-09`；第 32 条在 `in events.lift_class` 那句后面加一句：`A place round (a goal with released(X), version 35, TODO 62) keeps these up to the container; in it and still failing it is in_not_released, container_moved or in_not_settled, by the predicate that failed.`

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_rsi_failure_class.py tests/test_rsi_forced_build.py tests/test_rsi_past_tools.py tests/test_repository_rules.py"`
Expected: PASS。失败时先看是不是有测试钉住了规则版本号或失败类清单，跟着改。

- [x] **Step 5: 提交**

```bash
git add scripts/rsi/failure_class.py scripts/rsi/loop.py scripts/rsi/rules.md tests/test_rsi_failure_class.py
git commit -F - <<'MSG'
rsi failure class: a place round in the container is classed by the predicate that failed (user 2026-12-09, TODO 62.1)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 5: 主库 `plan_for` 认识 place 目标

**Files:**
- Modify: `src/locomani/tasks/scene/skills/__init__.py`（`plan_for` 和它的文档字符串）
- Test: `src/locomani/tasks/scene/skills/test_plan_for.py`

**Interfaces:**
- Consumes: Task 1 的 `released`。
- Produces: 目标 `in(X, C)` 加 `released(X)`、`on(C, S)`（任意子集，X 和 C 必须是 `in` 的那两个）时 `plan_for` 返回走 `put_into` 的计划。

- [x] **Step 1: 写失败的测试**（加在 `test_plan_for.py` 里已有的 `plan_for` 测试类中；先读该文件，按它已有的任务夹具写）

```python
    def test_a_place_goal_takes_the_put_in(self):
        """TODO 62: in(X, C) with released(X) and on(C, S) of the same X and C is the put-in; another object's
        released or another container's on is not covered."""
        task = SimpleNamespace(goal=["in(Can, Bowl)", "released(Can)", "on(Bowl, T)"])
        with mock.patch.object(skills, "put_into", return_value=Outcome(True, "", 0.0, 0.0)) as put:
            plan = skills.plan_for(task)
            self.assertIsNotNone(plan)
            plan("ctx")
        put.assert_called_once_with("ctx", "Can", "Bowl")
        self.assertIsNone(skills.plan_for(SimpleNamespace(goal=["in(Can, Bowl)", "released(Book)"])))
        self.assertIsNone(skills.plan_for(SimpleNamespace(goal=["in(Can, Bowl)", "on(Can, T)"])))
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="src/locomani/tasks/scene/skills/test_plan_for.py"`
Expected: FAIL，`plan_for` 返回 `None`。

- [x] **Step 3: 实现**

`plan_for` 里 `ins = [...]` 后面的第一个 `if` 改成：

```python
    if len(ins) == 1 and all(
        p.name == "in"
        or (p.name in ("upright", "released") and p.args[0] == ins[0][0])
        or (p.name == "on" and p.args[0] == ins[0][1])
        for p in preds
    ):
        key, container = ins[0]
        return lambda ctx: put_into(ctx, key, container)
```

文档字符串里“exactly one in(X, C), alone or with upright(X)”那句补上 `released(X)` 和 `on(C, S)`（the place tasks, TODO 62）。

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="src/locomani/tasks/scene/skills/test_plan_for.py src/locomani/tasks/scene/skills/test_pack.py src/locomani/tasks/scene/skills/test_into.py tests/test_scene_skills_catalog.py"`
Expected: PASS。若有测试要求 `scripts/rsi/seeds/gso_picked_start/__init__.py` 和主库一致，把同样的改动抄过去。

- [x] **Step 5: 提交**

```bash
git add src/locomani/tasks/scene/skills/__init__.py src/locomani/tasks/scene/skills/test_plan_for.py
git commit -F - <<'MSG'
scene skills: plan_for sends a place goal (in + released + on of the container) to the put-in (user 2026-12-09, TODO 62.1)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 6: 挑选场景 `single_place`

**Files:**
- Modify: `src/locomani/sim/gso_objects.py`（`PICK_SCENES`）
- Modify: `scripts/gso_scene_pick.py`（标签页按钮、页头、`save` 的 note、模块文档字符串）
- Modify: `scripts/prepare_logistics_scene.py`、`scripts/gso_preview.py`（只改帮助文字和文档字符串里列场景名的地方）
- Modify: `assets/mujoco_scanned_objects/scene_picks.json`（加 `single_place`）
- Test: `tests/test_gso_scene_pick.py`、`tests/test_gso_gallery.py`

**Interfaces:**
- Produces: `PICK_SCENES["single_place"] = {"kind": "single", "count": (15, 20), "scene": "logistics_room_gso_single_place", "carton": True}`；`scene_picks.json` 的 `scenes.single_place`。

- [x] **Step 1: 写失败的测试**（`tests/test_gso_scene_pick.py`；先读该文件，用它已有的 catalog 夹具）

```python
def test_the_one_hand_place_scene_takes_15_to_20_one_hand_objects_and_the_carton():
    """TODO 62 (user 2026-12-09): logistics_room_gso_single_place -- the one-hand objects again, with the carton they
    are put into; fewer than twenty when they do not all fit beside it."""
    spec = G.PICK_SCENES["single_place"]
    assert spec == {"kind": "single", "count": (15, 20), "scene": "logistics_room_gso_single_place", "carton": True}
    assert G.PICK_SCENES["single"]["count"] == (20, 20) and not G.PICK_SCENES["single"]["carton"]  # unchanged
    assert list(G.PICK_SCENES) == ["single", "bimanual", "single_place"]


def test_the_tracked_picks_file_has_the_place_scene_within_its_range():
    catalog = json.loads((ROOT / "assets/mujoco_scanned_objects/catalog.json").read_text())
    picks = G.load_picks(ROOT / "assets/mujoco_scanned_objects/scene_picks.json", catalog, complete=True)
    place, single = picks["scenes"]["single_place"], picks["scenes"]["single"]
    assert 15 <= len(place["objects"]) <= 20 and set(place["objects"]) <= set(single["objects"])
    assert place["seed"] == single["seed"]
```

挑选页的测试（同一个文件里测 `page` 的地方）加一句断言：`'data-tab="single_place"' in page`。

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_gso_scene_pick.py"`
Expected: FAIL，`KeyError: 'single_place'`。

- [x] **Step 3: 实现**

`gso_objects.py`：

```python
PICK_SCENES = {
    # user 2026-11-17: the one-hand scene has no carton, so 20 objects fit; the two-hand one keeps it (a task of its own)
    "single": {"kind": "single", "count": (20, 20), "scene": "logistics_room_gso_single", "carton": False},
    "bimanual": {"kind": "bimanual", "count": (5, 9), "scene": "logistics_room_gso_bimanual", "carton": True},
    # user 2026-12-09 (TODO 62): the place tasks' one-hand scene, the carton back in; as many of the twenty as fit
    "single_place": {"kind": "single", "count": (15, 20), "scene": "logistics_room_gso_single_place", "carton": True},
}
```

`gso_scene_pick.py`：标签页那一行加第三个按钮 `<button data-tab="single_place">Single-hand place scene (+ carton)</button>`；页头 `two RSI test scenes` 改成 `RSI test scenes`；`save` 的 note 和模块文档字符串里的 `single|bimanual` 改成 `single|bimanual|single_place`。

`scene_picks.json`：用脚本从 `single` 复制（不手写）：

```bash
"$VENV_SIM_PY" - <<'EOF'
import json
from pathlib import Path
p = Path("assets/mujoco_scanned_objects/scene_picks.json")
d = json.loads(p.read_text())
d["scenes"]["single_place"] = {"seed": d["scenes"]["single"]["seed"], "objects": list(d["scenes"]["single"]["objects"])}
d["scenes"] = dict(sorted(d["scenes"].items()))
p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
EOF
git diff --stat assets/mujoco_scanned_objects/scene_picks.json
```

（写法和 `gso_scene_pick.save` 一致：`check_picks` 按场景名排序，`indent=1`。）

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_gso_scene_pick.py tests/test_gso_gallery.py tests/test_gso_preview.py tests/test_gso_catalog.py"`
Expected: PASS。

- [x] **Step 5: 提交**

```bash
git add src/locomani/sim/gso_objects.py scripts/gso_scene_pick.py scripts/prepare_logistics_scene.py scripts/gso_preview.py assets/mujoco_scanned_objects/scene_picks.json tests/test_gso_scene_pick.py tests/test_gso_gallery.py
git commit -F - <<'MSG'
gso scenes: the one-hand place scene logistics_room_gso_single_place, 15-20 objects and the carton (user 2026-12-09, TODO 62.3)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 7: 任务族生成：一个场景一组族，place 的任务行

查到的现状：仓库里的 `gso_single_grasp.json` 和 `gso_bimanual_lift.json` 比生成器多三项，是 11-27 手工加的：`"compose": "program"`、`"stop_no_progress": 2`，以及 `keep` 里的 `scripts/rsi/verdict.py`、`merge.py`、`hit_rate.py`。现在重新生成会把它们冲掉。这一步先让生成器补上这三项，使重新生成的结果和仓库里的文件逐字节相同，再加 place 族。

**Files:**
- Modify: `scripts/rsi/gso_family.py`（`PICKED`、`KEEP_PICKED`、`place_rows`、`write_picked`、模块文档字符串）
- Create: `scripts/rsi/plans/gso_single_place.md`、`scripts/rsi/plans/gso_bimanual_place.md`
- Test: `tests/test_gso_family.py`、`tests/test_gso_place.py`

**Interfaces:**
- Consumes: Task 1（`released`）、Task 3（`front_clear`）、Task 6（`gso.picks == "single_place"`）。
- Produces: `GF.PICKED: dict[str, list[dict]]`（场景名到族说明的列表；每个说明有 `name`、`kind`、`goal`（`"lift"` 或 `"place"`）、`plan`、`base_plan`、`pool_seed`、`stop_no_progress`、`skills_note`）；`GF.place_rows(meta: dict, kind: str, reach: float) -> list[dict]`；`GF.write_picked(...)` 返回场景每个族的 `{族名: 任务数}`。族文件新键 `knowledge_task`（只有 place 族有）。

- [x] **Step 1: 写失败的测试**

`tests/test_gso_place.py`：

```python
def gso_meta(which):
    import gso_family as GF  # noqa: F401
    from test_gso_family import META as FAMILY_META

    meta = json.loads(json.dumps(FAMILY_META))
    meta["gso"].update(picks=which, scene=f"logistics_room_gso_{which}", seed=3)
    return meta


def test_a_place_row_puts_the_object_in_the_carton_lets_go_and_keeps_the_carton_on_the_platform():
    import gso_family as GF

    meta = gso_meta("single_place")
    meta["surfaces"] = {"A": {}}
    for o in meta["objects"].values():
        o["surface"] = "A"
    rows = GF.place_rows(meta, "single", 0.35)
    assert [r["id"] for r in rows] == ["place_gso_0001"]  # the carton is not put into itself, a two-hand object not here
    r = rows[0]
    assert r["goal"] == ["in(gso_0001, nor_cal_box)", "released(gso_0001)", "on(nor_cal_box, A)"]
    assert (r["hold_s"], r["judge_s"]) == (2.0, 5.0)
    assert r["placement"] == {
        "depth_m": [0.0, 0.35], "shuffle_others": True,
        "objects": {"nor_cal_box": {"depth_m": [0.18, 0.31], "yaw_deg": [85, 90], "front_clear": True}},
    }  # fmt: skip
    assert "red mug" in r["prompts"][0] and "box" in r["prompts"][0]
    two = GF.place_rows(meta, "bimanual", 0.35)
    assert [r["id"] for r in two] == ["place_gso_0002"]
    assert two[0]["placement"]["hands_clear_m"] == GF.HANDS_CLEAR_M  # the hugged object's corridors, not the carton's
    assert "hands_clear_m" not in two[0]["placement"]["objects"]["nor_cal_box"]
```

（文件头加 `import json`。）

`tests/test_gso_family.py`：把 `test_a_hand_picked_scene_gets_one_family_lifted_and_judged_over_the_last_5_s` 里 `assert GF.write(scene, tmp_path / "families") == {name: len(ids)}` 改成

```python
        wrote = GF.write(scene, tmp_path / "families")
        assert wrote[name] == len(ids)
        assert set(wrote) == ({name} if which == "single" else {name, "gso_bimanual_place"})
```

并在同一个循环里、读出 `fam` 之后加（生成器补上手工加的三项）：

```python
        assert (fam["compose"], fam["stop_no_progress"]) == ("program", 2)
        assert {"scripts/rsi/verdict.py", "scripts/rsi/merge.py", "scripts/rsi/hit_rate.py"} <= set(fam["sandbox"]["keep"])
        assert "knowledge_task" not in fam
```

再加两个测试：

```python
def test_the_place_families_of_the_picked_scenes(tmp_path):
    """TODO 62 (user 2026-12-09): the two-hand scene gets gso_bimanual_place beside gso_bimanual_lift, the one-hand
    place scene gso_single_place; a place family stops after 3 iterations without progress and tags its knowledge."""
    for which, name, ids, seed in (("single_place", "gso_single_place", ["place_gso_0001"], 11_000_000),
                                   ("bimanual", "gso_bimanual_place", ["place_gso_0002"], 11_500_000)):  # fmt: skip
        meta = json.loads(json.dumps(META))
        meta["gso"].update(picks=which, scene=f"logistics_room_gso_{which}", seed=3)
        meta["surfaces"] = {"A": {}}
        for o in meta["objects"].values():
            o["surface"] = "A"
        scene = tmp_path / which
        scene.mkdir()
        (scene / "scene_meta.json").write_text(json.dumps(meta))
        assert GF.write(scene, tmp_path / "families")[name] == len(ids)
        fam = json.loads((tmp_path / f"families/{name}.json").read_text())
        rows = [json.loads(x) for x in (tmp_path / f"families/{name}_tasks.jsonl").read_text().splitlines()]
        assert fam["tasks"] == [r["id"] for r in rows] == ids
        assert (fam["stop_no_progress"], fam["compose"], fam["knowledge_task"]) == (3, "program", "place")
        assert fam["pools"]["diag"]["seed"] == seed and fam["pools"]["sealed"]["seed"] == seed + 200_000
        assert (fam["hold_s"], fam["judge_s"], fam["stop_rate"]) == (2.0, 5.0, 0.95)
        assert fam["plan"] in fam["sandbox"]["keep"] and (ROOT / fam["plan"]).is_file()
        assert {"scripts/rsi/knowledge.py", "scripts/rsi/knowledge"} <= set(fam["sandbox"]["keep"])
        assert all(r["goal"][1].startswith("released(") for r in rows)


def test_regenerating_the_two_tracked_picked_families_changes_no_byte(tmp_path):
    """The lift families of the two built scenes come out of the generator as they are tracked (62: untouched)."""
    for scene, names in (("logistics_room_gso_single", ["gso_single_grasp"]),
                         ("logistics_room_gso_bimanual", ["gso_bimanual_lift"])):  # fmt: skip
        d = ROOT / "outputs/scene_discovery" / scene
        if not (d / "scene_meta.json").is_file():
            pytest.skip(f"{scene} not built (docs/rsi_logistic_room_1030_single_bimanual.md section 3)")
        GF.write(d, tmp_path)
        for n in names:
            for f in (f"{n}.json", f"{n}_tasks.jsonl"):
                assert (tmp_path / f).read_bytes() == (ROOT / "scripts/rsi/families" / f).read_bytes(), f
```

- [x] **Step 2: 跑测试，确认失败**

Run: `make test TESTS="tests/test_gso_place.py tests/test_gso_family.py"`
Expected: FAIL，`module 'gso_family' has no attribute 'place_rows'`，以及 `KeyError: 'compose'`。

- [x] **Step 3: 实现**

`gso_family.py`：

```python
# the picked families' keep list: KEEP_COMMON with the three modules the loop's program composer and the role funnel
# read (verdict.py, merge.py, hit_rate.py; added to the tracked family files by hand on 2026-11-27, TODO 55 / 56)
KEEP_PICKED = [x for k in KEEP_COMMON for x in
               ((k, "scripts/rsi/verdict.py", "scripts/rsi/merge.py", "scripts/rsi/hit_rate.py")
                if k == "scripts/rsi/gate.py" else (k,))]  # fmt: skip
MAIN_NOTE = "the main skill library as it stands: {}; sandbox.seed null"
PICKED = {
    "single": [
        {"name": "gso_single_grasp", "kind": "single", "goal": "lift", "plan": "scripts/rsi/plans/gso_single_grasp.md",
         "base_plan": "scripts/rsi/plans/gso_grasp.md", "pool_seed": 9_000_000, "stop_no_progress": 2,
         "skills_note": MAIN_NOTE.format("its one-hand pick (skills/pick.py)")},
    ],
    "bimanual": [
        {"name": "gso_bimanual_lift", "kind": "bimanual", "goal": "lift", "plan": "scripts/rsi/plans/gso_bimanual_lift.md",
         "base_plan": "scripts/rsi/plans/gso_bimanual.md", "pool_seed": 9_500_000, "stop_no_progress": 2,
         "skills_note": MAIN_NOTE.format("its two-hand hug pick (skills/bimanual.py)")},
        # user 2026-12-09 (TODO 62): the same scene's place family -- each two-hand object put into the carton
        {"name": "gso_bimanual_place", "kind": "bimanual", "goal": "place", "plan": "scripts/rsi/plans/gso_bimanual_place.md",
         "base_plan": "scripts/rsi/plans/gso_bimanual.md", "pool_seed": 11_500_000, "stop_no_progress": 3,
         "skills_note": MAIN_NOTE.format("its two-hand put-in (skills/pack.py put_in over skills/bimanual.py)")},
    ],
    "single_place": [
        {"name": "gso_single_place", "kind": "single", "goal": "place", "plan": "scripts/rsi/plans/gso_single_place.md",
         "base_plan": "scripts/rsi/plans/gso_grasp.md", "pool_seed": 11_000_000, "stop_no_progress": 3,
         "skills_note": MAIN_NOTE.format("its one-hand put-in (skills/pack.py put_in over skills/into.py)")},
    ],
}  # fmt: skip
```

（两个 lift 族的 `skills_note` 文字必须和现在逐字相同；用 Step 4 的逐字节测试核对。）

```python
def place_rows(meta: dict, kind: str, reach: float) -> list[dict]:
    """TODO 62 (user 2026-12-09): the place rows of a hand-picked scene -- each object of `kind` but the carton put
    into the carton and let go, the carton still on its platform: `in(X, carton)`, `released(X)`, `on(carton, S)`,
    judged over the last 5 s. The carton stands on its band with nothing between it and its edge (`front_clear`); a
    two-hand X keeps its hug corridors (`hands_clear_m`), as in the lift family."""
    room = meta["room"]["rooms"] and next(iter(meta["room"]["rooms"]))
    surface = meta["objects"][CARTON]["surface"]
    band = (meta.get("gso") or {}).get("carton_placement") or CARTON_BAND
    hands = "both hands" if kind == "bimanual" else "one hand"
    out = []
    for key, o in meta["objects"].items():
        sem = o.get("semantic") or {}
        if not o.get("free") or sem.get("graspable") != kind or key == CARTON:
            continue
        p = sem["phrase"]
        placement: dict = {"depth_m": [0.0, round(reach, 3)], "shuffle_others": True}
        if kind == "bimanual":
            placement["hands_clear_m"] = HANDS_CLEAR_M
        placement["objects"] = {CARTON: {**band, "front_clear": True}}
        out.append({
            "id": f"place_{key}",
            "goal": [f"in({key}, {CARTON})", f"released({key})", f"on({CARTON}, {surface})"],
            "prompts": [f"put the {p} into the cardboard box with {hands} and let go of it",
                        f"place the {p} in the open box on the platform and take your hands away"],
            "room": room, "placement": placement, **TIMING,
        })  # fmt: skip
    return out
```

`write_picked`：对 `PICKED[which]` 里的每个说明循环；`rows = place_rows(meta, kind, reach) if spec["goal"] == "place" else rows_for(meta, kind, reach, lift=lift, timed=True)`；族文件里 `**STOPS,` 后面加 `"compose": "program", "stop_no_progress": spec["stop_no_progress"],`；`keep` 用 `KEEP_PICKED`；place 族在 `"skills_note"` 后面加 `"knowledge_task": "place"`；place 族的 `about` 另写一句（目标是放入、松手、纸箱留在平台上，其余场景描述沿用）。`lift_nor_cal_box` 的检查只对 lift 族做。带纸箱的 place 场景没有纸箱时 `SystemExit`。返回 `{族名: 任务数}` 的合并。

两份计划照 `gso_single_grasp.md` / `gso_bimanual_lift.md` 的结构写（第 0 节目标，其余指向基础计划）：目标三条、最后 5 s 判定、进度阶段 none / picked / over_opening / in_container / goal、放入方式不限制（可以从箱沿上方松手）、纸箱 0.3 kg 不能被推下平台、每局记录的 `release_height_m`、失败类（Task 4）。先读两份现有计划的全文再写，节号和现有的一致（角色提示词引用节号）。

- [x] **Step 4: 跑测试，确认通过**

Run: `make test TESTS="tests/test_gso_place.py tests/test_gso_family.py tests/test_gso_one.py tests/test_gso_preview.py tests/test_rsi_knowledge.py"`
Expected: PASS（`test_regenerating_...` 在两个场景已建好的这台机器上要真的跑到，不是 skip）。

- [x] **Step 5: 提交**

```bash
git add scripts/rsi/gso_family.py scripts/rsi/plans/gso_single_place.md scripts/rsi/plans/gso_bimanual_place.md tests/test_gso_family.py tests/test_gso_place.py
git commit -F - <<'MSG'
gso families: a picked scene writes a list of families; the place rows and plans (user 2026-12-09, TODO 62.4)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 8: 建新场景，生成两个 place 族，起点检查

**Files:**
- Create（生成）: `outputs/scene_discovery/logistics_room_gso_single_place/`（运行时目录，不进 git）、`configs/scenes.yaml` 的一项、`scripts/rsi/families/gso_single_place.json` + `_tasks.jsonl`、`gso_bimanual_place.json` + `_tasks.jsonl`
- Modify（可能）: `assets/mujoco_scanned_objects/scene_picks.json`（删物体时）
- Test: `tests/test_gso_family.py`

- [x] **Step 1: 先看脚本会不会删东西**

```bash
grep -n "rmtree\|\.unlink\|rm -\|shutil.move\|os.remove" scripts/gso_preview.py scripts/prepare_logistics_scene.py scripts/gso_start_check.py scripts/rsi/gso_family.py
```

只允许删新场景自己的目录和 `outputs/gso_preview/` 里它自己的文件。有别的就停下看清楚。

- [x] **Step 2: 建新场景**

```bash
export LOCOMANI_WORKSPACE=$HOME/workspace; . scripts/paths.sh
PY=$VENV_SIM_PY
CUDA_VISIBLE_DEVICES=0 $PY scripts/gso_preview.py --picks single_place
```

Expected: 场景目录 `outputs/scene_discovery/logistics_room_gso_single_place/`，lint 0 错误，预览图 `outputs/gso_preview/logistics_room_gso_single_place.png`，族文件 `gso_single_place.json`。看一眼预览图。

- [x] **Step 3: 双手场景只重写族文件，不重建场景**

```bash
$PY scripts/rsi/gso_family.py outputs/scene_discovery/logistics_room_gso_bimanual
git status --short scripts/rsi/families/
```

Expected: 新增 `gso_bimanual_place.json` 和 `_tasks.jsonl`；`gso_bimanual_lift.*` 没有改动（`git status` 里不出现）。

- [x] **Step 4: 起点检查**

```bash
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_single_place.json --out outputs/gso_preview/starts_gso_single_place.json
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_bimanual_place.json --out outputs/gso_preview/starts_gso_bimanual_place.json
```

记下每个任务 20 个种子里抽到几个起点。

- [x] **Step 5: single-place 不够 6 个时删物体（设计 3.2）**

只要 `gso_single_place` 有任务少于 6 个：算出清单里占地最大的一件（`catalog.json` 里 `object_box` 的 `half_extent[0] * half_extent[1]` 最大），从 `scene_picks.json` 的 `single_place` 里删掉，删掉场景目录 `outputs/scene_discovery/logistics_room_gso_single_place` 重建（Step 2），再查（Step 4）。最少到 15 件；到 15 件还不满足就停下汇报。记下删了哪几件。双手场景不删。

- [x] **Step 6: 加测试，钉住建好的场景上的起点**

`tests/test_gso_family.py`（场景没建就 skip，和现有的写法一样）：

```python
def test_the_place_families_starts_keep_the_cartons_front_clear():
    """TODO 62: in every start a place family draws, the carton stands on its band, long side along the edge, and no
    other object's footprint is in the strip between it and that edge."""
    from locomani.primitives.navigator import build
    from locomani.tasks.scene import start as S
    from locomani.tasks.scene.world import BODY_RADIUS_M

    for name in ("gso_single_place", "gso_bimanual_place"):
        if not (ROOT / f"scripts/rsi/families/{name}.json").is_file():
            pytest.skip(f"no {name} family")
        raw = json.loads((ROOT / f"scripts/rsi/families/{name}.json").read_text())
        if not (ROOT / raw["scene"] / "scene_meta.json").is_file():
            pytest.skip(f"{raw['scene']} not built (docs/rsi_logistic_room_1030_single_bimanual.md section 3)")
        fam = F.load(name)
        meta = fam["meta"]
        occ, nav = build(meta, body_radius=BODY_RADIUS_M)
        got = 0
        for t in fam["tasks"][:4]:
            task = F.task(fam, t)
            assert list(task.objects) == [t.split("_", 1)[1], GF.CARTON]
            for i in range(10):
                try:
                    st = S.sample_start(meta, occ, nav, list(task.objects), np.random.default_rng(i), seed=i,
                                        spawn=fam["spawn"], placement=fam["rows"][t]["placement"])  # fmt: skip
                except RuntimeError:
                    continue
                got += 1
                surf = meta["surfaces"][meta["objects"][GF.CARTON]["surface"]]
                fps = {k: S.footprint(meta["objects"][k], p, q) for k, (p, q) in st.placements.items()}
                depth = min(S.edge_depths(surf, fps[GF.CARTON][0]).values())
                assert 0.18 - 1e-6 <= depth <= 0.31 + 1e-6
                for strip in S.front_strip(surf, fps[GF.CARTON]):
                    for k, fp in fps.items():
                        if k not in task.objects:
                            assert not S.overlap(strip, fp, 0.0), (name, t, i, k)
        assert got
```

Run: `make test TESTS="tests/test_gso_family.py tests/test_gso_place.py tests/test_gso_scene_pick.py"`
Expected: PASS，这个测试真的跑到。

- [x] **Step 7: Unreal 关卡**

按 runbook 第 8 节的命令给 `logistics_room_gso_single_place` 建关卡（先读第 8 节，命令里把场景名换成新场景）。Unreal 编辑器要 `-nocef`（本机）。建不成时记下错误，不挡后面的步骤，写进汇报。

- [x] **Step 8: 提交**

```bash
git add configs/scenes.yaml assets/mujoco_scanned_objects/scene_picks.json scripts/rsi/families/gso_single_place.json scripts/rsi/families/gso_single_place_tasks.jsonl scripts/rsi/families/gso_bimanual_place.json scripts/rsi/families/gso_bimanual_place_tasks.jsonl tests/test_gso_family.py
git status --short    # outputs/ 不进 git；别的会话的改动不在暂存区
git commit -F - <<'MSG'
gso families: gso_single_place and gso_bimanual_place generated from the built scenes (user 2026-12-09, TODO 62.3-62.5)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

---

### Task 9: 主库放入冒烟

**Files:** 不改代码。产物在 `outputs/gso_pack_check/<族>/`。

- [x] **Step 1: 看脚本会不会删东西**

```bash
grep -n "rmtree\|\.unlink\|rm -\|shutil.move\|os.remove" scripts/gso_pack_check.py
```

- [x] **Step 2: 每个 place 族跑几个任务**

```bash
export LOCOMANI_WORKSPACE=$HOME/workspace; . scripts/paths.sh; PY=$VENV_SIM_PY
for t in $(python3 -c "import json;print(' '.join(json.load(open('scripts/rsi/families/gso_single_place.json'))['tasks'][:5]))"); do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/gso_pack_check.py --family gso_single_place --task $t
done
for t in $(python3 -c "import json;print(' '.join(json.load(open('scripts/rsi/families/gso_bimanual_place.json'))['tasks'][:4]))"); do
  CUDA_VISIBLE_DEVICES=0 $PY scripts/gso_pack_check.py --family gso_bimanual_place --task $t
done
```

（先 `--help` 看参数；一个任务想多看几个起点就加它的 seed 参数。）

- [x] **Step 3: 汇总**

读 `outputs/gso_pack_check/gso_*_place/*.json`，每局列出：`ok`、`stage_name`、`failure_class`、`why`、`release_height_m`。回答三个问题：

1. 箱口够不够得到：有没有局到过 `over_opening` 或更高。
2. 主库的放入走到哪一级，败在哪一类。
3. `released` 和 `on(nor_cal_box, A)` 在真实的仿真状态上判得对不对（挑一局成功或接近成功的看 `why`）。

没有任何一局到 `over_opening`，就是“箱口够不到”的信号：停下汇报，不改摆法。

---

### Task 10: runbook、设计文档、TODO，然后停下汇报

**Files:**
- Modify: `docs/rsi_logistic_room_1030_single_bimanual.md`（第 2、3、4、6、8 节）
- Modify: `docs/handoff/multi-family-rsi-plan-20261209.md`（实施中查到的四处修正，见下）
- Modify: `TODO.md`（62.1–62.5 打勾，写结果；只暂存自己的那一段）

- [x] **Step 1: runbook**

第 2 节：挑选页有三个标签页，第三个是单手放入场景（15–20 件，带纸箱）。第 3 节：`gso_preview.py --picks` 的命令加 `single_place`，产物加新场景目录、预览图和两个 place 族。第 4 节：起点检查加两条 place 族的命令。第 6 节：冒烟加两条 place 族的命令和 Task 9 量到的结果。第 8 节：Unreal 关卡加新场景。只写命令和结果，不写设计理由。

Run: `python3 scripts/lint_repository.py --navigation-only --changed-docs`
Expected: `PASS: 0 issues`。

- [x] **Step 2: 设计文档的修正**（Task 2、3、4、7 查到的）

- 2.4：松手高度在 `episode.py` 里从每 0.1 s 的判定采样算，不在 `scene_round.py`。
- 2.3：place 目标的三个失败类，规则第 35 版。
- 3.3：`gso_bimanual_place` 的 `hands_clear_m` 写在共享一层（纸箱有自己的条件，所以只作用于 X）。
- 3.4：生成器补上 11-27 手工加进两个族文件的三项。

- [x] **Step 3: TODO 62.1–62.5，提交**

```bash
git add docs/rsi_logistic_room_1030_single_bimanual.md docs/handoff/multi-family-rsi-plan-20261209.md
# TODO.md 有别的会话的未提交改动：只把自己的那一段放进暂存区（HEAD 的内容加自己的改动，git update-index --cacheinfo）
git commit -F - <<'MSG'
docs: the place scene and families in the single / bimanual runbook; phase 1 results (user 2026-12-09, TODO 62.5)

Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>
MSG
```

- [x] **Step 4: 停下汇报**

报告：删了哪些物体、两个 place 族每个任务的起点数、主库放入冒烟每局走到哪一级、箱口够不够得到、Unreal 关卡建没建成、跑过的测试。然后等用户确认，再写第二期的计划。

---

## 第二期（用户确认之后另写计划）

2026-12-10 已写并做完：[第二期计划](2026-12-09-multi-family-rsi-phase2.md)，结果在设计文档第 13 节。下面是当时列的范围，第 5 条后来按设计 3.4 的更正没有做（`sandbox.py` 不改写说明和计划）。

`docs/superpowers/plans/2026-12-09-multi-family-rsi-phase2.md`，对应设计文档第 4–7 节和 TODO 62.6–62.9：

1. `alternate.py` 改成 N 族（`init` 的参数、沙盒名、轮转、停止、封存、`status`、`publish`、`--sync` 只支持两族、旧状态文件）。
2. `knowledge.py`：条目的 `task` 字段、`KNOWLEDGE.md` 分节、N 族的特征列标记、`STAGES` 加 carry / place / release 和 `FORMAT` 3；`port_pick` 的 N 族测试。
3. 两个报告页：N 族、逐件物体的 grasp 对 place 对比、知识流向表。
4. runbook 7.9 节“模式 6”、第 5 节测试清单；四族桩冒烟。
5. 从 `seeds/atomic` 起步时 `sandbox.py` 对族说明和计划的改写，确认对两个 place 族同样生效（设计 3.4）。
