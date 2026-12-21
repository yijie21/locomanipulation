"""The teacher view's target information: `region` (the judge's placement surface), `support` (what the object stood on
at the start) and `goal`, on a small scene: a table, a tilted cart board, and a box above the table with a loose mat and a
drawn-only slab between them, a roof over the cart, a crate whose origin is a bottom corner, a tray that stands on the
table with its origin in its bottom face, and a block that is a mesh. The collision geoms of table and roof are drawn
with alpha 0, like the real scenes' (mj_ray does not see those)."""

from types import SimpleNamespace

import numpy as np
import pytest

from locomani.locoman import judge
from locomani.locoman.teacher import facade

mujoco = pytest.importorskip("mujoco")

XML = """
<mujoco>
  <asset>
    <mesh name="block" vertex="0 0 0  0.4 0 0  0 0.2 0  0.4 0.2 0  0 0 0.1  0.4 0 0.1  0 0.2 0.1  0.4 0.2 0.1"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1"/>
    <body name="table" pos="1.25 0 0.4">
      <geom name="table_top" type="box" size="0.6 0.4 0.012" pos="0 0 0.412" rgba="0.5 0.5 0.5 0"/>
      <geom name="table_drawn" type="box" size="0.7 0.5 0.005" pos="0 0 0.455" contype="0" conaffinity="0"/>
    </body>
    <body name="cart" pos="0.24 -0.88 0.375" euler="0 3 0">
      <geom name="board" type="box" size="0.3 0.2 0.01"/>
    </body>
    <geom name="roof" type="box" size="0.1 0.1 0.01" pos="0.24 -0.88 1.2" rgba="0.5 0.5 0.5 0"/>
    <geom name="roof_drawn" type="box" size="0.1 0.1 0.01" pos="0.24 -0.88 0.9" contype="0" conaffinity="0"/>
    <body name="box" pos="0.8 -0.1 1.0">
      <freejoint/>
      <geom name="box_geom" type="box" size="0.22 0.163 0.123"/>
      <body name="box_part"/>
    </body>
    <body name="crate" pos="-1 1 0.3">
      <freejoint/>
      <geom name="crate_geom" type="box" size="0.1 0.2 0.05" pos="0.1 0.2 0.05"/>
    </body>
    <body name="mat" pos="0.8 -0.1 0.9">
      <freejoint/>
      <geom name="mat_geom" type="box" size="0.1 0.1 0.002"/>
    </body>
    <body name="tray" pos="1.5 0.2 0.824">
      <freejoint/>
      <geom name="tray_geom" type="box" size="0.05 0.05 0.01" pos="0 0 0.01"/>
    </body>
    <body name="block" pos="-2 0 0.5">
      <freejoint/>
      <geom name="block_geom" type="mesh" mesh="block"/>
    </body>
    <body name="ball" pos="-1 -1 0.5">
      <freejoint/>
      <geom name="ball_geom" type="sphere" size="0.05"/>
    </body>
  </worldbody>
  <compiler angle="degree"/>
</mujoco>
"""
SQUARE = (np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]), np.ones(4))


class Region:
    """The official Region's fields on one box geom: world axes at the start, attached to the geom's body."""

    floor = False

    def __init__(self, model, data, geom: str, top=None):
        g = model.geom(geom).id
        self.body = int(model.geom_bodyid[g])
        self.rotation = data.xmat[self.body].reshape(3, 3).T.copy()
        self.origin = data.xpos[self.body].copy()
        signs = 2.0 * np.array(list(np.ndindex(2, 2, 2))) - 1.0
        pts = data.geom_xpos[g] + (signs * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T - self.origin
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        self.height = float(pts[:, 2].max())
        self.normals, self.offsets = SQUARE[0], np.array([hi[0], -lo[0], hi[1], -lo[1]])
        self.center, self.top = (lo + hi) / 2, top

    def frame(self, data):
        return data.xpos[self.body], data.xmat[self.body].reshape(3, 3) @ self.rotation

    def local(self, data, shape):
        origin, rotation = self.frame(data)
        return (shape.world(data) - origin) @ rotation


class Shape:
    """The official Shape's fields on a body with one box geom: the body and its corners in the world."""

    def __init__(self, model, body: int):
        self.body = body
        g = next(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == body)
        signs = 2.0 * np.array(list(np.ndindex(2, 2, 2))) - 1.0
        self.points = model.geom_pos[g] + signs * model.geom_size[g]

    def world(self, data):
        return self.points @ data.xmat[self.body].reshape(3, 3).T + data.xpos[self.body]


class Env:
    split, task_id = "train", "Bimanual-Coordination/task1"

    def __init__(self, primary="box", free=None):
        self.mjModel = mujoco.MjModel.from_xml_string(XML)
        self.mjData = mujoco.MjData(self.mjModel)
        mujoco.mj_forward(self.mjModel, self.mjData)
        self.primary = primary  # `free`: the body that carries the primary's free joint, when it is not the primary
        self.adr = int(self.mjModel.jnt_qposadr[self.mjModel.body(free or primary).jntadr[0]])
        self.start = self.mjData.qpos[self.adr : self.adr + 3].copy()
        self.preds: list = []

    def _bid(self, name):
        return self.mjModel.body(name).id

    def truth(self):
        q = self.mjData.qpos[self.adr : self.adr + 7]
        obj = dict(kind="body", names=[self.primary], value=q[:3].copy(), pos=q[:3].copy(), quat=q[3:7].copy())
        return {"primary_object": dict(obj, init_value=self.start.copy()), "task": {}}

    def placement(self, body: str, geom: str = "board", **kw):
        ctx = SimpleNamespace(model=self.mjModel)
        region = Region(self.mjModel, self.mjData, geom, **kw)
        return SimpleNamespace(region=region, ctx=ctx, object=Shape(self.mjModel, self._bid(body)), release=True)

    def view(self):
        return facade.TruthView(self, lambda: SimpleNamespace(placements=lambda env: list(self.preds)))


def area(corners) -> float:
    x, y = np.asarray(corners)[:, 0], np.asarray(corners)[:, 1]
    return float(0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1)))  # positive: counter-clockwise


def test_polygon_of_half_planes():
    square = judge._polygon(*SQUARE, center=(0.0, 0.0))
    assert len(square) == 4 and area(square) == pytest.approx(4.0)
    assert {tuple(np.round(p, 6)) for p in square} == {(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)}
    cut = judge._polygon(np.vstack([SQUARE[0], [[1.0, 1.0]]]), np.r_[SQUARE[1], 1.0], center=(0.0, 0.0))
    assert len(cut) == 5 and area(cut) == pytest.approx(3.5)  # the corner beyond x + y = 1 is cut off
    open_side = judge._polygon(np.array([[1.0, 0.0]]), np.array([0.5]), center=(0.0, 0.0), reach=2.0)
    assert area(open_side) == pytest.approx(2.5 * 4.0)  # one half-plane: the rest is the square of half side `reach`
    assert len(judge._polygon(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([-1.0, -1.0]), center=(0.0, 0.0))) == 0


def test_region_surface_is_the_boards_top_and_moves_with_its_body():
    env = Env()
    d = env.mjData
    pred = env.placement("box", top=0.5)
    s = judge.region_surface(d, pred)
    tilt = np.radians(3.0)
    high = 0.375 + 0.3 * np.sin(tilt) + 0.01 * np.cos(tilt)  # the board's highest point: a region's height is that
    assert s["name"] == "cart" and s["release"] is True
    np.testing.assert_allclose(s["center"], [0.24, -0.88, high], atol=1e-6)
    np.testing.assert_allclose(s["up"], [0.0, 0.0, 1.0], atol=1e-9)
    assert s["corners"].shape == (4, 3) and area(s["corners"]) > 0
    np.testing.assert_allclose(s["corners"][:, 2], high, atol=1e-6)
    half_x = 0.3 * np.cos(tilt) + 0.01 * np.sin(tilt)
    np.testing.assert_allclose(np.ptp(s["corners"][:, :2], axis=0), [2 * half_x, 0.4], atol=1e-6)
    assert s["ceiling"] == pytest.approx(0.5 - (high - 0.375))

    d.xpos[pred.region.body] += [0.1, 0.2, 0.0]  # the cart rolled away: the surface is where the cart is now
    np.testing.assert_allclose(judge.region_surface(d, pred)["center"], [0.34, -0.68, high], atol=1e-6)

    floor = env.placement("box")
    floor.region.floor, floor.release = True, False
    s = judge.region_surface(d, floor)
    assert s["center"] is None and s["corners"] is None and s["ceiling"] is None and s["release"] is False


def test_the_views_region_is_the_primary_objects_placement():
    env = Env()
    view = env.view()
    assert view.region() is None  # a task that places nothing
    env.preds = [env.placement("ball", "table_top"), env.placement("box")]
    assert view.region()["name"] == "cart"
    env.preds = [env.placement("ball", "table_top")]
    assert view.region()["name"] == "table"  # no placement of the primary object: the task's first one

    part = Env("box_part", free="box")  # the judge names the body with the joint, the task a body welded to it
    part.preds = [part.placement("ball", "table_top"), part.placement("box")]
    assert part.view().region()["name"] == "cart"


def test_the_views_ceiling_is_the_judges_or_the_first_solid_geom_above():
    env = Env()
    view = env.view()
    env.preds = [env.placement("box")]
    s = view.region()
    assert s["ceiling"] == pytest.approx(1.19 - s["center"][2], abs=2e-3)  # the roof, not the drawn slab below it
    env.preds = [env.placement("box", top=0.5)]
    assert view.region()["ceiling"] == pytest.approx(0.5 - (s["center"][2] - 0.375))  # the judge's own limit
    env.preds = [env.placement("box", "table_top")]
    assert view.region()["ceiling"] is None  # open: the slab above the table is only drawn


def test_support_is_the_fixed_solid_surface_below_the_start():
    env = Env()
    view = env.view()
    s = view.support()
    assert s["name"] == "table" and s["top"] == pytest.approx(0.824, abs=1e-4)  # not the mat, not the drawn slab
    assert s["corners"].shape == (4, 3) and area(s["corners"]) == pytest.approx(1.2 * 0.8, abs=1e-6)
    np.testing.assert_allclose(s["corners"][:, :2].min(0), [0.65, -0.4], atol=1e-6)
    np.testing.assert_allclose(s["corners"][:, :2].max(0), [1.85, 0.4], atol=1e-6)
    np.testing.assert_allclose(s["corners"][:, 2], 0.824, atol=1e-4)

    env.mjData.qpos[env.adr : env.adr + 3] = [0.2, -0.9, 0.6]  # carried away: still what it stood on at the start
    mujoco.mj_forward(env.mjModel, env.mjData)
    assert view.support()["name"] == "table"

    tray = Env("tray").view().support()  # its origin lies in the table's top face
    assert tray["name"] == "table" and tray["top"] == pytest.approx(0.824, abs=1e-4)

    ball = Env("ball").view().support()  # over the bare floor: a plane has no outline
    assert ball["name"] == "floor" and ball["top"] == pytest.approx(0.0, abs=1e-4) and ball["corners"] is None


def test_goal_is_where_the_objects_origin_rests_in_the_middle_of_the_region():
    env = Env()
    view = env.view()
    np.testing.assert_allclose(view.goal(), [0.8, -0.1, 1.0])  # no region, no goal in the task: where the object is
    env.preds = [env.placement("box")]
    top = judge.region_surface(env.mjData, env.preds[0])["center"]
    np.testing.assert_allclose(view.goal(), top + [0.0, 0.0, 0.123], atol=1e-9)
    env.mjData.qpos[env.adr + 3 : env.adr + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]  # on its side: y is up
    mujoco.mj_forward(env.mjModel, env.mjData)
    np.testing.assert_allclose(view.goal(), top + [0.0, 0.0, 0.163], atol=1e-9)

    crate = Env("crate")  # its origin is a bottom corner: the goal is the origin's place, not the middle's
    crate.preds = [crate.placement("crate")]
    np.testing.assert_allclose(crate.view().goal(), top + [-0.1, -0.2, 0.0], atol=1e-9)
    np.testing.assert_allclose(
        judge.resting_shift(crate.mjData, crate.preds[0]), top + [-0.1, -0.2, 0.0] - [-1, 1, 0.3]
    )

    floor = crate.placement("crate")
    floor.region.floor = True
    assert judge.resting_shift(crate.mjData, floor) is None


def test_half_extent_and_center_are_the_geoms_own_box_also_for_a_mesh():
    np.testing.assert_allclose(Env().view().target()["half_extent"], [0.22, 0.163, 0.123], atol=1e-9)
    crate = Env("crate").view().target()  # its origin is a bottom corner: `center` is the middle of the box
    np.testing.assert_allclose(crate["half_extent"], [0.1, 0.2, 0.05], atol=1e-9)
    np.testing.assert_allclose(crate["center"], crate["pos"] + [0.1, 0.2, 0.05], atol=1e-9)
    block = Env("block").view()  # a mesh 0.4 x 0.2 x 0.1: not the radius of its bounding sphere (0.23) on every axis
    np.testing.assert_allclose(block.target()["half_extent"], [0.2, 0.1, 0.05], atol=1e-6)
    np.testing.assert_allclose(block.target()["center"], [-1.8, 0.1, 0.55], atol=1e-6)
    side = Env()  # turned on its side: the middle is where the body is, the half extents stay the body's own
    side.mjData.qpos[side.adr + 3 : side.adr + 7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
    mujoco.mj_forward(side.mjModel, side.mjData)
    np.testing.assert_allclose(side.view().target()["center"], [0.8, -0.1, 1.0], atol=1e-9)


def test_hull_is_counter_clockwise_and_drops_inner_points():
    pts = [(0, 0), (2, 0), (2, 1), (0, 1), (1, 0.5), (1, 0), (2, 1)]
    hull = facade._hull(pts)
    assert len(hull) == 4 and area(hull) == pytest.approx(2.0)
    assert len(facade._hull([(0, 0), (1, 1)])) == 2
