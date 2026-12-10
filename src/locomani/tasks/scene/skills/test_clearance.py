"""The gripper's clearance to the scene's static objects along the motor trace (clearance.sweep): the least distance
and the box it is to; a scene with no static object beside its furniture (the hand-picked logistics scenes: every
object is free, the platform is the surface's furniture) has nothing to measure to and gives None, as an empty stretch
does. Run with `make test TESTS="src/locomani/tasks/scene/skills/test_clearance.py"`."""

import unittest
from types import SimpleNamespace

import numpy as np

from locomani.tasks.scene.skills import clearance

QUAT = [1.0, 0.0, 0.0, 0.0]


def motor(wrist):
    """A motor with one trace row: the robot at the origin facing +x, the right wrist at `wrist`."""
    row = dict(t=1.0, robot=np.array([0.0, 0.0, 0.8, *QUAT]), wrists=np.array([[0.0, 0.3, 1.0], wrist]))
    return SimpleNamespace(trace=[row], yaw=lambda: 0.0, jaw_centre=lambda side: (np.zeros(3), np.eye(3)))


def meta(static: bool) -> dict:
    """A platform (the surface's furniture) with a free mug on it and, with `static`, a wall box 0.5 m ahead."""
    objects = {
        "platform": dict(init_pos=[0, 0, 0.2], init_quat=QUAT, box=dict(half_extent=[0.6, 0.45, 0.2])),
        "mug": dict(free=True, init_pos=[0, 0, 0.45], init_quat=QUAT, box=dict(half_extent=[0.04, 0.04, 0.05])),
    }
    if static:
        objects["wall_box"] = dict(init_pos=[1.0, 0, 1.0], init_quat=QUAT, box=dict(half_extent=[0.1, 0.1, 0.1]))
    return dict(objects=objects, surfaces={"A": dict(of_object="platform")})


class Sweep(unittest.TestCase):
    def test_the_least_distance_is_to_the_static_box_and_names_it(self):
        out = clearance.sweep(SimpleNamespace(meta=meta(True)), motor([0.4, 0.0, 1.0]), "right", 0)
        self.assertEqual(out["near"], "wall_box")
        self.assertEqual(out["t"], 1.0)
        self.assertGreater(out["cm"], 0.0)
        self.assertLess(out["cm"], 50.0)  # the fingertips reach ahead of the wrist, towards the box's near face

    def test_a_scene_with_no_static_object_beside_its_furniture_gives_none(self):
        world = SimpleNamespace(meta=meta(False))
        self.assertEqual(clearance.static_boxes(world.meta)[0], [])
        self.assertIsNone(clearance.sweep(world, motor([0.4, 0.0, 1.0]), "right", 0))

    def test_an_empty_stretch_of_the_trace_gives_none(self):
        self.assertIsNone(clearance.sweep(SimpleNamespace(meta=meta(True)), motor([0.4, 0.0, 1.0]), "right", 1))


if __name__ == "__main__":
    unittest.main()
