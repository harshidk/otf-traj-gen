"""Unit tests for the field grid, A* planner, and path simplification."""

import numpy as np
import pytest

from swerve_traj.geometry import CircleObstacle, Vector2d
from swerve_traj.planner import AStarPlanner, Field, NoPathError


def _sample_polyline(pts, step=0.05):
    out = []
    for a, b in zip(pts, pts[1:]):
        d = a.distance_to(b)
        n = max(2, int(np.ceil(d / step)))
        for k in range(n):
            out.append(a + (b - a) * (k / n))
    out.append(pts[-1])
    return out


def _assert_clear_of_inflated(pts, planner):
    inflated = planner.inflated_obstacles()
    for p in pts:
        assert not any(o.contains(p) for o in inflated), f"point {p} inside an obstacle"


def test_astar_finds_obstacle_free_path():
    field = Field(10, 10, 0.25)
    obstacles = [CircleObstacle(Vector2d(5, 5), 1.0)]
    planner = AStarPlanner(field, obstacles, robot_radius=0.3, margin=0.15)
    path = planner.plan(Vector2d(0.5, 0.5), Vector2d(9.5, 9.5))
    assert path[0] == Vector2d(0.5, 0.5)
    assert path[-1] == Vector2d(9.5, 9.5)
    _assert_clear_of_inflated(_sample_polyline(path), planner)


def test_simplify_keeps_clearance_and_shortens():
    field = Field(10, 10, 0.25)
    obstacles = [CircleObstacle(Vector2d(5, 5), 1.0)]
    planner = AStarPlanner(field, obstacles, robot_radius=0.3, margin=0.15)
    raw = planner.plan(Vector2d(0.5, 0.5), Vector2d(9.5, 9.5))
    simplified = planner.simplify(raw)
    assert len(simplified) <= len(raw)
    assert simplified[0] == raw[0]
    assert simplified[-1] == raw[-1]
    _assert_clear_of_inflated(_sample_polyline(simplified), planner)


def test_plan_start_equals_goal():
    field = Field(5, 5, 0.25)
    planner = AStarPlanner(field, [], robot_radius=0.3)
    path = planner.plan(Vector2d(2.5, 2.5), Vector2d(2.5, 2.5))
    assert len(path) == 1


def test_plan_fully_blocked_raises():
    field = Field(5, 5, 0.25)
    planner = AStarPlanner(
        field, [CircleObstacle(Vector2d(2.5, 2.5), 10.0)], robot_radius=0.3
    )
    with pytest.raises(NoPathError):
        planner.plan(Vector2d(0.5, 0.5), Vector2d(4.5, 4.5))


def test_plan_outside_field_raises():
    field = Field(5, 5, 0.25)
    planner = AStarPlanner(field, [], robot_radius=0.3)
    with pytest.raises(NoPathError):
        planner.plan(Vector2d(-1.0, 2.5), Vector2d(4.5, 4.5))


def test_set_obstacles_rerasterizes():
    field = Field(5, 5, 0.25)
    planner = AStarPlanner(field, [], robot_radius=0.3)
    assert not field.grid.any()
    planner.set_obstacles([CircleObstacle(Vector2d(2.5, 2.5), 1.0)])
    assert field.grid.any()
    path = planner.plan(Vector2d(0.5, 0.5), Vector2d(4.5, 4.5))
    _assert_clear_of_inflated(_sample_polyline(path), planner)
