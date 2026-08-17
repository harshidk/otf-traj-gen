"""Unit tests for the D* Lite incremental planner: correctness parity with A*,
cheaper incremental replanning, obstacle removal recovery, and degenerate
cases."""

import math

import numpy as np
import pytest

from swerve_traj.geometry import CircleObstacle, Vector2d
from swerve_traj.planner import AStarPlanner, DStarLitePlanner, Field, NoPathError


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


def _path_cost(pts, field):
    """Cost of the path in the cell graph (world points mapped back to cells).
    Comparing raw world lengths is apples-to-oranges because different optimal
    cell sequences drop different endpoint cells."""
    cells = [field.world_to_cell(p) for p in pts]
    return sum(
        math.hypot(u[0] - v[0], u[1] - v[1]) * field.cell_size_m
        for u, v in zip(cells, cells[1:])
    )


_START, _GOAL = Vector2d(0.5, 0.5), Vector2d(9.5, 9.5)
_OBSTACLE = CircleObstacle(Vector2d(5, 5), 1.0)


def test_dstar_initial_plan_is_obstacle_free():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [_OBSTACLE], 0.3, 0.15)
    path = planner.plan(_START, _GOAL)
    assert path[0] == _START
    assert path[-1] == _GOAL
    _assert_clear_of_inflated(_sample_polyline(path), planner)


def test_dstar_replan_avoids_new_obstacle():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [], 0.3, 0.15)
    planner.plan(_START, _GOAL)  # straight diagonal
    planner.set_obstacles([_OBSTACLE])  # new obstacle right on the path
    path = planner.plan(_START, _GOAL)
    _assert_clear_of_inflated(_sample_polyline(path), planner)
    assert len(path) > 2  # must detour now


def test_dstar_replan_cost_matches_astar():
    def plan_with(cls):
        f = Field(10, 10, 0.25)
        p = cls(f, [_OBSTACLE], 0.3, 0.15)
        return p.plan(_START, _GOAL), p

    dstar_path, dstar = plan_with(DStarLitePlanner)
    astar_path, astar = plan_with(AStarPlanner)
    assert _path_cost(dstar_path, dstar.field) == pytest.approx(
        _path_cost(astar_path, astar.field), abs=1e-6
    )


def test_dstar_incremental_replan_is_cheaper_than_astar():
    # Local change scenario: a base obstacle already forces a long detour, and
    # a small bump injected right on the current path only invalidates a small
    # region — exactly where incremental replanning pays off. (Injecting a big
    # obstacle mid-diagonal forces a wholesale detour where D* Lite has no
    # advantage over A*.)
    base = [CircleObstacle(Vector2d(5, 5), 1.0)]
    bump = CircleObstacle(Vector2d(3.5, 3.5), 0.5)

    dstar = DStarLitePlanner(Field(10, 10, 0.25), list(base), 0.3, 0.15)
    dstar.plan(_START, _GOAL)
    dstar.set_obstacles(base + [bump])
    path = dstar.plan(_START, _GOAL)
    _assert_clear_of_inflated(_sample_polyline(path), dstar)
    dstar_expansions = dstar.last_expansions

    astar = AStarPlanner(Field(10, 10, 0.25), base + [bump], 0.3, 0.15)
    astar_path = astar.plan(_START, _GOAL)
    astar_expansions = astar.last_expansions

    # incremental replan re-expands only the invalidated region: well under
    # half of a full A* re-plan, and the result is still optimal
    assert dstar_expansions < astar_expansions / 2
    assert _path_cost(path, dstar.field) == pytest.approx(
        _path_cost(astar_path, astar.field), abs=1e-6
    )


def test_dstar_obstacle_removal_recovers_short_path():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [_OBSTACLE], 0.3, 0.15)
    detour = planner.plan(_START, _GOAL)
    planner.set_obstacles([])  # obstacle disappears
    straight = planner.plan(_START, _GOAL)
    # recovered path matches a fresh A* plan on the empty field, and is
    # shorter than the old detour
    astar = AStarPlanner(Field(10, 10, 0.25), [], 0.3, 0.15)
    astar_path = astar.plan(_START, _GOAL)
    assert _path_cost(straight, planner.field) == pytest.approx(
        _path_cost(astar_path, astar.field), abs=1e-6
    )
    assert _path_cost(straight, planner.field) < _path_cost(detour, planner.field)


def test_dstar_multiple_obstacle_changes():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [], 0.3, 0.15)
    planner.plan(_START, _GOAL)
    obstacles = [_OBSTACLE]
    planner.set_obstacles(list(obstacles))
    path2 = planner.plan(_START, _GOAL)
    _assert_clear_of_inflated(_sample_polyline(path2), planner)
    obstacles.append(CircleObstacle(Vector2d(3, 7), 0.8))
    planner.set_obstacles(list(obstacles))
    path3 = planner.plan(_START, _GOAL)
    _assert_clear_of_inflated(_sample_polyline(path3), planner)


def test_dstar_termination_is_consistent():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [_OBSTACLE], 0.3, 0.15)
    planner.plan(_START, _GOAL)
    start_cell = (2, 2)
    goal_cell = (38, 38)
    assert planner._g[start_cell] == planner._rhs[start_cell]
    assert planner._g[goal_cell] == 0.0
    assert planner._rhs[goal_cell] == 0.0


def test_dstar_goal_change_reinitializes():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [_OBSTACLE], 0.3, 0.15)
    planner.plan(_START, _GOAL)
    new_goal = Vector2d(9.5, 0.5)
    path = planner.plan(_START, new_goal)
    assert path[0] == _START
    assert path[-1] == new_goal
    _assert_clear_of_inflated(_sample_polyline(path), planner)


def test_dstar_start_equals_goal():
    field = Field(5, 5, 0.25)
    planner = DStarLitePlanner(field, [], 0.3)
    path = planner.plan(Vector2d(2.5, 2.5), Vector2d(2.5, 2.5))
    assert len(path) == 1


def test_dstar_fully_blocked_raises():
    field = Field(5, 5, 0.25)
    planner = DStarLitePlanner(
        field, [CircleObstacle(Vector2d(2.5, 2.5), 10.0)], 0.3
    )
    with pytest.raises(NoPathError):
        planner.plan(Vector2d(0.5, 0.5), Vector2d(4.5, 4.5))


def test_dstar_outside_field_raises():
    field = Field(5, 5, 0.25)
    planner = DStarLitePlanner(field, [], 0.3)
    with pytest.raises(NoPathError):
        planner.plan(Vector2d(-1.0, 2.5), Vector2d(4.5, 4.5))


def test_dstar_blocked_after_replan_raises():
    field = Field(10, 10, 0.25)
    planner = DStarLitePlanner(field, [], 0.3, 0.15)
    planner.plan(_START, _GOAL)
    # wall across the whole field: goal becomes unreachable after a replan
    planner.set_obstacles([CircleObstacle(Vector2d(5, 5), 10.0)])
    with pytest.raises(NoPathError):
        planner.plan(_START, _GOAL)
