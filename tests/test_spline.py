"""Unit tests for the Hermite/Bezier spline math and corner correction."""

import math

import pytest

from swerve_traj.geometry import CircleObstacle, Vector2d
from swerve_traj.spline import (
    CubicHermiteSpline1Segment,
    HeadingSpline,
    HermiteSplinePath,
    correct_spline_collisions,
    cubic_bezier_eval,
    hermite_to_bezier_control_points,
)


def test_hermite_endpoint_interpolation_and_tangents():
    p0, p1 = Vector2d(0, 0), Vector2d(2, 3)
    m0, m1 = Vector2d(1, 0), Vector2d(0, -1)
    seg = CubicHermiteSpline1Segment(p0, m0, p1, m1)
    assert seg.eval(0.0) == p0
    assert seg.eval(1.0) == p1
    assert seg.eval_derivative(0.0) == m0
    assert seg.eval_derivative(1.0) == m1


def test_bezier_conversion_matches_hermite():
    p0, p1 = Vector2d(0, 0), Vector2d(2, 3)
    m0, m1 = Vector2d(1, 0), Vector2d(0, -1)
    seg = CubicHermiteSpline1Segment(p0, m0, p1, m1)
    b0, b1, b2, b3 = hermite_to_bezier_control_points(p0, m0, p1, m1)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        h = seg.eval(t)
        b = cubic_bezier_eval(b0, b1, b2, b3, t)
        assert abs(h.x - b.x) < 1e-9
        assert abs(h.y - b.y) < 1e-9


def _path(*pts):
    return HermiteSplinePath(
        [Vector2d(x, y) for x, y in pts],
        Vector2d(1, 0),
        Vector2d(0, 1),
        tangent_mode="c2",
    )


def test_path_interpolates_waypoints():
    path = _path((0, 0), (1, 2), (3, 1), (4.5, 3), (6, 2))
    n = path.total_segments()
    assert path.eval(0.0) == path.waypoints[0]
    for k in range(1, n + 1):
        assert path.eval(float(k)).distance_to(path.waypoints[k]) < 1e-9
    assert path.eval(float(n)) == path.waypoints[-1]


def test_c2_second_derivative_continuity():
    path = _path((0, 0), (1, 2), (3, 1), (4.5, 3), (6, 2))
    for k in range(1, path.total_segments()):
        left = path.eval_second_derivative(k - 1e-9)
        right = path.eval_second_derivative(k + 1e-9)
        assert abs(left.x - right.x) < 1e-6
        assert abs(left.y - right.y) < 1e-6


def test_catmull_rom_tangent_formula():
    waypoints = [Vector2d(0, 0), Vector2d(1, 0), Vector2d(2, 2), Vector2d(4, 3)]
    path = HermiteSplinePath(waypoints, Vector2d(5, 0), Vector2d(0, 5))
    # m_1 = (P2 - P0)/2 = (1, 1); m_2 = (P3 - P1)/2 = (1.5, 1.5)
    assert path.segments[0].m1.x == pytest.approx(1.0)
    assert path.segments[0].m1.y == pytest.approx(1.0)
    assert path.segments[1].m1.x == pytest.approx(1.5)
    assert path.segments[1].m1.y == pytest.approx(1.5)


def test_c2_straight_line_has_constant_tangent():
    waypoints = [Vector2d(0, 0), Vector2d(1, 0), Vector2d(2, 0), Vector2d(3, 0)]
    path = HermiteSplinePath(waypoints, Vector2d(1, 0), Vector2d(1, 0), tangent_mode="c2")
    for seg in path.segments:
        assert seg.m0.y == pytest.approx(0.0, abs=1e-9)
        assert seg.m0.x == pytest.approx(1.0, abs=1e-9)
        assert seg.m1.x == pytest.approx(1.0, abs=1e-9)


def test_heading_spline_unwraps_and_interpolates():
    # 0 -> pi: jump of exactly pi is kept, spline interpolates monotonically
    hs = HeadingSpline([0.0, math.pi], 0.0, 0.0)
    assert hs.eval(0.5) == pytest.approx(math.pi / 2)
    # a > pi jump (1.5pi) unwraps to the short way around (backwards)
    hs1 = HeadingSpline([0.0, 1.5 * math.pi], 0.0, 0.0)
    assert hs1.eval(0.5) == pytest.approx(-math.pi / 4)
    # full spin as a 3-knot ramp (0 -> pi -> 2pi) survives unwrapping
    hs2 = HeadingSpline([0.0, math.pi, 2.0 * math.pi], 0.0, 0.0)
    assert hs2.eval(1.0) == pytest.approx(math.pi)
    assert hs2.eval(2.0) == pytest.approx(2.0 * math.pi)


def test_correct_spline_collisions_clears_obstacle():
    waypoints = [Vector2d(0, 0), Vector2d(4, 0.5), Vector2d(8, 0)]
    path = HermiteSplinePath(waypoints, Vector2d(2, 0), Vector2d(2, 0), tangent_mode="c2")
    obs = [CircleObstacle(Vector2d(4, 0.5), 0.6)]  # sits right on the middle waypoint
    corrected = correct_spline_collisions(path, obs)
    # dense sampling: nothing may be inside the obstacle
    n_seg = corrected.total_segments()
    for k in range(200 * n_seg + 1):
        p = corrected.eval(k / 200.0)
        assert not obs[0].contains(p)
