"""Unit tests for arc-length parameterization and the velocity profile."""

import math

import numpy as np
import pytest

from swerve_traj.geometry import Vector2d
from swerve_traj.profiler import (
    KinematicLimits,
    arc_length_table,
    generate_velocity_profile,
    integrate_time,
)
from swerve_traj.spline import HermiteSplinePath


def _straight_path():
    return HermiteSplinePath(
        [Vector2d(0, 0), Vector2d(10, 0)],
        Vector2d(0, 0),
        Vector2d(0, 0),
        tangent_mode="catmull_rom",
    )


def test_arc_length_table_is_monotonic_and_consistent():
    table = arc_length_table(_straight_path())
    assert table.s_values[0] == 0.0
    assert np.all(np.diff(table.s_values) >= 0)
    assert table.total_length == pytest.approx(10.0, abs=1e-6)
    # s <-> param round trip
    s_mid = table.total_length * 0.4
    param = table.s_to_param(s_mid)
    assert table.param_to_s(param) == pytest.approx(s_mid, abs=1e-6)


def test_profile_respects_limits_and_boundaries():
    path = _straight_path()
    table = arc_length_table(path)
    limits = KinematicLimits(max_vel=4.0, max_accel=3.0, max_centripetal_accel=5.0)
    v = generate_velocity_profile(path, table, limits, v_start=0.0, v_end=0.0)
    assert v[0] == 0.0
    assert v[-1] == 0.0
    assert v.max() <= limits.max_vel + 1e-9
    # straight line with room to cruise: peak hits max_vel
    assert v.max() == pytest.approx(limits.max_vel, abs=1e-6)
    # acceleration limit never exceeded
    t = integrate_time(table, v)
    a = np.abs(np.diff(v) / np.diff(t))
    assert a.max() <= limits.max_accel + 1e-6


def test_profile_velocity_never_exceeds_max_vel_with_feasible_start():
    path = _straight_path()
    table = arc_length_table(path)
    limits = KinematicLimits(max_vel=4.0, max_accel=3.0, max_centripetal_accel=5.0)
    v = generate_velocity_profile(path, table, limits, v_start=1.5, v_end=1.5)
    assert v[0] == 1.5
    assert v[-1] == 1.5
    assert v.max() <= limits.max_vel + 1e-9
    assert v.min() >= 0.0


def test_profile_slows_for_tight_curve():
    # A hairpin: go right, then double back left through a tight turn.
    waypoints = [Vector2d(0, 0), Vector2d(1.5, 0.5), Vector2d(0, 1.0)]
    path = HermiteSplinePath(
        waypoints, Vector2d(2, 0), Vector2d(-2, 0), tangent_mode="c2"
    )
    table = arc_length_table(path, samples_per_segment=80)
    limits = KinematicLimits(max_vel=4.0, max_accel=3.0, max_centripetal_accel=1.5)
    v = generate_velocity_profile(path, table, limits, v_start=1.0, v_end=1.0)
    # curvature cap must bite: peak speed well below the straight-line max
    assert v.max() < limits.max_vel * 0.7


def test_integrate_time_monotonic():
    table = arc_length_table(_straight_path())
    limits = KinematicLimits(max_vel=4.0, max_accel=3.0, max_centripetal_accel=5.0)
    v = generate_velocity_profile(_straight_path(), table, limits, 0.0, 0.0)
    t = integrate_time(table, v)
    assert t[0] == 0.0
    assert np.all(np.diff(t) > 0)
    assert t[-1] > 0.0
