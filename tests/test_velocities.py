"""Tests for trajectories with nonzero start and end velocity vectors: the
path must leave tangent to the start velocity, arrive tangent to the end
velocity, and the speed profile must respect the boundary speeds (no braking
to zero at either end)."""

import math

import pytest

from swerve_traj.geometry import CircleObstacle, Pose2d, RobotState, Vector2d
from swerve_traj.generator import TrajectoryGenerator
from swerve_traj.planner import Field
from swerve_traj.profiler import KinematicLimits

FIELD = Field(16.0, 8.0, 0.25)
LIMITS = KinematicLimits(max_vel=4.0, max_accel=2.5, max_centripetal_accel=2.0)
OBSTACLES = [
    CircleObstacle(Vector2d(4.5, 2.0), 0.8),
    CircleObstacle(Vector2d(8.0, 6.0), 1.0),
    CircleObstacle(Vector2d(11.5, 2.5), 0.7),
    CircleObstacle(Vector2d(13.0, 5.0), 0.7),
]
START = RobotState(Pose2d(2.0, 4.0, 0.0), vx=1.5, vy=1.2, omega=0.0)
GOAL = Pose2d(14.0, 3.0, math.pi / 2)
GOAL_VEL = Vector2d(0.8, 1.3)


def _make_trajectory(planner: str = "astar"):
    gen = TrajectoryGenerator(FIELD, LIMITS, 0.45, 0.15, planner=planner)
    gen.set_obstacles(OBSTACLES)
    return gen.generate(START, GOAL, GOAL_VEL, 0.0, heading_mode="ramp")


@pytest.mark.parametrize("planner", ["astar", "dstar"])
def test_trajectory_respects_nonzero_boundary_velocities(planner):
    traj = _make_trajectory(planner)

    s0 = traj.sample(0.0)
    assert s0.pose.x == pytest.approx(2.0, abs=1e-9)
    assert s0.pose.y == pytest.approx(4.0, abs=1e-9)
    assert s0.pose.heading == pytest.approx(0.0, abs=1e-9)
    assert s0.vx == pytest.approx(1.5, abs=1e-6)
    assert s0.vy == pytest.approx(1.2, abs=1e-6)

    sT = traj.sample(traj.total_time())
    assert sT.pose.x == pytest.approx(14.0, abs=1e-6)
    assert sT.pose.y == pytest.approx(3.0, abs=1e-6)
    assert sT.pose.heading == pytest.approx(math.pi / 2, abs=1e-6)
    assert sT.vx == pytest.approx(0.8, abs=1e-6)
    assert sT.vy == pytest.approx(1.3, abs=1e-6)

    # boundary speeds are the velocity norms: no braking to zero at either end
    assert math.hypot(s0.vx, s0.vy) == pytest.approx(math.hypot(1.5, 1.2), abs=1e-6)
    assert math.hypot(sT.vx, sT.vy) == pytest.approx(math.hypot(0.8, 1.3), abs=1e-6)


def test_spline_tangent_directions_match_boundary_velocities():
    traj = _make_trajectory()
    n = traj.path.total_segments()
    m0 = traj.path.eval_derivative(0.0)
    m1 = traj.path.eval_derivative(float(n))

    # tangent DIRECTIONS match the requested velocities (magnitudes are
    # chord-scaled so the curve stays well-shaped)
    assert m0.normalized().x == pytest.approx(1.5 / math.hypot(1.5, 1.2), abs=1e-9)
    assert m0.normalized().y == pytest.approx(1.2 / math.hypot(1.5, 1.2), abs=1e-9)
    assert m1.normalized().x == pytest.approx(0.8 / math.hypot(0.8, 1.3), abs=1e-9)
    assert m1.normalized().y == pytest.approx(1.3 / math.hypot(0.8, 1.3), abs=1e-9)

    # and the sampled trajectory speed equals the velocity norms at both ends
    s0, sT = traj.sample(0.0), traj.sample(traj.total_time())
    assert math.hypot(s0.vx, s0.vy) == pytest.approx(math.hypot(1.5, 1.2), abs=1e-6)
    assert math.hypot(sT.vx, sT.vy) == pytest.approx(math.hypot(0.8, 1.3), abs=1e-6)


def test_nonzero_boundary_velocity_trajectory_never_enters_obstacles():
    traj = _make_trajectory()
    inflated = [o.inflate(0.6) for o in OBSTACLES]
    t = 0.0
    n_checked = 0
    while t <= traj.total_time():
        pt = traj.sample(t)
        p = Vector2d(pt.pose.x, pt.pose.y)
        for obs in inflated:
            assert not obs.contains(p), f"trajectory enters obstacle at t={t:.3f}: {p}"
        n_checked += 1
        t += 0.02
    assert n_checked > 100
