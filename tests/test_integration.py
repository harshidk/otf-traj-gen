"""End-to-end integration tests: generated and replanned trajectories must
never enter any inflated obstacle."""

import math

import pytest

from swerve_traj.geometry import (
    CircleObstacle,
    PolygonObstacle,
    Pose2d,
    RobotState,
    Vector2d,
)
from swerve_traj.generator import TrajectoryGenerator
from swerve_traj.planner import Field
from swerve_traj.profiler import KinematicLimits


@pytest.mark.parametrize("planner", ["astar", "dstar"])
def test_generated_trajectory_never_enters_inflated_obstacles(planner):
    field = Field(10, 10, 0.25)
    obstacles = [
        CircleObstacle(Vector2d(3.0, 3.0), 0.8),
        CircleObstacle(Vector2d(6.5, 6.5), 1.0),
        PolygonObstacle(
            [
                Vector2d(2.0, 7.0),
                Vector2d(4.5, 7.0),
                Vector2d(4.5, 8.2),
                Vector2d(2.0, 8.2),
            ]
        ),
    ]
    gen = TrajectoryGenerator(
        field,
        KinematicLimits(max_vel=4.0, max_accel=3.0, max_centripetal_accel=2.0),
        robot_radius=0.3,
        margin=0.15,
        planner=planner,
    )
    gen.set_obstacles(obstacles)

    start = RobotState(Pose2d(0.5, 0.5, 0.0), 0.0, 0.0, 0.0)
    goal = Pose2d(9.0, 9.0, 0.0)
    traj = gen.generate(start, goal, Vector2d(0, 0), 0.0)

    inflated = [o.inflate(0.3 + 0.15) for o in obstacles]
    t = 0.0
    dt = 0.02
    n_checked = 0
    while t <= traj.total_time():
        pt = traj.sample(t)
        p = Vector2d(pt.pose.x, pt.pose.y)
        for obs in inflated:
            assert not obs.contains(p), f"trajectory enters an obstacle at t={t:.3f}: {p}"
        n_checked += 1
        t += dt
    assert n_checked > 100  # sanity: we actually sampled densely


@pytest.mark.parametrize("planner", ["astar", "dstar"])
def test_replanned_trajectory_never_enters_inflated_obstacles(planner):
    """Demo-style on-the-fly replan: a new obstacle appears mid-run and the
    replanned trajectory must stay clear of ALL inflated obstacles (original
    set + injected). Regression for the bug where the obstacle set was
    accidentally replaced by the injected one, letting the path cut straight
    through the originals, and for corner grazes thinner than the collision
    check's sample spacing."""
    field = Field(16.0, 8.0, 0.25)
    obstacles = [
        CircleObstacle(Vector2d(4.0, 2.0), 0.8),
        CircleObstacle(Vector2d(8.0, 6.0), 1.0),
        PolygonObstacle(
            [
                Vector2d(11.0, 1.0),
                Vector2d(12.5, 1.0),
                Vector2d(12.5, 2.5),
                Vector2d(11.0, 2.5),
            ]
        ),
        CircleObstacle(Vector2d(13.5, 5.5), 0.7),
    ]
    gen = TrajectoryGenerator(
        field,
        KinematicLimits(max_vel=4.0, max_accel=2.5, max_centripetal_accel=2.0),
        robot_radius=0.45,
        margin=0.15,
        planner=planner,
    )
    gen.set_obstacles(obstacles)

    start = RobotState(Pose2d(1.0, 4.0, 0.0), 0.0, 0.0, 0.0)
    goal = Pose2d(15.0, 4.0, math.pi)
    traj1 = gen.generate(start, goal, Vector2d(0, 0), 0.0, heading_mode="ramp")

    # simulate: run 1.5 s, then a new obstacle appears right on the old path
    st = traj1.sample(1.5)
    current = RobotState(st.pose, st.vx, st.vy, st.omega, t=1.5)
    new_obstacle = CircleObstacle(Vector2d(7.5, 4.0), 1.0)
    traj2 = gen.replan(
        current,
        goal,
        Vector2d(0, 0),
        0.0,
        new_obstacles=obstacles + [new_obstacle],  # replan REPLACES the set
        heading_mode="ramp",
    )

    inflated = [o.inflate(0.45 + 0.15) for o in obstacles + [new_obstacle]]
    t = 0.0
    dt = 0.02
    n_checked = 0
    while t <= traj2.total_time():
        pt = traj2.sample(t)
        p = Vector2d(pt.pose.x, pt.pose.y)
        for obs in inflated:
            assert not obs.contains(p), (
                f"replanned trajectory enters an obstacle at t={t:.3f}: {p}"
            )
        n_checked += 1
        t += dt
    assert n_checked > 100
