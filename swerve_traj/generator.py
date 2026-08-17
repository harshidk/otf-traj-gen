"""Top-level orchestration: plan -> spline -> profile -> trajectory, plus
on-the-fly replanning. ``replan()`` is explicitly named so the "hot-swap
continuity" requirement is obvious at call sites: the current state MUST come
from odometry, not the original start.
"""

from __future__ import annotations

import math

from .geometry import Pose2d, RobotState, Vector2d
from .planner import AStarPlanner, DStarLitePlanner, Field
from .profiler import (
    KinematicLimits,
    arc_length_table,
    generate_velocity_profile,
    integrate_time,
)
from .spline import HeadingSpline, HermiteSplinePath, correct_spline_collisions
from .trajectory import Trajectory


class TrajectoryGenerator:
    def __init__(
        self,
        field: Field,
        limits: KinematicLimits,
        robot_radius: float,
        margin: float = 0.15,
        planner: str | AStarPlanner | DStarLitePlanner = "astar",
    ):
        """``planner`` selects the global planner: ``"astar"`` (default, full
        re-plan every call), ``"dstar"`` (incremental replanning via D* Lite,
        keeps the search state across calls), or a ready-made planner
        instance."""
        self.field = field
        self.limits = limits
        self.robot_radius = float(robot_radius)
        self.margin = float(margin)
        if isinstance(planner, str):
            if planner == "astar":
                self.planner = AStarPlanner(field, [], robot_radius, margin)
            elif planner == "dstar":
                self.planner = DStarLitePlanner(field, [], robot_radius, margin)
            else:
                raise ValueError(
                    f"unknown planner {planner!r}: expected 'astar', 'dstar', "
                    "or a planner instance"
                )
        else:
            self.planner = planner
        self._obstacles: list = []

    def set_obstacles(self, obstacles: list) -> None:
        """Replace the obstacle set everywhere (planner grid + collision check)."""
        self._obstacles = list(obstacles)
        self.planner.set_obstacles(self._obstacles)

    def _inflated_obstacles(self) -> list:
        return [o.inflate(self.robot_radius + self.margin) for o in self._obstacles]

    def generate(
        self,
        start: RobotState,
        goal: Pose2d,
        goal_vel: Vector2d,
        goal_omega: float,
        heading_mode: str = "tangent",
    ) -> Trajectory:
        """Full pipeline for one start -> goal shot.

        ``heading_mode`` controls the interior heading knots: ``"tangent"``
        aligns the robot with the path direction at each waypoint, ``"ramp"``
        interpolates heading linearly from start to goal heading (e.g. to make
        the robot spin while driving straight — the swerve-specific payoff).
        """
        waypoints = self.planner.plan(start.pose.translation(), goal.translation())
        waypoints = self.planner.simplify(waypoints)

        start_vel = Vector2d(start.vx, start.vy)
        path = HermiteSplinePath(waypoints, start_vel, goal_vel, tangent_mode="c2")
        path = correct_spline_collisions(path, self._inflated_obstacles())

        headings = self._build_headings(path, start, goal, heading_mode)
        heading_spline = HeadingSpline(headings, start.omega, goal_omega)

        arc_table = arc_length_table(path)
        v_profile = generate_velocity_profile(
            path, arc_table, self.limits, v_start=start_vel.norm(), v_end=goal_vel.norm()
        )
        t_table = integrate_time(arc_table, v_profile)
        return Trajectory(path, heading_spline, arc_table, v_profile, t_table)

    def _build_headings(
        self, path: HermiteSplinePath, start: RobotState, goal: Pose2d, mode: str
    ) -> list[float]:
        n = len(path.waypoints)
        if mode == "ramp":
            h0, h1 = start.pose.heading, goal.heading
            return [h0 + (h1 - h0) * i / (n - 1) for i in range(n)]
        headings = [start.pose.heading]
        for k in range(1, n - 1):
            d = path.eval_derivative(float(k))
            headings.append(math.atan2(d.y, d.x))
        headings.append(goal.heading)
        return headings

    def replan(
        self,
        current_state: RobotState,
        goal: Pose2d,
        goal_vel: Vector2d,
        goal_omega: float,
        new_obstacles: list | None = None,
        heading_mode: str = "tangent",
    ) -> Trajectory:
        """Identical to generate() but explicitly named for the hot-swap
        continuity requirement. ``current_state`` MUST come from odometry, not
        the original start.

        ``new_obstacles`` REPLACES the obstacle set (same semantics as
        ``set_obstacles``), so callers must pass the complete list — e.g.
        ``new_obstacles=current_obstacles + [new_one]``. Passing only the new
        obstacle drops the existing ones and lets the path cut through them."""
        if new_obstacles is not None:
            self.set_obstacles(new_obstacles)
        return self.generate(
            current_state, goal, goal_vel, goal_omega, heading_mode=heading_mode
        )
