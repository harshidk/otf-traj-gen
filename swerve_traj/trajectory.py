"""The sampled trajectory: ties the spline, heading spline, arc-length table,
and velocity profile together into a single ``sample(t) -> TrajectoryPoint``
interface (the call a simulated control loop would make every ~20 ms)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Pose2d, Vector2d
from .profiler import ArcLengthTable
from .spline import HeadingSpline, HermiteSplinePath


@dataclass
class TrajectoryPoint:
    t: float
    pose: Pose2d
    vx: float
    vy: float
    omega: float
    ax: float
    ay: float


class Trajectory:
    def __init__(
        self,
        path: HermiteSplinePath,
        heading_spline: HeadingSpline,
        arc_table: ArcLengthTable,
        v_profile: np.ndarray,
        t_table: np.ndarray,
    ):
        self.path = path
        self.heading_spline = heading_spline
        self.arc_table = arc_table
        self.v_profile = v_profile
        self.t_table = t_table

    def total_time(self) -> float:
        return float(self.t_table[-1])

    def _state_at(self, t: float):
        """Pose/velocity/heading/omega at time t, without acceleration (kept
        separate so the acceleration finite difference does not recurse)."""
        t = min(max(t, 0.0), self.total_time())
        s = float(np.interp(t, self.t_table, self.arc_table.s_values))
        param = self.arc_table.s_to_param(s)
        pos = self.path.eval(param)
        tangent = self.path.eval_derivative(param)
        tn = tangent.norm()
        v = float(np.interp(s, self.arc_table.s_values, self.v_profile))
        if tn < 1e-9:
            direction = Vector2d(1.0, 0.0)
            dparam_dt = 0.0
        else:
            direction = tangent / tn
            dparam_dt = v / tn
        vel = direction * v
        heading = self.heading_spline.eval(param)
        omega = self.heading_spline.eval_derivative(param) * dparam_dt
        return pos, vel, heading, omega

    def sample(self, t: float) -> TrajectoryPoint:
        pos, vel, heading, omega = self._state_at(t)
        h = 0.002  # finite-difference stencil for acceleration
        _, vel_plus, _, _ = self._state_at(t + h)
        _, vel_minus, _, _ = self._state_at(t - h)
        ax = (vel_plus.x - vel_minus.x) / (2.0 * h)
        ay = (vel_plus.y - vel_minus.y) / (2.0 * h)
        return TrajectoryPoint(
            t=float(t),
            pose=Pose2d(pos.x, pos.y, heading),
            vx=vel.x,
            vy=vel.y,
            omega=omega,
            ax=ax,
            ay=ay,
        )
