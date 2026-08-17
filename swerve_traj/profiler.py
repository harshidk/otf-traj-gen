"""Arc-length parameterization and kinematic velocity profiling.

Produces the lookup tables that turn a geometric spline into a
time-parameterized trajectory: at any time t we can recover arc length s, the
spline parameter, and speed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .spline import HermiteSplinePath


@dataclass
class ArcLengthTable:
    """Cumulative arc length at dense spline samples, with interpolation
    helpers between arc length s and spline parameter (segment index + t)."""

    s_values: np.ndarray  # cumulative arc length at each sample (m)
    param_values: np.ndarray  # spline parameter at each sample (segment units)
    total_length: float

    def s_to_param(self, s: float) -> float:
        return float(np.interp(s, self.s_values, self.param_values))

    def param_to_s(self, param: float) -> float:
        return float(np.interp(param, self.param_values, self.s_values))


def arc_length_table(
    path: HermiteSplinePath, samples_per_segment: int = 50
) -> ArcLengthTable:
    """Densely sample the spline and build the cumulative arc-length table."""
    n_seg = path.total_segments()
    n = n_seg * samples_per_segment + 1
    params = np.linspace(0.0, float(n_seg), n)
    pts = np.array([[path.eval(float(p)).x, path.eval(float(p)).y] for p in params])
    diffs = np.diff(pts, axis=0)
    ds = np.hypot(diffs[:, 0], diffs[:, 1])
    s = np.concatenate(([0.0], np.cumsum(ds)))
    return ArcLengthTable(s, params, float(s[-1]))


@dataclass
class KinematicLimits:
    max_vel: float  # m/s, module speed cap
    max_accel: float  # m/s^2
    max_centripetal_accel: float  # m/s^2, lateral grip/tip limit


_EPS = 1e-6


def generate_velocity_profile(
    path: HermiteSplinePath,
    arc_table: ArcLengthTable,
    limits: KinematicLimits,
    v_start: float,
    v_end: float,
) -> np.ndarray:
    """Return v[i] for each arc-length sample point s[i].

    1. v_curvature[i] = sqrt(max_centripetal_accel / max(curvature[i], eps))
    2. v_cap[i] = min(max_vel, v_curvature[i])
    3. Forward pass from v_start (acceleration-limited)
    4. Backward pass from v_end (deceleration-limited)
    5. v[i] = min(v_fwd[i], v_bwd[i]), with boundary conditions pinned.
    """
    s = arc_table.s_values
    params = arc_table.param_values
    curv = np.array([path.curvature(float(p)) for p in params])
    v_curv = np.sqrt(limits.max_centripetal_accel / np.maximum(curv, _EPS))
    v_cap = np.minimum(limits.max_vel, v_curv)

    n = len(s)
    ds = np.diff(s)

    v_fwd = np.empty(n)
    v_bwd = np.empty(n)
    v_fwd[0] = min(v_start, v_cap[0])
    for i in range(1, n):
        v_fwd[i] = min(
            v_cap[i], math.sqrt(v_fwd[i - 1] ** 2 + 2.0 * limits.max_accel * ds[i - 1])
        )
    v_bwd[-1] = min(v_end, v_cap[-1])
    for i in range(n - 2, -1, -1):
        v_bwd[i] = min(
            v_cap[i], math.sqrt(v_bwd[i + 1] ** 2 + 2.0 * limits.max_accel * ds[i])
        )

    v = np.minimum(v_fwd, v_bwd)
    v[0] = min(v_start, v_cap[0])
    v[-1] = min(v_end, v_cap[-1])
    return np.clip(v, 0.0, limits.max_vel)


def integrate_time(arc_table: ArcLengthTable, v: np.ndarray) -> np.ndarray:
    """dt = ds / avg(v[i], v[i+1]) per sample interval; cumulative sum -> t[i]."""
    s = arc_table.s_values
    ds = np.diff(s)
    v_avg = np.maximum(0.5 * (v[:-1] + v[1:]), 1e-6)
    return np.concatenate(([0.0], np.cumsum(ds / v_avg)))
