"""Cubic Hermite splines for path position and heading, plus the post-fit
corner-cutting correction pass.

The spline math lives here as the single source of truth; Bezier is a thin
conversion layer over the same curves (see ``hermite_to_bezier_control_points``
and ``cubic_bezier_eval``).
"""

from __future__ import annotations

import math

import numpy as np

try:
    from scipy.linalg import solve_banded

    _HAVE_SCIPY = True
except ImportError:  # pragma: no cover - exercised when scipy is absent
    _HAVE_SCIPY = False

from .geometry import CircleObstacle, PolygonObstacle, Vector2d, edge_outward_normals


# ---------------------------------------------------------------------------
# Hermite basis functions
# ---------------------------------------------------------------------------

def _hermite_basis(t: float):
    t2 = t * t
    t3 = t2 * t
    return (2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2)


def _hermite_basis_derivative(t: float):
    t2 = t * t
    return (6 * t2 - 6 * t, 3 * t2 - 4 * t + 1, -6 * t2 + 6 * t, 3 * t2 - 2 * t)


def _hermite_basis_second(t: float):
    return (12 * t - 6, 6 * t - 4, -12 * t + 6, 6 * t - 2)


class CubicHermiteSpline1Segment:
    """One cubic Hermite segment on t in [0, 1] with endpoints p0, p1 and
    tangent vectors m0, m1."""

    def __init__(self, p0: Vector2d, m0: Vector2d, p1: Vector2d, m1: Vector2d):
        self.p0, self.m0, self.p1, self.m1 = p0, m0, p1, m1

    def eval(self, t: float) -> Vector2d:
        h00, h10, h01, h11 = _hermite_basis(t)
        return self.p0 * h00 + self.m0 * h10 + self.p1 * h01 + self.m1 * h11

    def eval_derivative(self, t: float) -> Vector2d:
        h00, h10, h01, h11 = _hermite_basis_derivative(t)
        return self.p0 * h00 + self.m0 * h10 + self.p1 * h01 + self.m1 * h11

    def eval_second_derivative(self, t: float) -> Vector2d:
        h00, h10, h01, h11 = _hermite_basis_second(t)
        return self.p0 * h00 + self.m0 * h10 + self.p1 * h01 + self.m1 * h11

    def curvature(self, t: float) -> float:
        """Curvature magnitude: |x'y'' - y'x''| / (x'^2 + y'^2)^1.5."""
        d = self.eval_derivative(t)
        dd = self.eval_second_derivative(t)
        denom = (d.x * d.x + d.y * d.y) ** 1.5
        if denom < 1e-12:
            return 0.0
        return abs(d.x * dd.y - d.y * dd.x) / denom


# ---------------------------------------------------------------------------
# Bezier conversion (thin layer, same curves)
# ---------------------------------------------------------------------------

def hermite_to_bezier_control_points(
    p0: Vector2d, m0: Vector2d, p1: Vector2d, m1: Vector2d
) -> tuple[Vector2d, Vector2d, Vector2d, Vector2d]:
    """Convert Hermite endpoint/tangent data to cubic Bezier control points."""
    return p0, p0 + m0 / 3.0, p1 - m1 / 3.0, p1


def cubic_bezier_eval(
    p0: Vector2d, c1: Vector2d, c2: Vector2d, p3: Vector2d, t: float
) -> Vector2d:
    u = 1.0 - t
    w0, w1, w2, w3 = u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t
    return p0 * w0 + c1 * w1 + c2 * w2 + p3 * w3


# ---------------------------------------------------------------------------
# Chained path
# ---------------------------------------------------------------------------

def _endpoint_tangent(vel: Vector2d, chord: Vector2d) -> Vector2d:
    """Scale a boundary velocity to the segment-chord magnitude.

    Hermite tangents live in "per segment" units, but a start/end velocity is
    in m/s; passing it raw makes the curve loop (and spike curvature) whenever
    the speed is large relative to the first/last segment. Only the direction
    of the velocity is meaningful to the geometry — the actual speed is
    imposed by the velocity profile — so we keep the direction and scale the
    magnitude to the chord length, matching the natural tangent scale."""
    speed = vel.norm()
    length = chord.norm()
    if speed < 1e-9 or length < 1e-9:
        return Vector2d(0.0, 0.0)
    return vel * (length / speed)


class HermiteSplinePath:
    """Chains one cubic Hermite segment per pair of consecutive waypoints.

    The path parameter ``s`` runs in [0, num_segments]; integer values land on
    waypoints. Tangents are computed globally via ``tangent_mode``:

    - ``catmull_rom``: m_i = (P_{i+1} - P_{i-1}) / 2 (C1 continuity).
    - ``c2``: tridiagonal solve for second-derivative continuity across all
      interior waypoints.

    The start/end velocity vectors set the tangent DIRECTION at the endpoints
    (scaled to the adjacent chord length so the curve stays well-shaped; the
    velocity profile independently imposes the boundary speeds).
    """

    def __init__(
        self,
        waypoints: list[Vector2d],
        start_vel: Vector2d,
        end_vel: Vector2d,
        tangent_mode: str = "catmull_rom",
    ):
        if len(waypoints) < 2:
            raise ValueError("HermiteSplinePath needs at least 2 waypoints")
        if tangent_mode not in ("catmull_rom", "c2"):
            raise ValueError(f"unknown tangent_mode: {tangent_mode!r}")
        self.waypoints = [Vector2d(w.x, w.y) for w in waypoints]
        self.start_vel = Vector2d(start_vel.x, start_vel.y)
        self.end_vel = Vector2d(end_vel.x, end_vel.y)
        self.tangent_mode = tangent_mode
        tangents = self._compute_tangents(
            self.waypoints, self.start_vel, self.end_vel, tangent_mode
        )
        self.segments = [
            CubicHermiteSpline1Segment(
                self.waypoints[i], tangents[i], self.waypoints[i + 1], tangents[i + 1]
            )
            for i in range(len(self.waypoints) - 1)
        ]

    def _compute_tangents(
        self,
        waypoints: list[Vector2d],
        start_vel: Vector2d,
        end_vel: Vector2d,
        mode: str,
    ) -> list[Vector2d]:
        n = len(waypoints)
        m0 = _endpoint_tangent(start_vel, waypoints[1] - waypoints[0])
        m_last = _endpoint_tangent(end_vel, waypoints[-1] - waypoints[-2])
        if mode == "catmull_rom":
            tangents = [m0]
            for i in range(1, n - 1):
                tangents.append((waypoints[i + 1] - waypoints[i - 1]) * 0.5)
            tangents.append(m_last)
            return tangents

        # c2: solve M_{k-1} + 4 M_k + M_{k+1} = 3 (P_{k+1} - P_{k-1}) for the
        # interior tangents M_1..M_{n-2} (derived from matching second
        # derivatives across segment boundaries), with M_0/M_{n-1} fixed.
        m = n - 2
        if m <= 0:  # single segment: nothing to solve
            return [m0, m_last]
        rhs = np.zeros((m, 2))
        for k in range(1, n - 1):
            d = waypoints[k + 1] - waypoints[k - 1]
            rhs[k - 1, 0] = 3.0 * d.x
            rhs[k - 1, 1] = 3.0 * d.y
        rhs[0, 0] -= m0.x
        rhs[0, 1] -= m0.y
        rhs[-1, 0] -= m_last.x
        rhs[-1, 1] -= m_last.y

        if _HAVE_SCIPY:
            ab = np.zeros((3, m))
            ab[1, :] = 4.0  # diagonal
            ab[0, :-1] = 1.0  # super-diagonal
            ab[2, 1:] = 1.0  # sub-diagonal
            sol = solve_banded((1, 1), ab, rhs)
        else:
            sol = _thomas_solve(
                sub=np.ones(m), diag=np.full(m, 4.0), sup=np.ones(m), b=rhs
            )

        tangents = [m0]
        for i in range(m):
            tangents.append(Vector2d(sol[i, 0], sol[i, 1]))
        tangents.append(m_last)
        return tangents

    def _route(self, s: float) -> tuple[int, float]:
        idx = int(math.floor(s))
        idx = min(max(idx, 0), len(self.segments) - 1)
        return idx, s - idx

    def eval(self, s: float) -> Vector2d:
        idx, t = self._route(s)
        return self.segments[idx].eval(t)

    def eval_derivative(self, s: float) -> Vector2d:
        idx, t = self._route(s)
        return self.segments[idx].eval_derivative(t)

    def eval_second_derivative(self, s: float) -> Vector2d:
        idx, t = self._route(s)
        return self.segments[idx].eval_second_derivative(t)

    def curvature(self, s: float) -> float:
        idx, t = self._route(s)
        return self.segments[idx].curvature(t)

    def total_segments(self) -> int:
        return len(self.segments)


def _thomas_solve(
    sub: np.ndarray, diag: np.ndarray, sup: np.ndarray, b: np.ndarray
) -> np.ndarray:
    """Thomas algorithm for a tridiagonal system with multiple right-hand
    sides (b is (m, n_rhs)). sub[0] and sup[-1] are unused."""
    m = len(diag)
    if m == 0:
        return b
    c = np.zeros(m)
    d = b.astype(float).copy()
    c[0] = sup[0] / diag[0]
    d[0] = d[0] / diag[0]
    for i in range(1, m):
        denom = diag[i] - sub[i] * c[i - 1]
        c[i] = sup[i] / denom if i < m - 1 else 0.0
        d[i] = (d[i] - sub[i] * d[i - 1]) / denom
    x = d
    for i in range(m - 2, -1, -1):
        x[i] = x[i] - c[i] * x[i + 1]
    return x


# ---------------------------------------------------------------------------
# Heading spline (independent 1D Hermite over unwrapped angle)
# ---------------------------------------------------------------------------

class HeadingSpline:
    """Separate 1D Hermite spline over heading, parameterized identically to
    the position spline (by segment index s).

    Angles are unwrapped before fitting so interpolation never takes the long
    way around a +/- pi crossing. The endpoint tangents are the given
    start_omega/end_omega values treated as radians per param unit
    ("unnormalized"); multiply ``eval_derivative()`` output by dparam/dt in the
    trajectory to recover rad/s.
    """

    def __init__(
        self, headings: list[float], start_omega: float, end_omega: float
    ):
        if len(headings) < 2:
            raise ValueError("HeadingSpline needs at least 2 heading knots")
        self.headings = list(np.unwrap(headings))
        self.start_omega = start_omega
        self.end_omega = end_omega
        tangents = [start_omega]
        for i in range(1, len(self.headings) - 1):
            tangents.append((self.headings[i + 1] - self.headings[i - 1]) / 2.0)
        tangents.append(end_omega)
        self.segments = [
            (self.headings[i], tangents[i], self.headings[i + 1], tangents[i + 1])
            for i in range(len(self.headings) - 1)
        ]

    def _route(self, s: float) -> tuple[int, float]:
        idx = int(math.floor(s))
        idx = min(max(idx, 0), len(self.segments) - 1)
        return idx, s - idx

    def eval(self, s: float) -> float:
        idx, t = self._route(s)
        h0, m0, h1, m1 = self.segments[idx]
        h00, h10, h01, h11 = _hermite_basis(t)
        return h0 * h00 + m0 * h10 + h1 * h01 + m1 * h11

    def eval_derivative(self, s: float) -> float:
        idx, t = self._route(s)
        h0, m0, h1, m1 = self.segments[idx]
        h00, h10, h01, h11 = _hermite_basis_derivative(t)
        return h0 * h00 + m0 * h10 + h1 * h01 + m1 * h11


# ---------------------------------------------------------------------------
# Corner-cutting correction pass
# ---------------------------------------------------------------------------

PUSH_CLEARANCE = 0.05  # extra clearance beyond the (already inflated) boundary


def _penetration(obs, p: Vector2d):
    """Return (depth, push_dir) if p is inside *obs*, else None.

    Circles give the exact penetration. Polygons use the signed distance to the
    closest edge line, which is exact for convex polygons (the common case for
    prototype obstacles like rectangles).
    """
    if isinstance(obs, CircleObstacle):
        d = p.distance_to(obs.center)
        if d >= obs.radius:
            return None
        if d < 1e-9:
            push = Vector2d(1.0, 0.0)
        else:
            push = (p - obs.center).normalized()
        return obs.radius - d, push
    if isinstance(obs, PolygonObstacle):
        normals = edge_outward_normals(obs.vertices)
        n = len(obs.vertices)
        best = None
        for i in range(n):
            signed = (p - obs.vertices[i]).dot(normals[i])
            if signed > 0.0:
                return None  # outside this edge => outside (convex assumption)
            depth = -signed
            if best is None or depth < best[0]:
                best = (depth, normals[i])
        return best
    raise TypeError(f"unsupported obstacle type: {type(obs).__name__}")


def _worst_penetration(path, obstacles, samples_per_segment: int):
    """Return (depth, s, push_dir) of the deepest obstacle violation, or None."""
    worst = None
    n_seg = path.total_segments()
    for seg in range(n_seg):
        for k in range(samples_per_segment + 1):
            s = seg + k / samples_per_segment
            p = path.eval(s)
            for obs in obstacles:
                pen = _penetration(obs, p)
                if pen is not None and (worst is None or pen[0] > worst[0]):
                    worst = (pen[0], s, pen[1])
    return worst


def correct_spline_collisions(
    path: HermiteSplinePath,
    obstacles: list,
    samples_per_segment: int = 100,
    max_iters: int = 5,
    max_inserts: int = 3,
) -> HermiteSplinePath:
    """Iterative "elastic band" relaxation: sample the spline, find the deepest
    penetration into an (inflated) obstacle, push the nearest waypoint out by
    penetration depth + clearance, and re-fit.

    Sampling density matters: a spline can graze a corner over a stretch
    thinner than the sample spacing, in which case a coarse check never even
    sees the violation (default 100 samples/segment). If the push loop stalls,
    insert a new waypoint at the worst violation (pushed clear) and keep
    relaxing, up to ``max_inserts`` times. Bounded and best-effort overall."""
    if not obstacles:
        return path
    waypoints = [Vector2d(w.x, w.y) for w in path.waypoints]

    def rebuild() -> HermiteSplinePath:
        return HermiteSplinePath(
            waypoints, path.start_vel, path.end_vel, path.tangent_mode
        )

    inserts_done = 0
    while True:
        for _ in range(max_iters):
            cur = rebuild()
            worst = _worst_penetration(cur, obstacles, samples_per_segment)
            if worst is None:
                return cur
            depth, s, push_dir = worst
            idx = min(len(waypoints) - 1, round(s))
            waypoints[idx] = waypoints[idx] + push_dir * (depth + PUSH_CLEARANCE)

        # Push loop stalled: verify once more; if still violating, insert a
        # waypoint at the deepest point (pushed clear) and retry, or give up
        # as a bounded best effort.
        cur = rebuild()
        worst = _worst_penetration(cur, obstacles, samples_per_segment)
        if worst is None or inserts_done >= max_inserts:
            return cur
        inserts_done += 1
        depth, s, push_dir = worst
        p = cur.eval(s)
        insert_at = min(len(waypoints), round(s) + 1)
        waypoints.insert(insert_at, p + push_dir * (depth + PUSH_CLEARANCE))
