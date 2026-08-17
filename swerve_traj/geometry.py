"""Core geometry primitives: vectors, poses, robot state, and obstacles.

Kept deliberately small and dependency-free (pure Python + ``math``) so the
classes translate 1:1 to Java/WPILib units later.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class Vector2d:
    """A 2D vector / point with basic arithmetic."""

    x: float
    y: float

    def __add__(self, other: "Vector2d") -> "Vector2d":
        return Vector2d(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vector2d") -> "Vector2d":
        return Vector2d(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vector2d":
        return Vector2d(self.x * scalar, self.y * scalar)

    __rmul__ = __mul__

    def __truediv__(self, scalar: float) -> "Vector2d":
        return Vector2d(self.x / scalar, self.y / scalar)

    def __neg__(self) -> "Vector2d":
        return Vector2d(-self.x, -self.y)

    def norm(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vector2d":
        n = self.norm()
        if n < 1e-12:
            raise ValueError("cannot normalize the zero vector")
        return self / n

    def dot(self, other: "Vector2d") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Vector2d") -> float:
        return self.x * other.y - self.y * other.x

    def distance_to(self, other: "Vector2d") -> float:
        return (self - other).norm()

    def __eq__(self, other: object) -> bool:  # type: ignore[override]
        if not isinstance(other, Vector2d):
            return NotImplemented
        return self.x == other.x and self.y == other.y

    def __hash__(self) -> int:  # type: ignore[override]
        return hash((self.x, self.y))


@dataclass
class Pose2d:
    """A pose on the field: position plus heading in radians."""

    x: float
    y: float
    heading: float

    def translation(self) -> Vector2d:
        return Vector2d(self.x, self.y)


@dataclass
class RobotState:
    """Full robot state, field-relative. Used as the start condition for
    (re)planning; on a real robot this would come from odometry."""

    pose: Pose2d
    vx: float  # field-relative linear velocity, m/s
    vy: float
    omega: float  # angular velocity, rad/s
    t: float = 0.0


class Obstacle(ABC):
    """Anything the robot must stay out of.

    ``inflate()`` bakes the robot radius + safety margin into a single
    enlarged copy, used upstream of both the grid planner and the post-fit
    corner-cutting check.
    """

    @abstractmethod
    def inflate(self, margin: float) -> "Obstacle": ...

    @abstractmethod
    def contains(self, p: Vector2d) -> bool: ...

    @abstractmethod
    def distance_to(self, p: Vector2d) -> float: ...


@dataclass
class CircleObstacle(Obstacle):
    center: Vector2d
    radius: float

    def inflate(self, margin: float) -> "CircleObstacle":
        return CircleObstacle(self.center, self.radius + margin)

    def contains(self, p: Vector2d) -> bool:
        return p.distance_to(self.center) <= self.radius

    def distance_to(self, p: Vector2d) -> float:
        return max(0.0, p.distance_to(self.center) - self.radius)


@dataclass
class PolygonObstacle(Obstacle):
    """Closed polygon given as an ordered list of vertices (CW or CCW)."""

    vertices: list[Vector2d]

    def inflate(self, margin: float) -> "PolygonObstacle":
        """Offset every vertex outward along the bisector of its adjacent edge
        normals. Exact for convex polygons, approximate for concave ones."""
        if margin == 0.0:
            return PolygonObstacle(list(self.vertices))
        normals = edge_outward_normals(self.vertices)
        n = len(self.vertices)
        out = []
        for i in range(n):
            d = normals[(i - 1) % n] + normals[i]
            if d.norm() < 1e-12:
                d = normals[i]
            out.append(self.vertices[i] + d.normalized() * margin)
        return PolygonObstacle(out)

    def contains(self, p: Vector2d) -> bool:
        """Ray-casting point-in-polygon test."""
        inside = False
        n = len(self.vertices)
        for i in range(n):
            a, b = self.vertices[i], self.vertices[(i + 1) % n]
            if (a.y > p.y) != (b.y > p.y):
                x_int = a.x + (p.y - a.y) * (b.x - a.x) / (b.y - a.y)
                if p.x < x_int:
                    inside = not inside
        return inside

    def distance_to(self, p: Vector2d) -> float:
        if self.contains(p):
            return 0.0
        n = len(self.vertices)
        return min(
            _point_segment_distance(p, self.vertices[i], self.vertices[(i + 1) % n])
            for i in range(n)
        )


def _signed_area(vertices: list[Vector2d]) -> float:
    area = 0.0
    n = len(vertices)
    for i in range(n):
        a, b = vertices[i], vertices[(i + 1) % n]
        area += a.x * b.y - b.x * a.y
    return 0.5 * area


def edge_outward_normals(vertices: list[Vector2d]) -> list[Vector2d]:
    """Outward unit normal for each directed edge of a polygon."""
    n = len(vertices)
    if n < 3:
        raise ValueError("a polygon needs at least 3 vertices")
    ccw = _signed_area(vertices) >= 0.0
    normals = []
    for i in range(n):
        a, b = vertices[i], vertices[(i + 1) % n]
        dx, dy = b.x - a.x, b.y - a.y
        nrm = Vector2d(dy, -dx) if ccw else Vector2d(-dy, dx)
        normals.append(nrm.normalized())
    return normals


def _point_segment_distance(p: Vector2d, a: Vector2d, b: Vector2d) -> float:
    ab = b - a
    length_sq = ab.dot(ab)
    if length_sq < 1e-12:
        return p.distance_to(a)
    t = (p - a).dot(ab) / length_sq
    t = min(max(t, 0.0), 1.0)
    closest = a + ab * t
    return p.distance_to(closest)
