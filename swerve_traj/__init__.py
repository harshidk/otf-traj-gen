"""Swerve-drive trajectory generator prototype.

Pure-Python pipeline: A* global planning -> Hermite spline (position +
independent heading) -> arc-length parameterization + kinematic velocity
profile -> time-parameterized trajectory sampling, with on-the-fly replanning
and matplotlib visualization.
"""

from .geometry import CircleObstacle, PolygonObstacle, Pose2d, RobotState, Vector2d
from .spline import HeadingSpline, HermiteSplinePath
from .profiler import KinematicLimits
from .trajectory import Trajectory, TrajectoryPoint
from .generator import TrajectoryGenerator

__version__ = "0.1.0"

__all__ = [
    "CircleObstacle",
    "PolygonObstacle",
    "Pose2d",
    "RobotState",
    "Vector2d",
    "HeadingSpline",
    "HermiteSplinePath",
    "KinematicLimits",
    "Trajectory",
    "TrajectoryPoint",
    "TrajectoryGenerator",
]
