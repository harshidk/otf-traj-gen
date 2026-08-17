"""matplotlib helpers: static trajectory plots (speed heatmap, velocity
profile) and an animation of the robot driving the trajectory. The animation
is the key sanity check that heading decouples from path direction."""
# noqa: D103

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, Polygon as MplPolygon

from .geometry import CircleObstacle, PolygonObstacle, Pose2d
from .planner import Field
from .trajectory import Trajectory


def draw_obstacle(ax, obstacle, **kwargs):
    if isinstance(obstacle, CircleObstacle):
        patch = Circle((obstacle.center.x, obstacle.center.y), obstacle.radius, **kwargs)
    elif isinstance(obstacle, PolygonObstacle):
        patch = MplPolygon([(v.x, v.y) for v in obstacle.vertices], **kwargs)
    else:
        raise TypeError(f"unsupported obstacle type: {type(obstacle).__name__}")
    ax.add_patch(patch)
    return patch


def _draw_pose_arrow(ax, pose: Pose2d, color: str, length: float = 0.6):
    dx, dy = length * math.cos(pose.heading), length * math.sin(pose.heading)
    ax.annotate(
        "",
        xy=(pose.x + dx, pose.y + dy),
        xytext=(pose.x, pose.y),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2),
    )
    ax.plot([pose.x], [pose.y], marker="o", color=color, markersize=5)


def _sample_xy_speed(trajectory: Trajectory, dt: float = 0.05):
    times = np.arange(0.0, trajectory.total_time(), dt)
    pts = np.zeros((len(times), 2))
    speeds = np.zeros(len(times))
    for k, t in enumerate(times):
        st = trajectory.sample(float(t))
        pts[k, 0], pts[k, 1] = st.pose.x, st.pose.y
        speeds[k] = math.hypot(st.vx, st.vy)
    return times, pts, speeds


def plot_static(
    trajectory: Trajectory,
    obstacles=(),
    waypoints=None,
    inflated=None,
    field: Field | None = None,
    ax=None,
    dt: float = 0.05,
):
    """Plot the path colored by speed, obstacles (solid) with inflated boundary
    (dashed), waypoints, and start/end pose arrows."""
    if ax is None:
        _, ax = plt.subplots()

    _, pts, speeds = _sample_xy_speed(trajectory, dt)
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    lc = LineCollection(segs, cmap="viridis")
    lc.set_array(0.5 * (speeds[:-1] + speeds[1:]))
    lc.set_linewidth(2.5)
    ax.add_collection(lc)
    cbar = plt.colorbar(lc, ax=ax)
    cbar.set_label("speed (m/s)")

    for obs in obstacles:
        draw_obstacle(ax, obs, facecolor="#cccccc", edgecolor="#666666")
    if inflated is not None:
        for obs in inflated:
            draw_obstacle(ax, obs, facecolor="none", edgecolor="#999999", linestyle="--")

    if waypoints is not None:
        wx = [w.x for w in waypoints]
        wy = [w.y for w in waypoints]
        ax.plot(wx, wy, "ko-", markersize=5, linewidth=1, alpha=0.6)

    _draw_pose_arrow(ax, trajectory.sample(0.0).pose, color="green")
    _draw_pose_arrow(ax, trajectory.sample(trajectory.total_time()).pose, color="red")

    if field is not None:
        ax.set_xlim(0, field.width_m)
        ax.set_ylim(0, field.height_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    return ax


def plot_velocity_profile(trajectory: Trajectory, ax=None, dt: float = 0.01):
    """v(t) and |a(t)| vs time."""
    if ax is None:
        _, ax = plt.subplots()
    times = np.arange(0.0, trajectory.total_time(), dt)
    v = np.array(
        [math.hypot(trajectory.sample(float(t)).vx, trajectory.sample(float(t)).vy) for t in times]
    )
    a = np.array(
        [math.hypot(trajectory.sample(float(t)).ax, trajectory.sample(float(t)).ay) for t in times]
    )
    ax.plot(times, v, label="speed")
    ax.plot(times, a, label="|accel|")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("v (m/s), |a| (m/s²)")
    ax.legend()
    ax.grid(True)
    return ax


def animate(
    trajectory: Trajectory,
    obstacles=(),
    inflated=None,
    field: Field | None = None,
    dt: float = 0.02,
    interval: int = 50,
    robot_size=(0.7, 0.7),
    trail_len: int = 60,
):
    """Animate the robot (oriented rectangle + heading line + trail) along
    ``trajectory.sample(t)``. Returns the FuncAnimation; call plt.show()."""
    fig, ax = plt.subplots()
    for obs in obstacles:
        draw_obstacle(ax, obs, facecolor="#cccccc", edgecolor="#666666")
    if inflated is not None:
        for obs in inflated:
            draw_obstacle(ax, obs, facecolor="none", edgecolor="#999999", linestyle="--")

    _, pts, _ = _sample_xy_speed(trajectory, dt)
    ax.plot(pts[:, 0], pts[:, 1], "-", color="#888888", lw=1.5, alpha=0.8)
    if field is not None:
        ax.set_xlim(0, field.width_m)
        ax.set_ylim(0, field.height_m)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Robot driving the trajectory (heading decoupled from path)")

    robot = MplPolygon(np.zeros((4, 2)), closed=True, facecolor="#1f77b4", edgecolor="black")
    ax.add_patch(robot)
    (heading_line,) = ax.plot([], [], color="red", lw=2)
    (trail,) = ax.plot([], [], color="#1f77b4", lw=1.5, alpha=0.4)

    length, width = robot_size

    def corners(pose: Pose2d):
        c, s = math.cos(pose.heading), math.sin(pose.heading)
        local = [(-length / 2, -width / 2), (length / 2, -width / 2),
                 (length / 2, width / 2), (-length / 2, width / 2)]
        return [(pose.x + c * dx - s * dy, pose.y + s * dx + c * dy) for dx, dy in local]

    n_frames = int(trajectory.total_time() / dt) + 1

    def update(frame):
        t = min(frame * dt, trajectory.total_time())
        pose = trajectory.sample(float(t)).pose
        robot.set_xy(corners(pose))
        hl = 0.5
        heading_line.set_data(
            [pose.x, pose.x + hl * math.cos(pose.heading)],
            [pose.y, pose.y + hl * math.sin(pose.heading)],
        )
        lo = max(0, frame - trail_len)
        trail.set_data(pts[lo:frame + 1, 0], pts[lo:frame + 1, 1])
        return robot, heading_line, trail

    return FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=False)
