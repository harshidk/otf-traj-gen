"""Nonzero start/end velocity demo.

Generate a single-shot trajectory where the robot is ALREADY MOVING when
planning starts (nonzero start velocity vector) and is still moving when it
reaches the goal (nonzero end velocity vector) — no braking to zero at either
end. The path must leave the start tangent to the start velocity and arrive
tangent to the end velocity, while the heading spline keeps facing decoupled
from the travel direction.

Usage:
    python examples/demo_velocities.py                # interactive plots + animation
    python examples/demo_velocities.py --save out/    # headless PNG export
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

# Allow running as `python examples/demo_velocities.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        default=None,
        metavar="DIR",
        help="export PNGs to DIR instead of showing interactive plots",
    )
    parser.add_argument(
        "--planner",
        default="astar",
        choices=("astar", "dstar"),
        help="global planner: 'astar' (full re-plan) or 'dstar' (incremental)",
    )
    args = parser.parse_args()

    if args.save:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from swerve_traj import viz
    from swerve_traj.generator import TrajectoryGenerator
    from swerve_traj.geometry import CircleObstacle, Pose2d, RobotState, Vector2d
    from swerve_traj.planner import Field
    from swerve_traj.profiler import KinematicLimits

    FIELD = Field(16.0, 8.0, 0.25)
    LIMITS = KinematicLimits(max_vel=4.0, max_accel=2.5, max_centripetal_accel=2.0)
    ROBOT_RADIUS, MARGIN = 0.45, 0.15

    obstacles = [
        CircleObstacle(Vector2d(4.5, 2.0), 0.8),
        CircleObstacle(Vector2d(8.0, 6.0), 1.0),
        CircleObstacle(Vector2d(11.5, 2.5), 0.7),
        CircleObstacle(Vector2d(13.0, 5.0), 0.7),
    ]

    # The robot is already moving when planning starts (moving right and up at
    # 1.92 m/s while facing straight right)...
    start = RobotState(Pose2d(2.0, 4.0, 0.0), vx=1.5, vy=1.2, omega=0.0)
    # ...and is still moving when it reaches the goal (moving up-right at
    # 1.53 m/s while facing up) — the trajectory must not brake to zero.
    goal = Pose2d(14.0, 3.0, math.pi / 2)
    goal_vel, goal_omega = Vector2d(0.8, 1.3), 0.0

    gen = TrajectoryGenerator(FIELD, LIMITS, ROBOT_RADIUS, MARGIN, planner=args.planner)
    gen.set_obstacles(obstacles)
    t0 = time.perf_counter()
    traj = gen.generate(start, goal, goal_vel, goal_omega, heading_mode="ramp")
    dt_ms = (time.perf_counter() - t0) * 1e3

    s0, sT = traj.sample(0.0), traj.sample(traj.total_time())
    print(f"generate [{args.planner}]: {dt_ms:6.1f} ms   expansions: {gen.planner.last_expansions}   "
          f"T={traj.total_time():.2f} s")
    print(f"start: pose=({s0.pose.x:.2f}, {s0.pose.y:.2f}, {math.degrees(s0.pose.heading):.0f} deg)  "
          f"v=({s0.vx:.2f}, {s0.vy:.2f}) m/s  speed={math.hypot(s0.vx, s0.vy):.2f}")
    print(f"goal:  pose=({sT.pose.x:.2f}, {sT.pose.y:.2f}, {math.degrees(sT.pose.heading):.0f} deg)  "
          f"v=({sT.vx:.2f}, {sT.vy:.2f}) m/s  speed={math.hypot(sT.vx, sT.vy):.2f}")

    # ---- static plot: path colored by speed + velocity arrows (0.5 s of travel)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    viz.plot_static(
        traj,
        obstacles=obstacles,
        waypoints=traj.path.waypoints,
        inflated=gen.planner.inflated_obstacles(),
        field=FIELD,
        ax=ax,
    )
    for pose, vx, vy, color, label in [
        (s0.pose, start.vx, start.vy, "tab:blue", "start velocity"),
        (sT.pose, goal_vel.x, goal_vel.y, "tab:orange", "end velocity"),
    ]:
        scale = 0.5
        ax.annotate(
            "",
            xy=(pose.x + vx * scale, pose.y + vy * scale),
            xytext=(pose.x, pose.y),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2),
        )
        ax.plot([], [], color=color, lw=2.2, label=label)
    ax.legend(loc="upper left")
    ax.set_title(
        "Nonzero boundary velocities: leaves moving, arrives moving "
        "(blue/orange = velocity, green/red = heading)"
    )

    # ---- velocity profile: starts and ends above zero
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    viz.plot_velocity_profile(traj, ax=ax2)
    ax2.set_title(
        f"Speed: starts at {math.hypot(s0.vx, s0.vy):.2f} m/s, "
        f"ends at {math.hypot(sT.vx, sT.vy):.2f} m/s (no stop)"
    )

    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "static_path.png", dpi=120, bbox_inches="tight")
        fig2.savefig(out / "velocity_profile.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        plt.close(fig2)
        print(f"wrote {out / 'static_path.png'} and {out / 'velocity_profile.png'}")
    else:
        viz.animate(
            traj,
            obstacles=obstacles,
            inflated=gen.planner.inflated_obstacles(),
            field=FIELD,
        )
        plt.show()


if __name__ == "__main__":
    main()
