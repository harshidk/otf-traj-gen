"""On-the-fly replanning demo.

Generate a trajectory, simulate 1.5 s of it, inject a new obstacle right on
the old path, and replan from the simulated odometry state. Prints wall-clock
times for each generate()/replan() call — the real "is this fast enough for a
match" number — and visualizes both the pre- and post-replan paths.

Usage:
    python examples/demo_replan.py                # interactive plots + animation
    python examples/demo_replan.py --save out/    # headless PNG export
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

# Allow running as `python examples/demo_replan.py` from the repo root.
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
        help="global planner: 'astar' (full re-plan every call) or 'dstar' "
        "(incremental D* Lite replanning)",
    )
    args = parser.parse_args()

    if args.save:
        import matplotlib

        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from swerve_traj import viz
    from swerve_traj.generator import TrajectoryGenerator
    from swerve_traj.geometry import (
        CircleObstacle,
        PolygonObstacle,
        Pose2d,
        RobotState,
        Vector2d,
    )
    from swerve_traj.planner import Field
    from swerve_traj.profiler import KinematicLimits

    FIELD_W, FIELD_H = 16.0, 8.0
    CELL_SIZE = 0.25
    ROBOT_RADIUS = 0.45
    MARGIN = 0.15
    LIMITS = KinematicLimits(max_vel=4.0, max_accel=2.5, max_centripetal_accel=2.0)
    REPLAN_AT = 1.5  # seconds into the first trajectory before injecting an obstacle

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
        Field(FIELD_W, FIELD_H, CELL_SIZE), LIMITS, ROBOT_RADIUS, MARGIN,
        planner=args.planner,
    )
    gen.set_obstacles(obstacles)

    start = RobotState(Pose2d(1.0, 4.0, 0.0), 0.0, 0.0, 0.0)
    # Drive right across the field while rotating 180 deg to face left: the
    # swerve payoff — heading fully decoupled from travel direction. (A full
    # 2pi spin would be ambiguous to np.unwrap on a straight-line path.)
    goal = Pose2d(15.0, 4.0, math.pi)
    goal_vel, goal_omega = Vector2d(0.0, 0.0), 0.0

    t0 = time.perf_counter()
    traj1 = gen.generate(start, goal, goal_vel, goal_omega, heading_mode="ramp")
    t_gen = time.perf_counter() - t0
    print(f"initial generate [{args.planner}]: {t_gen * 1e3:7.1f} ms   "
          f"expansions: {gen.planner.last_expansions}   "
          f"trajectory time: {traj1.total_time():.2f} s")

    # Simulate the control loop: run traj1 for REPLAN_AT seconds, then a new
    # obstacle appears right on the old straight path. NOTE: replan()'s
    # new_obstacles REPLACES the obstacle set, so pass the full set
    # (obstacles + the new one) — a common footgun that drops the originals.
    st = traj1.sample(REPLAN_AT)
    current = RobotState(st.pose, st.vx, st.vy, st.omega, t=REPLAN_AT)
    new_obstacle = CircleObstacle(Vector2d(7.5, 4.0), 1.0)
    t0 = time.perf_counter()
    traj2 = gen.replan(
        current, goal, goal_vel, goal_omega,
        new_obstacles=obstacles + [new_obstacle], heading_mode="ramp",
    )
    t_replan = time.perf_counter() - t0
    print(f"replan [{args.planner}]: {t_replan * 1e3:7.1f} ms   "
          f"expansions: {gen.planner.last_expansions}   "
          f"trajectory time: {traj2.total_time():.2f} s")
    print(
        f"replan at t={REPLAN_AT:.2f}s from odometry state "
        f"pose=({current.pose.x:.2f}, {current.pose.y:.2f}, {math.degrees(current.pose.heading):.0f} deg) "
        f"v=({current.vx:.2f}, {current.vy:.2f}) m/s"
    )
    if args.planner == "dstar":
        print(
            "note: dstar kept its search state across calls and re-expanded only "
            "the invalidated region - most effective for local obstacle changes; "
            "a wholesale detour like this costs about the same as a full A* re-plan"
        )

    inflated = gen.planner.inflated_obstacles()
    all_obstacles = obstacles + [new_obstacle]

    # ---- static plot: pre-replan path (dashed) vs replanned path (speed heatmap)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    viz.plot_static(
        traj2,
        obstacles=all_obstacles,
        waypoints=traj2.path.waypoints,
        inflated=inflated,
        field=gen.field,
        ax=ax,
    )
    ts = np.arange(0.0, traj1.total_time(), 0.05)
    old = np.array([[traj1.sample(float(t)).pose.x, traj1.sample(float(t)).pose.y] for t in ts])
    ax.plot(old[:, 0], old[:, 1], "--", color="gray", lw=1.5, label="pre-replan path")
    # highlight the injected obstacle
    viz.draw_obstacle(ax, new_obstacle, facecolor="#ff9999", edgecolor="#cc0000")
    ax.legend(loc="upper left")
    ax.set_title("On-the-fly replan: injected obstacle (red) forces a detour")

    # ---- velocity profile of the replanned trajectory
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    viz.plot_velocity_profile(traj2, ax=ax2)
    ax2.set_title("Replanned trajectory: speed and |accel| vs time")

    if args.save:
        out = Path(args.save)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "static_path.png", dpi=120, bbox_inches="tight")
        fig2.savefig(out / "velocity_profile.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
        plt.close(fig2)
        print(f"wrote {out / 'static_path.png'} and {out / 'velocity_profile.png'}")
    else:
        # ---- animation: robot drives the replanned trajectory
        viz.animate(
            traj2,
            obstacles=all_obstacles,
            inflated=inflated,
            field=gen.field,
        )
        plt.show()


if __name__ == "__main__":
    main()
