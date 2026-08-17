# Swerve Drive Trajectory Generator — Python Prototype

A pure-Python prototype of a swerve-drive trajectory generator (no RoboRIO /
Java dependency) that can later be ported to Java/WPILib units with minimal
translation.

## Pipeline

1. **Global planning** — a start/end pose + velocity, and circular/polygonal
   obstacles go into an occupancy grid (`Field`); A* (or incremental D* Lite)
   finds a coarse obstacle-free path, then line-of-sight pruning (`simplify`)
   cuts the grid staircasing down to a handful of true turning waypoints.
2. **Spline fitting** — a cubic Hermite spline (C² via tridiagonal solve, or
   Catmull-Rom) is fit through the waypoints, with a Bezier conversion layer,
   an *independent* heading spline (swerve is holonomic — heading decouples
   from path direction), and an iterative corner-cutting correction pass that
   pushes waypoints out of inflated obstacles.
3. **Velocity profiling** — arc-length parameterization plus a trapezoidal
   velocity profile respecting max speed, max acceleration, and
   curvature-based centripetal limits (slow down for turns).
4. **Trajectory sampling** — `Trajectory.sample(t)` returns pose, velocity,
   and acceleration at any time, ready for a (simulated) 20 ms control loop.
5. **On-the-fly replanning** — `TrajectoryGenerator.replan()` takes the
   current odometry state (and optionally new obstacles) mid-run and produces
   a new trajectory from that state, simulating match conditions. Pass
   `planner="dstar"` to the generator to use D* Lite: the priority queue and
   cost estimates survive across calls, so an obstacle change only re-expands
   the invalidated region instead of a full re-plan.
6. **Visualization** — matplotlib static plots (speed heatmap along the path,
   v(t)/a(t) profile) plus an animation of the robot driving the trajectory.

## Layout

```
swerve_traj/            # the package
    geometry.py         # Vector2d, Pose2d, RobotState, Circle/PolygonObstacle
    planner.py          # Field occupancy grid + A* + simplify()
    spline.py           # cubic Hermite (position), heading spline, corner correction
    profiler.py         # arc-length table + velocity profile + time integration
    trajectory.py       # Trajectory.sample(t)
    generator.py        # TrajectoryGenerator.generate()/replan()
    viz.py              # matplotlib plotting/animation
tests/                  # unit tests + end-to-end integration tests
examples/demo_replan.py     # on-the-fly replanning demo with timing
examples/demo_velocities.py # nonzero start/end velocity demo
```

## Install & run

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib, pytest
pytest                             # run the test suite
python examples/demo_replan.py     # on-the-fly replanning demo (plots + animation)
python examples/demo_velocities.py # nonzero start/end velocity demo
python examples/demo_replan.py --save out/   # headless PNG export
```

> `scipy` is used for the C² tridiagonal solve when installed; a pure-numpy
> Thomas-algorithm fallback keeps the code running without it.

## Design notes

- Obstacles are inflated once (`robot_radius + margin`) and reused upstream of
  both the planner grid and the post-fit collision check.
- The spline/profiler modules are dependency-light and mirror the structure a
  future Java port would use.
- The demo prints the wall-clock time of each `generate()`/`replan()` call —
  that is the real "fast enough for a match?" number.
- Heading is interpolated with an unwrapped-angle spline; pass
  `heading_mode="ramp"` to make the robot spin continuously while driving
  straight (the swerve-specific payoff shown in the demo).
- Nonzero start/end velocity vectors are supported end to end: the spline
  leaves/arrives tangent to them (scaled to the chord so the curve stays
  well-shaped) and the profile starts/ends at the corresponding speeds
  instead of braking to zero — see `examples/demo_velocities.py`.
- Polygon inflation is exact for convex polygons, approximate for concave.
- Two global planners, same interface: `AStarPlanner` (full re-plan every
  call) and `DStarLitePlanner` (incremental — `set_obstacles()` updates only
  the changed edges, `plan()` re-expands only the invalidated region). Both
  track `last_expansions` so you can see the difference; `python
  examples/demo_replan.py --planner dstar` demonstrates it.

## Replanning semantics

`replan(current_state, goal, ...)` is identical to `generate()` but the
`current_state` **must come from odometry, not the original start** — that is
the "hot-swap continuity" requirement: the new trajectory starts exactly where
the robot actually is, with its current velocity, heading, and angular rate.
