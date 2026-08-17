"""Global obstacle-aware planning: a discretized field, A* search, D* Lite
incremental replanning, and line-of-sight path simplification.

A* is the simple baseline; ``DStarLitePlanner`` is a drop-in swap that keeps
its priority queue and g/rhs cost estimates across calls, so on an obstacle-set
change only the invalidated region gets re-expanded instead of the whole
search. Both expose the same public interface (``plan`` / ``simplify`` /
``set_obstacles`` / ``inflated_obstacles``) and track ``last_expansions``.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from .geometry import Obstacle, Vector2d


class NoPathError(RuntimeError):
    """Raised when the planner cannot find a route between start and goal."""


_NEIGHBORS = [
    (dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if not (dx == 0 and dy == 0)
]


class Field:
    """2D occupancy grid over the field. ``grid[j, i] == True`` means blocked
    (row j is the y axis, column i is the x axis)."""

    def __init__(self, width_m: float, height_m: float, cell_size_m: float):
        if width_m <= 0 or height_m <= 0 or cell_size_m <= 0:
            raise ValueError("field dimensions and cell size must be positive")
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.cell_size_m = float(cell_size_m)
        self.nx = max(1, int(round(self.width_m / self.cell_size_m)))
        self.ny = max(1, int(round(self.height_m / self.cell_size_m)))
        self.grid = np.zeros((self.ny, self.nx), dtype=bool)

    def rasterize_obstacles(self, obstacles: list[Obstacle]) -> None:
        """Mark cells blocked if their center or any corner is inside an
        obstacle (conservative, reduces diagonal corner clipping)."""
        self.grid.fill(False)
        cell = self.cell_size_m
        for j in range(self.ny):
            y0 = j * cell
            for i in range(self.nx):
                x0 = i * cell
                probe = [
                    Vector2d(x0 + cell * 0.5, y0 + cell * 0.5),  # center
                    Vector2d(x0, y0),
                    Vector2d(x0 + cell, y0),
                    Vector2d(x0, y0 + cell),
                    Vector2d(x0 + cell, y0 + cell),
                ]
                if any(o.contains(p) for o in obstacles for p in probe):
                    self.grid[j, i] = True

    def in_bounds(self, i: int, j: int) -> bool:
        return 0 <= i < self.nx and 0 <= j < self.ny

    def is_blocked(self, i: int, j: int) -> bool:
        return not self.in_bounds(i, j) or bool(self.grid[j, i])

    def world_to_cell(self, p: Vector2d) -> tuple[int, int]:
        return int(math.floor(p.x / self.cell_size_m)), int(
            math.floor(p.y / self.cell_size_m)
        )

    def cell_to_world(self, i: int, j: int) -> Vector2d:
        return Vector2d(
            (i + 0.5) * self.cell_size_m, (j + 0.5) * self.cell_size_m
        )

    def contains(self, p: Vector2d) -> bool:
        return 0.0 <= p.x <= self.width_m and 0.0 <= p.y <= self.height_m


class _PlannerBase:
    """Shared grid-planner machinery: obstacle inflation + occupancy grid,
    plus line-of-sight path simplification."""

    def __init__(
        self,
        field: Field,
        obstacles: list[Obstacle],
        robot_radius: float,
        margin: float = 0.15,
    ):
        self.field = field
        self.robot_radius = float(robot_radius)
        self.margin = float(margin)
        self.obstacles = list(obstacles)
        self._inflated = [o.inflate(self.robot_radius + self.margin) for o in obstacles]
        self.field.rasterize_obstacles(self._inflated)

    def set_obstacles(self, obstacles: list[Obstacle]) -> None:
        """Replace the obstacle set and re-rasterize the occupancy grid."""
        self.obstacles = list(obstacles)
        self._inflated = [o.inflate(self.robot_radius + self.margin) for o in obstacles]
        self.field.rasterize_obstacles(self._inflated)

    def inflated_obstacles(self) -> list[Obstacle]:
        return list(self._inflated)

    # -- simplification -----------------------------------------------------

    def simplify(self, path: list[Vector2d], step: float = 0.05) -> list[Vector2d]:
        """Greedy line-of-sight pruning: drop waypoints whenever the straight
        line between the last kept point and the candidate stays clear of all
        inflated obstacles. Cuts grid staircasing down to true turning points."""
        if len(path) <= 2:
            return list(path)
        kept = [path[0]]
        for i in range(1, len(path)):
            if self._line_clear(kept[-1], path[i], step):
                continue
            prev = path[i - 1]
            if prev != kept[-1]:
                kept.append(prev)
        if kept[-1] != path[-1]:
            kept.append(path[-1])
        return kept

    def _line_clear(self, a: Vector2d, b: Vector2d, step: float) -> bool:
        dist = a.distance_to(b)
        if dist < 1e-9:
            return True
        n = max(2, int(math.ceil(dist / step)))
        for k in range(1, n):
            p = a + (b - a) * (k / n)
            if any(o.contains(p) for o in self._inflated):
                return False
        return True

    @staticmethod
    def _clamp_cell(i: int, j: int, field: Field) -> tuple[int, int]:
        return (
            min(max(i, 0), field.nx - 1),
            min(max(j, 0), field.ny - 1),
        )


class AStarPlanner(_PlannerBase):
    """8-connected grid A* with Euclidean heuristic."""

    def __init__(
        self,
        field: Field,
        obstacles: list[Obstacle],
        robot_radius: float,
        margin: float = 0.15,
    ):
        super().__init__(field, obstacles, robot_radius, margin)
        self.last_expansions = 0

    def plan(self, start: Vector2d, goal: Vector2d) -> list[Vector2d]:
        """A* over the cell grid; returns waypoints as world points with the
        exact start/goal as the endpoints."""
        if not self.field.contains(start) or not self.field.contains(goal):
            raise NoPathError("start and goal must be inside the field")
        si, sj = self._clamp_cell(*self.field.world_to_cell(start), self.field)
        gi, gj = self._clamp_cell(*self.field.world_to_cell(goal), self.field)
        if (si, sj) == (gi, gj):
            return [self.field.cell_to_world(si, sj)]
        if self.field.is_blocked(si, sj) or self.field.is_blocked(gi, gj):
            raise NoPathError("start or goal cell is blocked")

        start_cell = (si, sj)
        goal_cell = (gi, gj)
        g_score = {start_cell: 0.0}
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        counter = 0
        open_heap = [(self._heuristic(si, sj, gi, gj), counter, 0.0, start_cell)]
        self.last_expansions = 0
        while open_heap:
            _, _, g, current = heapq.heappop(open_heap)
            if g > g_score.get(current, math.inf):
                continue  # stale entry
            self.last_expansions += 1
            if current == goal_cell:
                return self._reconstruct(came_from, current, start, goal)
            ci, cj = current
            for di, dj in _NEIGHBORS:
                ni, nj = ci + di, cj + dj
                if self.field.is_blocked(ni, nj):
                    continue
                nbr = (ni, nj)
                step_cost = math.hypot(di, dj) * self.field.cell_size_m
                tentative = g_score[current] + step_cost
                if tentative < g_score.get(nbr, math.inf):
                    g_score[nbr] = tentative
                    came_from[nbr] = current
                    counter += 1
                    f = tentative + self._heuristic(ni, nj, gi, gj)
                    heapq.heappush(open_heap, (f, counter, tentative, nbr))
        raise NoPathError("no obstacle-free path found")

    def _heuristic(self, i: int, j: int, gi: int, gj: int) -> float:
        return math.hypot(gi - i, gj - j) * self.field.cell_size_m

    def _reconstruct(self, came_from, goal_cell, start: Vector2d, goal: Vector2d):
        cells = [goal_cell]
        while cells[-1] in came_from:
            cells.append(came_from[cells[-1]])
        cells.reverse()
        pts = [Vector2d(start.x, start.y)]
        pts.extend(self.field.cell_to_world(i, j) for i, j in cells[1:-1])
        pts.append(Vector2d(goal.x, goal.y))
        return pts


class _LazyMinHeap:
    """Priority queue with lazy deletion: ``_keys`` mirrors the heap entries,
    and stale entries (superseded by a newer key for the same node) are
    discarded when they surface at the top."""

    def __init__(self):
        self._heap: list[tuple[float, float, int, tuple[int, int]]] = []
        self._keys: dict[tuple[int, int], tuple[float, float]] = {}
        self._counter = 0

    def __contains__(self, node) -> bool:
        return node in self._keys

    def insert(self, node, key: tuple[float, float]) -> None:
        self._keys[node] = key
        heapq.heappush(self._heap, (key[0], key[1], self._counter, node))
        self._counter += 1

    def remove(self, node) -> None:
        self._keys.pop(node, None)

    def top_key(self) -> tuple[float, float]:
        while self._heap:
            k1, k2, _, node = self._heap[0]
            if node in self._keys and self._keys[node] == (k1, k2):
                return (k1, k2)
            heapq.heappop(self._heap)
        return (math.inf, math.inf)

    def pop(self) -> tuple[int, int]:
        while self._heap:
            k1, k2, _, node = heapq.heappop(self._heap)
            if node in self._keys and self._keys[node] == (k1, k2):
                del self._keys[node]
                return node
        raise KeyError("pop from an empty heap")


class DStarLitePlanner(_PlannerBase):
    """Incremental replanning via D* Lite (Koenig & Likhachev 2002).

    Same public interface as ``AStarPlanner``, so it is a drop-in swap. Unlike
    A*, the g/rhs cost estimates and the priority queue survive across calls:
    ``set_obstacles()`` processes only the edges whose cost changed, and the
    next ``plan()`` re-expands just the invalidated region instead of clearing
    the whole search.

    The search runs backward from the goal toward the current start cell; the
    heuristic is the Euclidean distance to the start, which stays consistent
    as edges are removed/restored. ``plan()`` re-initializes the search only
    when the goal cell changes.
    """

    def __init__(
        self,
        field: Field,
        obstacles: list[Obstacle],
        robot_radius: float,
        margin: float = 0.15,
    ):
        super().__init__(field, obstacles, robot_radius, margin)
        self._g: dict[tuple[int, int], float] = {}
        self._rhs: dict[tuple[int, int], float] = {}
        self._queue = _LazyMinHeap()
        self._s_start: tuple[int, int] | None = None
        self._s_goal: tuple[int, int] | None = None
        self.last_expansions = 0

    # -- obstacle management (incremental) ----------------------------------

    def set_obstacles(self, obstacles: list[Obstacle]) -> None:
        old_grid = self.field.grid.copy()
        super().set_obstacles(obstacles)
        if self._s_goal is None:
            return  # no active search to update yet
        new_grid = self.field.grid
        # Only the cells that changed state affect the graph, and an incident
        # edge changes cost exactly when the neighbor is free (if the neighbor
        # is blocked the edge stays infinite in both grids). Collect the
        # affected tails once, then re-key each once — UpdateVertex recomputes
        # rhs from scratch, so per-edge updates would be redundant work.
        to_update: set[tuple[int, int]] = set()
        for j, i in np.argwhere(old_grid != new_grid):
            cell = (int(i), int(j))
            for di, dj in _NEIGHBORS:
                ni, nj = cell[0] + di, cell[1] + dj
                if not self.field.in_bounds(ni, nj):
                    continue
                if not new_grid[nj, ni]:  # free neighbor: edge cost changed
                    to_update.add(cell)
                    to_update.add((ni, nj))
        for u in to_update:
            if u != self._s_goal:
                self._update_vertex(u)

    # -- graph helpers ------------------------------------------------------

    def _edge_cost(self, u: tuple[int, int], v: tuple[int, int]) -> float:
        if self.field.is_blocked(u[0], u[1]) or self.field.is_blocked(v[0], v[1]):
            return math.inf
        return math.hypot(u[0] - v[0], u[1] - v[1]) * self.field.cell_size_m

    def _successors(self, u: tuple[int, int]):
        i, j = u
        for di, dj in _NEIGHBORS:
            ni, nj = i + di, j + dj
            if self.field.in_bounds(ni, nj):
                yield (ni, nj)

    def _predecessors(self, u: tuple[int, int]):
        return self._successors(u)  # undirected grid: successors == predecessors

    def _h(self, u: tuple[int, int]) -> float:
        si, sj = self._s_start
        return math.hypot(u[0] - si, u[1] - sj) * self.field.cell_size_m

    def _calculate_key(self, u: tuple[int, int]) -> tuple[float, float]:
        g = self._g.get(u, math.inf)
        rhs = self._rhs.get(u, math.inf)
        return (min(g, rhs) + self._h(u), min(g, rhs))

    @staticmethod
    def _key_less(a: tuple[float, float], b: tuple[float, float], eps: float = 1e-9):
        """Lexicographic key comparison with an epsilon band on the dominating
        component. Cells on the straight start-goal line have g + h exactly
        equal to key(s_start)[0] in exact arithmetic, so float rounding would
        otherwise terminate the search early and leave stale g values queued.
        Treating near-equal first components as ties and falling through to
        the second component keeps the search running (extra work is always
        safe; terminating early is not)."""
        if a[0] < b[0] - eps:
            return True
        if a[0] <= b[0] + eps:
            return a[1] < b[1]
        return False

    # -- D* Lite core -------------------------------------------------------

    def _initialize(self, goal_cell: tuple[int, int]) -> None:
        self._g = {}
        self._rhs = {}
        self._queue = _LazyMinHeap()
        self._s_goal = goal_cell
        self._rhs[goal_cell] = 0.0
        self._queue.insert(goal_cell, self._calculate_key(goal_cell))

    def _update_vertex(self, u: tuple[int, int]) -> None:
        """Recompute rhs(u) = min over successors (c + g) and re-key the node.
        The goal's rhs is pinned at 0. This is the LPA*/D* Lite formulation:
        every update recomputes rhs from the current successor g values, so
        changed edges simply need to trigger an UpdateVertex on their tail."""
        if u != self._s_goal:
            rhs = math.inf
            for s in self._successors(u):
                c = self._edge_cost(u, s)
                if math.isinf(c):
                    continue
                rhs = min(rhs, c + self._g.get(s, math.inf))
            self._rhs[u] = rhs
        if self._g.get(u, math.inf) != self._rhs.get(u, math.inf):
            self._queue.insert(u, self._calculate_key(u))  # (re-)key; old entry goes stale
        elif u in self._queue:
            self._queue.remove(u)

    def _compute_shortest_path(self) -> None:
        self.last_expansions = 0
        while True:
            top = self._queue.top_key()
            key_start = self._calculate_key(self._s_start)
            rhs_start = self._rhs.get(self._s_start, math.inf)
            g_start = self._g.get(self._s_start, math.inf)
            if not (self._key_less(top, key_start) or abs(rhs_start - g_start) > 1e-9):
                break
            k_old = top
            u = self._queue.pop()
            self.last_expansions += 1
            k_new = self._calculate_key(u)
            if self._key_less(k_old, k_new):  # key went stale (e.g. start moved): re-insert
                self._queue.insert(u, k_new)
            elif self._g.get(u, math.inf) > self._rhs.get(u, math.inf):
                self._g[u] = self._rhs.get(u, math.inf)
                for s in self._predecessors(u):
                    self._update_vertex(s)
            else:  # g(u) <= rhs(u): over-consistent, raise g to re-propagate
                self._g[u] = math.inf
                for s in list(self._predecessors(u)) + [u]:
                    self._update_vertex(s)

    def _rekey_queue(self) -> None:
        """Rebuild the priority queue with keys recomputed under the current
        start cell (the h heuristic depends on it)."""
        nodes = list(self._queue._keys)
        self._queue = _LazyMinHeap()
        for node in nodes:
            self._queue.insert(node, self._calculate_key(node))

    def _follow_path(
        self, start_cell: tuple[int, int], goal_cell: tuple[int, int]
    ) -> list[tuple[int, int]]:
        cells = [start_cell]
        current = start_cell
        guard = self.field.nx * self.field.ny + 1
        while current != goal_cell:
            best, best_val = None, math.inf
            for succ in self._successors(current):
                c = self._edge_cost(current, succ)
                if math.isinf(c):
                    continue
                val = c + self._g.get(succ, math.inf)
                if val < best_val:
                    best, best_val = succ, val
            if best is None or math.isinf(best_val):
                raise NoPathError("no obstacle-free path found")
            current = best
            cells.append(current)
            guard -= 1
            if guard <= 0:
                raise NoPathError("path following did not terminate")
        return cells

    # -- public API ---------------------------------------------------------

    def plan(self, start: Vector2d, goal: Vector2d) -> list[Vector2d]:
        """Incremental D* Lite search. Keeps the g/rhs state and priority
        queue from previous calls when the goal cell is unchanged; only the
        changed edges (applied via ``set_obstacles``) are re-expanded."""
        if not self.field.contains(start) or not self.field.contains(goal):
            raise NoPathError("start and goal must be inside the field")
        si, sj = self._clamp_cell(*self.field.world_to_cell(start), self.field)
        gi, gj = self._clamp_cell(*self.field.world_to_cell(goal), self.field)
        start_cell, goal_cell = (si, sj), (gi, gj)
        if start_cell == goal_cell:
            return [self.field.cell_to_world(si, sj)]
        if self.field.is_blocked(si, sj) or self.field.is_blocked(gi, gj):
            raise NoPathError("start or goal cell is blocked")

        self._s_start = start_cell
        if self._s_goal != goal_cell:
            self._initialize(goal_cell)  # fresh search for a new goal
        else:
            # The start cell may have moved, which changes the h heuristic for
            # every cell. Queue keys computed under the old h can be stale and
            # (crucially) larger than they should be, letting the search
            # terminate early with stale g values that break path following.
            self._rekey_queue()
        self._compute_shortest_path()
        if math.isinf(self._rhs.get(start_cell, math.inf)):
            raise NoPathError("no obstacle-free path found")
        cells = self._follow_path(start_cell, goal_cell)
        pts = [Vector2d(start.x, start.y)]
        pts.extend(self.field.cell_to_world(i, j) for i, j in cells[1:-1])
        pts.append(Vector2d(goal.x, goal.y))
        return pts
