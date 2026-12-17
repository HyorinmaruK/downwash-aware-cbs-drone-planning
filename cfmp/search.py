"""Space-time A* (paper Sec. IV).

This is the A* of the course activity (me570_graph.Graph.search, Ver. 2: an
open queue ordered by f = g + h, backpointers, stop when the goal is popped),
run over states (voxel, time) instead of graph nodes. Every move, waits
included, costs one step, so g is the time and h is the exact grid distance to
the goal. Because g is fixed by the time, a state never needs reopening.
"""
import heapq
import time

import numpy as np

from .geometry import ACTIONS, HOVER_DZ, REACH, STEP, WAIT


class Timeout(Exception):
    """Raised when a planner passes its wall-clock deadline."""


class Grid:
    """Voxel grid with C-order indices v = (x * Y + y) * Z + z and the moves
    (action, next voxel) available from every free voxel."""

    def __init__(self, free):
        self.free, self.shape = free, free.shape
        X, Y, Z = free.shape
        self.nv, self.nz, self._yz = free.size, Z, Y * Z
        self.coords = np.indices(free.shape).reshape(3, -1).T.astype(np.int16)
        self.succ = [[] for _ in range(self.nv)]
        idx = np.arange(self.nv).reshape(free.shape)
        for a, delta in enumerate(ACTIONS):
            src = tuple(slice(max(0, -d), n - max(0, d)) for d, n in zip(delta, free.shape))
            dst = tuple(slice(max(0, d), n - max(0, -d)) for d, n in zip(delta, free.shape))
            ok = free[src] & free[dst]
            for v, w in zip(idx[src][ok].tolist(), idx[dst][ok].tolist()):
                self.succ[v].append((a, w))
        # moves along an axis of size 1 cannot occur, and on a one-layer map (Z = 1) a vertical
        # move would have the same index step as a move in y, so they are left out
        self._action = {dx * Y * Z + dy * Z + dz: a for a, (dx, dy, dz) in enumerate(ACTIONS)
                        if all(n > 1 or m == 0 for m, n in zip((dx, dy, dz), free.shape))}
        # conflicting[aj]: offsets (from a drone taking aj) and actions of another drone that conflict
        k = np.array(REACH)
        self.conflicting = [[(*(o - k).tolist(), int(ai)) for *o, ai in np.argwhere(STEP[..., :, aj])]
                            for aj in range(len(ACTIONS))]

    def index(self, xyz):
        x, y, z = xyz
        return (x * self.shape[1] + y) * self.nz + z

    def xyz(self, v):
        x, r = divmod(v, self._yz)
        return (x, *divmod(r, self.nz))

    def action(self, v, w):
        return self._action[w - v]


class Reservations:
    """Moves that the paths of higher-priority drones forbid. A move is
    (step t, voxel v, action a). A reserved drone waits at its goal for ever
    after it arrives, which forbids some moves at every later step."""

    def __init__(self, grid):
        self.grid = grid
        self.timed = set()        # (t * nv + v) * 7 + a
        self.forever = {}         # v * 7 + a -> first step from which the move is forbidden
        self.last_wait = {}       # v -> last step at which waiting at v is forbidden

    def add(self, path):
        g, (X, Y, Z) = self.grid, self.grid.shape
        for t, w in enumerate(path):
            last = t == len(path) - 1
            x, y, z = g.xyz(w)
            for dx, dy, dz, ai in g.conflicting[WAIT if last else g.action(w, path[t + 1])]:
                u, s, r = x + dx, y + dy, z + dz
                if not (0 <= u < X and 0 <= s < Y and 0 <= r < Z):
                    continue
                v = (u * Y + s) * Z + r
                if last:
                    key = v * 7 + ai
                    self.forever[key] = min(self.forever.get(key, t), t)
                else:
                    self.timed.add((t * g.nv + v) * 7 + ai)
                    if ai == WAIT:
                        self.last_wait[v] = max(self.last_wait.get(v, -1), t)

    def blocks(self, t, v, a):
        return ((t * self.grid.nv + v) * 7 + a in self.timed
                or self.forever.get(v * 7 + a, t + 1) <= t)


def astar(grid, start, goal, dist, *, horizon=600, blocked=None, vcons=frozenset(),
          mcons=frozenset(), cat=None, deadline=None, max_expansions=300_000):
    """Earliest-arrival path from `start` to `goal` as a list of voxel indices,
    or None. `dist` lists the grid distance to the goal (-1: unreachable);
    `blocked` holds reserved paths; `vcons` and `mcons` are CBS constraints,
    keys t * nv + v (vertex) and (t * nv + v) * 7 + a (move); `cat(t, v)`
    counts other drones near v at time t and breaks ties between equal f."""
    nv = grid.nv
    t_stop = _stop_time(nv, goal, vcons, mcons, blocked)
    if t_stop is None or dist[start] < 0:
        return None
    parent = {start: -1}          # state s = t * nv + v -> previous state
    queue = [(dist[start], 0, dist[start], 0, start)]       # (f, cat count, h, t, v)
    for expanded in range(1, max_expansions + 1):
        if not queue:
            return None
        _, c, _, t, v = heapq.heappop(queue)
        s = t * nv + v
        if v == goal and t >= t_stop:
            path = []
            while s != -1:
                path.append(s % nv)
                s = parent[s]
            return path[::-1]
        if expanded % 4096 == 0 and deadline is not None and time.monotonic() > deadline:
            raise Timeout
        if t >= horizon:
            continue
        for a, w in grid.succ[v]:
            s1 = s + nv + w - v
            if s1 in parent or s * 7 + a in mcons or s1 in vcons:
                continue
            if blocked is not None and blocked.blocks(t, v, a):
                continue
            h1 = dist[w]
            if h1 >= 0:
                parent[s1] = s
                heapq.heappush(queue, (t + 1 + h1, c + (cat(t + 1, w) if cat else 0), h1, t + 1, w))
    return None


def _stop_time(nv, goal, vcons, mcons, blocked):
    """Earliest time from which a drone may wait at its goal for ever, or None if never."""
    t_stop = 0
    for key in vcons:
        t, v = divmod(key, nv)
        if v == goal:
            t_stop = max(t_stop, t + 1)
    for key in mcons:
        (t, v), a = divmod(key // 7, nv), key % 7
        if v == goal and a == WAIT:
            t_stop = max(t_stop, t + 1)
    if blocked is not None:
        if goal * 7 + WAIT in blocked.forever:
            return None
        t_stop = max(t_stop, blocked.last_wait.get(goal, -1) + 1)
    return t_stop


def focal_search(grid, start, goal, dist, w, *, horizon=600, vcons=frozenset(),
                 mcons=frozenset(), cat=None, deadline=None, max_expansions=300_000):
    """Low level of ECBS: focal search over (voxel, time) states. Among the open
    states with f <= w * f_min it expands the one with the fewest conflicts so
    far (counted by `cat`). Returns (path, f_min): the path costs at most
    w * f_min, and f_min, the smallest f still open when the goal is reached,
    is a lower bound on the cost of an optimal path. (None, None) if none."""
    nv = grid.nv
    t_stop = _stop_time(nv, goal, vcons, mcons, None)
    if t_stop is None or dist[start] < 0:
        return None, None
    parent, closed = {start: -1}, set()
    buckets, open_count, f_heap = {}, {}, []        # open states by integer f

    def add(f, entry):
        buckets.setdefault(f, []).append(entry)
        if not open_count.get(f):                       # f is (again) the f of an open state
            heapq.heappush(f_heap, f)
        open_count[f] = open_count.get(f, 0) + 1

    f0 = dist[start]
    add(f0, (0, f0, f0, 0, start))
    focal, f_min = [(0, f0, f0, 0, start)], f0
    for expanded in range(1, max_expansions + 1):
        if not focal:
            return None, None
        c, f, h, t, v = heapq.heappop(focal)
        s = t * nv + v
        closed.add(s)
        open_count[f] -= 1
        while f_heap and open_count[f_heap[0]] == 0:
            heapq.heappop(f_heap)
        if v == goal and t >= t_stop:
            path = []
            while s != -1:
                path.append(s % nv)
                s = parent[s]
            return path[::-1], f_min
        if expanded % 4096 == 0 and deadline is not None and time.monotonic() > deadline:
            raise Timeout
        if t < horizon:
            bound = int(w * f_min + 1e-9)
            for a, u in grid.succ[v]:
                s1 = s + nv + u - v
                if s1 in parent or s * 7 + a in mcons or s1 in vcons or dist[u] < 0:
                    continue
                parent[s1] = s
                h1 = dist[u]
                entry = (c + (cat(t + 1, u) if cat else 0), t + 1 + h1, h1, t + 1, u)
                add(entry[1], entry)
                if entry[1] <= bound:
                    heapq.heappush(focal, entry)
        if f_heap and f_heap[0] > f_min:                # the lower bound rose: admit states into focal
            old, f_min = int(w * f_min + 1e-9), f_heap[0]
            for g in range(old + 1, int(w * f_min + 1e-9) + 1):
                for entry in buckets.get(g, ()):
                    if entry[3] * nv + entry[4] not in closed:
                        heapq.heappush(focal, entry)
    return None, None


def make_cat(grid, paths):
    """Conflict avoidance table: cat(t, v) counts the drones of `paths` that are
    in the voxel column of v at time t and within the downwash exclusion of v."""
    if not paths:
        return None
    nz, T = grid.nz, max(map(len, paths))
    table = {}
    for p in paths:
        for t in range(T):
            w = p[min(t, len(p) - 1)]
            table.setdefault((t, w // nz), []).append(w % nz)

    def cat(t, v):
        zs = table.get((min(t, T - 1), v // nz))
        return sum(abs(v % nz - z) <= HOVER_DZ for z in zs) if zs else 0
    return cat
