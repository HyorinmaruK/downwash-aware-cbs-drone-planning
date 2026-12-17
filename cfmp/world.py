"""Voxel maps, grid distances and start-goal sampling (paper Sec. VI)."""
from dataclasses import dataclass

import numpy as np

from .geometry import REACH, VERTEX

SHAPE = (60, 60, 20)              # 30 x 30 x 10 m at 0.5 m per voxel


def make_map(family, density, rng, shape=SHAPE):
    """Free-voxel mask of one map from `family` with the given obstacle density."""
    occ = np.zeros(shape, bool)
    X, Y, Z = shape
    if family == "warehouse":
        # racks 2 m deep, 2 m aisles, a 2 m cross-aisle every 10 m; the height sets the density
        foot = np.outer(np.arange(X) % 8 >= 4, np.arange(Y) % 20 >= 4)
        height = min(Z - 4, round(density * Z / foot.mean()))     # keep 2 m below the ceiling
        occ[foot, :height] = True
        return ~occ
    while occ.mean() < density:
        if family == "random":            # 1 m cubes anywhere
            size = np.array([2, 2, 2])
            lo = rng.integers(0, np.array(shape) - size + 1)
        elif family == "urban":           # ground-anchored columns, 1-4 m wide and 2-10 m tall
            side = rng.integers(2, 9)
            size = np.array([side, side, rng.integers(4, Z + 1)])
            lo = np.append(rng.integers(0, [X - side + 1, Y - side + 1]), 0)
        else:
            raise ValueError(f"unknown map family {family!r}")
        occ[tuple(slice(a, a + s) for a, s in zip(lo, size))] = True
    return ~occ


def _grow(m):
    """m dilated by one voxel along each axis."""
    g = m.copy()
    g[1:] |= m[:-1]
    g[:-1] |= m[1:]
    g[:, 1:] |= m[:, :-1]
    g[:, :-1] |= m[:, 1:]
    g[:, :, 1:] |= m[:, :, :-1]
    g[:, :, :-1] |= m[:, :, 1:]
    return g


def distances(free, source):
    """Breadth-first-search distance in steps from voxel `source`; -1 where unreachable."""
    dist = np.full(free.shape, -1, np.int32)
    front = np.zeros(free.shape, bool)
    front[tuple(source)] = True
    seen, d = front.copy(), 0
    while front.any():
        dist[front] = d
        front = _grow(front) & free & ~seen
        seen |= front
        d += 1
    return dist


def largest_component(free):
    """The largest 6-connected set of free voxels."""
    rest, best = free.copy(), np.zeros_like(free)
    while rest.sum() > best.sum():
        comp = distances(free, np.argwhere(rest)[0]) >= 0
        rest &= ~comp
        if comp.sum() > best.sum():
            best = comp
    return best


@dataclass
class Instance:
    """A map cut to its largest free component, with ordered start-goal pairs."""
    free: np.ndarray
    starts: list
    goals: list


def _hover_conflict(p, others):
    """True when a drone hovering at voxel p conflicts with one hovering at any of `others`."""
    k = np.array(REACH)
    return any((np.abs(d) <= k).all() and VERTEX[tuple(d + k)]
               for d in (np.subtract(p, o) for o in others))


def sample_instance(free, n, rng, min_dist=10):
    """n start-goal pairs on the largest free component of `free`: starts are
    pairwise separated, goals are pairwise separated, and every goal is at
    least `min_dist` steps from its start. Use the first N pairs for N drones."""
    comp = largest_component(free)
    cells = np.argwhere(comp)
    starts, goals = [], []
    while len(starts) < n:
        g = tuple(int(c) for c in cells[rng.integers(len(cells))])
        if _hover_conflict(g, goals):
            continue
        far = cells[distances(comp, g)[tuple(cells.T)] >= min_dist]
        for s in far[rng.permutation(len(far))[:50]]:
            s = tuple(int(c) for c in s)
            if not _hover_conflict(s, starts):
                starts.append(s)
                goals.append(g)
                break
    return Instance(comp, starts, goals)
