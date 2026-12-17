"""Collision checking between drones (paper Sec. III).

A drone is the axis-aligned ellipsoid E = diag(R, R, RZ); two drones are
separated when ||E^-1 (p_i - p_j)|| >= 2 (Eq. 1). Within a time step both move
linearly, so the minimum of that norm over the step has a closed form (Eq. 2).
On the voxel grid only a few relative offsets and action pairs can conflict,
so the test is evaluated once into lookup tables that every planner uses.
"""
import itertools

import numpy as np

H, R, RZ = 0.5, 0.2, 0.6          # voxel side, horizontal and vertical drone radii (m)
DT = 0.5                          # time step (s)
ACTIONS = ((0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
WAIT = 0
REACH = (2, 2, 4)                 # start-of-step offsets (voxels) beyond which no step conflicts
_INV = np.array([1 / R, 1 / R, 1 / RZ])
_K = np.array(REACH)


def min_sep_sq(d0, d1):
    """Minimum over alpha in [0, 1] of ||E^-1 (d0 + alpha (d1 - d0))||^2 (offsets in metres)."""
    s0 = np.asarray(d0, float) * _INV
    sd = np.asarray(d1, float) * _INV - s0
    den = sd @ sd
    a = 0.0 if den == 0 else min(1.0, max(0.0, -(s0 @ sd) / den))
    s = s0 + a * sd
    return float(s @ s)


def _tables():
    """VERTEX[o]: drones hovering at voxel offset o conflict.
    STEP[o, ai, aj]: drone i, at offset o from drone j when the step starts,
    conflicts with j during a step in which i takes action ai and j takes aj."""
    shape = tuple(2 * k + 1 for k in REACH)
    vertex, step = np.zeros(shape, bool), np.zeros(shape + (7, 7), bool)
    moves = np.array(ACTIONS, float) * H
    for off in itertools.product(*(range(-k, k + 1) for k in REACH)):
        idx = tuple(np.add(off, REACH))
        d0 = np.array(off, float) * H
        vertex[idx] = min_sep_sq(d0, d0) < 4
        for ai, aj in itertools.product(range(7), repeat=2):
            step[idx + (ai, aj)] = min_sep_sq(d0, d0 + moves[ai] - moves[aj]) < 4
    return vertex, step


VERTEX, STEP = _tables()
_hover = np.argwhere(VERTEX) - _K
assert (_hover[:, :2] == 0).all(), "hovering drones conflict only within one voxel column"
HOVER_DZ = int(np.abs(_hover[:, 2]).max())   # 2: a drone excludes two voxels above and below

# action index of a unit displacement coded as (dx + 1) * 9 + (dy + 1) * 3 + (dz + 1)
ACTION_OF = np.full(27, -1, np.int8)
for _a, (_x, _y, _z) in enumerate(ACTIONS):
    ACTION_OF[(_x + 1) * 9 + (_y + 1) * 3 + _z + 1] = _a


def actions(P):
    """Action indices, shape (n, T), of voxel positions P of shape (n, T + 1, 3)."""
    d = np.diff(P.astype(np.int8), axis=1) + 1
    return ACTION_OF[d[..., 0] * 9 + d[..., 1] * 3 + d[..., 2]]


def step_conflicts(P, A, Q=None, B=None):
    """C[i, j, t] is True when drone i (positions P, actions A) and drone j
    (positions Q, actions B) conflict during step t. Without Q the drones of P
    are checked against each other, ignoring i == j."""
    same = Q is None
    if same:
        Q, B = P, A
    d = P[:, None, :-1] - Q[None, :, :-1]          # voxel offsets at the start of each step
    near = (np.abs(d) <= _K).all(-1)
    if same:
        near[np.arange(len(P)), np.arange(len(P))] = False
    i, j, t = np.nonzero(near)
    o = d[i, j, t] + _K
    out = np.zeros(near.shape, bool)
    out[i, j, t] = STEP[o[:, 0], o[:, 1], o[:, 2], A[i, t], B[j, t]]
    return out
