"""Smooth trajectories for the discrete plans, re-verified in continuous time (paper Sec. V).

A plan moves every drone between voxel centers in synchronized steps of DT seconds. The
trajectory layer keeps that path and that schedule and changes only how a drone moves
within a step: on step t it follows the straight segment from p(t) to p(t+1) with a
quintic time scaling s(tau), tau in [0, 1], that leaves p(t) with normalized speed
sigma(t), reaches p(t+1) with speed sigma(t+1), and has zero acceleration at both ends.
A drone keeps full speed (sigma = 1) through a waypoint where it continues straight and
stops (sigma = 0) at every turn, wait, start and goal, so each trajectory is twice
continuously differentiable and stays on the planned segments, which keep a clearance
of at least h/2 > r from every obstacle.

Two drones that use the same scaling on a step, or of which one waits, keep the relative
path of the piecewise-linear plan, which the planners verified with Eq. (2). Only pairs
that both move with different scalings can come closer. For those the scaled distance
||E^-1 (p_i - p_j)|| is sampled at K + 1 points of the step and bounded between samples
by its Lipschitz constant, which certifies the whole interval. Where the certified bound
falls below 2, both drones stop at both ends of that step, which gives them the same
scaling there. The repair repeats until every step is certified; it ends at the latest
when every drone stops at every waypoint, where all drones share one scaling and the
trajectory has the relative paths of the verified plan.

The final trajectories are then re-verified on their own, without relying on the planners'
check: every pair of nearby drones on every step, exactly (closed form) where the relative
motion is a straight segment traversed once, that is, when both drones use the same scaling
or one of them waits, and with the certified bound otherwise, refined with 16 times more
samples where the bound is within the sampling slack of 2.
"""
import numpy as np
from numpy.polynomial import polynomial as poly

from .geometry import DT, H

V_LIMIT, A_LIMIT = 3.0, 6.0      # m/s and m/s^2: speed and acceleration limits of a small quadrotor
SAMPLES = 128                    # samples per step for the certified check

# Quintic Hermite scalings with s(0) = 0, s(1) = 1, s'(0) = a, s'(1) = b, s''(0) = s''(1) = 0,
# indexed by 2a + b for a, b in {0, 1}; coefficients of tau^0 .. tau^5.
_H01 = np.array([0, 0, 0, 10, -15, 6], float)
_H10 = np.array([0, 1, 0, -6, 8, -3], float)
_H11 = np.array([0, 0, 0, -4, 7, -3], float)
COEF = np.array([_H01 + a * _H10 + b * _H11 for a in (0, 1) for b in (0, 1)])


def _max_abs_on_unit(c):
    """Largest |p(tau)| over [0, 1] of the polynomial with coefficients c, at its critical points."""
    crit = [x.real for x in poly.polyroots(poly.polyder(c)) if abs(x.imag) < 1e-12 and 0 <= x.real <= 1]
    return max(abs(poly.polyval(x, c)) for x in [0.0, 1.0, *crit])


SPEED = np.array([_max_abs_on_unit(poly.polyder(c)) for c in COEF])          # max |s'| per scaling
ACCEL = np.array([_max_abs_on_unit(poly.polyder(c, 2)) for c in COEF])       # max |s''| per scaling
TAU = np.linspace(0.0, 1.0, SAMPLES + 1)
S = np.array([poly.polyval(TAU, c) for c in COEF])                          # (4, SAMPLES + 1)


def position(p0, p1, a, b, tau):
    """Point at fraction tau of a step from p0 to p1 with end speeds a, b in {0, 1}."""
    return np.asarray(p0, float) + poly.polyval(tau, COEF[2 * a + b]) * (np.asarray(p1, float) - p0)


def _reach(r, rz, h):
    """Start-of-step offsets (voxels) beyond which two drones moving one voxel cannot come within
    the ellipsoid separation, whatever their timing within the step."""
    return np.array([np.ceil(2 * r / h + 2) - 1] * 2 + [np.ceil(2 * rz / h + 2) - 1])


def _uncertified(d, move, moving, sigma, r, rz, h):
    """Steps (i, j, t), i < j, whose certified lower bound on ||E^-1 (p_i - p_j)|| is below 2."""
    prof = 2 * sigma[:, :-1] + sigma[:, 1:]                       # scaling of every drone on every step
    n = len(moving)
    cand = ((np.abs(d) <= _reach(r, rz, h)).all(-1) & moving[:, None] & moving[None, :]
            & (prof[:, None] != prof[None, :]) & np.triu(np.ones((n, n), bool), 1)[:, :, None])
    i, j, t = np.nonzero(cand)
    if not len(i):
        return np.zeros((0, 3), int)
    low = lower_bound(d[i, j, t], move[i, t], move[j, t], prof[i, t], prof[j, t], h / np.array([r, r, rz]))
    bad = low < 2
    return np.stack([i[bad], j[bad], t[bad]], axis=1)


def lower_bound(d0, mi, mj, pi, pj, scale, samples=SAMPLES):
    """Certified lower bound on min over a step of ||scale * (p_i - p_j)|| for drones that start
    d0 voxels apart and move by mi, mj with scalings pi, pj: the samples, less the largest dip
    the Lipschitz constant allows between two of them."""
    s = S if samples == SAMPLES else np.array([poly.polyval(np.linspace(0, 1, samples + 1), c) for c in COEF])
    rel = d0[:, None, :] + s[pi][:, :, None] * mi[:, None, :] - s[pj][:, :, None] * mj[:, None, :]
    dist = np.linalg.norm(rel * scale, axis=-1)                    # (m, samples + 1)
    lip = SPEED[pi] * np.linalg.norm(mi * scale, axis=-1) + SPEED[pj] * np.linalg.norm(mj * scale, axis=-1)
    return ((dist[:, :-1] + dist[:, 1:]) / 2 - lip[:, None] / (2 * samples)).min(axis=1)


def segment_min(d0, rel_move, scale):
    """Exact min over alpha in [0, 1] of ||scale * (d0 + alpha rel_move)||, the closed form of Eq. (2)."""
    s0, sd = d0 * scale, rel_move * scale
    den = (sd * sd).sum(-1)
    a = np.clip(-(s0 * sd).sum(-1) / np.where(den > 0, den, 1), 0, 1)
    return np.linalg.norm(s0 + a[:, None] * sd, axis=-1)


def certify(P, sigma, r, rz, h=H):
    """Independent continuous-time check of the trajectories given by P and sigma: the smallest
    certified ||E^-1 (p_i - p_j)|| over every pair of nearby drones and every step (inf if none)."""
    P = np.asarray(P, np.int16)
    move = np.diff(P, axis=1)
    moving = (move != 0).any(-1)
    prof = 2 * sigma[:, :-1] + sigma[:, 1:]
    d = P[:, None, :-1] - P[None, :, :-1]
    n = len(P)
    near = (np.abs(d) <= _reach(r, rz, h)).all(-1) & np.triu(np.ones((n, n), bool), 1)[:, :, None]
    i, j, t = np.nonzero(near)
    if not len(i):
        return float("inf")
    scale = h / np.array([r, r, rz])
    mi, mj, d0 = move[i, t], move[j, t], d[i, j, t]
    same = (prof[i, t] == prof[j, t]) | ~moving[i, t] | ~moving[j, t]
    best = segment_min(d0[same], (mi - mj)[same], scale).min(initial=np.inf)
    k = ~same
    if k.any():
        low = lower_bound(d0[k], mi[k], mj[k], prof[i, t][k], prof[j, t][k], scale)
        close = low < 2
        if close.any():                                           # tighten borderline pairs before judging
            low[close] = lower_bound(d0[k][close], mi[k][close], mj[k][close], prof[i, t][k][close],
                                     prof[j, t][k][close], scale, 16 * SAMPLES)
        best = min(best, low.min())
    return float(best)


def refine(P, r, rz, h=H, dt=DT):
    """Smooth, certified trajectories for voxel positions P of shape (n, T + 1, 3), padded so
    that every drone waits at its goal. Returns the waypoint speeds sigma (n, T + 1) and the
    statistics of the refinement."""
    P = np.asarray(P, np.int16)
    move = np.diff(P, axis=1)                                     # (n, T, 3)
    moving = (move != 0).any(-1)
    sigma = np.zeros(P.shape[:2], bool)
    sigma[:, 1:-1] = moving[:, :-1] & moving[:, 1:] & (move[:, :-1] == move[:, 1:]).all(-1)
    straight = int(sigma.sum())
    d = P[:, None, :-1] - P[None, :, :-1]                          # offsets at the start of every step
    stops = 0
    while True:
        bad = _uncertified(d, move, moving, sigma, r, rz, h)
        if not len(bad):
            break
        before = int(sigma.sum())
        for i, j, t in bad:
            sigma[[i, i, j, j], [t, t + 1, t, t + 1]] = False
        stops += before - int(sigma.sum())
        if int(sigma.sum()) == before:                             # nothing left to repair
            break
    clearance = certify(P, sigma, r, rz, h)                        # independent final check
    ok = clearance >= 2
    prof = 2 * sigma[:, :-1] + sigma[:, 1:]
    vmax = float(SPEED[prof][moving].max() * h / dt) if moving.any() else 0.0
    amax = float(ACCEL[prof][moving].max() * h / dt ** 2) if moving.any() else 0.0
    return sigma, {"ok": bool(ok), "min_sep": round(clearance, 4) if np.isfinite(clearance) else None,
                   "pass_through": round((straight - stops) / straight, 4) if straight else 1.0,
                   "stops_added": stops, "straight": straight, "vmax": round(vmax, 4), "amax": round(amax, 4),
                   "stretch": round(max(1.0, vmax / V_LIMIT, (amax / A_LIMIT) ** 0.5), 4)}
