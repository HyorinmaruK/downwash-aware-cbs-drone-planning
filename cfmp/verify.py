"""Independent plan checker (paper Sec. IV).

It re-derives validity from the map and the plan alone, in metres. It does not
use the planners' lookup tables or their neighbourhood bound, so an error in
those cannot hide a collision.
"""
import numpy as np

H, R, RZ = 0.5, 0.2, 0.6


def verify(free, starts, goals, paths):
    """Violations of a plan given as one list of (x, y, z) voxels per drone,
    one entry per time step, the last entry at the goal. Empty means valid."""
    errors = []
    for i, p in enumerate(map(np.asarray, paths)):
        if tuple(p[0]) != tuple(starts[i]) or tuple(p[-1]) != tuple(goals[i]):
            errors.append(f"drone {i}: does not go from its start to its goal")
        if not (((p >= 0) & (p < free.shape)).all() and free[tuple(p.T)].all()):
            errors.append(f"drone {i}: leaves the free space")
        if (np.abs(np.diff(p, axis=0)).sum(1) > 1).any():
            errors.append(f"drone {i}: a move does not join face-adjacent voxels")
    if errors:
        return errors
    # Moves between face-adjacent free voxels keep every body at least h/2 > r from obstacles.
    assert R < H / 2
    T = max(map(len, paths))
    X = np.stack([np.vstack([p, np.repeat(np.asarray(p[-1:]), T - len(p), 0)]) for p in paths])
    X = X * H / np.array([R, R, RZ])                   # scaled so that separation means norm >= 2
    iu = np.triu_indices(len(paths), 1)
    for t in range(T - 1):
        d0 = (X[:, None, t] - X[None, :, t])[iu]
        dd = (X[:, None, t + 1] - X[None, :, t + 1])[iu] - d0
        den = (dd * dd).sum(1)
        a = np.clip(-(d0 * dd).sum(1) / np.where(den > 0, den, 1), 0, 1)
        q = ((d0 + a[:, None] * dd) ** 2).sum(1)
        errors += [f"step {t}: drones {iu[0][k]} and {iu[1][k]} overlap" for k in np.flatnonzero(q < 4 - 1e-9)]
    return errors
