"""Prioritized planning, CBS and CP-CBS (paper Sec. IV)."""
import heapq
import itertools
import time
from dataclasses import dataclass

import numpy as np

from .geometry import REACH, VERTEX, actions, step_conflicts
from .search import Reservations, Timeout, astar, focal_search, make_cat
from .world import distances


@dataclass
class Result:
    paths: list = None        # one voxel-index path per drone, or None on failure
    resolved: int = 0         # resolved conflicts, counted as in Table II of the paper
    restarts: int = 0
    merges: int = 0
    failed_merges: int = 0
    lower_bound: int = None   # certified lower bound on the optimal sum of costs, if the planner gives one
    reroutes: int = 0         # drones prioritized planning replanned (instrumented runs only)
    induced: int = None       # conflicts those replans added with the shortest paths of later drones
    # CP-CBS instrumentation (Task E); recorded only, never used by the search
    cluster_sizes: list = None    # sizes of the clusters at the end of Phase 1, largest first
    t_phase1: float = None        # wall-clock seconds in Phase 1 (from the call of cp_cbs)
    t_phase2: float = None        # wall-clock seconds in Phase 2
    left_cap: int = None          # conflicting cluster pairs left after Phase 1 because the merge exceeds kmax
    left_failed: int = None       # ... because their merge had failed (budget B exhausted)
    resolved_phase1: int = None   # the part of `resolved` counted in Phase 1


class Problem:
    """An instance prepared for planning. The heuristics and the shared
    shortest paths are computed here, inside the planner's time budget."""

    def __init__(self, grid, starts, goals, deadline=None, horizon=600):
        self.grid, self.deadline, self.horizon = grid, deadline, horizon
        self.n = len(starts)
        self.start = [grid.index(p) for p in starts]
        self.goal = [grid.index(p) for p in goals]
        self.dist = [distances(grid.free, p).ravel().tolist() for p in goals]
        self.init = [self.search(i) for i in range(self.n)]
        self.d0 = [len(p) - 1 for p in self.init]

    def search(self, i, **kw):
        return astar(self.grid, self.start[i], self.goal[i], self.dist[i],
                     horizon=self.horizon, deadline=self.deadline, **kw)

    def focal(self, i, w, **kw):
        return focal_search(self.grid, self.start[i], self.goal[i], self.dist[i], w,
                            horizon=self.horizon, deadline=self.deadline, **kw)

    def check_time(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise Timeout

    def fixed_order(self):
        """PP-fixed: decreasing shortest-path length, ties by index."""
        return sorted(range(self.n), key=lambda i: (-self.d0[i], i))

    def conflicts(self, paths, others=None):
        """Conflict array C[i, j, t] of `paths` against `others`, or among
        themselves, and the padded positions of `paths`."""
        T = max(map(len, paths + (others or []))) - 1
        P = self._positions(paths, T)
        if others is None:
            return step_conflicts(P, actions(P)), P
        Q = self._positions(others, T)
        return step_conflicts(P, actions(P), Q, actions(Q)), P

    def _positions(self, paths, T):
        return self.grid.coords[np.array([p + [p[-1]] * (T + 1 - len(p)) for p in paths])]


def pp(prob, order, rng=None):
    """Prioritized planning in `order` (PP-fixed); with `rng`, restart from a
    random order after every failure until the deadline (PP-RR). A drone keeps
    its shortest path when that path has no conflict with the drones before it.
    With `prob.instrument`, it also counts the conflicts each replan adds with the
    shortest paths of the drones still to be planned; for one complete attempt,
    resolved conflicts = N0 + induced conflicts exactly (Sec. VII-D)."""
    res, order = Result(), list(order)
    instrument = getattr(prob, "instrument", False)
    if instrument:
        res.induced = 0
    while True:
        table, done, paths = Reservations(prob.grid), [], [None] * prob.n
        for k, i in enumerate(order):
            p = prob.init[i]
            if done:
                n_conf = int(prob.conflicts([p], [paths[j] for j in done])[0].sum())
                if n_conf:
                    res.resolved += n_conf
                    p = prob.search(i, blocked=table)
                    if instrument and p is not None:
                        res.reroutes += 1
                        later = [prob.init[j] for j in order[k + 1:]]
                        if later:
                            res.induced += (int(prob.conflicts([p], later)[0].sum())
                                            - int(prob.conflicts([prob.init[i]], later)[0].sum()))
            if p is None:
                break
            paths[i] = p
            table.add(p)
            done.append(i)
        else:
            res.paths = paths
            return res
        if rng is None:
            return res
        prob.check_time()
        res.restarts += 1
        rng.shuffle(order)


def cbs(prob, agents, table=None, budget=None):
    """Conflict-Based Search over `agents` with the paths in `table` reserved.
    Returns (paths by agent, or None) and the number of expanded nodes that held
    a conflict, at most `budget` of them."""
    agents = list(agents)
    root = {i: prob.init[i] if table is None else prob.search(i, blocked=table) for i in agents}
    if any(p is None for p in root.values()):
        return None, 0
    tie, empty = itertools.count(), (frozenset(), frozenset())
    count, _, first = _conflicts(prob, agents, root)
    # nodes are ordered by sum of costs, then by number of conflicts
    queue = [(_soc(root), count, next(tie), first, root, {i: empty for i in agents})]
    expanded = 0
    while queue:
        prob.check_time()
        *_, conflict, paths, cons = heapq.heappop(queue)
        if conflict is None:
            return paths, expanded
        expanded += 1
        if budget is not None and expanded > budget:
            return None, expanded
        for k, key, is_vertex in conflict:          # one child per drone of the conflict
            vc, mc = cons[k]
            vc, mc = (vc | {key}, mc) if is_vertex else (vc, mc | {key})
            p = prob.search(k, blocked=table, vcons=vc, mcons=mc,
                            cat=make_cat(prob.grid, [paths[j] for j in agents if j != k]))
            if p is not None:
                child = {**paths, k: p}
                count, _, first = _conflicts(prob, agents, child)
                heapq.heappush(queue, (_soc(child), count, next(tie), first, child, {**cons, k: (vc, mc)}))
    return None, expanded


def _soc(paths):
    return sum(len(p) - 1 for p in paths.values())


def _conflicts(prob, agents, paths):
    """Number of conflicts (pair, step) and of conflicting pairs among `agents`,
    and the earliest conflict as two (drone, constraint key, is_vertex) entries,
    one per child of the CBS split; (0, 0, None) when the paths are conflict-free."""
    if len(agents) < 2:
        return 0, 0, None
    C, P = prob.conflicts([paths[i] for i in agents])
    hits = np.argwhere(C)
    if not len(hits):
        return 0, 0, None
    i, j, t = hits[np.argmin(hits[:, 2])]
    vertex = bool(VERTEX[tuple(P[i, t] - P[j, t] + np.array(REACH))])
    out = []
    for a in (agents[i], agents[j]):
        p, nv = paths[a], prob.grid.nv
        v = p[min(t, len(p) - 1)]
        if vertex:
            key = t * nv + v
        else:
            key = (t * nv + v) * 7 + prob.grid.action(v, p[min(t + 1, len(p) - 1)])
        out.append((a, int(key), vertex))
    return len(hits) // 2, len(np.unique(np.sort(hits[:, :2], axis=1), axis=0)), out


def cp_cbs(prob, kmax, budget, rng):
    """Cluster-Prioritized CBS (Algorithm 1 of the paper).

    Instrumentation only (no effect on the plan): `prob.trace`, when present, is a
    dict updated in place with the current phase ("phase1-detect", "phase1-merge",
    "phase2"), so a benchmark that catches Timeout can tell where the time ran out."""
    t_start = time.monotonic()
    trace = getattr(prob, "trace", None)
    if trace is None:
        trace = {}
    trace.update(phase="phase1-detect", merges=0, failed_merges=0, t_start=t_start)
    res, plans = Result(), list(prob.init)
    cluster = {i: (i,) for i in range(prob.n)}          # drone -> members of its cluster
    failed = set()
    while True:                                         # Phase 1: capped independence detection
        prob.check_time()
        hits = np.argwhere(prob.conflicts(plans)[0])
        pair = next(((cluster[i], cluster[j]) for i, j, _ in hits[np.argsort(hits[:, 2], kind="stable")]
                     if cluster[i] != cluster[j] and len(cluster[i]) + len(cluster[j]) <= kmax
                     and frozenset((cluster[i], cluster[j])) not in failed), None)
        if pair is None:
            # instrumentation: conflicting pairs of clusters left for Phase 2, and why they were not merged
            left = {frozenset((cluster[i], cluster[j])) for i, j, _ in hits if cluster[i] != cluster[j]}
            res.left_cap = sum(sum(map(len, q)) > kmax for q in left)
            res.left_failed = len(left) - res.left_cap
            break
        trace["phase"] = "phase1-merge"
        paths, expanded = cbs(prob, pair[0] + pair[1], None, budget)
        trace["phase"] = "phase1-detect"
        res.resolved += expanded
        if paths is None:
            failed.add(frozenset(pair))
            res.failed_merges += 1
            trace["failed_merges"] = res.failed_merges
            continue
        merged = tuple(sorted(pair[0] + pair[1]))
        for i in merged:
            cluster[i], plans[i] = merged, paths[i]
        res.merges += 1
        trace["merges"] = res.merges
    # every Phase-1 cluster plan is optimal for its cluster alone, so their costs sum to a
    # lower bound on the optimal sum of costs (Proposition 2)
    res.lower_bound = sum(len(p) - 1 for p in plans)
    res.resolved_phase1 = res.resolved
    t_phase2_start = time.monotonic()
    res.t_phase1 = t_phase2_start - t_start
    res.cluster_sizes = sorted((len(c) for c in set(cluster.values())), reverse=True)
    trace.update(phase="phase2", t_phase1=res.t_phase1, cluster_sizes=res.cluster_sizes,
                 left_cap=res.left_cap, left_failed=res.left_failed,
                 t_phase2_start=t_phase2_start)
    order = sorted(set(cluster.values()), key=lambda c: (-max(prob.d0[i] for i in c), min(c)))
    phase1 = plans
    while True:                                         # Phase 2: priorities between clusters
        table, done, plans = Reservations(prob.grid), [], list(phase1)
        for c in order:
            if done:
                n_conf = int(prob.conflicts([plans[i] for i in c], [plans[j] for j in done])[0].sum())
                if n_conf:
                    res.resolved += n_conf
                    paths, expanded = cbs(prob, c, table, budget)
                    res.resolved += expanded
                    if paths is None:
                        break
                    for i in c:
                        plans[i] = paths[i]
            for i in c:
                table.add(plans[i])
                done.append(i)
        else:
            res.paths = plans
            res.t_phase2 = time.monotonic() - t_phase2_start
            return res
        prob.check_time()
        res.restarts += 1
        trace["restarts"] = res.restarts
        rng.shuffle(order)


def ecbs(prob, w, budget=None):
    """ECBS (Barer et al. 2014): CBS with focal search at both levels. The high
    level expands, among the nodes whose cost is at most w * LB, the one with the
    fewest conflicting pairs; LB is the smallest sum of low-level lower bounds
    still open, so the plan costs at most w times the optimum. Returns (paths by
    agent or None, expanded nodes with a conflict, LB when the plan was found)."""
    agents, empty = list(range(prob.n)), (frozenset(), frozenset())
    paths, lbs = {}, {}
    for i in agents:                                  # root: plan around the drones already planned
        paths[i], lbs[i] = prob.focal(i, w, cat=make_cat(prob.grid, list(paths.values())))
        if paths[i] is None:
            return None, 0, None
    tie = itertools.count()
    _, pairs, first = _conflicts(prob, agents, paths)
    nodes = [(_soc(paths), sum(lbs.values()), pairs, next(tie), first, paths, lbs, {i: empty for i in agents})]
    expanded = 0
    while nodes:
        prob.check_time()
        lb = min(node[1] for node in nodes)
        k = min((i for i, node in enumerate(nodes) if node[0] <= w * lb),
                key=lambda i: (nodes[i][2], nodes[i][0], nodes[i][3]))
        _, _, _, _, conflict, paths, lbs, cons = nodes.pop(k)
        if conflict is None:
            return paths, expanded, lb
        expanded += 1
        if budget is not None and expanded > budget:
            return None, expanded, lb
        for a, key, is_vertex in conflict:
            vc, mc = cons[a]
            vc, mc = (vc | {key}, mc) if is_vertex else (vc, mc | {key})
            p, lb_a = prob.focal(a, w, vcons=vc, mcons=mc,
                                 cat=make_cat(prob.grid, [paths[j] for j in agents if j != a]))
            if p is not None:
                child, child_lbs = {**paths, a: p}, {**lbs, a: lb_a}
                _, pairs, first = _conflicts(prob, agents, child)
                nodes.append((_soc(child), sum(child_lbs.values()), pairs, next(tie), first,
                              child, child_lbs, {**cons, a: (vc, mc)}))
    return None, expanded, None


def eecbs(prob, w, budget=None):
    """EECBS (Li, Ruml and Koenig 2021) without its add-ons (bypassing, conflict
    prioritization, symmetry reasoning): the low level is the focal search of ECBS,
    and the high level replaces the focal list of ECBS by explicit estimation search.
    Each node has a cost (its sum of costs), a lower bound LB_node (sum of the
    low-level f_min), the number d of conflicting pairs, and an inadmissible
    estimate f_hat = cost + h_hat with h_hat = d * eps, where eps is the running mean
    of the cost increase of a child over its parent (online learning, simplified
    from the paper). With LB the smallest open LB_node, the node expanded is, in
    this order: the node with fewest conflicts among f_hat <= w * min f_hat if its
    cost is at most w * LB; else the node with the smallest f_hat if its cost is at
    most w * LB; else the node with the smallest LB_node. Every expanded node has
    cost <= w * LB or the smallest LB, so the plan costs at most w times the
    optimum. Returns (paths by agent or None, expanded nodes with a conflict, LB)."""
    agents, empty = list(range(prob.n)), (frozenset(), frozenset())
    paths, lbs = {}, {}
    for i in agents:
        paths[i], lbs[i] = prob.focal(i, w, cat=make_cat(prob.grid, list(paths.values())))
        if paths[i] is None:
            return None, 0, None
    tie = itertools.count()
    _, pairs, first = _conflicts(prob, agents, paths)
    # node: [cost, LB_node, d, tie, first conflict, paths, lbs, constraints]
    nodes = [(_soc(paths), sum(lbs.values()), pairs, next(tie), first, paths, lbs, {i: empty for i in agents})]
    expanded, eps_sum, eps_n = 0, 0.0, 0
    while nodes:
        prob.check_time()
        eps = eps_sum / eps_n if eps_n else 0.0
        fhat = [n[0] + n[2] * eps for n in nodes]
        lb = min(n[1] for n in nodes)
        fmin = min(fhat)
        k_focal = min((i for i in range(len(nodes)) if fhat[i] <= w * fmin + 1e-9),
                      key=lambda i: (nodes[i][2], nodes[i][0], nodes[i][3]))
        k_open = min(range(len(nodes)), key=lambda i: (fhat[i], nodes[i][3]))
        if nodes[k_focal][0] <= w * lb + 1e-9:
            k = k_focal
        elif nodes[k_open][0] <= w * lb + 1e-9:
            k = k_open
        else:
            k = min(range(len(nodes)), key=lambda i: (nodes[i][1], nodes[i][3]))
        cost, _, _, _, conflict, paths, lbs, cons = nodes.pop(k)
        if conflict is None:
            return paths, expanded, lb
        expanded += 1
        if budget is not None and expanded > budget:
            return None, expanded, lb
        for a, key, is_vertex in conflict:
            vc, mc = cons[a]
            vc, mc = (vc | {key}, mc) if is_vertex else (vc, mc | {key})
            p, lb_a = prob.focal(a, w, vcons=vc, mcons=mc,
                                 cat=make_cat(prob.grid, [paths[j] for j in agents if j != a]))
            if p is not None:
                child, child_lbs = {**paths, a: p}, {**lbs, a: lb_a}
                _, pairs, first = _conflicts(prob, agents, child)
                child_cost = _soc(child)
                eps_sum, eps_n = eps_sum + max(0, child_cost - cost), eps_n + 1
                nodes.append((child_cost, sum(child_lbs.values()), pairs, next(tie), first,
                              child, child_lbs, {**cons, a: (vc, mc)}))
    return None, expanded, None


def eecbs_full(prob, w, budget=None):
    """EECBS as in Sec. 3 of Li, Ruml and Koenig (AAAI 2021) and their code
    (github.com/Jiaoyang-Li/EECBS, high-level solver EES, GLOBAL online errors),
    without the CBS add-ons of their Sec. 4 (bypassing, conflict prioritization,
    symmetry reasoning, WDG heuristic).
      Low level: the focal search of ECBS (A* f bounds, conflict count h_c from the
      conflict avoidance table as focal key); it returns a path of cost <= w f_min and
      the lower bound f_min.
      High level, Explicit Estimation Search over three lists of the open nodes:
      CLEANUP by lb(N) (sum of low-level f_min), OPEN by f_hat(N) = cost(N) + h_hat(N),
      FOCAL = {N in OPEN : f_hat(N) <= w min f_hat}, by d(N) = conflicting pairs. With
      LB = max(LB, min lb) it expands best FOCAL if its cost <= w LB, else best OPEN if
      its cost <= w LB, else best CLEANUP, so the plan costs at most w C*.
      Online learning: after an expansion, with bc the child of smallest f_hat (ties:
      smaller d), the one-step errors eps_d = 1 + d(bc) - d(N), eps_c = cost(bc) - cost(N)
      are added to global sums, and a new node gets h_hat = int(d * c) with
      c = sum eps_c / (n - sum eps_d), or 10 * mean eps_c when n <= sum eps_d (as in
      their code). h_hat is computed once, when the node is generated.
    Returns (paths by agent or None, expanded nodes with a conflict, LB)."""
    agents, empty = list(range(prob.n)), (frozenset(), frozenset())
    paths, lbs = {}, {}
    for i in agents:
        paths[i], lbs[i] = prob.focal(i, w, cat=make_cat(prob.grid, list(paths.values())))
        if paths[i] is None:
            return None, 0, None
    tie = itertools.count()
    err = [0, 0.0, 0.0]                                # n, sum eps_d, sum eps_c

    def h_hat(d):
        n, sd, sc = err
        if n == 0:
            return 0
        c = sc / n * 10 if n <= sd else sc / (n - sd)
        return int(d * c)

    def node(paths, lbs, cons):
        _, d, first = _conflicts(prob, agents, paths)
        cost = _soc(paths)
        # [cost, lb, d, f_hat, tie, first conflict, paths, lbs, constraints]
        return (cost, sum(lbs.values()), d, cost + h_hat(d), next(tie), first, paths, lbs, cons)

    nodes = [node(paths, lbs, {i: empty for i in agents})]
    expanded, LB = 0, 0
    while nodes:
        prob.check_time()
        LB = max(LB, min(n[1] for n in nodes))
        fmin = min(n[3] for n in nodes)
        best_d = min((n for n in nodes if n[3] <= w * fmin + 1e-9), key=lambda n: (n[2], n[3], n[4]))
        best_f = min(nodes, key=lambda n: (n[3], n[2], n[4]))
        if best_d[0] <= w * LB + 1e-9:
            cur = best_d
        elif best_f[0] <= w * LB + 1e-9:
            cur = best_f
        else:
            cur = min(nodes, key=lambda n: (n[1], n[4]))
        nodes.remove(cur)
        cost, _, d, _, _, conflict, paths, lbs, cons = cur
        if conflict is None:
            return paths, expanded, LB
        expanded += 1
        if budget is not None and expanded > budget:
            return None, expanded, LB
        children = []
        for a, key, is_vertex in conflict:
            vc, mc = cons[a]
            vc, mc = (vc | {key}, mc) if is_vertex else (vc, mc | {key})
            p, lb_a = prob.focal(a, w, vcons=vc, mcons=mc,
                                 cat=make_cat(prob.grid, [paths[j] for j in agents if j != a]))
            if p is not None:
                children.append(node({**paths, a: p}, {**lbs, a: lb_a}, {**cons, a: (vc, mc)}))
        if children:
            bc = min(children, key=lambda n: (n[3], n[2]))
            err[0] += 1
            err[1] += 1 + bc[2] - d
            err[2] += bc[0] - cost
            nodes.extend(children)
    return None, expanded, None
