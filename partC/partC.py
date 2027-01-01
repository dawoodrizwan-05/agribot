"""
partC/partC.py - CS-860 Project 2 (AgriBot), Part C.
Implements exactly tasks C1, C2, C3, C4, and C5 per the assignment document.
Allowed libraries: numpy, pandas, matplotlib (standard library otherwise).
"""
from __future__ import annotations

import itertools
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class Factor:
    variables: List[str]
    cardinalities: List[int]
    table: np.ndarray

    def copy(self) -> "Factor":
        return Factor(list(self.variables), list(self.cardinalities), self.table.copy())


class BayesNet:
    def __init__(
        self,
        nodes: List[str],
        domains: Dict[str, List[str]],
        parents: Dict[str, List[str]],
        cpts: Dict[str, np.ndarray],
    ) -> None:
        self.nodes = list(nodes)
        self.domains = domains
        self.parents = parents
        self.cpts = cpts
        self.children: Dict[str, List[str]] = {n: [] for n in self.nodes}
        for v, ps in self.parents.items():
            for p in ps:
                self.children[p].append(v)
        self.val_to_idx: Dict[str, Dict[str, int]] = {
            v: {val: i for i, val in enumerate(vals)} for v, vals in self.domains.items()
        }
        self.topo_order = self._topological_sort()

    def _topological_sort(self) -> List[str]:
        in_deg = {n: len(self.parents[n]) for n in self.nodes}
        q = deque([n for n in self.nodes if in_deg[n] == 0])
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            for c in self.children[u]:
                in_deg[c] -= 1
                if in_deg[c] == 0:
                    q.append(c)
        return order

    def make_factor(self, var: str) -> Factor:
        scope = list(self.parents[var]) + [var]
        cards = [len(self.domains[v]) for v in scope]
        return Factor(scope, cards, self.cpts[var].copy())

    def encode_evidence(self, evidence: Dict[str, str]) -> Dict[str, int]:
        return {k: self.val_to_idx[k][v] for k, v in evidence.items()}

    def bn_param_count(self) -> int:
        total = 0
        for v in self.nodes:
            parent_prod = int(np.prod([len(self.domains[p]) for p in self.parents[v]])) if self.parents[v] else 1
            total += parent_prod * (len(self.domains[v]) - 1)
        return total

    def full_joint_param_count(self) -> int:
        return int(np.prod([len(self.domains[v]) for v in self.nodes])) - 1


def build_bn() -> BayesNet:
    nodes = [
        "Sun", "Rain", "Irrigation", "SoilMoisture", "Disease",
        "Ripe", "Colour", "Sugar", "LeafSpots", "Firmness",
    ]
    domains = {
        "Sun": ["high", "low"],
        "Rain": ["yes", "no"],
        "Irrigation": ["on", "off"],
        "SoilMoisture": ["dry", "normal", "wet"],
        "Disease": ["yes", "no"],
        "Ripe": ["unripe", "ripe", "overripe"],
        "Colour": ["green", "yellow", "red"],
        "Sugar": ["low", "high"],
        "LeafSpots": ["yes", "no"],
        "Firmness": ["soft", "firm"],
    }
    parents = {
        "Sun": [],
        "Rain": [],
        "Irrigation": [],
        "SoilMoisture": ["Rain", "Irrigation"],
        "Disease": ["SoilMoisture"],
        "Ripe": ["Sun", "Disease"],
        "Colour": ["Ripe", "Disease"],
        "Sugar": ["Ripe"],
        "LeafSpots": ["Disease"],
        "Firmness": ["Ripe", "Disease"],
    }
    cpts = {
        "Sun": np.array([0.6, 0.4]),
        "Rain": np.array([0.3, 0.7]),
        "Irrigation": np.array([0.5, 0.5]),
        "SoilMoisture": np.array([
            [[0.02, 0.28, 0.70], [0.05, 0.55, 0.40]],
            [[0.10, 0.70, 0.20], [0.60, 0.38, 0.02]],
        ]),
        "Disease": np.array([
            [0.05, 0.95],
            [0.10, 0.90],
            [0.40, 0.60],
        ]),
        "Ripe": np.array([
            [[0.35, 0.35, 0.30], [0.20, 0.65, 0.15]],
            [[0.60, 0.25, 0.15], [0.50, 0.45, 0.05]],
        ]),
        "Colour": np.array([
            [[0.70, 0.25, 0.05], [0.85, 0.13, 0.02]],
            [[0.15, 0.50, 0.35], [0.05, 0.25, 0.70]],
            [[0.05, 0.55, 0.40], [0.02, 0.18, 0.80]],
        ]),
        "Sugar": np.array([
            [0.90, 0.10],
            [0.25, 0.75],
            [0.10, 0.90],
        ]),
        "LeafSpots": np.array([
            [0.80, 0.20],
            [0.05, 0.95],
        ]),
        "Firmness": np.array([
            [[0.15, 0.85], [0.05, 0.95]],
            [[0.55, 0.45], [0.30, 0.70]],
            [[0.95, 0.05], [0.90, 0.10]],
        ]),
    }
    return BayesNet(nodes, domains, parents, cpts)


def restrict_factor(f: Factor, evidence: Dict[str, int]) -> Factor:
    idx, new_vars, new_cards = [], [], []
    for v, c in zip(f.variables, f.cardinalities):
        if v in evidence:
            idx.append(evidence[v])
        else:
            idx.append(slice(None))
            new_vars.append(v)
            new_cards.append(c)
    return Factor(new_vars, new_cards, np.asarray(f.table[tuple(idx)], dtype=np.float64))


def multiply_factors(f1: Factor, f2: Factor) -> Factor:
    if not f1.variables:
        return Factor(list(f2.variables), list(f2.cardinalities), f1.table * f2.table)
    if not f2.variables:
        return Factor(list(f1.variables), list(f1.cardinalities), f1.table * f2.table)

    out_vars = list(f1.variables)
    out_cards = list(f1.cardinalities)
    for v, c in zip(f2.variables, f2.cardinalities):
        if v not in out_vars:
            out_vars.append(v)
            out_cards.append(c)

    shape1 = [out_cards[i] if out_vars[i] in f1.variables else 1 for i in range(len(out_vars))]
    shape2 = [out_cards[i] if out_vars[i] in f2.variables else 1 for i in range(len(out_vars))]
    perm1 = [f1.variables.index(v) for v in out_vars if v in f1.variables]
    perm2 = [f2.variables.index(v) for v in out_vars if v in f2.variables]
    return Factor(out_vars, out_cards, np.transpose(f1.table, perm1).reshape(shape1) * np.transpose(f2.table, perm2).reshape(shape2))


def sum_out_factor(f: Factor, var: str) -> Factor:
    axis = f.variables.index(var)
    new_vars = [v for v in f.variables if v != var]
    new_cards = [c for v, c in zip(f.variables, f.cardinalities) if v != var]
    return Factor(new_vars, new_cards, np.asarray(np.sum(f.table, axis=axis), dtype=np.float64))


def normalize_factor(f: Factor) -> Factor:
    s = float(np.sum(f.table))
    return Factor(list(f.variables), list(f.cardinalities), f.table / s if s > 0 else f.table.copy())


# C1: Bayes-ball & full joint
def bayes_ball_reachable(bn: BayesNet, start: str, evidence: Set[str]) -> Set[str]:
    ancestors: Set[str] = set()
    stack = list(evidence)
    while stack:
        node = stack.pop()
        if node not in ancestors:
            ancestors.add(node)
            stack.extend(bn.parents[node])

    visited: Set[Tuple[str, str]] = set()
    q = deque([(start, "up"), (start, "down")])
    reachable: Set[str] = set()
    while q:
        node, direction = q.popleft()
        if (node, direction) in visited:
            continue
        visited.add((node, direction))
        if node not in evidence:
            reachable.add(node)
        if direction == "up" and node not in evidence:
            for p in bn.parents[node]:
                q.append((p, "up"))
            for c in bn.children[node]:
                q.append((c, "down"))
        elif direction == "down":
            if node not in evidence:
                for c in bn.children[node]:
                    q.append((c, "down"))
            if node in ancestors:
                for p in bn.parents[node]:
                    q.append((p, "up"))
    return reachable


def build_full_joint(bn: BayesNet) -> Factor:
    f = bn.make_factor(bn.topo_order[0])
    for v in bn.topo_order[1:]:
        f = multiply_factors(f, bn.make_factor(v))
    return f


def check_independence_numeric(joint: Factor, x: str, y: str, evidence: Dict[str, int], tol: float = 1e-9) -> bool:
    f = restrict_factor(joint, evidence) if evidence else joint.copy()
    for v in list(f.variables):
        if v not in (x, y):
            f = sum_out_factor(f, v)
    f = normalize_factor(f)
    if f.variables != [x, y]:
        f = Factor([x, y], [f.cardinalities[1], f.cardinalities[0]], f.table.T)
    px = f.table.sum(axis=1, keepdims=True)
    py = f.table.sum(axis=0, keepdims=True)
    return bool(np.max(np.abs(f.table - px * py)) < tol)


# C2: Enumeration & Variable Elimination
def inference_by_enumeration(bn: BayesNet, query_vars: List[str], evidence: Dict[str, str]) -> Factor:
    joint = restrict_factor(build_full_joint(bn), bn.encode_evidence(evidence))
    for v in list(joint.variables):
        if v not in query_vars:
            joint = sum_out_factor(joint, v)
    perm = [joint.variables.index(v) for v in query_vars]
    cards = [len(bn.domains[v]) for v in query_vars]
    return normalize_factor(Factor(query_vars, cards, np.transpose(joint.table, perm)))


def min_fill_order(bn: BayesNet, hidden_vars: Set[str]) -> List[str]:
    adj: Dict[str, Set[str]] = {v: set() for v in bn.nodes}
    for v in bn.nodes:
        for a, b in itertools.combinations(bn.parents[v] + [v], 2):
            adj[a].add(b)
            adj[b].add(a)
    remaining = set(hidden_vars)
    order: List[str] = []
    while remaining:
        best_var, best_fill = None, float("inf")
        for v in sorted(remaining):
            nbrs = [u for u in adj[v] if u in remaining or u not in hidden_vars]
            fill = sum(1 for a, b in itertools.combinations(nbrs, 2) if b not in adj[a])
            if fill < best_fill:
                best_fill = fill
                best_var = v
        assert best_var is not None
        nbrs = list(adj[best_var])
        for a, b in itertools.combinations(nbrs, 2):
            adj[a].add(b)
            adj[b].add(a)
        for u in nbrs:
            adj[u].discard(best_var)
        remaining.remove(best_var)
        order.append(best_var)
    return order


def variable_elimination(
    bn: BayesNet, query_vars: List[str], evidence: Dict[str, str], order: List[str]
) -> Tuple[Factor, int, float]:
    t0 = time.perf_counter()
    ev_idx = bn.encode_evidence(evidence)
    factors = [restrict_factor(bn.make_factor(v), ev_idx) for v in bn.nodes]
    max_factor_size = max((int(f.table.size) for f in factors), default=1)
    for var in order:
        with_var = [f for f in factors if var in f.variables]
        if not with_var:
            continue
        without_var = [f for f in factors if var not in f.variables]
        prod = with_var[0]
        for f in with_var[1:]:
            prod = multiply_factors(prod, f)
            max_factor_size = max(max_factor_size, int(prod.table.size))
        factors = without_var + [sum_out_factor(prod, var)]
    res = factors[0]
    for f in factors[1:]:
        res = multiply_factors(res, f)
        max_factor_size = max(max_factor_size, int(res.table.size))
    perm = [res.variables.index(v) for v in query_vars]
    cards = [len(bn.domains[v]) for v in query_vars]
    elapsed = time.perf_counter() - t0
    return normalize_factor(Factor(query_vars, cards, np.transpose(res.table, perm))), max_factor_size, elapsed


# C3: Prior, Rejection, Likelihood Weighting, Gibbs sampling
def _sample_rows(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw one category per row of an (n, k) probability table."""
    cdf = np.cumsum(probs, axis=1)
    return (rng.random(len(probs))[:, None] > cdf[:, :-1]).sum(axis=1)


def _cond_probs(bn: BayesNet, v: str, s: Dict[str, np.ndarray], n: int) -> np.ndarray:
    """P(v | parents) for each of the n samples, shape (n, |v|)."""
    if not bn.parents[v]:
        return np.broadcast_to(bn.cpts[v], (n, len(bn.domains[v])))
    return bn.cpts[v][tuple(s[p] for p in bn.parents[v])]


def _sample_prior(bn: BayesNet, n: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    s: Dict[str, np.ndarray] = {}
    for v in bn.topo_order:
        s[v] = _sample_rows(_cond_probs(bn, v, s, n), rng)
    return s


def _normalized(w: np.ndarray) -> np.ndarray:
    total = w.sum()
    return w / total if total > 0 else np.ones_like(w) / len(w)


def prior_sampling_joint(bn: BayesNet, query_var: str, evidence: Dict[str, str], n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Estimate P(q, e) for each q as a fraction of all prior samples, then normalize."""
    ev_idx = bn.encode_evidence(evidence)
    s = _sample_prior(bn, n_samples, rng)
    match = np.ones(n_samples, dtype=bool)
    for k, val in ev_idx.items():
        match &= s[k] == val
    joint = np.bincount(s[query_var][match], minlength=len(bn.domains[query_var])) / n_samples
    return _normalized(joint)


def rejection_sampling(bn: BayesNet, query_var: str, evidence: Dict[str, str], n_samples: int, rng: np.random.Generator) -> np.ndarray:
    return prior_sampling_joint(bn, query_var, evidence, n_samples, rng)


def likelihood_weighting(bn: BayesNet, query_var: str, evidence: Dict[str, str], n_samples: int, rng: np.random.Generator) -> np.ndarray:
    ev_idx = bn.encode_evidence(evidence)
    s: Dict[str, np.ndarray] = {}
    w = np.ones(n_samples, dtype=np.float64)
    for v in bn.topo_order:
        probs = _cond_probs(bn, v, s, n_samples)
        if v in ev_idx:
            s[v] = np.full(n_samples, ev_idx[v])
            w *= probs[:, ev_idx[v]]
        else:
            s[v] = _sample_rows(probs, rng)
    return _normalized(np.bincount(s[query_var], weights=w, minlength=len(bn.domains[query_var])))


def gibbs_sampling(bn: BayesNet, query_var: str, evidence: Dict[str, str], n_samples: int, rng: np.random.Generator, burn_in: int = 200) -> np.ndarray:
    """n_samples in total; above 1,000 they come from independent chains of 1,000 kept sweeps each."""
    chains = max(1, n_samples // 1000)
    sweeps = n_samples // chains
    ev_idx = bn.encode_evidence(evidence)
    non_ev = [v for v in bn.topo_order if v not in ev_idx]
    state = {
        v: np.full(chains, ev_idx[v]) if v in ev_idx else rng.integers(len(bn.domains[v]), size=chains)
        for v in bn.nodes
    }
    counts = np.zeros(len(bn.domains[query_var]), dtype=np.float64)
    for step in range(burn_in + sweeps):
        for v in non_ev:
            probs = np.array(_cond_probs(bn, v, state, chains))
            for c in bn.children[v]:
                for val in range(probs.shape[1]):
                    idx = tuple(val if p == v else state[p] for p in bn.parents[c]) + (state[c],)
                    probs[:, val] *= bn.cpts[c][idx]
            probs /= probs.sum(axis=1, keepdims=True)
            state[v] = _sample_rows(probs, rng)
        if step >= burn_in:
            counts += np.bincount(state[query_var], minlength=len(counts))
    return counts / counts.sum()


# C4: CPT learning with Laplace smoothing
def learn_cpts_kl(bn: BayesNet, df: pd.DataFrame, ns: Sequence[int], alpha: float = 1.0) -> Tuple[List[float], Dict[str, float]]:
    avg_kls: List[float] = []
    last_kls: Dict[str, float] = {}
    for n in ns:
        sub = df.iloc[:n]
        kls: Dict[str, float] = {}
        for v in bn.nodes:
            ps = bn.parents[v]
            shape = tuple(len(bn.domains[p]) for p in ps) + (len(bn.domains[v]),)
            counts = np.full(shape, alpha, dtype=np.float64)
            if ps:
                for _, row in sub.iterrows():
                    idx = tuple(bn.val_to_idx[p][str(row[p])] for p in ps) + (bn.val_to_idx[v][str(row[v])],)
                    counts[idx] += 1.0
            else:
                for val in sub[v]:
                    counts[bn.val_to_idx[v][str(val)]] += 1.0
            est = counts / counts.sum(axis=-1, keepdims=True)
            true = bn.cpts[v]
            eps = 1e-12
            kls[v] = float(np.mean(np.sum(true * np.log((true + eps) / (est + eps)), axis=-1)))
        avg_kls.append(float(np.mean(list(kls.values()))))
        last_kls = kls
    return avg_kls, last_kls


# C5: Decision network & VPI
U_HARVEST = np.array([[-30.0, -20.0], [5.0, 40.0], [-10.0, 10.0]])
U_WAIT = np.array([[-5.0, 10.0], [-10.0, 5.0], [-30.0, -25.0]])


def compute_meu_and_vpi(bn: BayesNet, evidence: Dict[str, str]) -> Tuple[float, str, float]:
    hidden = [v for v in bn.nodes if v not in ("Ripe", "Disease") and v not in evidence]
    post, _, _ = variable_elimination(bn, ["Ripe", "Disease"], evidence, hidden)
    eu_h = float(np.sum(post.table * U_HARVEST))
    eu_w = float(np.sum(post.table * U_WAIT))
    meu_now = max(eu_h, eu_w)
    best_act = "harvest" if eu_h >= eu_w else "wait"

    hidden_f = [v for v in bn.nodes if v != "Firmness" and v not in evidence]
    p_firm, _, _ = variable_elimination(bn, ["Firmness"], evidence, hidden_f)
    meu_after = 0.0
    for fi, fval in enumerate(bn.domains["Firmness"]):
        ev_f = dict(evidence)
        ev_f["Firmness"] = fval
        h_f = [v for v in bn.nodes if v not in ("Ripe", "Disease") and v not in ev_f]
        post_f, _, _ = variable_elimination(bn, ["Ripe", "Disease"], ev_f, h_f)
        meu_after += float(p_firm.table[fi]) * max(float(np.sum(post_f.table * U_HARVEST)), float(np.sum(post_f.table * U_WAIT)))
    return meu_now, best_act, meu_after - meu_now


def main() -> None:
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(out_dir, exist_ok=True)
    bn = build_bn()
    rng = np.random.default_rng(42)

    print("=== C1 ===")
    print(f"BN params: {bn.bn_param_count()}, Full joint params: {bn.full_joint_param_count()}")
    joint = build_full_joint(bn)
    for x, y, ev in [
        ("Sun", "Rain", {}),
        ("Sun", "Rain", {"Colour": "red"}),
        ("Rain", "Ripe", {"SoilMoisture": "normal"}),
        ("Rain", "Irrigation", {"Disease": "yes"}),
        ("LeafSpots", "Colour", {"Disease": "yes"}),
        ("Sun", "Disease", {"Firmness": "soft"}),
    ]:
        dsep = y not in bayes_ball_reachable(bn, x, set(ev.keys()))
        num = check_independence_numeric(joint, x, y, bn.encode_evidence(ev))
        print(f"  {x} _|_ {y} | {list(ev.keys())}: d-sep={dsep}, numeric={num}")

    print("\n=== C2 ===")
    queries = [
        (["Ripe"], {"Colour": "red", "Sugar": "high", "LeafSpots": "yes"}),
        (["Disease"], {"Colour": "yellow", "Firmness": "soft"}),
        (["Rain"], {"LeafSpots": "yes", "Irrigation": "off"}),
        (["Ripe"], {"Colour": "green", "Sugar": "high", "LeafSpots": "yes", "Firmness": "soft"}),
    ]
    exact_posteriors = []
    for qvars, ev in queries:
        enum_res = inference_by_enumeration(bn, qvars, ev)
        exact_posteriors.append(enum_res.table)
        hidden = [v for v in bn.nodes if v not in qvars and v not in ev]
        orders = {
            "topological": [v for v in bn.topo_order if v in hidden],
            "reverse_topo": [v for v in reversed(bn.topo_order) if v in hidden],
            "min_fill": min_fill_order(bn, set(hidden)),
        }
        print(f"  P({qvars[0]} | {ev}) = {np.round(enum_res.table, 4)}")
        for name, order in orders.items():
            ve_res, max_sz, dt = variable_elimination(bn, qvars, ev, order)
            print(f"    {name:12s}: max_factor={max_sz:3d}, time={dt*1e3:.2f}ms, max_diff={np.max(np.abs(enum_res.table - ve_res.table)):.2e}")

    print("\n=== C3 ===")
    sample_counts = [100, 1000, 10000, 100000, 1000000]
    for label, ev, exact in [
        ("easy", queries[0][1], exact_posteriors[0]),
        ("rare", queries[3][1], exact_posteriors[3]),
    ]:
        errs = {m: [] for m in ("prior", "rejection", "likelihood", "gibbs")}
        for n in sample_counts:
            errs["prior"].append(float(np.max(np.abs(prior_sampling_joint(bn, "Ripe", ev, n, rng) - exact))))
            errs["rejection"].append(float(np.max(np.abs(rejection_sampling(bn, "Ripe", ev, n, rng) - exact))))
            errs["likelihood"].append(float(np.max(np.abs(likelihood_weighting(bn, "Ripe", ev, n, rng) - exact))))
            errs["gibbs"].append(float(np.max(np.abs(gibbs_sampling(bn, "Ripe", ev, n, rng) - exact))))
        p_e = float(restrict_factor(joint, bn.encode_evidence(ev)).table.sum())
        print(f"  {label} query: P(e) = {p_e:.5f}")
        for m, vals in errs.items():
            print(f"    {m:10s}: " + "  ".join(f"{x:.4f}" for x in vals))
        plt.figure(figsize=(6, 4))
        for m, vals in errs.items():
            plt.loglog(sample_counts, vals, marker="o", label=m)
        plt.xlabel("Sample count")
        plt.ylabel("Max absolute error")
        plt.title(f"C3: {label} query")
        plt.legend()
        plt.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"c3_{label}.png"), dpi=150)
        plt.close()

    print("\n=== C4 ===")
    csv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "partC", "field_log.csv")
    df = pd.read_csv(csv_path)
    ns = [100, 500, 1000, 5000]
    avg_kls, last_kls = learn_cpts_kl(bn, df, ns, alpha=1.0)
    for n, kl in zip(ns, avg_kls):
        print(f"  n={n:4d}: avg KL = {kl:.5f}")
    slowest = max(last_kls.items(), key=lambda kv: kv[1])
    print(f"  Slowest CPT: {slowest[0]} (KL={slowest[1]:.5f})")
    plt.figure(figsize=(6, 4))
    plt.plot(ns, avg_kls, marker="o")
    plt.xlabel("n")
    plt.ylabel("Average KL divergence")
    plt.title("C4: Average KL divergence vs n")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "c4_kl.png"), dpi=150)
    plt.close()

    print("\n=== C5 ===")
    for ev in [
        {"Colour": "red", "Sugar": "high", "LeafSpots": "yes"},
        {"Colour": "yellow", "Sugar": "high", "LeafSpots": "no"},
        {"Colour": "yellow", "Sugar": "low", "LeafSpots": "yes"},
        {"Colour": "yellow", "Sugar": "high", "LeafSpots": "yes"},
        {"Colour": "yellow", "Sugar": "low", "LeafSpots": "no"},
        {"Colour": "green", "Sugar": "high", "LeafSpots": "no"},
    ]:
        meu, act, vpi = compute_meu_and_vpi(bn, ev)
        print(f"  {ev}: MEU={meu:.3f} ({act}), VPI={vpi:.3f}, worth the probe cost of 2: {vpi > 2.0}")


if __name__ == "__main__":
    main()