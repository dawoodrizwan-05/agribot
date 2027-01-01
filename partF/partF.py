"""
partF/partF.py - CS-860 Project 2 (AgriBot), Part F: Learning without the model.
Covers:
  F1: Q-learning and SARSA (decaying eps-greedy, Robbins-Monro alpha schedule),
      20,000 episodes, 10 seeds with 95% confidence bands.
  F2: Model-based RL (R-max style: transition count estimation, VI every 500 episodes,
      bonus R_max for (s, a) visited < m times).
  F3: Comparison vs exact Q* from Part E:
      max-norm error ||Q - Q*||_inf, greedy action match fraction vs pi*,
      and stranding rate during learning.

Allowed libraries: numpy, scipy (sparse linear algebra only), matplotlib.
"""
from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Allow importing orchard.py and partE/partE.py from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
PARTE_DIR = os.path.join(BASE_DIR, "partE")
if PARTE_DIR not in sys.path:
    sys.path.insert(0, PARTE_DIR)

from orchard import ACTION_NAMES, MOVE_ACTIONS, Orchard  # noqa: E402
from partE import ALL_ACTIONS, CHARGE_ACT, HARVEST_ACT, HarvestMDP, value_iteration  # noqa: E402


# ---------------------------------------------------------------------------
# Simulator (wraps true MDP dynamics without exposing probabilities to agents)
# ---------------------------------------------------------------------------
class OrchardSim:
    """Black-box step simulator sampled from the true Map S transitions."""

    def __init__(self, mdp: HarvestMDP) -> None:
        self.mdp = mdp
        self.n_states = mdp.n_states
        self.n_actions = len(ALL_ACTIONS)
        self.start_state = mdp.encode(mdp.dock_idx, mdp.b_max, 0)
        self.is_terminal = mdp.is_terminal
        self.is_stranded = mdp.is_stranded
        self.is_goal = mdp.is_goal

        # Precompute per-(s, a) transition arrays for fast sampling
        self._next_states: List[List[np.ndarray]] = []
        self._next_probs: List[List[np.ndarray]] = []
        self._next_rewards: List[List[np.ndarray]] = []

        for a in ALL_ACTIONS:
            P_a = mdp.P[a]
            ns_list: List[np.ndarray] = []
            np_list: List[np.ndarray] = []
            nr_list: List[np.ndarray] = []
            indptr = P_a.indptr
            indices = P_a.indices
            data = P_a.data
            for s in range(self.n_states):
                start, end = indptr[s], indptr[s + 1]
                cols = indices[start:end]
                probs = data[start:end]
                # Exact transition reward (depends on landing terminal state)
                if mdp.is_terminal[s]:
                    rews = np.zeros(len(cols), dtype=np.float64)
                elif a in MOVE_ACTIONS:
                    rews = np.full(len(cols), -1.0, dtype=np.float64)
                    rews[mdp.is_stranded[cols]] -= 100.0
                    rews[mdp.is_goal[cols]] += 50.0
                elif a == HARVEST_ACT:
                    rews = np.full(len(cols), mdp.R[a][s], dtype=np.float64)
                else:  # CHARGE
                    rews = np.full(len(cols), -1.0, dtype=np.float64)
                ns_list.append(cols)
                np_list.append(probs)
                nr_list.append(rews)
            self._next_states.append(ns_list)
            self._next_probs.append(np_list)
            self._next_rewards.append(nr_list)

    def reset(self) -> int:
        return self.start_state

    def step(self, s: int, a: int, rng: np.random.Generator) -> Tuple[int, float, bool]:
        cols = self._next_states[a][s]
        probs = self._next_probs[a][s]
        rews = self._next_rewards[a][s]
        if len(cols) == 1:
            ns = int(cols[0])
            r = float(rews[0])
        else:
            u = rng.random()
            cum = 0.0
            idx = len(cols) - 1
            for i in range(len(cols)):
                cum += probs[i]
                if u <= cum:
                    idx = i
                    break
            ns = int(cols[idx])
            r = float(rews[idx])
        return ns, r, bool(self.is_terminal[ns])


# ---------------------------------------------------------------------------
# Helpers: Exact Q* and Metrics
# ---------------------------------------------------------------------------
def compute_q_star(mdp: HarvestMDP, gamma: float = 0.95, theta: float = 1e-8) -> Tuple[np.ndarray, np.ndarray]:
    V_star, _, _ = value_iteration(mdp, gamma=gamma, theta=theta)
    Q_star = np.zeros((mdp.n_states, len(ALL_ACTIONS)), dtype=np.float64)
    for a in ALL_ACTIONS:
        Q_star[:, a] = mdp.R[a] + gamma * (mdp.P[a] @ V_star)
    pi_star = np.argmax(Q_star, axis=1)
    return Q_star, pi_star


def eval_q_against_star(Q: np.ndarray, Q_star: np.ndarray, pi_star: np.ndarray, nonterm: np.ndarray) -> Tuple[float, float]:
    max_err = float(np.max(np.abs(Q[nonterm] - Q_star[nonterm])))
    greedy = np.argmax(Q[nonterm], axis=1)
    # Any action that attains max Q* is optimal, so ties with pi* count as matches
    q_s = Q_star[nonterm]
    match_frac = float(np.mean(q_s[np.arange(len(nonterm)), greedy] >= q_s.max(axis=1) - 1e-6))
    return max_err, match_frac


def epsilon_greedy(Q_s: np.ndarray, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(0, len(Q_s)))
    return int(np.argmax(Q_s))


def smooth_curve(arr: np.ndarray, window: int = 200) -> np.ndarray:
    """Moving average along the last axis (episodes)."""
    kernel = np.ones(window, dtype=np.float64) / window
    if arr.ndim == 1:
        return np.convolve(arr, kernel, mode="valid")
    return np.array([np.convolve(row, kernel, mode="valid") for row in arr])


def plot_with_ci(
    ax: plt.Axes,
    x: np.ndarray,
    data: np.ndarray,
    label: str,
    color: str,
) -> None:
    """Plots mean +/- 95% CI across seeds (axis 0)."""
    mean = data.mean(axis=0)
    std = data.std(axis=0, ddof=1) if data.shape[0] > 1 else np.zeros_like(mean)
    ci = (2.262 if data.shape[0] == 10 else 1.96) * std / np.sqrt(data.shape[0])  # t(9) for 10 seeds
    ax.plot(x, mean, label=label, color=color, linewidth=1.5)
    ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.18)


# ---------------------------------------------------------------------------
# F1: Tabular Q-learning & SARSA (Robbins-Monro alpha schedule)
# ---------------------------------------------------------------------------
def run_td_agent(
    sim: OrchardSim,
    algo: str,
    n_episodes: int,
    gamma: float,
    max_steps: int,
    seed: int,
    Q_star: np.ndarray,
    pi_star: np.ndarray,
    nonterm: np.ndarray,
    eval_every: int = 500,
    eps_start: float = 1.0,
    eps_min: float = 0.05,
    eps_decay_episodes: int = 16000,
    alpha_exp: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Robbins-Monro learning rate: alpha(s,a) = 1.0 / (N(s,a) ** alpha_exp)
    with alpha_exp in (0.5, 1.0] so sum(alpha) = inf and sum(alpha^2) < inf.
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((sim.n_states, sim.n_actions), dtype=np.float64)
    N = np.zeros((sim.n_states, sim.n_actions), dtype=np.int64)

    returns = np.zeros(n_episodes, dtype=np.float64)
    stranded = np.zeros(n_episodes, dtype=np.float64)
    eval_eps: List[int] = []
    q_errs: List[float] = []
    pi_matches: List[float] = []

    for ep in range(1, n_episodes + 1):
        frac = min(1.0, (ep - 1) / max(1, eps_decay_episodes))
        eps = eps_start + frac * (eps_min - eps_start)

        s = sim.reset()
        a = epsilon_greedy(Q[s], eps, rng)
        ep_ret = 0.0
        disc = 1.0

        for _ in range(max_steps):
            ns, r, done = sim.step(s, a, rng)
            ep_ret += disc * r
            disc *= gamma

            N[s, a] += 1
            alpha = 1.0 / (N[s, a] ** alpha_exp)

            if done:
                target = r
                Q[s, a] += alpha * (target - Q[s, a])
                if sim.is_stranded[ns]:
                    stranded[ep - 1] = 1.0
                break
            else:
                if algo == "q_learning":
                    target = r + gamma * float(np.max(Q[ns]))
                    na = epsilon_greedy(Q[ns], eps, rng)
                elif algo == "sarsa":
                    na = epsilon_greedy(Q[ns], eps, rng)
                    target = r + gamma * float(Q[ns, na])
                else:
                    raise ValueError(f"Unknown algo: {algo}")

                Q[s, a] += alpha * (target - Q[s, a])
                s = ns
                a = na

        returns[ep - 1] = ep_ret

        if ep % eval_every == 0 or ep == 1:
            err, mfrac = eval_q_against_star(Q, Q_star, pi_star, nonterm)
            eval_eps.append(ep)
            q_errs.append(err)
            pi_matches.append(mfrac)

    return returns, stranded, np.array(eval_eps), np.array(q_errs), np.array(pi_matches)


# ---------------------------------------------------------------------------
# F2: Model-based RL (R-max style)
# ---------------------------------------------------------------------------
def rmax_value_iteration(
    n_states: int,
    n_actions: int,
    sa_counts: np.ndarray,
    trans_counts: List[Dict[Tuple[int, int], int]],
    rew_sums: np.ndarray,
    is_terminal: np.ndarray,
    m_known: int,
    r_max: float,
    gamma: float,
    max_iters: int = 80,
    tol: float = 1e-3,
) -> np.ndarray:
    """Computes optimistic Q(s, a) using R-max exploration bonus for N(s,a) < m_known."""
    v_max = r_max / (1.0 - gamma)
    V = np.zeros(n_states, dtype=np.float64)
    Q = np.zeros((n_states, n_actions), dtype=np.float64)

    # Precompute known (s, a) average rewards
    known = sa_counts >= m_known
    avg_r = np.zeros((n_states, n_actions), dtype=np.float64)
    avg_r[known] = rew_sums[known] / sa_counts[known]

    # Set unknown non-terminal (s, a) to optimistic v_max
    Q[~known] = v_max
    Q[is_terminal, :] = 0.0

    # Group transitions by (s, a)
    sa_trans: Dict[Tuple[int, int], List[Tuple[int, float]]] = {}
    for a in range(n_actions):
        for (s, ns), cnt in trans_counts[a].items():
            if known[s, a] and not is_terminal[s]:
                sa_trans.setdefault((s, a), []).append((ns, cnt / sa_counts[s, a]))

    for _ in range(max_iters):
        for (s, a), outcomes in sa_trans.items():
            exp_v = 0.0
            for ns, p in outcomes:
                exp_v += p * V[ns]
            Q[s, a] = avg_r[s, a] + gamma * exp_v
        V_new = np.max(Q, axis=1)
        V_new[is_terminal] = 0.0
        if float(np.max(np.abs(V_new - V))) < tol:
            break
        V = V_new
    return Q


def run_rmax_agent(
    sim: OrchardSim,
    n_episodes: int,
    gamma: float,
    max_steps: int,
    seed: int,
    Q_star: np.ndarray,
    pi_star: np.ndarray,
    nonterm: np.ndarray,
    m_known: int = 5,
    r_max: float = 25.0,
    plan_every: int = 500,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_s, n_a = sim.n_states, sim.n_actions
    sa_counts = np.zeros((n_s, n_a), dtype=np.int64)
    rew_sums = np.zeros((n_s, n_a), dtype=np.float64)
    trans_counts: List[Dict[Tuple[int, int], int]] = [{} for _ in range(n_a)]

    v_max = r_max / (1.0 - gamma)
    Q = np.full((n_s, n_a), v_max, dtype=np.float64)
    Q[sim.is_terminal, :] = 0.0

    returns = np.zeros(n_episodes, dtype=np.float64)
    stranded = np.zeros(n_episodes, dtype=np.float64)
    eval_eps: List[int] = []
    q_errs: List[float] = []
    pi_matches: List[float] = []

    for ep in range(1, n_episodes + 1):
        s = sim.reset()
        ep_ret = 0.0
        disc = 1.0

        for _ in range(max_steps):
            # Greedy with respect to optimistic Q
            a = int(np.argmax(Q[s]))
            ns, r, done = sim.step(s, a, rng)
            ep_ret += disc * r
            disc *= gamma

            sa_counts[s, a] += 1
            rew_sums[s, a] += r
            key = (s, ns)
            trans_counts[a][key] = trans_counts[a].get(key, 0) + 1

            s = ns
            if done:
                if sim.is_stranded[ns]:
                    stranded[ep - 1] = 1.0
                break

        returns[ep - 1] = ep_ret

        if ep % plan_every == 0 or ep == 1:
            if ep % plan_every == 0:
                Q = rmax_value_iteration(
                    n_s, n_a, sa_counts, trans_counts, rew_sums,
                    sim.is_terminal, m_known=m_known, r_max=r_max, gamma=gamma,
                )
            err, mfrac = eval_q_against_star(Q, Q_star, pi_star, nonterm)
            eval_eps.append(ep)
            q_errs.append(err)
            pi_matches.append(mfrac)

    return returns, stranded, np.array(eval_eps), np.array(q_errs), np.array(pi_matches)


# ---------------------------------------------------------------------------
# Seeds are independent, so they run in parallel; each keeps its own generator,
# and the results do not depend on the number of workers.
# ---------------------------------------------------------------------------
_W: Dict[str, object] = {}


def _init_worker(gamma: float) -> None:
    orchard = Orchard(os.path.join(BASE_DIR, "data", "maps", "map_S.txt"), b_max=15)
    mdp = HarvestMDP(orchard, b_max=15, p_mud_succ=0.60)
    _W["sim"] = OrchardSim(mdp)
    _W["Q_star"], _W["pi_star"] = compute_q_star(mdp, gamma=gamma, theta=1e-8)
    _W["nonterm"] = np.nonzero(~mdp.is_terminal)[0]


def _run_seed(job: Tuple[str, Dict[str, float]]) -> Tuple[np.ndarray, ...]:
    key, kwargs = job
    if key == "rmax":
        return run_rmax_agent(**_W, **kwargs)
    return run_td_agent(algo=key, **_W, **kwargs)


def main() -> None:
    out_dir = os.path.join(BASE_DIR, "partF", "plots")
    os.makedirs(out_dir, exist_ok=True)

    gamma = 0.95
    n_episodes = 20000
    n_seeds = 10
    max_steps = 150
    m_known = 5  # Justified: enough samples to estimate slip/mud probabilities without stalling exploration
    plan_every = 500

    algos = {
        "Q-learning": ("tab:blue", "q_learning"),
        "SARSA": ("tab:orange", "sarsa"),
        f"R-max (m={m_known})": ("tab:green", "rmax"),
    }

    results: Dict[str, Dict[str, np.ndarray]] = {}
    workers = min(4, os.cpu_count() or 1)
    pool = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(gamma,))
    for label, (_, key) in algos.items():
        print(f"\n=== Running {label} ({n_seeds} seeds x {n_episodes} episodes) ===", flush=True)
        t0 = time.perf_counter()
        extra = {"m_known": m_known, "plan_every": plan_every} if key == "rmax" else {"eval_every": plan_every}
        jobs = [
            (key, dict(n_episodes=n_episodes, gamma=gamma, max_steps=max_steps, seed=100 + sd, **extra))
            for sd in range(n_seeds)
        ]
        all_ret, all_str, all_ev, all_err, all_match = zip(*pool.map(_run_seed, jobs))
        eval_eps = all_ev[0]

        results[label] = {
            "ret": np.array(all_ret),
            "strand": np.array(all_str),
            "err": np.array(all_err),
            "match": np.array(all_match),
            "eval_eps": eval_eps,
        }
        print(f"  Finished in {time.perf_counter() - t0:.1f} s")
        print(f"  Final mean return (last 500 eps): {results[label]['ret'][:, -500:].mean():.2f}")
        print(f"  Final max-norm error:             {results[label]['err'][:, -1].mean():.2f}")
        print(f"  Final greedy match vs pi*:        {results[label]['match'][:, -1].mean():.3f}")
        print(f"  Overall stranding rate:           {results[label]['strand'].mean():.3%}")

    pool.shutdown()

    # Plot F1/F2: Learning curves (smoothed average return per episode with 95% CI)
    window = 400
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, (color, _) in algos.items():
        sm = smooth_curve(results[label]["ret"], window=window)
        x = np.arange(window, n_episodes + 1)
        plot_with_ci(ax, x, sm, label, color)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Discounted Return (moving avg)")
    ax.set_title("Part F: Learning Curves (10 seeds, 95% CI)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "f_learning_curves.png"), dpi=150)
    plt.close(fig)

    # Plot F3: Max-norm Q error, greedy policy match, and stranding rate
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for label, (color, _) in algos.items():
        ev = results[label]["eval_eps"]
        plot_with_ci(axes[0], ev, results[label]["err"], label, color)
        plot_with_ci(axes[1], ev, results[label]["match"], label, color)
        sm_st = smooth_curve(results[label]["strand"], window=window)
        plot_with_ci(axes[2], np.arange(window, n_episodes + 1), sm_st, label, color)

    axes[0].set_title("Max-norm Error ||Q - Q*||_inf")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Max error")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Greedy Action Match vs pi*")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Fraction matching")
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Stranding Rate During Learning")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Stranding rate (moving avg)")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "f3_comparison.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()