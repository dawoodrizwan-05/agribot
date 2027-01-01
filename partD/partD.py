"""
partD/partD.py - CS-860 Project 2 (AgriBot), Part D: Localization under the canopy.
Implements D2 (exact forward filtering), D3 (particle filter with systematic resampling),
D4 (Viterbi vs per-step filtering maxima), and D5 (kidnapping failure & recovery on run 3).

Allowed libraries: numpy, pandas, matplotlib (standard library otherwise).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow importing orchard.py from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from orchard import ACTION_NAMES, MOVE_ACTIONS, Orchard  # noqa: E402

ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ACTION_NAMES)}


def load_run_csv(path: str, orchard: Orchard) -> Tuple[List[int], List[Tuple[int, int]], List[int]]:
    """
    Parse a run CSV into (actions, observations, true_cell_indices).
    Handles common column naming conventions in run_1.csv / run_2.csv / run_3.csv.
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}

    # Action column
    act_col = cols.get("action") or cols.get("a")
    actions = [
        -1 if pd.isna(a) else ACTION_TO_IDX.get(str(a).strip().upper(), -1)
        for a in df[act_col]
    ]

    # Observation columns: (c, b) trunk count and band beacon
    c_col = cols.get("c") or cols.get("trunk_count") or cols.get("trunks") or cols.get("obs_c")
    b_col = cols.get("b") or cols.get("band") or cols.get("beacon") or cols.get("obs_b")
    obs = [(int(c), int(b)) for c, b in zip(df[c_col], df[b_col])]

    # True state column (for scoring only)
    if "true_row" in cols and "true_col" in cols:
        true_cells = [orchard.cell_to_idx[(int(r), int(c))] for r, c in zip(df[cols["true_row"]], df[cols["true_col"]])]
    elif "row" in cols and "col" in cols:
        true_cells = [orchard.cell_to_idx[(int(r), int(c))] for r, c in zip(df[cols["row"]], df[cols["col"]])]
    elif "true_cell" in cols:
        true_cells = [int(x) for x in df[cols["true_cell"]]]
    else:
        raise ValueError(f"Unrecognized true-state columns in {path}: {list(df.columns)}")

    return actions, obs, true_cells


def precompute_transitions(orchard: Orchard) -> Dict[int, np.ndarray]:
    """T[a][s, s'] = P(s' | s, a) for all movement actions."""
    return {a: orchard.get_move_transition_matrix(a) for a in MOVE_ACTIONS}


def exact_forward_filtering(
    orchard: Orchard,
    T: Dict[int, np.ndarray],
    actions: List[int],
    obs: List[Tuple[int, int]],
) -> np.ndarray:
    """
    Returns beliefs array of shape (len(obs), num_cells).
    Initial belief B_0 is uniform over navigable cells (updated with o_0 if applicable).
    """
    n_steps = len(obs)
    n_cells = orchard.num_cells
    beliefs = np.zeros((n_steps, n_cells), dtype=np.float64)

    b = np.full(n_cells, 1.0 / n_cells, dtype=np.float64)
    for t in range(n_steps):
        if t > 0:
            a = actions[t]
            if a in T:
                b = T[a].T @ b
        c_obs, b_obs = obs[t]
        b = b * orchard.obs_likelihood(c_obs, b_obs)
        s = b.sum()
        b = b / s if s > 0 else np.full(n_cells, 1.0 / n_cells, dtype=np.float64)
        beliefs[t] = b
    return beliefs


def expected_loc_error(orchard: Orchard, beliefs: np.ndarray, true_cells: List[int]) -> np.ndarray:
    coords = np.array(orchard.cells, dtype=np.float64)  # (num_cells, 2)
    errors = np.zeros(len(true_cells), dtype=np.float64)
    for t, tc in enumerate(true_cells):
        dists = np.abs(coords[:, 0] - coords[tc, 0]) + np.abs(coords[:, 1] - coords[tc, 1])
        errors[t] = float(np.dot(beliefs[t], dists))
    return errors


def belief_entropy(beliefs: np.ndarray) -> np.ndarray:
    eps = 1e-15
    return -np.sum(beliefs * np.log(beliefs + eps), axis=1)


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    return np.searchsorted(cumsum, positions)


def particle_filter(
    orchard: Orchard,
    T_cdf: Dict[int, np.ndarray],
    actions: List[int],
    obs: List[Tuple[int, int]],
    n_particles: int,
    rng: np.random.Generator,
    use_recovery: bool = False,
    alpha_slow: float = 0.02,
    alpha_fast: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (pf_beliefs, avg_likelihoods) with shapes (T, num_cells) and (T,).
    When use_recovery=True, each particle is replaced by a uniformly random one with
    probability max(0, 1 - w_fast / w_slow), where w_fast and w_slow are short- and
    long-run averages of the observation likelihood (Augmented MCL).
    """
    n_steps = len(obs)
    n_cells = orchard.num_cells
    pf_beliefs = np.zeros((n_steps, n_cells), dtype=np.float64)
    avg_liks = np.zeros(n_steps, dtype=np.float64)

    particles = rng.integers(0, n_cells, size=n_particles)
    w_slow = w_fast = None
    for t in range(n_steps):
        if t > 0:
            a = actions[t]
            if a in T_cdf:
                u = rng.random(n_particles)
                cdfs = T_cdf[a][particles]  # (N, num_cells)
                particles = (u[:, None] > cdfs[:, :-1]).sum(axis=1)

        c_obs, b_obs = obs[t]
        obs_vec = orchard.obs_likelihood(c_obs, b_obs)
        weights = obs_vec[particles]
        mean_w = float(weights.mean())
        avg_liks[t] = mean_w

        w_sum = weights.sum()
        if w_sum > 0:
            weights /= w_sum
        else:
            weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)

        counts = np.bincount(particles, weights=weights, minlength=n_cells)
        pf_beliefs[t] = counts

        particles = particles[systematic_resample(weights, rng)]
        if use_recovery:
            w_slow = mean_w if w_slow is None else w_slow + alpha_slow * (mean_w - w_slow)
            w_fast = mean_w if w_fast is None else w_fast + alpha_fast * (mean_w - w_fast)
            p_inject = max(0.0, 1.0 - w_fast / w_slow) if w_slow > 0 else 1.0
            replace = rng.random(n_particles) < p_inject
            particles[replace] = rng.integers(0, n_cells, size=int(replace.sum()))

    return pf_beliefs, avg_liks


def viterbi(
    orchard: Orchard,
    T: Dict[int, np.ndarray],
    actions: List[int],
    obs: List[Tuple[int, int]],
) -> List[int]:
    """Log-space Viterbi most-likely state sequence."""
    n_steps = len(obs)
    n_cells = orchard.num_cells
    eps = 1e-15
    with np.errstate(divide="ignore"):
        log_T = {a: np.log(mat) for a, mat in T.items()}  # impossible moves stay at -inf

    dp = np.full((n_steps, n_cells), -np.inf, dtype=np.float64)
    back = np.zeros((n_steps, n_cells), dtype=np.int64)

    c0, b0 = obs[0]
    dp[0] = np.log(1.0 / n_cells) + np.log(orchard.obs_likelihood(c0, b0) + eps)

    for t in range(1, n_steps):
        a = actions[t]
        c_obs, b_obs = obs[t]
        log_obs = np.log(orchard.obs_likelihood(c_obs, b_obs) + eps)
        if a in log_T:
            # scores[s, s'] = dp[t-1, s] + log_T[a][s, s']
            scores = dp[t - 1][:, None] + log_T[a]
            back[t] = np.argmax(scores, axis=0)
            dp[t] = np.max(scores, axis=0) + log_obs
        else:
            back[t] = np.arange(n_cells)
            dp[t] = dp[t - 1] + log_obs

    path = [0] * n_steps
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(n_steps - 2, -1, -1):
        path[t] = int(back[t + 1, path[t + 1]])
    return path


def tv_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum(np.abs(p - q), axis=1)


def plot_belief_heatmaps(orchard: Orchard, beliefs: np.ndarray, steps: List[int], title: str, out_path: str) -> None:
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3.6))
    for ax, st in zip(axes, steps):
        idx = min(st, len(beliefs) - 1)  # row t of the log is step t
        grid = np.full((orchard.rows, orchard.cols), np.nan, dtype=np.float64)
        for ci, (r, c) in enumerate(orchard.cells):
            grid[r, c] = beliefs[idx, ci]
        im = ax.imshow(grid, cmap="viridis", origin="upper")
        ax.set_title(f"Step {st}")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = os.path.join(BASE_DIR, "partD", "plots")
    os.makedirs(out_dir, exist_ok=True)

    map_path = os.path.join(BASE_DIR, "data", "maps", "map_S.txt")
    orchard = Orchard(map_path, b_max=15)
    T = precompute_transitions(orchard)
    T_cdf = {a: np.cumsum(mat, axis=1) for a, mat in T.items()}

    # D2: Exact forward filtering on runs 1 and 2
    print("=== D2: Exact Forward Filtering ===")
    runs = {}
    for run_id in (1, 2):
        path = os.path.join(BASE_DIR, "data", "partD", f"run_{run_id}.csv")
        actions, obs, true_cells = load_run_csv(path, orchard)
        beliefs = exact_forward_filtering(orchard, T, actions, obs)
        err = expected_loc_error(orchard, beliefs, true_cells)
        ent = belief_entropy(beliefs)
        runs[run_id] = (actions, obs, true_cells, beliefs, err, ent)
        print(f"  Run {run_id}: final expected error={err[-1]:.3f}, final entropy={ent[-1]:.3f}")
        plot_belief_heatmaps(
            orchard, beliefs, [1, 10, 30, 100],
            f"D2: Run {run_id} Exact Belief",
            os.path.join(out_dir, f"d2_run{run_id}_heatmaps.png"),
        )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for run_id in (1, 2):
        _, _, _, _, err, ent = runs[run_id]
        axes[0].plot(err, label=f"Run {run_id}")
        axes[1].plot(ent, label=f"Run {run_id}")
    axes[0].set_title("Expected Localization Error")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Manhattan error")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_title("Belief Entropy")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Entropy (nats)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "d2_error_entropy.png"), dpi=150)
    plt.close(fig)

    # D3: Particle filter vs exact belief on Run 2 (20 seeds)
    print("\n=== D3: Particle Filter TV Distance (Run 2, 20 seeds) ===")
    actions2, obs2, _, exact2, _, _ = runs[2]
    particle_counts = [50, 200, 1000, 5000]
    smallest_valid = None
    plt.figure(figsize=(7, 4.5))
    for n_p in particle_counts:
        tvs = np.zeros((20, len(obs2)), dtype=np.float64)
        for seed in range(20):
            rng = np.random.default_rng(1000 + seed)
            pf_b, _ = particle_filter(orchard, T_cdf, actions2, obs2, n_p, rng, use_recovery=False)
            tvs[seed] = tv_distance(pf_b, exact2)
        mean_tv = tvs.mean(axis=0)
        max_mean_tv = float(mean_tv.max())
        print(f"  N={n_p:4d}: mean TV={mean_tv.mean():.4f}, max mean TV={max_mean_tv:.4f}")
        if smallest_valid is None and max_mean_tv <= 0.1:
            smallest_valid = n_p
        plt.plot(mean_tv, label=f"N={n_p}")
    print(f"  Smallest N staying <= 0.1 on run 2: {smallest_valid}")
    plt.axhline(0.1, color="black", linestyle="--", linewidth=1, label="TV = 0.1")
    plt.xlabel("Step")
    plt.ylabel("Mean TV distance (20 seeds)")
    plt.title("D3: Particle Filter vs Exact Belief (Run 2)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "d3_tv_distance.png"), dpi=150)
    plt.close(fig)

    # D4: Viterbi vs per-step filtering maxima
    print("\n=== D4: Viterbi vs Per-Step Filtering Maxima ===")
    for run_id in (1, 2):
        actions, obs, _, beliefs, _, _ = runs[run_id]
        vit_path = viterbi(orchard, T, actions, obs)
        map_path = [int(np.argmax(beliefs[t])) for t in range(len(obs))]
        disagreements = [t for t in range(len(obs)) if vit_path[t] != map_path[t]]
        print(f"  Run {run_id}: {len(disagreements)} disagreements")
        if disagreements:
            t0 = disagreements[0]
            print(f"    First disagreement at step t={t0}: Viterbi={orchard.cells[vit_path[t0]]}, Filter MAP={orchard.cells[map_path[t0]]}")
        jumps = [t for t in range(1, len(obs)) if T[actions[t]][map_path[t - 1], map_path[t]] == 0.0]
        print(f"    Filter-maximum sequence makes {len(jumps)} moves the motion model gives probability 0")
        t1 = next(t for t in jumps if vit_path[t] != map_path[t])
        print(
            f"    Example t={t1} ({ACTION_NAMES[actions[t1]]}): filter {orchard.cells[map_path[t1 - 1]]} -> {orchard.cells[map_path[t1]]}, "
            f"Viterbi {orchard.cells[vit_path[t1 - 1]]} -> {orchard.cells[vit_path[t1]]}"
        )

    # D5: Run 3 kidnapping (step 60)
    print("\n=== D5: Run 3 Kidnapping ===")
    path3 = os.path.join(BASE_DIR, "data", "partD", "run_3.csv")
    actions3, obs3, true3 = load_run_csv(path3, orchard)
    exact3 = exact_forward_filtering(orchard, T, actions3, obs3)
    exact3_err = expected_loc_error(orchard, exact3, true3)

    def mean_error(use_recovery: bool) -> Tuple[np.ndarray, np.ndarray]:
        errs = np.array([
            expected_loc_error(
                orchard,
                particle_filter(orchard, T_cdf, actions3, obs3, 1000, np.random.default_rng(1000 + sd), use_recovery)[0],
                true3,
            )
            for sd in range(20)
        ])
        return errs.mean(axis=0), errs

    err_std, all_std = mean_error(False)
    err_rec, all_rec = mean_error(True)

    # Recovery time after step 60 (first step >= 60 with expected error < 2.0)
    def recovery_time(err: np.ndarray, start: int = 60, thresh: float = 2.0) -> int | None:
        for t in range(start, len(err)):
            if err[t] < thresh:
                return t - start
        return None

    print(f"  Peak error at t=60: exact={exact3_err[60]:.2f}, standard PF={err_std[60]:.2f}, augmented PF={err_rec[60]:.2f}")
    print(f"  Exact recovery time: {recovery_time(exact3_err)} steps")
    for name, errs in (("Standard", all_std), ("Augmented", all_rec)):
        times = [recovery_time(e) for e in errs]
        done = [x for x in times if x is not None]
        print(f"  {name} PF recovery time (20 seeds): mean={np.mean(done):.1f}, min={min(done)}, max={max(done)}, never={len(times) - len(done)}")
        print(f"    mean error t=10..59: {errs[:, 10:60].mean():.2f}, t=60..100: {errs[:, 60:].mean():.2f}")

    plt.figure(figsize=(7, 4.5))
    plt.plot(exact3_err, label="Exact filter")
    plt.plot(err_std, label="Standard PF (N=1000, 20 seeds)")
    plt.plot(err_rec, label="PF + Recovery (N=1000, 20 seeds)")
    plt.axvline(60, color="red", linestyle="--", linewidth=1, label="Kidnapping (step 60)")
    plt.xlabel("Step")
    plt.ylabel("Expected localization error")
    plt.title("D5: Kidnapping Recovery (Run 3)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "d5_kidnapping.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()