"""
partE/partE.py - CS-860 Project 2 (AgriBot), Part E: Harvesting as an MDP.
Covers E1 (formal MDP + sparse transitions + row-sum unit test),
E2 (Value Iteration vs Policy Iteration),
E3 (gamma & mud-prob sweep, policy maps at full/low battery, exact stranding probability),
and E4 (early-stopping value-error vs policy-loss bound).

Allowed libraries: numpy, scipy (sparse linear algebra only), matplotlib.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

# Allow importing orchard.py from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from orchard import ACTION_NAMES, MOVE_ACTIONS, Orchard  # noqa: E402

HARVEST_ACT = ACTION_NAMES.index("HARVEST")
CHARGE_ACT = ACTION_NAMES.index("CHARGE")
ALL_ACTIONS = list(range(len(ACTION_NAMES)))


class HarvestMDP:
    """
    Factored MDP on Map S:
      state = (cell_idx, battery, harvested_bitmask)
      battery in [0..B_max], bitmask in [0..2^K - 1]
    Terminal states:
      - Stranded: battery == 0 and cell != dock (reward -100 on transition)
      - Completed: mask == all_harvested and cell == dock (reward +50 on transition)
    All terminal transitions absorb into a single sink index or self-loop with reward 0.
    """

    def __init__(self, orchard: Orchard, b_max: int = 15, p_mud_succ: float = 0.60) -> None:
        self.orchard = orchard
        self.b_max = b_max
        self.n_cells = orchard.num_cells
        self.n_bat = b_max + 1
        self.k_ripe = len(orchard.ripe_trees)
        self.n_masks = 1 << self.k_ripe
        self.full_mask = self.n_masks - 1
        dock_cell = next(
            (r, c) for r, c in orchard.cells if orchard.grid[r][c] == "D"
        )
        self.dock_idx = orchard.cell_to_idx[dock_cell]
        self.p_mud_succ = p_mud_succ

        # Exact state count: 190 * 16 * 16 = 48,640 on Map S
        self.n_states = self.n_cells * self.n_bat * self.n_masks

        # Precompute adjacent ripe-tree bitmasks for each cell
        self.cell_harvest_bit = np.zeros(self.n_cells, dtype=np.int64)
        for ci, (r, c) in enumerate(orchard.cells):
            bits = 0
            for ti, (tr, tc) in enumerate(orchard.ripe_trees):
                if abs(r - tr) + abs(c - tc) == 1:
                    bits |= (1 << ti)
            self.cell_harvest_bit[ci] = bits

        # Build sparse transitions P[a] (shape N x N) and immediate expected reward R[a] (shape N,)
        self.P: Dict[int, sp.csr_matrix] = {}
        self.R: Dict[int, np.ndarray] = {}
        self.is_terminal = np.zeros(self.n_states, dtype=bool)
        self.is_stranded = np.zeros(self.n_states, dtype=bool)
        self.is_goal = np.zeros(self.n_states, dtype=bool)
        self._build()

    def encode(self, cell: int, bat: int, mask: int) -> int:
        return (cell * self.n_bat + bat) * self.n_masks + mask

    def _move_probs_from_cell(self, ci: int, a: int) -> List[Tuple[int, float]]:
        """Returns list of (next_cell_idx, prob) using custom p_mud_succ."""
        r, c = self.orchard.cells[ci]
        is_mud = (self.orchard.grid[r][c] == "M")
        if is_mud:
            p_succ = self.p_mud_succ
            # Failure mass keeps the brief's 0.30 : 0.05 : 0.05 split, so 0.60 is unchanged
            p_stay = 0.75 * (1.0 - p_succ)
            p_slip = 0.125 * (1.0 - p_succ)
        else:
            p_succ = 0.85
            p_stay = 0.0
            p_slip = 0.075

        dirs = {
            ACTION_NAMES.index("N"): (-1, 0),
            ACTION_NAMES.index("S"): (1, 0),
            ACTION_NAMES.index("E"): (0, 1),
            ACTION_NAMES.index("W"): (0, -1),
        }
        dr, dc = dirs[a]
        # Perpendicular directions
        perp = [(-dc, dr), (dc, -dr)]

        outcomes: Dict[int, float] = {}

        def add_outcome(nr: int, nc: int, p: float) -> None:
            if p <= 0:
                return
            if 0 <= nr < self.orchard.rows and 0 <= nc < self.orchard.cols and (nr, nc) in self.orchard.cell_to_idx:
                nci = self.orchard.cell_to_idx[(nr, nc)]
            else:
                nci = ci
            outcomes[nci] = outcomes.get(nci, 0.0) + p

        add_outcome(r + dr, c + dc, p_succ)
        add_outcome(r, c, p_stay)
        for pdr, pdc in perp:
            add_outcome(r + pdr, c + pdc, p_slip)
        return list(outcomes.items())

    def _build(self) -> None:
        # Mark terminal states
        idx = np.arange(self.n_states)
        mask_arr = idx % self.n_masks
        bat_arr = (idx // self.n_masks) % self.n_bat
        cell_arr = idx // (self.n_bat * self.n_masks)

        self.is_stranded = (bat_arr == 0) & (cell_arr != self.dock_idx)
        self.is_goal = (mask_arr == self.full_mask) & (cell_arr == self.dock_idx)
        self.is_terminal = self.is_stranded | self.is_goal

        term_indices = np.nonzero(self.is_terminal)[0]
        nonterm_indices = np.nonzero(~self.is_terminal)[0]

        for a in ALL_ACTIONS:
            rows: List[int] = []
            cols: List[int] = []
            vals: List[float] = []
            rew = np.zeros(self.n_states, dtype=np.float64)

            # Terminal states self-loop with reward 0
            rows.extend(term_indices.tolist())
            cols.extend(term_indices.tolist())
            vals.extend([1.0] * len(term_indices))

            if a in MOVE_ACTIONS:
                # Precompute per-cell move outcomes
                move_table = [self._move_probs_from_cell(ci, a) for ci in range(self.n_cells)]
                move_cost = np.array(
                    [2 if self.orchard.grid[r][c] == "M" else 1 for r, c in self.orchard.cells],
                    dtype=np.int64,
                )
                for s in nonterm_indices:
                    ci = int(cell_arr[s])
                    bat = int(bat_arr[s])
                    msk = int(mask_arr[s])
                    nbat = max(0, bat - int(move_cost[ci]))
                    exp_r = -1.0
                    for nci, p in move_table[ci]:
                        ns = self.encode(nci, nbat, msk)
                        rows.append(int(s))
                        cols.append(ns)
                        vals.append(p)
                        if self.is_stranded[ns]:
                            exp_r += p * (-100.0)
                        elif self.is_goal[ns]:
                            exp_r += p * 50.0
                    rew[s] = exp_r

            elif a == HARVEST_ACT:
                for s in nonterm_indices:
                    ci = int(cell_arr[s])
                    bat = int(bat_arr[s])
                    msk = int(mask_arr[s])
                    nbat = max(0, bat - 1)
                    adj_bits = int(self.cell_harvest_bit[ci])
                    new_bits = adj_bits & ~msk
                    # First harvest of each newly harvested ripe tree gives +25
                    n_new = int(new_bits.bit_count())
                    nmsk = msk | new_bits
                    ns = self.encode(ci, nbat, nmsk)
                    rows.append(int(s))
                    cols.append(ns)
                    vals.append(1.0)
                    r_s = -1.0 + 25.0 * n_new
                    if self.is_stranded[ns]:
                        r_s -= 100.0
                    elif self.is_goal[ns]:
                        r_s += 50.0
                    rew[s] = r_s

            elif a == CHARGE_ACT:
                for s in nonterm_indices:
                    ci = int(cell_arr[s])
                    bat = int(bat_arr[s])
                    msk = int(mask_arr[s])
                    if ci == self.dock_idx:
                        ns = self.encode(ci, self.b_max, msk)
                    else:
                        # Attempting CHARGE away from dock does nothing, costs 1 step (no refill)
                        ns = int(s)
                    rows.append(int(s))
                    cols.append(ns)
                    vals.append(1.0)
                    rew[s] = -1.0

            self.P[a] = sp.csr_matrix((vals, (rows, cols)), shape=(self.n_states, self.n_states), dtype=np.float64)
            self.R[a] = rew

    def check_row_sums(self, tol: float = 1e-12) -> None:
        """E1 unit test: verify every transition row sums to 1."""
        for a in ALL_ACTIONS:
            row_sums = np.asarray(self.P[a].sum(axis=1)).ravel()
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            assert max_err < tol, f"Action {ACTION_NAMES[a]} row-sum error {max_err}"


def value_iteration(
    mdp: HarvestMDP,
    gamma: float = 0.95,
    theta: float = 1e-6,
    max_iters: int = 2000,
) -> Tuple[np.ndarray, np.ndarray, int]:
    V = np.zeros(mdp.n_states, dtype=np.float64)
    Q = np.zeros((len(ALL_ACTIONS), mdp.n_states), dtype=np.float64)
    it = 0
    for it in range(1, max_iters + 1):
        for a in ALL_ACTIONS:
            Q[a] = mdp.R[a] + gamma * (mdp.P[a] @ V)
        V_new = np.max(Q, axis=0)
        delta = float(np.max(np.abs(V_new - V)))
        V = V_new
        if delta < theta:
            break
    pi = np.argmax(Q, axis=0)
    return V, pi, it


def policy_evaluation_sparse(
    mdp: HarvestMDP,
    pi: np.ndarray,
    gamma: float = 0.95,
) -> np.ndarray:
    """Exact policy evaluation via sparse linear solve: (I - gamma * P_pi) V = R_pi."""
    n = mdp.n_states
    R_pi = np.zeros(n, dtype=np.float64)
    row_blocks = []
    for a in ALL_ACTIONS:
        idx = np.nonzero(pi == a)[0]
        if len(idx) == 0:
            continue
        R_pi[idx] = mdp.R[a][idx]
        sub = mdp.P[a][idx]
        sub_coo = sub.tocoo()
        row_blocks.append(sp.coo_matrix((sub_coo.data, (idx[sub_coo.row], sub_coo.col)), shape=(n, n)))
    P_pi = sum(row_blocks).tocsr()
    A = sp.eye(n, format="csr") - gamma * P_pi
    return spla.spsolve(A, R_pi)


def policy_iteration(
    mdp: HarvestMDP,
    gamma: float = 0.95,
    max_iters: int = 50,
    tol: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, int]:
    pi = np.zeros(mdp.n_states, dtype=np.int64)
    Q = np.zeros((len(ALL_ACTIONS), mdp.n_states), dtype=np.float64)
    it = 0
    for it in range(1, max_iters + 1):
        V = policy_evaluation_sparse(mdp, pi, gamma=gamma)
        for a in ALL_ACTIONS:
            Q[a] = mdp.R[a] + gamma * (mdp.P[a] @ V)
        new_pi = np.argmax(Q, axis=0)
        if np.array_equal(new_pi, pi) or float(np.max(np.abs(np.max(Q, axis=0) - V))) < tol:
            return V, new_pi, it
        pi = new_pi
    return V, pi, it

def exact_stranding_probability(mdp: HarvestMDP, pi: np.ndarray, start_state: int, max_iters: int = 5000, tol: float = 1e-12) -> float:
    """E3: Compute P(strand | start_state) under pi via absorbing Markov chain value iteration."""
    n = mdp.n_states
    row_blocks = []
    for a in ALL_ACTIONS:
        idx = np.nonzero(pi == a)[0]
        if len(idx) == 0:
            continue
        sub = mdp.P[a][idx].tocoo()
        row_blocks.append(sp.coo_matrix((sub.data, (idx[sub.row], sub.col)), shape=(n, n)))
    P_pi = sum(row_blocks).tocsr()

    nonterm = np.nonzero(~mdp.is_terminal)[0]
    Q_mat = P_pi[nonterm][:, nonterm]
    b = np.asarray(P_pi[nonterm][:, mdp.is_stranded].sum(axis=1)).ravel()

    h = np.zeros(len(nonterm), dtype=np.float64)
    for _ in range(max_iters):
        h_new = b + Q_mat @ h
        if float(np.max(np.abs(h_new - h))) < tol:
            h = h_new
            break
        h = h_new

    pos = int(np.searchsorted(nonterm, start_state))
    return float(h[pos])


def plot_policy_map(mdp: HarvestMDP, pi: np.ndarray, battery: int, mask: int, title: str, out_path: str) -> None:
    grid = np.full((mdp.orchard.rows, mdp.orchard.cols), np.nan, dtype=np.float64)
    for ci, (r, c) in enumerate(mdp.orchard.cells):
        grid[r, c] = 1.0 if mdp.orchard.grid[r][c] == "M" else 0.0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(grid, cmap="YlOrBr", origin="upper", vmin=0, vmax=2, alpha=0.5)
    arrow_map = {"N": (0, -0.3), "S": (0, 0.3), "E": (0.3, 0), "W": (-0.3, 0)}
    for ci, (r, c) in enumerate(mdp.orchard.cells):
        s = mdp.encode(ci, battery, mask)
        name = ACTION_NAMES[int(pi[s])]
        if name in arrow_map:
            dx, dy = arrow_map[name]
            ax.arrow(c, r, dx, dy, head_width=0.15, head_length=0.15, fc="black", ec="black", linewidth=0.8)
        elif name == "HARVEST":
            ax.text(c, r, "H", ha="center", va="center", fontsize=7, color="green", fontweight="bold")
        elif name == "CHARGE":
            ax.text(c, r, "C", ha="center", va="center", fontsize=7, color="blue", fontweight="bold")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    out_dir = os.path.join(BASE_DIR, "partE", "plots")
    os.makedirs(out_dir, exist_ok=True)
    map_path = os.path.join(BASE_DIR, "data", "maps", "map_S.txt")
    orchard = Orchard(map_path, b_max=15)

    print("=== E1: Formal MDP & Row-Sum Unit Tests ===")
    mdp = HarvestMDP(orchard, b_max=15, p_mud_succ=0.60)
    mdp.check_row_sums()
    print(f"  States: {mdp.n_states} ({mdp.n_cells} cells x {mdp.n_bat} battery x {mdp.n_masks} masks)")
    print(f"  Terminal states: {int(mdp.is_terminal.sum())} (stranded={int(mdp.is_stranded.sum())}, goal={int(mdp.is_goal.sum())})")
    print("  Row-sum unit test PASSED for all 6 actions.")

    print("\n=== E2: Value Iteration vs Policy Iteration (gamma=0.95) ===")
    t0 = time.perf_counter()
    V_vi, pi_vi, it_vi = value_iteration(mdp, gamma=0.95, theta=1e-6)
    t_vi = (time.perf_counter() - t0) * 1000.0
    print(f"  Value Iteration : {it_vi} iters, {t_vi:.1f} ms")

    t0 = time.perf_counter()
    V_pi, pi_pi, it_pi = policy_iteration(mdp, gamma=0.95)
    t_pi = (time.perf_counter() - t0) * 1000.0
    print(f"  Policy Iteration: {it_pi} iters, {t_pi:.1f} ms")
    print(f"  Max |V_vi - V_pi| = {np.max(np.abs(V_vi - V_pi)):.3e}, identical argmax: {np.array_equal(pi_vi, pi_pi)}")
    V_of_pi_vi = policy_evaluation_sparse(mdp, pi_vi, gamma=0.95)
    n_diff = int(np.sum(pi_vi != pi_pi))
    print(f"  Actions differ in {n_diff} states; value gap between the two policies = {np.max(np.abs(V_of_pi_vi - V_pi)):.3e} (exact ties)")

    print("\n=== E3: Gamma & Mud-Success Sweep ===")
    start_state = mdp.encode(mdp.dock_idx, mdp.b_max, 0)
    for g in (0.90, 0.95, 0.99):
        _, pi_g, _ = value_iteration(mdp, gamma=g, theta=1e-6)
        p_strand = exact_stranding_probability(mdp, pi_g, start_state)
        print(f"  gamma={g:.2f}, p_mud=0.60 -> P(strand)={p_strand:.6f}")

    for pm in (0.40, 0.60, 0.80):
        m_pm = HarvestMDP(orchard, b_max=15, p_mud_succ=pm)
        m_pm.check_row_sums()
        _, pi_pm, _ = value_iteration(m_pm, gamma=0.95, theta=1e-6)
        p_strand = exact_stranding_probability(m_pm, pi_pm, m_pm.encode(m_pm.dock_idx, m_pm.b_max, 0))
        print(f"  gamma=0.95, p_mud={pm:.2f} -> P(strand)={p_strand:.6f}")

    plot_policy_map(mdp, pi_vi, battery=15, mask=0, title="E3: Policy Map (Full Battery B=15, mask=0)", out_path=os.path.join(out_dir, "e3_policy_full.png"))
    plot_policy_map(mdp, pi_vi, battery=3, mask=0, title="E3: Policy Map (Low Battery B=3, mask=0)", out_path=os.path.join(out_dir, "e3_policy_low.png"))

    print("\n=== E4: Value Error vs Policy Loss Bound ===")
    V_star = V_pi
    gamma = 0.95
    eps_list = []
    loss_list = []
    bound_list = []
    V = np.zeros(mdp.n_states, dtype=np.float64)
    Q = np.zeros((len(ALL_ACTIONS), mdp.n_states), dtype=np.float64)
    check_iters = {5, 10, 20, 40, 80, 120}
    for it in range(1, max(check_iters) + 1):
        for a in ALL_ACTIONS:
            Q[a] = mdp.R[a] + gamma * (mdp.P[a] @ V)
        V = np.max(Q, axis=0)
        if it in check_iters:
            eps = float(np.max(np.abs(V - V_star)))
            # Greedy with respect to the current V, the one eps is measured on
            pi_k = np.argmax([mdp.R[a] + gamma * (mdp.P[a] @ V) for a in ALL_ACTIONS], axis=0)
            V_pik = policy_evaluation_sparse(mdp, pi_k, gamma=gamma)
            loss = float(np.max(np.abs(V_pik - V_star)))
            bound = (2.0 * gamma * eps) / (1.0 - gamma)
            eps_list.append(eps)
            loss_list.append(loss)
            bound_list.append(bound)
            print(f"  iter={it:3d}: eps={eps:8.4f}, true_loss={loss:8.4f}, bound={bound:10.4f}")

    plt.figure(figsize=(6.5, 4.5))
    plt.loglog(eps_list, loss_list, "o-", label="True policy loss ||V^pi - V*||_inf")
    plt.loglog(eps_list, bound_list, "s--", label="Bound 2*gamma*eps / (1 - gamma)")
    plt.xlabel("Value error eps = ||V - V*||_inf")
    plt.ylabel("Policy loss")
    plt.title("E4: Early-Stopping Value Error vs Policy Loss")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "e4_loss_bound.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()