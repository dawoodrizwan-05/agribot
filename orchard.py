"""
orchard.py - Shared environment specification for CS-860 Project 2 (AgriBot).
Supports Map S, Map L, and any hidden Map H in the same text format.
Allowed libraries: numpy (standard library only otherwise).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

# Actions
N, S, E, W, HARVEST, CHARGE = 0, 1, 2, 3, 4, 5
ACTION_NAMES = ["N", "S", "E", "W", "HARVEST", "CHARGE"]
MOVE_ACTIONS = [N, S, E, W]

# (dr, dc) for N, S, E, W
DIRS = {
    N: (-1, 0),
    S: (1, 0),
    E: (0, 1),
    W: (0, -1),
}

# Perpendicular directions for slip
PERP_DIRS = {
    N: (E, W),
    S: (E, W),
    E: (N, S),
    W: (N, S),
}

# Symbols
FREE = "."
MUD = "M"
TREE = "T"
RIPE = "R"
DOCK = "D"


@dataclass(frozen=True)
class MoveOutcome:
    next_cell: int
    prob: float
    battery_cost: int


class Orchard:
    def __init__(
        self,
        map_path: str,
        b_max: int = 15,
        mud_p_intended: float = 0.60,
        free_p_intended: float = 0.85,
        num_bands: int = 5,
    ) -> None:
        self.map_path = map_path
        self.b_max = b_max
        self.num_bands = num_bands

        # Parse map text file
        with open(map_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        self.grid: List[str] = lines
        self.rows: int = len(lines)
        self.cols: int = len(lines[0])
        assert all(len(r) == self.cols for r in lines), "All map rows must have equal length."

        # Navigable cells (., M, D)
        self.cells: List[Tuple[int, int]] = []
        self.cell_to_idx: Dict[Tuple[int, int], int] = {}
        self.is_mud: List[bool] = []
        self.dock_coord: Tuple[int, int] | None = None
        self.ripe_trees: List[Tuple[int, int]] = []

        for r in range(self.rows):
            for c in range(self.cols):
                ch = self.grid[r][c]
                if ch in (FREE, MUD, DOCK):
                    idx = len(self.cells)
                    self.cells.append((r, c))
                    self.cell_to_idx[(r, c)] = idx
                    self.is_mud.append(ch == MUD)
                    if ch == DOCK:
                        self.dock_coord = (r, c)
                elif ch == RIPE:
                    self.ripe_trees.append((r, c))

        assert self.dock_coord is not None, "Map must contain a charging dock 'D'."
        self.num_cells: int = len(self.cells)
        self.dock_idx: int = self.cell_to_idx[self.dock_coord]
        self.num_ripe: int = len(self.ripe_trees)
        self.is_mud_arr = np.array(self.is_mud, dtype=bool)

        # Map each ripe tree index k -> set of adjacent navigable cell indices
        self.tree_adj_cells: List[List[int]] = []
        # Map each navigable cell index -> bitmask of adjacent ripe trees
        self.cell_adj_ripe_mask: np.ndarray = np.zeros(self.num_cells, dtype=np.int32)

        for k, (tr, tc) in enumerate(self.ripe_trees):
            adj = []
            for dr, dc in DIRS.values():
                nr, nc = tr + dr, tc + dc
                if (nr, nc) in self.cell_to_idx:
                    ci = self.cell_to_idx[(nr, nc)]
                    adj.append(ci)
                    self.cell_adj_ripe_mask[ci] |= (1 << k)
            self.tree_adj_cells.append(adj)

        # Transition parameters (supports Part E3 mud_p_intended sweeps)
        # For free cells: intended=0.85, stay=0.00, each perp=(1 - 0.85)/2 = 0.075
        # For mud cells: default intended=0.60, stay=0.30, each perp=0.05
        self.free_p_intended = free_p_intended
        self.free_p_stay = 0.0
        self.free_p_perp = (1.0 - free_p_intended) / 2.0

        self.mud_p_intended = mud_p_intended
        # Failure mass is split stay:slip:slip = 0.30:0.05:0.05 (the brief's ratio), so the
        # default is unchanged and every sweep value gives a valid distribution.
        self.mud_p_stay = 0.75 * (1.0 - mud_p_intended)
        self.mud_p_perp = 0.125 * (1.0 - mud_p_intended)

        # Precompute move transition outcomes: outcomes[cell_idx][action] -> List[MoveOutcome]
        self._move_outcomes: List[List[List[MoveOutcome]]] = self._build_move_outcomes()

        # Precompute sensor observation model parameters for Parts D & G
        self.trunk_counts = self._compute_trunk_counts()
        self.band_width = self.cols // self.num_bands
        self.cell_bands = np.array([min(c // self.band_width, self.num_bands - 1) for (_, c) in self.cells])
        self.obs_matrix = self._build_obs_matrix()

    def _step_coord(self, r: int, c: int, action: int) -> int:
        """Attempt a deterministic move from (r, c); blocked moves stay in place."""
        dr, dc = DIRS[action]
        nr, nc = r + dr, c + dc
        if (nr, nc) in self.cell_to_idx:
            return self.cell_to_idx[(nr, nc)]
        return self.cell_to_idx[(r, c)]

    def _build_move_outcomes(self) -> List[List[List[MoveOutcome]]]:
        """Precompute aggregated transition probabilities and battery costs per (cell, action)."""
        table: List[List[List[MoveOutcome]]] = []
        for idx, (r, c) in enumerate(self.cells):
            mud = self.is_mud[idx]
            cost = 2 if mud else 1
            p_int = self.mud_p_intended if mud else self.free_p_intended
            p_stay = self.mud_p_stay if mud else self.free_p_stay
            p_perp = self.mud_p_perp if mud else self.free_p_perp

            cell_actions: List[List[MoveOutcome]] = []
            for a in MOVE_ACTIONS:
                probs: Dict[int, float] = {}

                # Intended direction
                s_int = self._step_coord(r, c, a)
                probs[s_int] = probs.get(s_int, 0.0) + p_int

                # Stay in place (from mud slip)
                if p_stay > 0.0:
                    probs[idx] = probs.get(idx, 0.0) + p_stay

                # Perpendicular slips
                for pa in PERP_DIRS[a]:
                    s_perp = self._step_coord(r, c, pa)
                    probs[s_perp] = probs.get(s_perp, 0.0) + p_perp

                cell_actions.append(
                    [MoveOutcome(next_cell=ns, prob=p, battery_cost=cost) for ns, p in probs.items()]
                )
            table.append(cell_actions)
        return table

    def get_move_outcomes(self, cell_idx: int, action: int) -> List[MoveOutcome]:
        """Return possible (next_cell, prob, battery_cost) outcomes for a movement action."""
        return self._move_outcomes[cell_idx][action]

    def get_move_transition_matrix(self, action: int) -> np.ndarray:
        """Return dense (num_cells, num_cells) transition matrix T[s, s'] = P(s' | s, action)."""
        T = np.zeros((self.num_cells, self.num_cells), dtype=np.float64)
        for s in range(self.num_cells):
            for out in self._move_outcomes[s][action]:
                T[s, out.next_cell] += out.prob
        return T

    def _compute_trunk_counts(self) -> np.ndarray:
        """Number of trunks ('T' or 'R') in the 8-neighbourhood of each navigable cell."""
        counts = np.zeros(self.num_cells, dtype=np.int32)
        for idx, (r, c) in enumerate(self.cells):
            cnt = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        if self.grid[nr][nc] in (TREE, RIPE):
                            cnt += 1
            counts[idx] = cnt
        return counts

    def _build_obs_matrix(self) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Precompute P(o = (c, b) | cell) for all possible (trunk_count c, band b).
        - Trunk count c: exact 0.8, +1 or -1 with 0.1 each; out-of-range [0, 8] folds to true value.
        - Band beacon b: true band 0.7, neighbours 0.15 each; missing edge mass folds to true band.
        """
        obs_dict: Dict[Tuple[int, int], np.ndarray] = {}
        for c_obs in range(9):
            for b_obs in range(self.num_bands):
                p_vec = np.zeros(self.num_cells, dtype=np.float64)
                for s in range(self.num_cells):
                    # Trunk count likelihood
                    c_true = int(self.trunk_counts[s])
                    p_c = 0.0
                    for delta, mass in ((0, 0.8), (-1, 0.1), (1, 0.1)):
                        val = c_true + delta
                        if val < 0 or val > 8:
                            val = c_true
                        if val == c_obs:
                            p_c += mass

                    # Band beacon likelihood
                    b_true = int(self.cell_bands[s])
                    p_b = 0.0
                    for delta, mass in ((0, 0.70), (-1, 0.15), (1, 0.15)):
                        val = b_true + delta
                        if val < 0 or val >= self.num_bands:
                            val = b_true
                        if val == b_obs:
                            p_b += mass

                    p_vec[s] = p_c * p_b
                obs_dict[(c_obs, b_obs)] = p_vec
        return obs_dict

    def obs_likelihood(self, c_obs: int, b_obs: int) -> np.ndarray:
        """Return vector of length num_cells giving P(o = (c_obs, b_obs) | s)."""
        return self.obs_matrix[(c_obs, b_obs)]


if __name__ == "__main__":
    # Quick sanity check on Map S
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "data", "maps", "map_S.txt")
    orchard = Orchard(path, b_max=15)
    print(f"Loaded {orchard.map_path}: {orchard.rows}x{orchard.cols}")
    print(f"Navigable cells: {orchard.num_cells} (dock idx={orchard.dock_idx} at {orchard.dock_coord})")
    print(f"Ripe trees ({orchard.num_ripe}): {orchard.ripe_trees}")
    for a in MOVE_ACTIONS:
        T = orchard.get_move_transition_matrix(a)
        assert np.allclose(T.sum(axis=1), 1.0), f"Row sum != 1 for action {ACTION_NAMES[a]}"
    print("All move transition matrices passed row-sum unit test.")