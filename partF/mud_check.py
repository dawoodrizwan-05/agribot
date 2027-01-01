"""
partF/mud_check.py - supplementary check for the F3 discussion.
Counts where Q-learning and SARSA strand during the last 4,000 of 20,000 training
episodes, and how much low-battery time (battery <= 5) each spends on mud.
Uses 4 of the 10 seeds from partF.py. Run: python partF/mud_check.py
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Tuple

import numpy as np

import partF as F

N_EPISODES, TAIL, LOW_BATTERY = 20000, 4000, 5
SEEDS = (100, 101, 102, 103)


def run(job: Tuple[str, int]) -> Dict[str, int]:
    algo, seed = job
    F._init_worker(0.95)
    sim = F._W["sim"]
    mdp = sim.mdp
    mud = mdp.orchard.is_mud_arr
    base_step, base_reset = sim.step, sim.reset
    episode = 0
    c = {"low": 0, "low_mud": 0, "strand": 0, "strand_mud": 0, "harvest": 0}

    def reset() -> int:
        nonlocal episode
        episode += 1
        return base_reset()

    def step(s: int, a: int, rng: np.random.Generator) -> Tuple[int, float, bool]:
        ns, r, done = base_step(s, a, rng)
        if episode > N_EPISODES - TAIL:
            on_mud = bool(mud[s // (mdp.n_bat * mdp.n_masks)])
            if (s // mdp.n_masks) % mdp.n_bat <= LOW_BATTERY:
                c["low"] += 1
                c["low_mud"] += on_mud
            if sim.is_stranded[ns]:
                c["strand"] += 1
                c["strand_mud"] += on_mud
            c["harvest"] += r > 0
        return ns, r, done

    sim.step, sim.reset = step, reset
    F.run_td_agent(
        algo=algo, n_episodes=N_EPISODES, gamma=0.95, max_steps=150, seed=seed,
        eval_every=N_EPISODES, **F._W,
    )
    return c


def main() -> None:
    algos = ("q_learning", "sarsa")
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(run, [(a, s) for a in algos for s in SEEDS]))
    for i, algo in enumerate(algos):
        part = rows[i * len(SEEDS):(i + 1) * len(SEEDS)]
        t = {k: sum(int(x[k]) for x in part) / len(SEEDS) for k in part[0]}
        print(
            f"{algo:10s}: stranded {t['strand']:.0f} of {TAIL} ({t['strand'] / TAIL:.1%}), "
            f"from mud {t['strand_mud'] / t['strand']:.1%}, "
            f"low-battery steps on mud {t['low_mud'] / t['low']:.1%}, "
            f"harvests per episode {t['harvest'] / TAIL:.2f}"
        )


if __name__ == "__main__":
    main()
