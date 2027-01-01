# CS-860 Project 2: AgriBot Under Uncertainty (Parts C-F)

Muhammad Dawood Rizwan (581868), Ali Hasnain Raza (582616), Maaz Khaled (581287)

The report is `AgriBot_Project2_Report.pdf`. It covers Parts C, D, E and F.

## Setup

Python 3.12 or later is needed for the pinned package versions.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Commands

Run these from the repository root. Seeds are fixed in the scripts, and each script rewrites its own `plots/` folder.
Times were measured on a Core i7-10510U laptop.

| Command | Time | Prints | Figures written |
|---|---|---|---|
| `python partC/partC.py` | 15 s | C1 to C5 | `partC/plots/c3_easy.png`, `c3_rare.png`, `c4_kl.png` |
| `python partD/partD.py` | 20 s | D2 to D5 | `partD/plots/d2_run1_heatmaps.png`, `d2_run2_heatmaps.png`, `d2_error_entropy.png`, `d3_tv_distance.png`, `d5_kidnapping.png` |
| `python partE/partE.py` | 17 s | E1 to E4 | `partE/plots/e3_policy_full.png`, `e3_policy_low.png`, `e4_loss_bound.png` |
| `python partF/partF.py` | 3 min 5 s | F1 to F3 | `partF/plots/f_learning_curves.png`, `f3_comparison.png` |
| `python partF/mud_check.py` | 50 s | Additional four-seed check in F3 | none |

Part F runs its 10 seeds in up to 4 processes. The results do not depend on the number of processes.

To check that a map file loads and that its transition rows sum to 1:

```powershell
python orchard.py data/maps/map_L.txt
```

## Layout

- `orchard.py`: map parser, motion model and sensor model shared by all parts
- `partC/`: Bayes' net inference, sampling, CPT learning, value of information
- `partD/`: exact filter, particle filter, Viterbi, kidnapping recovery
- `partE/`: harvesting MDP, value and policy iteration, stranding probability, loss bound
- `partF/`: Q-learning, SARSA and R-max, compared with Q* from Part E
- `data/`: the issued data package, unchanged
