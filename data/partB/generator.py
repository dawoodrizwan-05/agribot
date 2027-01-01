"""Part B instance generator for the CS-860 AgriBot project.

Usage:  python csp_gen.py --tau 0.5 --seed 7 > instance.json

Model (matches the brief):
  - 3 robots (R0, R1, R2), 24 half-hour slots numbered 0..23.
  - 12 harvest tasks H0..H11 and 4 spray tasks S0..S3, each in one tree row 0..4.
  - Each task: duration d, ready slot r, deadline slot D.
    A task at start s occupies slots s .. s+d-1 and must satisfy  s >= r  and  s + d <= D.
  - Every row with a spray task has at least one harvest task; the spray starts only after
    all harvests in that row have finished.
  - Each robot has two CHARGE tasks of 1 slot (C<robot>a, C<robot>b); one robot charges at a time.
  - A robot works at most 8 slots before its first charge, between its charges, and after its last.
Window tightness tau in [0, 1]: each window is the task duration plus a slack of
round((1 - tau) * 12) slots, placed at a random position inside the day.
"""
import argparse, json, random

N_SLOTS, N_ROBOTS, N_ROWS = 24, 3, 5
MAX_SLACK = 12

def generate(tau, seed, n_harvest=12, n_spray=4):
    rng = random.Random(seed)
    slack = round((1 - tau) * MAX_SLACK)
    spray_rows = rng.sample(range(N_ROWS), n_spray)
    rows = spray_rows[:] + [rng.randrange(N_ROWS) for _ in range(n_harvest - n_spray)]
    rng.shuffle(rows)
    tasks = []
    def window(d, lo=0):
        width = min(N_SLOTS - lo, d + slack)
        r = rng.randint(lo, N_SLOTS - width)
        return r, r + width
    for i, row in enumerate(rows):
        d = rng.choice([1, 2, 2, 3])
        r, D = window(d)
        tasks.append({'id': f'H{i}', 'kind': 'harvest', 'row': row, 'duration': d, 'ready': r, 'deadline': D})
    for j, row in enumerate(spray_rows):
        d = rng.choice([2, 3])
        r, D = window(d, lo=4)
        tasks.append({'id': f'S{j}', 'kind': 'spray', 'row': row, 'duration': d, 'ready': r, 'deadline': D})
    return {'slots': N_SLOTS, 'robots': N_ROBOTS, 'rows': N_ROWS, 'max_work_between_charges': 8,
            'charge_duration': 1, 'charges_per_robot': 2, 'tau': tau, 'seed': seed, 'tasks': tasks}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tau', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    a = ap.parse_args()
    print(json.dumps(generate(a.tau, a.seed), indent=1))
