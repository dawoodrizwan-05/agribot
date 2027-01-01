# CS-860 AgriBot project: data package

Coordinates are (row, column) with (0, 0) at the top-left of each map.

## maps/
- `map_S.txt` (15 x 15) and `map_L.txt` (30 x 30). Symbols: `.` free, `M` mud, `T` trunk, `R` ripe trunk, `D` dock.

## partB/  (fleet scheduling)
- `instance_1.json` ... `instance_5.json`: the five issued instances.
- `generator.py`: the instance generator. `python generator.py --tau 0.5 --seed 7 > inst.json`
- Format: `slots` = 24 (numbered 0..23), `robots` = 3, `rows` = 5, `max_work_between_charges` = 8,
  `charges_per_robot` = 2, `charge_duration` = 1, and a list of `tasks`, each with
  `id`, `kind` (harvest | spray), `row`, `duration`, `ready`, `deadline`.
- A task that starts at slot s occupies slots s .. s+duration-1 and must satisfy s >= ready and s + duration <= deadline.
- Charge tasks are not listed in the file: every robot has two, of one slot each, as stated in the brief.
- The energy limit applies to work done before the first charge, between the charges, and after the second charge.

## partC/  (Bayes' net)
- `bayes_net.json`: variables and their values, parents, CPTs, the harvest/wait utility table, and the probe cost.
- `field_log.csv`: 5,000 complete samples drawn from the network (one column per variable). Use the first n rows for C4.

## partD/  (localization on Map S)
- `run_1.csv`, `run_2.csv`, `run_3.csv`: 101 rows each, t = 0 .. 100.
- Columns: `t`, `action` (the action taken between t-1 and t; empty at t = 0), `trunk_count` and `band`
  (the observation received at t), `true_row` and `true_col` (for scoring only: never give them to your filter),
  `note` (marks the kidnapping in run 3; for scoring only).
- The robot's starting cell is unknown to the filter: start from a uniform belief over navigable cells.
- Motion and sensor models are exactly as specified in the brief. Battery is not modelled in these runs.
- Run 3: after the action at t = 60 the robot is moved to a random cell at least 8 steps away.
