# Balloon navigation experiments

[Overview](../README.md) · [Methods and metric definitions](methods.md) · [Notebook](../analysis.ipynb) · [Saved results](benchmark/summary.json)

The [benchmark](../benchmark.py) groups seven studies into planning and learning. The numeric identifiers below correspond to the `step` fields in the saved JSON.

| Study | Question | Output directory |
| :--- | :--- | :--- |
| 1 | When does the goal come within the planning horizon? | `dp/` |
| 2 | How does discounting change the path and VI convergence? | `vi/` |
| 3 | Where do the DP and VI policies differ? | `comparison/` |
| 4 | How does fixed exploration affect learning? | `exploration/` |
| 5 | How many training transitions precede the first policy match? | `efficiency/` |
| 6 | Which learning rates and exploration rates work together? | `sensitivity/` |
| 7 | What happens when exploration decreases over time? | `schedules/` |

## Planning horizons and discounting

With horizons of 1, 3 and 5, DP climbs and earns −1, −3 and −5 respectively. At 7 and 9 it takes the shortcut for +6. At 15 and 30 it has time to take the detour for +7. The first decision rule across reachable nonterminal states agrees with VI at γ = 0.999 in 15 of 19 states for H = 9 and all 19 for H = 15 and 30.

![DP and VI policies and trajectories for three horizons and a high discount](benchmark/paths.png)

| VI discount | 7-step value | 14-step value | Chosen route | Full-table updates |
| ---: | ---: | ---: | :--- | ---: |
| 0.900 | **−1.657** | −2.374 | Shortcut | 45 |
| 0.990 | 5.018 | **5.303** | Detour | 460 |
| 0.999 | 5.899 | **6.819** | Detour | 4,607 |

The maximum change over reachable states alone met the tolerance after 15 updates in all three cases. Cells in the unreachable left column keep accumulating step costs. The [stopping-rule diagnostic](methods.md#why-value-iteration-takes-thousands-of-updates) measures both criteria on the same sequence of updates.

The [additional discount sweep](../discount_sweep.py) checks 200 settings. The 14-step route wins at 0.800–0.870 and 0.986–0.999 (85 settings). The shortcut wins at 0.871–0.985 (115 settings). The two return curves cross near 0.87007407 and 0.98511648. This analysis is separate from the seven archived studies.

## Exploration and learning speed

The reference policy comes from VI at γ = 0.9. Each setting uses α = 0.5, ten seeds (0–9), zero initial Q-values and 1,000 episodes per seed. Late return is the undiscounted training return over the last 100 episodes, summarized as mean ± sample standard deviation across seeds. Greedy trips use ε = 0 at evaluation.

| Training ε | Final agreement | Mean max Q-error | Greedy steps | Late return |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 94.7% | 14.300 | 14 | +7.000 ± 0.000 |
| 0.1 | 100% | 2.046 | 7 | +4.835 ± 0.250 |
| 0.5 | 100% | 1.023 | 7 | −4.147 ± 1.277 |
| Linear, 0.5 → 0.01 | 97.4% | 1.110 | 7 | +5.663 ± 0.118 |
| Exponential, 0.5 → 0.01 | 95.3% | 2.225 | 7 | +5.864 ± 0.066 |

With ε = 0, all seeds visited the same 36 of 38 reachable nonterminal state–action pairs. The only action disagreement was at the start. With ε = 0.1 and 0.5, every final greedy action matched VI, even though the Q-values still differed.

![Fixed exploration rates compared by return, Q-error, agreement and coverage](benchmark/exploration.png)

A 95% agreement threshold requires 19 of 19 matches because 18 of 19 is only 94.7%. The first observed match can occur up to 25 episodes after a change, and a short-lived match between checkpoints can go undetected.

| Training ε | Seeds ever reaching full agreement | Median training transitions among those seeds |
| :--- | ---: | ---: |
| 0 | 0/10 | — |
| 0.1 | 10/10 | 2,184.5 |
| 0.5 | 10/10 | 1,227.5 |
| Linear decay | 9/10 | 1,154 |
| Exponential decay | 6/10 | 1,375.5 |

Raising ε from 0.1 to 0.5 reduced the median count by 957 transitions, while late training return fell by 8.98 points. The first full match came sooner at ε = 0.5 for 6 of 10 paired seeds. Counts ranged from 1,166 to 9,842 at ε = 0.1 and from 516 to 5,397 at ε = 0.5. Both decay schedules took the shortcut in all ten final rollouts. The lower success counts for full agreement show how much a single path can miss about the rest of the policy.

![Fixed and decaying exploration compared over 1,000 training episodes](benchmark/schedules.png)

### Why the first move differs

[The start-state traces](assets/start-values.svg) use seed 0, the first seed in each group. The learner starts with both Q-values at zero. With ε = 0 it breaks the tie in favor of UP. The first reward is −1, so the update with α = 0.5 puts UP at −0.5. DOWN still has a value of zero and becomes the greedy choice for episode 2. The first risky cell costs 5 points, bringing DOWN to −2.5.

The learner tries DOWN at the start again in episodes 7, 13 and 19. Its estimate then stays at −7.404. With ε = 0.1, the estimate for DOWN overtakes UP at the end of episode 208 and remains higher. This is a change at one state. The full-policy metric above compares all 19 states at 25-episode intervals.

## Learning rate and exploration

The grid combines α in {0.1, 0.3, 0.5, 0.7, 0.9} with ε in {0, 0.05, 0.1, 0.3, 0.5}. At ε = 0.3, α = 0.9 matched the numerical VI Q-table on reachable states in all ten runs. Lowering α to 0.1 raised mean max Q-error to 1.097. Some cells round to 0.00 in the figure. The [notebook](../analysis.ipynb) displays small errors in scientific notation.

![Learning rate and exploration grid for Q-error, policy agreement and training return](benchmark/sensitivity.png)

## Reproduce the results

Start with the [CPU installation](../README.md#run-locally) and run commands from the repository root. The original [summary](benchmark/summary.json) records Python 3.15.0, PyTorch 2.16.0, NumPy 2.5.5 and Matplotlib 3.11.2. The version ranges in `requirements.txt` allow other compatible environments.

```bash
python test.py
python -m unittest discover -v
python discount_sweep.py --verify
python benchmark.py
python benchmark.py check
```

The full run writes plots, per-seed logs and a combined summary under `figures/benchmark/`. Study 5 reads study 4's logs, and studies 6 and 7 reuse its three fixed settings. The 25 fixed configurations and two schedules give 27 × 10 = **270 distinct runs**, or **270,000 training episodes**. The check validates study files, run identities, episode counts, logged checkpoints, visit totals and consistency of the combined summary.

For a partial run, choose a fresh output directory. Running both groups there creates the combined summary. The runner refuses to overwrite an existing study.

```bash
python benchmark.py planning --output figures/repeat
python benchmark.py learning --output figures/repeat
python benchmark.py check --output figures/repeat
python discount_sweep.py --summary figures/repeat/summary.json --verify
```

### Compare a rerun with the archive

The strict check below compares all seven result objects, ignoring environment metadata. Different library builds may produce numerical differences. Inspect the individual records if a comparison fails.

```python
import json
from pathlib import Path

def results(path):
    return [(r["step"], r["results"]) for r in json.loads(Path(path).read_text())]

assert results("figures/benchmark/summary.json") == results("docs/benchmark/summary.json")
```

### Generate figures

```bash
python plot_discount.py
python plot_start_values.py
python visualize.py --experiment all --seed 42 --save-dir figures/seed42
```

[plot_discount.py](../plot_discount.py) regenerates the discount chart from saved paths. [plot_start_values.py](../plot_start_values.py) reruns the two seed-0 training sessions on CPU and records the start-state Q-values after every episode. It writes [start-values.svg](assets/start-values.svg) without modifying the benchmark archive. [visualize.py](../visualize.py) runs single-seed illustrations and accepts `env`, `dp`, `vi` or `qlearning` to select a subset. Add `--show` for interactive windows. The [full benchmark](../benchmark.py) generates the multi-seed plots.
