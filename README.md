# Balloon Navigation with Reinforcement Learning

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

A balloon can only move **up or down**. Wind determines how far it drifts sideways. On this 6 × 6 map, two policies agree in 18 of 19 reachable nonterminal states. The one disagreement is at the start, and it **doubles the length of the trip**.

| Ride the ground wind · 7 steps | Climb first · 14 steps |
| :---: | :---: |
| ![The balloon rides two eastward gusts along the ground, then climbs](docs/benchmark/vi_traj_gamma0.9.gif) | ![The balloon climbs first and catches another eastward gust on the way down](docs/benchmark/vi_traj_gamma0.99.gif) |
| γ = 0.90 · Two penalties · **+6** total | γ = 0.99 · No penalties · **+7** total |

I compared finite-horizon dynamic programming (DP), value iteration (VI) and tabular Q-learning to see how far ahead a planner needs to look and how much exploration a learner needs to recover the same policy.

[Explore the notebook](analysis.ipynb) · [Seven experiments](docs/experiments.md) · [Methods](docs/methods.md) · [Run locally](#run-locally)

## Which route is better?

The balloon starts at (1, 0). Choosing DOWN at ground level leaves its altitude unchanged, so the wind pushes it east. Entering either of the first two risky cells costs 5 points. An ordinary move costs 1, and reaching (5, 5) pays 20.

With **seven moves** left, DP takes the shortcut. With six moves left at the same starting cell, the goal is out of reach and DP climbs to avoid the penalties. With **15 moves**, it can afford the detour and earns one more point.

VI discounts future rewards instead of imposing a deadline. As the discount factor γ increases, the preferred route **switches twice**.

![Shortcut return minus detour return crosses zero near 0.8701 and 0.9851](docs/assets/discount.svg)

- At **γ = 0.80**, the two immediate penalties outweigh the distant goal. The balloon climbs.
- At **γ = 0.90**, collecting the goal reward seven moves earlier makes the shortcut worthwhile.
- At **γ = 0.99**, future rewards retain nearly their full value. The detour wins again.

I calculated the crossings from the two reward sequences, then ran VI at **200 discounts** from 0.800 to 0.999. Every greedy route matched the higher-return path on that grid. [Inspect the calculation](discount_sweep.py).

## Can Q-learning find the shortcut?

Q-learning sees one transition at a time. I compared its greedy policy with VI at γ = 0.90 after 1,000 episodes per seed, using a learning rate of 0.5 and ten seeds per setting.

| Exploration ε | Final agreement | Greedy trip | First full match, median interactions | Late training return |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 94.7% | 14 steps | Never | +7.000 |
| 0.1 | 100% | 7 steps | 2,184.5 | +4.835 |
| 0.5 | 100% | 7 steps | 1,227.5 | −4.147 |

**A high agreement score can hide a costly decision.** Without explicit exploration, Q-learning missed only the starting action. Its longer trip earned more undiscounted points but had lower discounted value at γ = 0.90.

**Exploration has a cost during training.** Increasing ε from 0.1 to 0.5 shortened the wait for the first observed match. Random moves also reduced the average undiscounted return over the final 100 episodes. Both policies took seven steps with exploration turned off. [Compare fixed and decaying exploration](docs/experiments.md#exploration-and-learning-speed).

## Run locally

From the repository root, compare the saved routes using only Python 3.10+ and the standard library.

```bash
python discount_sweep.py
```

To run the solvers on CPU, create a virtual environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --method dp --horizon 7
python run.py --method vi --discount 0.99
python run.py --method qlearning --epsilon 0.1 --seed 0
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Run `python discount_sweep.py --verify` for the 200-point check or `python benchmark.py` for all **270 training runs**. The [reproduction guide](docs/experiments.md#reproduce-the-results) covers outputs, tests and individual experiment groups.

## Scope and credit

These results describe one deterministic wind map and a fixed starting cell. The simulator ends unsuccessful episodes at step 50 with a −20 reward. The planning model omits this timeout, and the learner cannot observe elapsed time.

This project grew out of Cornell CS 4789/5789. The wind environment and initial test harness come from the course. I implemented [DP](DP.py), [VI](VI.py) and [Q-learning](Qlearning.py), and extended the experiments with [multi-seed comparisons](benchmark.py), coverage measurements and a discount sweep.
