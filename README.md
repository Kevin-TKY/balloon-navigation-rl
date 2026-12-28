# Balloon Navigation with Reinforcement Learning

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

The balloon can only go **up or down**. Wind carries it sideways across a 6 × 6 map from (1, 0) to (5, 5). Each move earns one reward based on where the balloon lands. Reaching the goal pays **+20**, landing in a risky ground cell costs **5**, and any other move costs **1**. If the balloon still hasn't reached the goal on step 50, the simulator replaces that step's reward with **−20**.

Choosing DOWN at ground level keeps the balloon on the ground. The wind carries it east into risky cells on the first two moves. Choosing UP avoids both penalties. The two value iteration policies below agree in 18 of 19 reachable nonterminal states. **The first move alone doubles the trip length.** The totals under the animations are undiscounted.

| Ride the ground wind · 7 steps | Climb first · 14 steps |
| :---: | :---: |
| ![The balloon rides two eastward gusts along the ground, then climbs](docs/benchmark/vi_traj_gamma0.9.gif) | ![The balloon climbs first and catches another eastward gust on the way down](docs/benchmark/vi_traj_gamma0.99.gif) |
| γ = 0.90 · 20 − 2 × 5 − 4 × 1 = **+6** | γ = 0.99 · 20 − 13 × 1 = **+7** |

I compared finite-horizon dynamic programming (DP), value iteration (VI) and tabular Q-learning to see how far ahead a planner needs to look and how much exploration a learner needs to recover the same policy.

[Explore the notebook](analysis.ipynb) · [Seven experiments](docs/experiments.md) · [Methods](docs/methods.md) · [Run locally](#run-locally)

## Which route is better?

With six moves left, the goal is out of reach, so DP climbs to avoid the penalties. With **seven moves**, it takes the shortcut. With **15 moves**, it can afford the detour and earns one more point.

VI weights the first reward by 1, the second by γ, the third by γ², and so on. As γ increases, later rewards count for more and the preferred route **switches twice**.

![Shortcut return minus detour return crosses zero near 0.8701 and 0.9851](docs/assets/discount.svg)

- At **γ = 0.80**, the two immediate penalties outweigh the distant goal. The balloon climbs.
- At **γ = 0.90**, collecting the goal reward seven moves earlier makes the shortcut worthwhile.
- At **γ = 0.99**, future rewards retain nearly their full value. The detour wins again.

I [calculated the discounted return of each route](discount_sweep.py) directly from its rewards at 200 values of γ, from 0.800 to 0.999 in steps of 0.001. For each value, I also ran VI and followed its greedy policy from the start. **All 200 runs took the route with the higher discounted return**, choosing the shortcut 115 times and the detour 85 times.

## Does more exploration help Q-learning find the optimal policy sooner?

Both Q-learning and VI use **γ = 0.90** here. Q-learning estimates the discounted return of each action from experience. With probability ε it picks an action uniformly at random. Otherwise it picks the action with the higher Q-value. I trained each setting for 1,000 episodes per seed, using ten seeds and a learning rate of 0.5.

- **Final policy.** With exploration off, how many of the 19 decisions agree with VI, and how many steps does the trip take?
- **Learning speed.** Every 25 episodes I checked all 19 decisions. For each seed that reached a full match, I counted the training steps up to that first observation. The table reports the median across those seeds. A match can be temporary.
- **Cost of exploration.** The last column averages undiscounted returns over the final 100 episodes and across seeds. These episodes use the training ε, so the scores include the cost of random moves even after the policy has improved.

| Training ε | Final agreement | Greedy trip | Median steps to first full match | Mean return, last 100 episodes |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 94.7% | 14 steps | Never | +7.000 |
| 0.1 | 100% | 7 steps | 2,184.5 | +4.835 |
| 0.5 | 100% | 7 steps | 1,227.5 | −4.147 |

Raising ε from 0.1 to 0.5 cut the median by **957 steps**, but only 6 of 10 seeds reached a full match sooner. Late training return fell from +4.835 to −4.147. With exploration off, both settings produced a seven-step trip. [Compare fixed and decaying exploration](docs/experiments.md#exploration-and-learning-speed).

### Why does the greedy learner take the detour?

At ε = 0, the only disagreement with VI is the first move. Without discounting, the detour earns one extra point. At γ = 0.90, however, its discounted return is lower (−2.374 versus −1.657 for the shortcut).

The chart follows seed 0, the first of the ten runs for each setting. Solid lines show the two Q-values at the start after each episode. Dashed lines show the corresponding optimal values from VI.

![With ε = 0, the estimate for DOWN stops changing after episode 19. With ε = 0.1, it overtakes UP in episode 208.](docs/assets/start-values.svg)

Q-learning updates only the state and action it just tried. At **ε = 0**, the balloon chose DOWN at the start in episodes 2, 7, 13 and 19. After the two early penalties made the shortcut look costly, it never tried that first move again. The estimate stayed at −7.404, even as the learner discovered the value of later moves.

At **ε = 0.1**, repeated visits let the goal reward propagate back to the first move. By the end of episode 208, DOWN had overtaken UP and stayed ahead through episode 1,000.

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

These results describe one deterministic wind map and a fixed starting cell. The planning model omits the simulator's 50-step limit, and the learner cannot observe elapsed time.

This project grew out of Cornell CS 4789/5789. The wind environment and initial test harness come from the course. I implemented [DP](DP.py), [VI](VI.py) and [Q-learning](Qlearning.py), and extended the experiments with [multi-seed comparisons](benchmark.py), coverage measurements and a discount sweep.
