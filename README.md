# Balloon Navigation: Planning and Reinforcement Learning

The balloon can only choose **UP** or **DOWN**. Wind controls horizontal motion. To reach the top-right corner of a 6 × 6 grid, should it climb immediately or stay on the ground and ride the wind?

This CPU-only PyTorch project compares finite-horizon dynamic programming (DP), value iteration (VI), and tabular Q-learning across **seven experiments and 270 training runs**. The two VI policies below differ at just one reachable state: **the start**. That decision doubles the length of the trip.

| Start with DOWN · 7 steps | Start with UP · 14 steps |
| :---: | :---: |
| ![VI at discount 0.9 rides the wind along the ground before climbing](./docs/benchmark/vi_traj_gamma0.9.gif) | ![VI at discount 0.99 climbs first, then descends to catch a second eastbound wind](./docs/benchmark/vi_traj_gamma0.99.gif) |
| Two risk penalties · **+6** total reward | No risk penalties · **+7** total reward |

[Reproduce the results](#reproduce-the-results) · [Experiment data](./docs/benchmark/summary.json) · [Equations and evaluation](./docs/methods.md) · [Notebook](./colab.ipynb)

## Which route is better?

The balloon starts at `(1, 0)` and aims for `(5, 5)`. Wind acts **after** the vertical move, even at the ground or ceiling. Reaching the goal pays +20. An ordinary step costs 1, but entering a risky ground cell costs 5 instead.

The shortcut pays two early penalties to collect the goal reward sooner: **20 − 2 × 5 − 4 = 6**. The detour avoids both penalties but takes 13 ordinary steps before reaching the goal: **20 − 13 = 7**.

| VI discount γ | 7-step discounted return | 14-step discounted return | Chosen route | Full-table updates |
| ---: | ---: | ---: | :--- | ---: |
| 0.9 | **−1.657** | −2.374 | Shortcut | 45 |
| 0.99 | 5.018 | **5.303** | Detour | 460 |
| 0.999 | 5.899 | **6.819** | Detour | 4,607 |

**Discounting reverses the ranking.** At γ = 0.9, the extra seven steps reduce the present value of the goal reward enough to favor the shortcut. At γ = 0.99 and 0.999, avoiding the penalties matters more.

**Planning time changes the decision, too.** With 1, 3, or 5 moves, DP cannot reach the goal from the start. It climbs to avoid penalties, returning −1, −3, and −5 respectively. With 7 or 9 moves it takes the shortcut. With 15 or 30 moves it takes the detour, and its initial policy matches VI at γ = 0.999 in all 19 reachable non-goal states, up from 15 of 19 at H = 9. [Compare the policies and paths](./docs/benchmark/paths.png).

**Why 4,607 updates for a 14-step trip?** VI starts from zero and stops when the largest absolute Q-value change is at most 0.01. The reachable states met this threshold after **15 updates** at all three discounts. The full-table check also includes the leftmost column, which the balloon cannot enter from the start. A balloon placed there would keep paying the step cost forever. [Reproduce the stopping-rule comparison](./docs/methods.md#why-value-iteration-takes-thousands-of-updates).

## Can Q-learning recover the planner’s policy?

VI updates every state–action pair using known transitions and rewards. Q-learning sees only sampled transitions and updates one pair at a time. The benchmark uses VI at **γ = 0.9** as the reference, with **α = 0.5**, **1,000 episodes** and **10 seeds** per exploration strategy.

| Training ε | Final agreement | Mean max Q-error | Greedy steps | Training return, last 100 |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 94.7% | 14.300 | 14 | +7.000 ± 0.000 |
| 0.1 | **100%** | 2.046 | 7 | +4.835 ± 0.250 |
| 0.5 | **100%** | 1.023 | 7 | −4.147 ± 1.277 |
| Linear: 0.5 → 0.01 | 97.4% | 1.110 | 7 | +5.663 ± 0.118 |
| Exponential: 0.5 → 0.01 | 95.3% | 2.225 | 7 | +5.864 ± 0.066 |

Training return is the undiscounted sum of rewards while exploring, reported as mean ± sample SD across seeds. Greedy evaluation turns exploration off. Agreement compares actions in 19 reachable non-goal states; Q-error measures the largest absolute difference from VI over reachable state–action pairs.

- **One missed decision mattered.** With ε = 0, the agent visited 36 of 38 nonterminal state–action pairs. Its only policy disagreement was at the start: it climbed instead of riding the ground wind. All ten seeds produced the same behavior on this deterministic map.
- **More exploration found the reference policy sooner.** Raising ε from 0.1 to 0.5 reduced the median interaction count at the first observed full match from **2,184.5 to 1,227.5**, but lowered late training return by 8.98 points. Both settings finished with full agreement in all ten runs.
- **Decay improved late returns over fixed ε = 0.5.** Both schedules took the shortcut in all ten final rollouts. Only 9 of 10 linear and 6 of 10 exponential runs recorded a full policy match at any checkpoint. [Compare all five learning curves](./docs/benchmark/schedules.png).

The runner checks every 25 episodes. With 19 evaluated states, 18 matches give 94.7%, so reaching the 95% threshold requires all 19. A first match need not persist.

![Fixed exploration rates compared by training return, Q-error, policy agreement and coverage across ten seeds](./docs/benchmark/exploration.png)

### Learning rate and exploration

Across the 25 fixed (α, ε) combinations, **α = 0.9, ε = 0.3** matched the numerical VI Q-table on reachable states in all ten runs. At the same ε, lowering α to 0.1 raised mean max Q-error to 1.097. Several heatmap cells round to 0.00; the [unrounded results](./docs/benchmark/summary.json) distinguish them.

![Five-by-five sweep of learning rate and exploration rate, showing average Q-error, agreement and late training return](./docs/benchmark/sensitivity.png)

**Scope.** These results describe one deterministic wind map and one fixed start. The simulator ends unsuccessful episodes after 50 steps with a −20 reward, while the planning model has no timeout. Q-learning does not observe the elapsed time. A matching route therefore does not establish that the entire Q-table has converged.

## Reproduce the results

Use Python 3.10+ with a compatible CPU PyTorch build. The [recorded environment](./docs/benchmark/summary.json) used Python 3.15.0, PyTorch 2.16.0, NumPy 2.5.5 and Matplotlib 3.11.2.

```bash
git clone https://github.com/Kevin-TKY/balloon-navigation-rl.git
cd balloon-navigation-rl
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The ten sanity checks cover execution, shapes and types, not optimality.

**Inspect a single policy** with [run.py](./run.py):

```bash
python run.py --method dp --horizon 9 --verbose
python run.py --method vi --discount 0.9 --tolerance 0.01
python run.py --method qlearning --discount 0.9 --num-episodes 1000 --alpha 0.5 --epsilon 0.1 --seed 0
```

**Run the full benchmark** from the repository root with [balloon_steps.py](./balloon_steps.py). Steps 5–7 reuse the fixed-ε runs from step 4.

```bash
python balloon_steps.py 1      # DP horizons and time-dependent policies
python balloon_steps.py 2      # VI reward propagation and discount sweep
python balloon_steps.py 3      # DP vs. VI
python balloon_steps.py 4      # Fixed exploration, seeds 0–9
python balloon_steps.py 5      # Interactions to 90% and 95% agreement
python balloon_steps.py 6      # 5 × 5 learning-rate / exploration grid
python balloon_steps.py 7      # Linear and exponential decay
python balloon_steps.py check  # 7 summaries, 270 runs, 270,000 episodes
```

The 25 fixed settings and two decay schedules each use ten seeds. Raw logs, plots and GIFs go to `figures/portfolio/01` through `07` (Git-ignored). [Selected figures and summaries](./docs/benchmark/) are included here; the combined JSON omits only the per-update VI histories. For custom plots, see the [visualization guide](./docs/methods.md#additional-visualization-options).

## Implementation

| Component | What it does |
| --- | --- |
| [MDP.py](./MDP.py) | Wind dynamics, model tensors and a sampling interface |
| [DP.py](./DP.py) | Vectorized backward induction and time-dependent policies |
| [VI.py](./VI.py) | Synchronous Bellman updates and a convergence test |
| [Qlearning.py](./Qlearning.py) | Seeded ε-greedy exploration and in-place temporal-difference updates |
| [visualize.py](./visualize.py) | Reachability, evaluation metrics, policy plots and trajectory GIFs |

This project builds on an educational gridworld and test harness. The benchmark extends the original single-seed experiments with coverage tracking, interaction counts, a hyperparameter sweep and exploration schedules.
