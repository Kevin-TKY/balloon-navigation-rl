# Methods and evaluation

[Back to the benchmark](../README.md) · [Experiment summaries](./benchmark/summary.json)

## Markov decision process

The environment has 36 states on a 6 × 6 grid and two actions: UP and DOWN. Coordinates `(i, j)` represent horizontal position and altitude, encoded as `s = 6i + j`. The start is `(1, 0)` and the goal is `(5, 5)`.

A transition applies the vertical action first, then the wind at the intermediate cell, clipping movement at boundaries. The intermediate cell is not a visited MDP state. The released map is deterministic, but the planning implementations compute expectations over next states and also support stochastic transition tensors.

| Sampled outcome | Reward |
| --- | --- |
| Reach the goal | +20; episode ends |
| Fail to reach the goal by step 50 | −20; episode ends |
| Enter a risky bottom-row cell without timing out | −5 |
| Other nonterminal transition | −1 |

The planning model makes the goal absorbing with zero reward afterward. The objective is accumulated return, not simply shortest path: risk penalties and discounting can change the preferred route.

## Finite-horizon dynamic programming

Given the transition and reward models, backward induction solves the undiscounted H-step problem:

$$V_H^*(s)=0,$$

$$Q_t^*(s,a)=R(s,a)+\sum_{s'}P(s'|s,a)V_{t+1}^*(s'),$$

$$V_t^*(s)=\max_a Q_t^*(s,a),\qquad \pi_t^*(s)=\arg\max_a Q_t^*(s,a).$$

One backward pass from H − 1 to 0 suffices; there is no convergence loop. The policy depends on both state and time because the opportunity to earn future rewards changes with the remaining horizon.

For example, inspect the start cell in the H = 7 time slices. At t = 0 the policy selects DOWN to take the seven-step shortcut. At t = 1, a balloon still at that same cell would have only six moves left. It selects UP to avoid the ground penalty. This compares two entries in the policy table, not consecutive positions on the actual route.

## Infinite-horizon value iteration

For 0 ≤ γ < 1, the objective is expected discounted return. Synchronous Bellman optimality backups update all state–action pairs:

$$Q_{k+1}(s,a)=R(s,a)+\gamma\sum_{s'}P(s'|s,a)\max_{a'}Q_k(s',a').$$

Stop when the maximum absolute table change is at most the tolerance, or the iteration cap is reached. Extract values and a stationary policy with row-wise max and argmax.

The discounted Bellman operator is a contraction in the infinity norm, explaining convergence to its fixed point. Larger γ weakens the contraction bound; actual update counts still depend on the environment and tolerance.

The [route comparison](../README.md#which-route-is-better) evaluates both observed reward sequences at each discount, including the route VI did not choose. The first reward has weight 1:

```python
shortcut = [-5, -5] + [-1] * 4 + [20]
detour = [-1] * 13 + [20]
for gamma in (0.9, 0.99, 0.999):
    for route in (shortcut, detour):
        value = sum(gamma**t * r for t, r in enumerate(route))
        print(gamma, len(route), round(value, 3))
```

## Model-free tabular Q-learning

The agent obtains experience only through `reset()` and `step()`. An ε-greedy behavior policy samples uniformly from all actions with probability ε and chooses a greedy action otherwise. Random exploration may also choose the greedy action.

$$y=\begin{cases}r,&\text{if the episode ends},\\r+\gamma\max_{a'}Q(s',a'),&\text{otherwise},\end{cases}$$

$$Q(s,a)\leftarrow Q(s,a)+\alpha[y-Q(s,a)].$$

Only the observed state–action pair changes. Because the target is greedy even when behavior is exploratory, this is an **off-policy temporal-difference** method. Terminal transitions, including timeouts here, do not bootstrap. Argmax ties select the lowest action index, UP.

With ε = 0 there is no explicit exploration, although updates may still change the greedy action. Fixed α and ε are useful experimental controls, not a guarantee of exact asymptotic convergence; standard convergence results require suitable visitation and learning-rate conditions.

## Compare the methods fairly

| Method | Information | Update scope | Policy |
| --- | --- | --- | --- |
| DP | Transition and reward tables | All state–action pairs at each backward time step | Time-dependent |
| VI | Transition and reward tables | All state–action pairs per iteration | Stationary |
| Q-learning | Sampled transitions | One visited state–action pair per interaction | Stationary greedy policy after training |

**Modeling limitation:** DP and VI use an untruncated model. Q-learning's sampling interface adds the 50-step timeout and −20 terminal reward, but its state excludes elapsed time. Its table therefore cannot represent a fully time-dependent, timeout-aware value function. Exact agreement with VI is not guaranteed even with more training; visitation, exploration, and truncation all affect the comparison.

Long-horizon DP and VI with γ near 1 may favor similar routes without identical policies: finite horizons and discounting define different objectives. Policy agreement also compares against one tie-broken reference, not every equally valuable action.

## How the benchmark measures learning

The [benchmark runner](../balloon_steps.py) evaluates the greedy policy in a separate environment before training and every 25 episodes thereafter. These rollouts do not count toward the training interaction budget.

- **Episode return:** the undiscounted sum of sampled rewards, plotted with a 50-episode moving average. It evaluates the exploratory behavior policy, not only the final greedy policy.
- **Q-error:** maximum absolute difference from the VI reference over every action in states reachable from the fixed start:

  $$E_k=\max_{s\in S_{\mathrm{reach}},a\in A}|Q_k(s,a)-Q_{\mathrm{VI}}^*(s,a)|.$$

- **Policy agreement:** the fraction of reachable non-goal states whose greedy action matches VI:

  $$A_k=\frac{1}{|S_{\mathrm{eval}}|}\sum_{s\in S_{\mathrm{eval}}}\mathbf{1}[\arg\max_a Q_k(s,a)=\pi_{\mathrm{VI}}(s)],\quad S_{\mathrm{eval}}=S_{\mathrm{reach}}\setminus\{s_{\mathrm{goal}}\}.$$

The VI reference is numerical, at the chosen tolerance. Reachability uses the model **only for evaluation**; the Q-learning agent never reads transition or reward tables.

- **Coverage:** fraction of the 38 reachable nonterminal state–action pairs sampled at least once. Coverage does not say how often each pair was updated.
- **Time to agreement:** cumulative training transitions at the first logged checkpoint at or above the specified threshold. Medians exclude runs that never reached it. Later checkpoints can fall below the threshold.
- **Learning curves:** smooth each seed’s training returns with a trailing 50-episode window, then plot the mean and one sample standard deviation across seeds. The summary tables instead average episodes 901–1,000 per seed. Error bands describe variability, not confidence intervals.
- **Schedules:** for episode numbers 1 through 1,000, let `t = (episode - 1) / 999`. Linear decay uses `0.5 * (1 - t) + 0.01 * t`; exponential decay uses `0.5 * (0.01 / 0.5) ** t`. Both keep the same Q-table and random generator between episodes.

## Why value iteration takes thousands of updates

The global stopping rule checks all 36 states. The wind in column zero never carries the balloon east, so the goal is unreachable from that column. Each transition there costs 1. Starting from zero, the magnitude of the change at update $k$ in those cells is $\gamma^{k-1}$ in exact arithmetic. As γ approaches 1 this term decays slowly, even though the balloon cannot enter that column from the benchmark start.

To compare the two stopping criteria without changing the solver, run this diagnostic from the repository root. Both measurements use the same sequence of full-table updates.

```python
import torch
from MDP import build_default_balloon_mdp
from VI import ValueIteration
from visualize import _reachable_states

torch.set_num_threads(1)
for gamma in (0.9, 0.99, 0.999):
    env = build_default_balloon_mdp(discount=gamma)
    solver = ValueIteration(env)
    reachable = _reachable_states(env)
    q = torch.zeros_like(env.R)
    first = None
    for k in range(1, 10_001):
        new = solver.valueIterationStep(q)
        delta = (new - q).abs()
        q = new
        if first is None and delta[reachable].max().item() <= 0.01:
            first = k
        if delta.max().item() <= 0.01:
            print(gamma, first, k)  # discount, reachable, global
            break
```

## Additional visualization options

Run these commands from the repository root after [installation](../README.md#reproduce-the-results). These are single-seed visualizations, not the full benchmark.

```bash
python visualize.py --experiment all --save-dir figures

# Or run each group separately.
python visualize.py --experiment env --save-dir figures
python visualize.py --experiment dp --save-dir figures
python visualize.py --experiment vi --save-dir figures
python visualize.py --experiment qlearning --seed 0 --save-dir figures
```

Add `--show` for interactive plots. On a headless Unix machine, prefix the command with `MPLBACKEND=Agg`. PNGs and trajectory GIFs are saved under `figures/`, which is ignored by Git. The [notebook](../colab.ipynb) offers an interactive alternative; select a kernel with the dependencies installed and rerun cells for fresh results.

| Experiment | Default settings | What to inspect |
| --- | --- | --- |
| DP horizon sweep | H = 1, 3, 5, 7, 9 | Initial values and policies as the planning horizon changes |
| DP time slices | H = 7; selected time steps | Policy changes as the remaining horizon shrinks |
| VI propagation and discount sweep | γ = 0.9, 0.99, 0.999; tolerance = 0.01 | Reward propagation, policies, and convergence update counts |
| Q-learning exploration sweep | ε = 0, 0.1, 0.5; γ = 0.9; α = 0.5; 1,000 episodes | Returns, Q-error, policy agreement, and greedy trajectories |

Representative output names are `dp_horizon_sweep.png`, `vi_discount_sweep.png`, `vi_iterations_vs_discount.png`, `ql_learning_curves.png`, `ql_q_error.png`, and `ql_policy_agreement.png`. Trajectory GIFs reveal how actions and wind combine to move the balloon.

### Customize a single seed

The visualization CLI accepts only `--experiment`, `--save-dir`, `--show`, and `--seed`. Options such as `--num-episodes` belong to the single-run CLI, not the visualization CLI. To customize plotted experiments, use the Python API:

```python
from visualize import run_qlearning_experiments

results = run_qlearning_experiments(
    epsilons=(0.0, 0.1, 0.5),
    discount=0.9,
    num_episodes=2000,
    alpha=0.5,
    tolerance=0.01,
    log_every=25,
    seed=42,
    save_dir="figures/seed42",
    show=False,
)
```

Hold the episode budget, learning rate, discount, and VI tolerance fixed while varying exploration. Repeat with multiple seeds and separate output directories. **For nonzero Q-learning seeds, use the Q-learning-specific command or function:** the current `--experiment all` runner calls Q-learning with its default seed of 0.
