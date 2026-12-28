# How the balloon learns to navigate

[Project overview](../README.md) · [Experiments and reproduction](experiments.md) · [Recorded results](benchmark/summary.json)

## State, actions and rewards

The [environment](../MDP.py) encodes position and altitude as `s = 6x + y`. The balloon starts at (1, 0) and aims for (5, 5). UP is action 0 and DOWN is action 1. Greedy ties favor UP throughout the project.

First change altitude by one cell, clipping at the ground and ceiling. Then apply the horizontal wind at that intermediate cell and clip again. Only the final cell determines the reward. From (1, 0), DOWN leaves the balloon on the ground before the wind carries it to (2, 0).

| Outcome, in priority order | Reward | Episode ends |
| --- | ---: | :---: |
| Reach the goal | +20 | Yes |
| Still outside the goal after 50 moves in the simulator | −20 | Yes |
| Land on the ground at x ≥ 2 | −5 | No |
| Any other move | −1 | No |

The planning model has an absorbing goal with zero subsequent reward. It omits the simulator's timeout. Q-learning observes only the cell, so it cannot distinguish the first move from the last allowed move at that cell. This difference matters for interpreting discrepancies with the planner.

## Finite-horizon dynamic programming

[DP](../DP.py) maximizes the undiscounted sum over H actions. Set the value after the final move to zero and work backward from H − 1 through 0.

```math
V_H(s)=0
```

```math
Q_t(s,a)=R(s,a)+\sum_{s'} P(s'\mid s,a)V_{t+1}(s')
```

```math
V_t(s)=\max_a Q_t(s,a),\qquad \pi_t(s)=\arg\max_a Q_t(s,a)
```

At H = 7, the policy at the start chooses DOWN at time 0 and UP at time 1. These entries describe the same cell with different amounts of time remaining. In the actual rollout the first move already takes the balloon to another cell.

## Discounted value iteration

[VI](../VI.py) starts with a zero table. Each iteration uses the entire previous table to compute the next one for a discount factor in [0, 1).

```math
Q_{k+1}(s,a)=R(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_b Q_k(s',b)
```

The solver returns the greedy policy, state values, update count and maximum absolute change in Q. It stops at a change of at most 0.01 by default, or after 10,000 updates. The benchmark checks the final change to detect a run that hit the cap without satisfying the tolerance.

### Comparing two paths independently of VI

The [route analysis](../discount_sweep.py) reconstructs arrival rewards from saved coordinates. With the first reward weighted by 1, the two returns are

```math
G_7=-5-5\gamma-\sum_{t=2}^{5}\gamma^t+20\gamma^6
```

```math
G_{14}=-\sum_{t=0}^{12}\gamma^t+20\gamma^{13}
```

The script samples the difference from 0.800 to 0.999 in increments of 0.001. Bisection refines each observed sign change. This compares two specific routes. The optional VI check separately tests the greedy trajectory, reward sequence and initial value at each sampled discount. It makes no claim about unsampled policies between grid points.

## Tabular Q-learning

[Q-learning](../Qlearning.py) samples a uniformly random action with probability ε and acts greedily otherwise. Each observation supplies a reward, a next state and an indicator d equal to 1 on a goal or timeout and 0 otherwise.

```math
y=r+\gamma(1-d)\max_b Q(s',b)
```

```math
Q(s,a)\leftarrow Q(s,a)+\alpha\left[y-Q(s,a)\right]
```

Only the sampled entry changes. The agent uses the greedy next action in its target even when it explores, making the update off-policy. At ε = 0, updates can still change the greedy action. A fixed learning rate and finite episode budget give no guarantee of exact convergence.

## How the benchmark measures learning

The [runner](../benchmark.py) evaluates each greedy policy before training and every 25 episodes in a separate environment. Only training transitions count toward the interaction budget. The model supplies a numerical VI reference and the reachable states for evaluation. Training uses `reset()` and `step()`.

**Maximum Q-error** compares both actions in all 20 reachable states, including the absorbing goal. Let S denote those states and A the action set.

```math
E_k=\max_{s\in S,\,a\in A}\left|Q_k(s,a)-Q_{\mathrm{VI}}(s,a)\right|
```

**Policy agreement** compares greedy actions on the 19 reachable nonterminal states B. The indicator counts matches with one tie-broken VI policy.

```math
A_k=\frac{1}{19}\sum_{s\in B}\mathbf{1}\left[\pi_k(s)=\pi_{\mathrm{VI}}(s)\right]
```

**Coverage** is the share of the 38 nonterminal state–action pairs sampled at least once. A single visit counts as much as a thousand visits.

**Time to agreement** counts transitions through the first logged checkpoint at or above a threshold. The reported median includes only seeds that reach it. Agreement can subsequently fall.

**Training return** sums undiscounted rewards while exploring. Learning curves show a trailing 50-episode average per seed, then the mean and one sample standard deviation across seeds. Tables summarize episodes 901–1,000 per seed.

**Exploration schedules** use `t = (episode - 1) / 999`. Linear decay uses `0.5 * (1 - t) + 0.01 * t` and exponential decay uses `0.5 * (0.01 / 0.5) ** t`. Both retain the Q-table and random generator across episodes.

## Why value iteration takes thousands of updates

The global stopping rule checks all 36 states. The wind in column zero never carries the balloon east, so the goal is unreachable from that column. Each transition there costs 1. Starting from zero, the magnitude of the change at update k in those cells is `γ^(k−1)` in exact arithmetic. As γ approaches 1 this term decays slowly, even though the balloon cannot enter that column from the benchmark start.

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
