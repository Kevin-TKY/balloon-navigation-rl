"""Copy next to VI.py. Run python balloon_steps.py 1 through 7 in order."""
import argparse
import json
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import visualize as viz
from DP import DynamicProgramming
from MDP import build_default_balloon_mdp as make
from Qlearning import QLearning
from VI import ValueIteration

ROOT = Path("figures/portfolio")
ALPHAS = (.1, .3, .5, .7, .9)
EPS = (0., .05, .1, .3, .5)
BASE = (0., .1, .5)
N = 1000
SEEDS = range(10)
GAMMA = .9
TOL = .01


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def figure(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def rollout(env, policy):
    """Use the same sampling interface for every method, stopping DP at H."""
    state = env.reset()
    path = [state]
    rewards = []
    for t in range(len(policy) if policy.ndim == 2 else env.max_episode_steps):
        action = policy[t, state] if policy.ndim == 2 else policy[state]
        state, reward, done = env.step(int(action))
        path.append(state)
        rewards.append(float(reward))
        if done:
            break
    return dict(goal=env.is_goal(state), steps=len(rewards), total_return=sum(rewards),
                path=path, coordinates=[env.state_to_coord(s) for s in path])


def dp(out):
    viz.plot_environment(make(horizon=7), save_path=str(out / "wind.png"))
    plt.close("all")
    runs = viz.run_dp_horizon_sweep(horizons=(1, 3, 5, 7, 9), save_dir=str(out))
    viz.run_dp_time_slices(horizon=7, times=range(7), save_dir=str(out))
    rows = [dict(H=r["horizon"], value=r["V0_initial"],
                 **rollout(make(horizon=r["horizon"]), r["pi"])) for r in runs]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r["H"] for r in rows], [r["value"] for r in rows], "o-")
    ax.set(xlabel="Horizon", ylabel="Start value", xticks=[r["H"] for r in rows])
    figure(fig, out / "start_value.png")
    return rows


def vi(out):
    runs = viz.run_vi_discount_sweep(discounts=(.9, .99, .999), tolerance=TOL, save_dir=str(out))
    fig, ax = plt.subplots(figsize=(7, 4))
    rows = []
    for r in runs:
        gamma = r["discount"]
        viz.run_vi_propagation(discount=gamma, tolerance=TOL, save_dir=str(out))
        env = make(discount=gamma)
        solver = ValueIteration(env)
        q = torch.zeros_like(env.R)
        errors = []
        for _ in range(r["n_iters"]):
            new = solver.valueIterationStep(q)
            errors.append(float((new - q).abs().max()))
            q = new
        assert errors[-1] == r["epsilon"] and errors[-1] <= TOL
        ax.plot(range(1, len(errors)+1), errors, ".-", label=f"γ = {gamma}")
        rows.append(dict(gamma=gamma, value=r["V_initial"], updates=len(errors),
                         residual=errors[-1], history=errors, **rollout(env, r["pi"])))
    ax.set(xlabel="Bellman update", ylabel="Max absolute change in Q")
    ax.axhline(TOL, ls=":", color="black", label="Tolerance")
    ax.legend()
    figure(fig, out / "convergence.png")
    return rows


def reference(gamma):
    env = make(discount=gamma)
    q, pi, _, _, residual = viz._q_star_from_vi(env, tolerance=TOL)
    assert residual <= TOL
    reach = viz._reachable_states(env)
    return env, q, pi, reach, [s for s in reach if not env.is_goal(s)]


def agreement(pi, ref, idx):
    return int((pi[idx] == ref[idx]).sum()) / len(idx)


def compare(out):
    env, q, ref, _, idx = reference(.999)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    rows = []
    for ax, h in zip(axes, (9, 15, 30, None)):
        label = f"DP H={h}" if h else "VI γ=0.999"
        policy = DynamicProgramming(make(horizon=h)).dynamicProgramming()[0] if h else ref
        first = policy[0] if h else policy
        result = rollout(env, policy)
        diff = [s for s in idx if first[s] != ref[s]]
        ties = [s for s in diff if torch.isclose(q[s, 0], q[s, 1], atol=1e-6, rtol=0)]
        rows.append(dict(method=label, agreement=agreement(first, ref, idx),
                         disagreements=diff, vi_ties_among_disagreements=ties, **result))
        viz.plot_policy(env, first, ax=ax, trajectory=result["path"], title=label)
    figure(fig, out / "paths.png")
    return rows


class TrackedAgent(QLearning):
    def __init__(self, env, seed):
        super().__init__(env, seed=seed)
        self.visits = np.zeros((self.nStates, self.nActions), dtype=int)

    def epsilonGreedy(self, Q, state, epsilon):
        action = super().epsilonGreedy(Q, state, epsilon)
        self.visits[state, action] += 1
        return action


def train(alpha, strategy, seed, baseline):
    env, target, ref, reach, idx = baseline  # evaluation only
    agent = TrackedAgent(make(discount=GAMMA), seed)
    q = torch.zeros(agent.nStates, agent.nActions)
    logs, returns, rates = [], [], []
    wins = 0

    def log(ep):
        pi = q.argmax(1)
        logs.append(dict(episode=ep, interactions=int(agent.visits.sum()),
                         q_error=float((q[reach] - target[reach]).abs().max()),
                         agreement=agreement(pi, ref, idx),
                         coverage=float((agent.visits[idx] > 0).mean()),
                         policy=pi.tolist(), **rollout(env, pi)))

    log(0)
    for ep in range(1, N+1):
        t = (ep-1)/(N-1)
        if strategy == "linear":
            eps = .5*(1-t) + .01*t
        elif strategy == "exponential":
            eps = .5*(.01/.5)**t
        else:
            eps = strategy
        rates.append(eps)
        # Carry both Q and the agent's RNG forward, changing epsilon only between episodes.
        q, _, rewards = agent.qLearning(q, num_episodes=1, alpha=alpha, epsilon=eps)
        returns.append(rewards[0])
        wins += int(agent.mdp.is_goal(agent.mdp.current_state))
        if ep % 25 == 0:
            log(ep)
    return dict(alpha=alpha, strategy=strategy, seed=seed, gamma=GAMMA, tolerance=TOL,
                returns=returns, epsilons=rates, success=wins/N, logs=logs,
                visits=agent.visits.tolist(), Q=q.tolist())


def batch(out, alpha, strategy, baseline):
    rows = []
    for seed in SEEDS:
        print(f"α={alpha} ε={strategy} seed={seed}", flush=True)
        r = train(alpha, strategy, seed, baseline)
        save(out / f"a{alpha}_e{strategy}_s{seed}.json", r)
        rows.append(r)
    return rows


def fixed():
    groups = {}
    for e in BASE:
        files = [ROOT / "04" / f"a0.5_e{e}_s{s}.json" for s in SEEDS]
        if not all(p.is_file() for p in files):
            raise SystemExit("Run step 4 first.")
        groups[e] = [json.loads(p.read_text()) for p in files]
    return groups


def stats(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))


def summarize(rows):
    result = dict(alpha=rows[0]["alpha"], strategy=rows[0]["strategy"],
                  train_success=stats([r["success"] for r in rows]),
                  first100=stats([np.mean(r["returns"][:100]) for r in rows]),
                  last100=stats([np.mean(r["returns"][-100:]) for r in rows]))
    for key in ("q_error", "coverage", "agreement", "goal", "steps", "total_return", "interactions"):
        result[key] = stats([r["logs"][-1][key] for r in rows])
    for threshold in (.9, .95):
        hits = [next((p["interactions"] for p in r["logs"] if p["agreement"] >= threshold),
                     None) for r in rows]
        reached = [x for x in hits if x is not None]
        result[f"first_observed_{threshold}"] = dict(
            by_seed=hits, count=len(reached), median_if_reached=float(np.median(reached)) if reached else None)
    return result


def curves(out, groups):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, key, title in zip(axes.flat, ("returns", "q_error", "agreement", "coverage"),
                              ("Training return (50 episodes)", "Max Q error vs VI",
                               "Greedy agreement with VI", "State-action coverage")):
        for strategy, rows in groups.items():
            if key == "returns":
                data = np.array([np.convolve(r[key], np.ones(50)/50, mode="valid") for r in rows])
                x = np.arange(50, N+1)
            else:
                data = np.array([[p[key] for p in r["logs"]] for r in rows])
                x = [p["episode"] for p in rows[0]["logs"]]
            avg, sd = data.mean(0), data.std(0, ddof=1)
            line, = ax.plot(x, avg, label=f"ε: {strategy}")
            ax.fill_between(x, avg-sd, avg+sd, color=line.get_color(), alpha=.13)
        ax.set(title=title, xlabel="Episode")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Q-learning · 10 seeds · mean ± 1 sample SD")
    figure(fig, out / "learning.png")
    return [summarize(rows) for rows in groups.values()]


def exploration(out):
    baseline = reference(GAMMA)
    groups = {e: batch(out, .5, e, baseline) for e in BASE}
    env = baseline[0]
    for e, rows in groups.items():
        q = torch.tensor(rows[0]["Q"])
        pi = q.argmax(1)
        states, actions, rewards = viz.greedy_trajectory(env, pi)
        viz.save_trajectory_gif(env, states, str(out / f"greedy_{e}.gif"), pi=pi,
                                background_V=q.amax(1), actions=actions, rewards=rewards,
                                title=f"ε={e}, seed 0")
    return curves(out, groups)


def efficiency(out):
    env, _, ref, _, idx = reference(GAMMA)
    dp_pi, _ = DynamicProgramming(make(horizon=15)).dynamicProgramming()
    vi_result = rollout(env, ref)
    results = {"VI": vi_result, "DP15": dict(agreement=agreement(dp_pi[0], ref, idx),
                                            **rollout(env, dp_pi)), "Q-learning": []}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for e, rows in fixed().items():
        summary = summarize(rows)
        summary["return_gap_vi_minus_ql"] = vi_result["total_return"] - summary["total_return"]["mean"]
        summary["unvisited_pairs_by_seed"] = [
            [[s, a] for s in idx for a in range(env.nActions) if r["visits"][s][a] == 0] for r in rows]
        results["Q-learning"].append(summary)
        for ax, metric in zip(axes, ("agreement", "total_return")):
            for i, row in enumerate(rows):
                ax.plot([p["interactions"] for p in row["logs"]], [p[metric] for p in row["logs"]],
                        alpha=.45, color=f"C{BASE.index(e)}", label=f"ε={e}" if i == 0 else None)
    for ax, title in zip(axes, ("Greedy agreement with VI", "Greedy rollout return")):
        ax.set(xlabel="Training interactions", title=title)
        ax.legend()
    axes[1].axhline(vi_result["total_return"], color="black", ls=":")
    figure(fig, out / "efficiency.png")
    return results


def sensitivity(out):
    groups = fixed()
    baseline = reference(GAMMA)
    rows = []
    for a in ALPHAS:
        for e in EPS:
            runs = groups[e] if a == .5 and e in groups else batch(out, a, e, baseline)
            rows.append(summarize(runs))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, metric, title in zip(axes, ("q_error", "agreement", "last100"),
                                 ("Max Q error", "Policy agreement", "Last 100 training returns")):
        z = np.array([r[metric]["mean"] for r in rows]).reshape(len(ALPHAS), len(EPS))
        im = ax.imshow(z, cmap="viridis_r" if metric == "q_error" else "viridis")
        ax.set_xticks(range(len(EPS)), labels=EPS)
        ax.set_yticks(range(len(ALPHAS)), labels=ALPHAS)
        ax.set(title=title, xlabel="ε", ylabel="α")
        for (i, j), value in np.ndenumerate(z):
            color = "black" if im.cmap(im.norm(value))[1] > .65 else "white"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
    fig.suptitle("Mean over 10 seeds per configuration")
    figure(fig, out / "sensitivity.png")
    return rows


def schedules(out):
    groups = fixed()
    baseline = reference(GAMMA)
    for schedule in ("linear", "exponential"):
        groups[schedule] = batch(out, .5, schedule, baseline)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, rows in groups.items():
        ax.plot(range(1, N+1), rows[0]["epsilons"], label=str(name))
    ax.set(xlabel="Episode", ylabel="ε")
    ax.legend()
    figure(fig, out / "schedules.png")
    return curves(out, groups)


def check():
    for step in range(1, 8):
        out = ROOT / f"{step:02}"
        assert json.loads((out / "summary.json").read_text())
        assert any(p.stat().st_size for p in out.glob("*.png"))
    runs = list(ROOT.glob("*/a*_e*_s*.json"))
    expected = {(a, e, s) for a in ALPHAS for e in EPS for s in SEEDS}
    expected.update((.5, e, s) for e in ("linear", "exponential") for s in SEEDS)
    assert len(runs) == len(expected)
    for p in runs:
        r = json.loads(p.read_text())
        expected.remove((r["alpha"], r["strategy"], r["seed"]))
        assert len(r["returns"]) == N and len(r["logs"]) == 41, p
        assert r["logs"][-1]["interactions"] == np.sum(r["visits"]), p
    assert not expected
    print(f"OK: 7 summaries, {len(runs)} runs, {len(runs)*N:,} episodes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=[*"1234567", "check"])
    step = parser.parse_args().step
    if step == "check":
        check()
    else:
        torch.set_num_threads(1)
        out = ROOT / step.zfill(2)
        out.mkdir(parents=True, exist_ok=True)
        result = (dp, vi, compare, exploration, efficiency, sensitivity, schedules)[int(step)-1](out)
        save(out / "summary.json", dict(step=step, python=platform.python_version(),
                                        torch=torch.__version__, numpy=np.__version__,
                                        matplotlib=matplotlib.__version__, results=result))
        print("Saved:", out / "summary.json")
