"""Reproduce the planning and Q-learning comparisons on the balloon wind map."""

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

DEFAULT_OUTPUT = Path("figures/benchmark")
ALPHAS = (0.1, 0.3, 0.5, 0.7, 0.9)
EPS = (0.0, 0.05, 0.1, 0.3, 0.5)
BASE = (0.0, 0.1, 0.5)
N = 1000
SEEDS = range(10)
GAMMA = 0.9
TOL = 0.01


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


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
    return {
        "goal": env.is_goal(state),
        "steps": len(rewards),
        "total_return": sum(rewards),
        "path": path,
        "coordinates": [env.state_to_coord(s) for s in path],
    }


def dp(out):
    viz.plot_environment(make(horizon=7), save_path=str(out / "wind.png"))
    plt.close("all")
    runs = viz.run_dp_horizon_sweep(horizons=(1, 3, 5, 7, 9), save_dir=str(out))
    viz.run_dp_time_slices(horizon=7, times=range(7), save_dir=str(out))
    rows = [
        dict(
            H=r["horizon"],
            value=r["V0_initial"],
            **rollout(make(horizon=r["horizon"]), r["pi"]),
        )
        for r in runs
    ]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r["H"] for r in rows], [r["value"] for r in rows], "o-")
    ax.set(xlabel="Horizon", ylabel="Start value", xticks=[r["H"] for r in rows])
    figure(fig, out / "start_value.png")
    return rows


def vi(out):
    runs = viz.run_vi_discount_sweep(
        discounts=(0.9, 0.99, 0.999), tolerance=TOL, save_dir=str(out)
    )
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
        if errors[-1] != r["epsilon"] or errors[-1] > TOL:
            raise RuntimeError("Inconsistent VI residual")
        ax.plot(range(1, len(errors) + 1), errors, ".-", label=f"γ = {gamma}")
        rows.append(
            dict(
                gamma=gamma,
                value=r["V_initial"],
                updates=len(errors),
                residual=errors[-1],
                history=errors,
                **rollout(env, r["pi"]),
            )
        )
    ax.set(xlabel="Bellman update", ylabel="Max absolute change in Q")
    ax.axhline(TOL, ls=":", color="black", label="Tolerance")
    ax.legend()
    figure(fig, out / "convergence.png")
    return rows


def reference(gamma):
    env = make(discount=gamma)
    q, pi, _, _, residual = viz._q_star_from_vi(env, tolerance=TOL)
    if residual > TOL:
        raise RuntimeError("Value iteration failed to converge")
    reach = viz._reachable_states(env)
    return env, q, pi, reach, [s for s in reach if not env.is_goal(s)]


def agreement(pi, ref, idx):
    return int((pi[idx] == ref[idx]).sum()) / len(idx)


def compare(out):
    env, q, ref, _, idx = reference(0.999)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained")
    rows = []
    for ax, h in zip(axes, (9, 15, 30, None)):
        label = f"DP H={h}" if h else "VI γ=0.999"
        policy = (
            DynamicProgramming(make(horizon=h)).dynamicProgramming()[0] if h else ref
        )
        first = policy[0] if h else policy
        result = rollout(env, policy)
        diff = [s for s in idx if first[s] != ref[s]]
        ties = [s for s in diff if torch.isclose(q[s, 0], q[s, 1], atol=1e-6, rtol=0)]
        rows.append(
            dict(
                method=label,
                agreement=agreement(first, ref, idx),
                disagreements=diff,
                vi_ties_among_disagreements=ties,
                **result,
            )
        )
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
        logs.append(
            dict(
                episode=ep,
                interactions=int(agent.visits.sum()),
                q_error=float((q[reach] - target[reach]).abs().max()),
                agreement=agreement(pi, ref, idx),
                coverage=float((agent.visits[idx] > 0).mean()),
                policy=pi.tolist(),
                **rollout(env, pi),
            )
        )

    log(0)
    for ep in range(1, N + 1):
        t = (ep - 1) / (N - 1)
        if strategy == "linear":
            eps = 0.5 * (1 - t) + 0.01 * t
        elif strategy == "exponential":
            eps = 0.5 * (0.01 / 0.5) ** t
        else:
            eps = strategy
        rates.append(eps)
        # Carry both Q and the agent's RNG forward, changing epsilon only between episodes.
        q, _, rewards = agent.qLearning(q, num_episodes=1, alpha=alpha, epsilon=eps)
        returns.append(rewards[0])
        wins += int(agent.mdp.is_goal(agent.mdp.current_state))
        if ep % 25 == 0:
            log(ep)
    return {
        "alpha": alpha,
        "strategy": strategy,
        "seed": seed,
        "gamma": GAMMA,
        "tolerance": TOL,
        "returns": returns,
        "epsilons": rates,
        "success": wins / N,
        "logs": logs,
        "visits": agent.visits.tolist(),
        "Q": q.tolist(),
    }


def batch(out, alpha, strategy, baseline):
    rows = []
    for seed in SEEDS:
        print(f"α={alpha} ε={strategy} seed={seed}", flush=True)
        r = train(alpha, strategy, seed, baseline)
        save(out / f"a{alpha}_e{strategy}_s{seed}.json", r)
        rows.append(r)
    return rows


def fixed(root):
    groups = {}
    for e in BASE:
        files = [root / "exploration" / f"a0.5_e{e}_s{s}.json" for s in SEEDS]
        if not all(p.is_file() for p in files):
            raise FileNotFoundError("Missing fixed exploration runs")
        groups[e] = [json.loads(p.read_text()) for p in files]
    return groups


def stats(values):
    return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}


def summarize(rows):
    result = {
        "alpha": rows[0]["alpha"],
        "strategy": rows[0]["strategy"],
        "train_success": stats([r["success"] for r in rows]),
        "first100": stats([np.mean(r["returns"][:100]) for r in rows]),
        "last100": stats([np.mean(r["returns"][-100:]) for r in rows]),
    }
    for key in (
        "q_error",
        "coverage",
        "agreement",
        "goal",
        "steps",
        "total_return",
        "interactions",
    ):
        result[key] = stats([r["logs"][-1][key] for r in rows])
    for threshold in (0.9, 0.95):
        hits = [
            next(
                (p["interactions"] for p in r["logs"] if p["agreement"] >= threshold),
                None,
            )
            for r in rows
        ]
        reached = [x for x in hits if x is not None]
        result[f"first_observed_{threshold}"] = {
            "by_seed": hits,
            "count": len(reached),
            "median_if_reached": float(np.median(reached)) if reached else None,
        }
    return result


def curves(out, groups):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, key, title in zip(
        axes.flat,
        ("returns", "q_error", "agreement", "coverage"),
        (
            "Training return (50 episodes)",
            "Max Q error vs VI",
            "Greedy agreement with VI",
            "State-action coverage",
        ),
    ):
        for strategy, rows in groups.items():
            if key == "returns":
                data = np.array(
                    [np.convolve(r[key], np.ones(50) / 50, mode="valid") for r in rows]
                )
                x = np.arange(50, N + 1)
            else:
                data = np.array([[p[key] for p in r["logs"]] for r in rows])
                x = [p["episode"] for p in rows[0]["logs"]]
            avg, sd = data.mean(0), data.std(0, ddof=1)
            (line,) = ax.plot(x, avg, label=f"ε: {strategy}")
            ax.fill_between(x, avg - sd, avg + sd, color=line.get_color(), alpha=0.13)
        ax.set(title=title, xlabel="Episode")
        ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Q-learning · 10 seeds · mean ± 1 sample SD")
    figure(fig, out / "learning.png")
    return [summarize(rows) for rows in groups.values()]


def exploration(out):
    baseline = reference(GAMMA)
    groups = {e: batch(out, 0.5, e, baseline) for e in BASE}
    env = baseline[0]
    for e, rows in groups.items():
        q = torch.tensor(rows[0]["Q"])
        pi = q.argmax(1)
        states, actions, rewards = viz.greedy_trajectory(env, pi)
        viz.save_trajectory_gif(
            env,
            states,
            str(out / f"greedy_{e}.gif"),
            pi=pi,
            background_V=q.amax(1),
            actions=actions,
            rewards=rewards,
            title=f"ε={e}, seed 0",
        )
    return curves(out, groups)


def efficiency(out):
    env, _, ref, _, idx = reference(GAMMA)
    dp_pi, _ = DynamicProgramming(make(horizon=15)).dynamicProgramming()
    vi_result = rollout(env, ref)
    results = {
        "VI": vi_result,
        "DP15": dict(agreement=agreement(dp_pi[0], ref, idx), **rollout(env, dp_pi)),
        "Q-learning": [],
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for e, rows in fixed(out.parent).items():
        summary = summarize(rows)
        summary["return_gap_vi_minus_ql"] = (
            vi_result["total_return"] - summary["total_return"]["mean"]
        )
        summary["unvisited_pairs_by_seed"] = [
            [[s, a] for s in idx for a in range(env.nActions) if r["visits"][s][a] == 0]
            for r in rows
        ]
        results["Q-learning"].append(summary)
        for ax, metric in zip(axes, ("agreement", "total_return")):
            for i, row in enumerate(rows):
                ax.plot(
                    [p["interactions"] for p in row["logs"]],
                    [p[metric] for p in row["logs"]],
                    alpha=0.45,
                    color=f"C{BASE.index(e)}",
                    label=f"ε={e}" if i == 0 else None,
                )
    for ax, title in zip(axes, ("Greedy agreement with VI", "Greedy rollout return")):
        ax.set(xlabel="Training interactions", title=title)
        ax.legend()
    axes[1].axhline(vi_result["total_return"], color="black", ls=":")
    figure(fig, out / "efficiency.png")
    return results


def sensitivity(out):
    groups = fixed(out.parent)
    baseline = reference(GAMMA)
    rows = []
    for a in ALPHAS:
        for e in EPS:
            runs = groups[e] if a == 0.5 and e in groups else batch(out, a, e, baseline)
            rows.append(summarize(runs))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, metric, title in zip(
        axes,
        ("q_error", "agreement", "last100"),
        ("Max Q error", "Policy agreement", "Last 100 training returns"),
    ):
        z = np.array([r[metric]["mean"] for r in rows]).reshape(len(ALPHAS), len(EPS))
        im = ax.imshow(z, cmap="viridis_r" if metric == "q_error" else "viridis")
        ax.set_xticks(range(len(EPS)), labels=EPS)
        ax.set_yticks(range(len(ALPHAS)), labels=ALPHAS)
        ax.set(title=title, xlabel="ε", ylabel="α")
        for (i, j), value in np.ndenumerate(z):
            color = "black" if im.cmap(im.norm(value))[1] > 0.65 else "white"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
    fig.suptitle("Mean over 10 seeds per configuration")
    figure(fig, out / "sensitivity.png")
    return rows


def schedules(out):
    groups = fixed(out.parent)
    baseline = reference(GAMMA)
    for schedule in ("linear", "exponential"):
        groups[schedule] = batch(out, 0.5, schedule, baseline)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, rows in groups.items():
        ax.plot(range(1, N + 1), rows[0]["epsilons"], label=str(name))
    ax.set(xlabel="Episode", ylabel="ε")
    ax.legend()
    figure(fig, out / "schedules.png")
    return curves(out, groups)


# Preserve the numeric identifiers used by the archived summary.
PLANNING = {"dp": dp, "vi": vi, "comparison": compare}
LEARNING = {
    "exploration": exploration,
    "efficiency": efficiency,
    "sensitivity": sensitivity,
    "schedules": schedules,
}
STUDIES = {**PLANNING, **LEARNING}


def check(root):
    """Validate each study and return the same compact format as the archive."""
    summaries = []
    for step, name in enumerate(STUDIES, 1):
        folder = root / name
        summary = json.loads((folder / "summary.json").read_text())
        if summary["step"] != str(step) or not summary["results"]:
            raise ValueError(f"Invalid summary in {folder}")
        if not any(p.stat().st_size for p in folder.glob("*.png")):
            raise ValueError(f"No plots in {folder}")
        if name == "vi":
            for row in summary["results"]:
                if len(row.pop("history")) != row["updates"]:
                    raise ValueError("Incomplete VI history")
        summaries.append(summary)
    expected = {(a, e, s) for a in ALPHAS for e in EPS for s in SEEDS}
    expected.update((0.5, e, s) for e in ("linear", "exponential") for s in SEEDS)
    runs = sorted(root.glob("*/a*_e*_s*.json"))
    for path in runs:
        r = json.loads(path.read_text())
        key = r["alpha"], r["strategy"], r["seed"]
        if key not in expected:
            raise ValueError(f"Duplicate or unexpected run in {path}")
        expected.remove(key)
        if (
            len(r["returns"]) != N
            or len(r["epsilons"]) != N
            or [m["episode"] for m in r["logs"]] != list(range(0, N + 1, 25))
            or r["logs"][-1]["interactions"] != np.sum(r["visits"])
        ):
            raise ValueError(f"Invalid training log in {path}")
    if expected:
        raise ValueError(f"Missing {len(expected)} training runs")
    print(
        f"Verified {len(summaries)} studies, {len(runs)} runs, {len(runs) * N:,} episodes."
    )
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        nargs="?",
        choices=("planning", "learning", "all", "check"),
        default="all",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for raw logs and plots",
    )
    args = parser.parse_args(argv)
    root = args.output
    if args.suite == "check":
        if check(root) != json.loads((root / "summary.json").read_text()):
            raise ValueError("Combined summary does not match the study summaries")
        return
    selected = {"planning": PLANNING, "learning": LEARNING, "all": STUDIES}[args.suite]
    if (
        any((root / name).exists() for name in selected)
        or (root / "summary.json").exists()
    ):
        parser.error("Results exist. Choose a fresh --output directory.")
    torch.set_num_threads(1)
    for step, (name, study) in enumerate(STUDIES.items(), 1):
        if name not in selected:
            continue
        out = root / name
        out.mkdir(parents=True)
        result = study(out)
        save(
            out / "summary.json",
            {
                "step": str(step),
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "matplotlib": matplotlib.__version__,
                "results": result,
            },
        )
        print("Saved", out / "summary.json", flush=True)
    if all((root / name / "summary.json").is_file() for name in STUDIES):
        save(root / "summary.json", check(root))


if __name__ == "__main__":
    main()
