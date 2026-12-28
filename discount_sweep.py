"""Compare the archived routes with the standard library, optionally rerunning VI."""

import argparse
import itertools
import json
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent / "docs/benchmark/summary.json"
GRID = tuple(i / 1000 for i in range(800, 1000))


def routes(path=ARCHIVE):
    """Load the two distinct VI paths and recover rewards from arrival cells."""
    studies = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = next(s["results"] for s in studies if s["step"] == "2")
    result = {}
    for row in rows:
        cells = row["coordinates"]
        rewards = [
            20 if (x, y) == (5, 5) else -5 if y == 0 and x >= 2 else -1
            for x, y in cells[1:]
        ]
        if (
            cells[0] != [1, 0]
            or cells[-1] != [5, 5]
            or len(rewards) != row["steps"]
            or sum(rewards) != row["total_return"]
            or abs(value(rewards, row["gamma"]) - row["value"]) > 1e-4
        ):
            raise ValueError("Inconsistent archived trajectory")
        if result.setdefault(len(rewards), (cells, rewards)) != (cells, rewards):
            raise ValueError("Expected one path per route length")
    if set(result) != {7, 14}:
        raise ValueError("Expected the 7-step and 14-step routes")
    return result


def value(rewards, gamma):
    total = 0.0
    for reward in reversed(rewards):
        total = reward + gamma * total
    return total


def gap(paths, gamma):
    return value(paths[7][1], gamma) - value(paths[14][1], gamma)


def crossings(paths):
    """Refine changes of sign in the sampled range by bisection."""
    roots = []
    for lo, hi in itertools.pairwise(GRID):
        a, b = gap(paths, lo), gap(paths, hi)
        if a == 0:
            roots.append(lo)
        elif a * b < 0:
            for _ in range(40):
                mid = (lo + hi) / 2
                if a * gap(paths, mid) > 0:
                    lo = mid
                else:
                    hi = mid
            roots.append((lo + hi) / 2)
    if gap(paths, GRID[-1]) == 0:
        roots.append(GRID[-1])
    return roots


def verify(paths):
    """Check every greedy action sequence against the higher-return path."""
    import torch

    from MDP import build_default_balloon_mdp
    from VI import ValueIteration

    torch.set_num_threads(1)
    counts = {7: 0, 14: 0}
    for gamma in GRID:
        env = build_default_balloon_mdp(discount=gamma)
        pi, v, _, residual = ValueIteration(env).valueIteration(
            torch.zeros_like(env.R), tolerance=0.01
        )
        state = env.reset()
        cells = [list(env.state_to_coord(state))]
        rewards = []
        for _ in range(env.max_episode_steps):
            state, reward, done = env.step(int(pi[state]))
            cells.append(list(env.state_to_coord(state)))
            rewards.append(reward)
            if done:
                break
        length = 7 if gap(paths, gamma) > 0 else 14
        if (
            residual > 0.01
            or (cells, rewards) != paths[length]
            or abs(float(v[env.initial_state]) - value(rewards, gamma)) > 1e-4
        ):
            raise ValueError(f"Unexpected value or path at gamma={gamma}")
        counts[length] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Check the 200-point grid with PyTorch"
    )
    parser.add_argument("--summary", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    paths = routes(args.summary)
    print("Discount     7 steps    14 steps    Preferred")
    for gamma in (0.8, 0.87, 0.871, 0.9, 0.985, 0.986, 0.99, 0.999):
        a, b = (value(paths[n][1], gamma) for n in (7, 14))
        print(f"{gamma:.3f}    {a:10.4f}  {b:10.4f}    {7 if a > b else 14} steps")
    print("Return crossings:", ", ".join(f"{x:.8f}" for x in crossings(paths)))
    if args.verify:
        counts = verify(paths)
        print(
            f"Verified {sum(counts.values())} VI paths. Shortcut {counts[7]}, detour {counts[14]}."
        )


if __name__ == "__main__":
    main()
