"""Recreate the two seed-0 learning curves for the first decision."""

from math import log10
from pathlib import Path

import torch

from benchmark import GAMMA, N, TrackedAgent, reference
from MDP import DOWN, UP, build_default_balloon_mdp

OUTPUT = Path(__file__).resolve().parent / "docs/assets/start-values.svg"
BLUE, ORANGE, INK, MUTED = "#225bb8", "#c44a08", "#142640", "#465c75"


def trace(epsilon):
    """Record the start row after each episode, including visits with zero TD error."""
    env = build_default_balloon_mdp(discount=GAMMA)
    start = env.initial_state
    agent = TrackedAgent(env, seed=0)
    values, down_episodes = [], []

    def observe(episode, q):
        values.append(q[start].tolist())
        # On this map the start is visited exactly once per episode.
        if agent.visits[start].sum() != episode:
            raise ValueError("Expected exactly one starting action per episode")
        if agent.visits[start, DOWN] > len(down_episodes):
            down_episodes.append(episode)

    agent.qLearning(
        torch.zeros_like(env.R), num_episodes=N, alpha=0.5, epsilon=epsilon, on_episode=observe
    )
    return values, down_episodes


def steps(values, action, x, y):
    """Hold the last recorded value until the next update on the log axis."""
    coords = [f"M{x(1):.2f} {y(values[0][action]):.2f}"]
    previous = y(values[0][action])
    for episode, row in enumerate(values[1:], 2):
        current = y(row[action])
        if round(previous, 2) != round(current, 2):
            coords.append(f"H{x(episode):.2f}V{current:.2f}")
        previous = current
    return "".join(coords) + f"H{x(len(values)):.2f}"


def chart():
    env, target, *_ = reference(GAMMA)
    best = target[env.initial_state].tolist()
    left, visits = trace(0.0)
    right, _ = trace(0.1)
    last = visits[-1]
    # DOWN may briefly lead early on. Mark the final change in the greedy choice.
    switch = 1 + max(i for i, (up, down) in enumerate(right, 1) if up >= down)
    if left[-1][UP] <= left[-1][DOWN] or switch > N:
        raise ValueError("Check the final greedy decisions before labeling the chart")
    print(f"ε = 0, DOWN at the start in episodes {visits}. Final values {left[-1]}")
    print(f"ε = 0.1, DOWN leads from episode {switch}. Final values {right[-1]}")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="566" viewBox="0 0 1120 566" role="img" aria-labelledby="title desc">',
        '<title id="title">How exploration changes the first move</title>',
        f'<desc id="desc">Without exploration the last DOWN at the start is in episode {last}. '
        f"With exploration, DOWN overtakes UP in episode {switch} and stays ahead. "
        "Dashed lines show the value iteration estimates for the same actions.</desc>",
        '<rect width="1120" height="566" rx="16" fill="#f5f8fc"/>',
        f'<g font-family="DejaVu Sans, Arial, sans-serif" fill="{INK}">',
    ]

    def label(x, y, text, size=17, color=INK, bold=False, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{text}</text>'
        )

    def line(path, color, width=1.5, dashed=False):
        dash = ' stroke-dasharray="7 6"' if dashed else ""
        svg.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"'
            f' stroke-linejoin="round"{dash}/>'
        )

    label(30, 40, "Q-values at the starting cell", 26, bold=True)
    label(1090, 39, f"Seed 0   ·   α = 0.5   ·   γ = {GAMMA:.2f}", 18, MUTED, anchor="end")
    for action, color, name, xx in [(UP, BLUE, "UP", 32), (DOWN, ORANGE, "DOWN", 271)]:
        line(f"M{xx} 77h35", color, 4)
        label(xx + 46, 83, f"Q({name})", 18, color, True)
        line(f"M{xx + 485} 77h35", color, 2, True)
        label(xx + 531, 83, f"Q*({name}) = {best[action]:.3f}", 17, color)

    def y(value):
        return 188 - 32 * value

    for offset, values, title, route, event in [
        (0, left, "No exploration   ·   ε = 0", "Chooses UP   ·   14 steps", last),
        (550, right, "With exploration   ·   ε = 0.1", "Chooses DOWN   ·   7 steps", switch),
    ]:

        def x(episode):
            return offset + 67 + 451 * log10(episode) / log10(N)

        svg.append(
            f'<rect x="{offset + 18}" y="106" width="534" height="413" rx="12" '
            'fill="#fff" stroke="#dbe3ef"/>'
        )
        label(offset + 40, 137, title, 20, bold=True)
        label(offset + 40, 163, route, 16, BLUE if not offset else ORANGE, True)
        for tick in range(0, -9, -2):
            line(f"M{x(1)} {y(tick)}h451", "#dce4ef")
            label(x(1) - 10, y(tick) + 5, str(tick), 15, MUTED, anchor="end")
        for tick in (1, 3, 10, 30, 100, 300, 1000):
            line(f"M{x(tick):.2f} 188V476", "#e9eff6", 1)
            label(round(x(tick), 2), 502, f"{tick:,}", 15, MUTED, anchor="middle")
        for action, color in [(UP, BLUE), (DOWN, ORANGE)]:
            line(f"M{x(1)} {y(best[action]):.2f}h451", color, 1.8, True)
            line(steps(values, action, x, y), color, 3.3)

        px, py = x(event), y(values[event - 1][DOWN])
        if not offset:
            tx, ty = 336, 336
            note = "Last DOWN at start"
            line(f"M{tx + 14} {ty + 36} L{px:.2f} {py:.2f}", MUTED, 2)
        else:
            tx, ty = 943, 381
            note = "DOWN leads"
            line(f"M{tx + 43} {ty - 30} L{px:.2f} {py:.2f}", MUTED, 2)
        svg.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="6" fill="{ORANGE}" '
            'stroke="white" stroke-width="2"/>'
        )
        label(tx, ty, f"Episode {event}", 17, INK, True)
        label(tx, ty + 23, note, 16, MUTED)

    label(560, 550, "Training episode (log scale)", 18, MUTED, anchor="middle")
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUTPUT.write_text(chart(), encoding="utf-8")
