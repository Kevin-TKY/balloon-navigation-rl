"""Regenerate the README's route comparison from recorded trajectories."""

from pathlib import Path

from discount_sweep import GRID, crossings, gap, routes

OUTPUT = Path(__file__).resolve().parent / "docs/assets/discount.svg"


def chart(paths):
    teal, blue, ink = "#067462", "#265ab5", "#142640"
    low, high = crossings(paths)

    def x(gamma):
        return 80 + 860 * (gamma - 0.8) / 0.2

    def y(difference):
        return 206 - 79 * difference

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="458" viewBox="0 0 980 458" role="img" aria-labelledby="title desc">',
        '<title id="title">Which route pays more?</title>',
        f'<desc id="desc">The 7-step route beats the 14-step route between discounts {low:.4f} and {high:.4f}. Outside that interval the detour wins on the sampled grid.</desc>',
        '<rect width="980" height="458" rx="14" fill="#f8fafc"/>',
        f'<g font-family="DejaVu Sans, Arial, sans-serif" font-size="17" fill="{ink}">',
        '<text x="28" y="39" font-size="24" font-weight="bold">Discounted return difference</text>',
        '<text x="28" y="68">7-step shortcut minus 14-step detour</text>',
    ]
    for i, (label, color) in enumerate(
        [("Shortcut wins", teal), ("Detour wins", blue)]
    ):
        pos = 590 + 195 * i
        svg.append(f'<circle cx="{pos}" cy="46" r="7" fill="{color}"/>')
        svg.append(
            f'<text x="{pos + 15}" y="52" fill="{color}" font-weight="bold">{label}</text>'
        )
    for tick in (-2, -1, 0, 1):
        pos = y(tick)
        color = "#64748b" if tick == 0 else "#d5deeb"
        svg.append(f'<path d="M80 {pos}H940" stroke="{color}" stroke-width="1.5"/>')
        svg.append(
            f'<text x="63" y="{pos + 6}" text-anchor="end">{tick:+d}</text>'.replace(
                ">+0<", ">0<"
            )
        )
    for tick in (0.80, 0.85, 0.90, 0.95, 0.999):
        svg.append(
            f'<text x="{x(tick):.1f}" y="405" text-anchor="middle">{tick:.3f}</text>'
        )
    svg.append(
        '<text x="510" y="439" text-anchor="middle" font-weight="bold">Discount factor γ</text>'
    )
    for left, right, color in [
        (GRID[0], low, blue),
        (low, high, teal),
        (high, GRID[-1], blue),
    ]:
        samples = [left, *(g for g in GRID if left < g < right), right]
        pts = " ".join(f"{x(g):.2f},{y(gap(paths, g)):.2f}" for g in samples)
        svg.append(
            f'<polygon points="{x(left):.2f},206 {pts} {x(right):.2f},206" fill="{color}" opacity=".09"/>'
        )
        svg.append(
            f'<polyline points="{pts}" stroke="{color}" stroke-width="5" fill="none" stroke-linejoin="round"/>'
        )
    for g in (low, high):
        pos = round(x(g), 1)
        svg.append(
            f'<path d="M{pos} 206V377" stroke="#75869c" stroke-width="1.4" stroke-dasharray="5 5"/>'
        )
        svg.append(
            f'<circle cx="{pos}" cy="206" r="6" stroke="{ink}" stroke-width="3" fill="white"/>'
        )
        svg.append(
            f'<text x="{pos + 12 if g == low else pos - 12}" y="239" text-anchor="{"start" if g == low else "end"}" font-weight="bold">{g:.4f}</text>'
        )
    for g, dx, dy, color in [
        (0.8, 16, -62, blue),
        (0.9, -71, -32, teal),
        (0.99, -119, 45, blue),
    ]:
        px, py = x(g), y(gap(paths, g))
        svg.append(
            f'<circle cx="{px:.2f}" cy="{py:.2f}" r="7" fill="{color}" stroke="white" stroke-width="2"/>'
        )
        svg.append(
            f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" fill="{color}" font-weight="bold">γ = {g:.2f}</text>'
        )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(chart(routes()), encoding="utf-8")
