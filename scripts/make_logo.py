"""Generates the Rubigo logo and banner: python3 scripts/make_logo.py assets

The mark is an isometric cube in the flat style of the C-ML tiles. Its left face is solid
rust (iron oxide) and its right face is a small neural network drawn in the face's own
isometric plane: solid metal on one side, a learned network on the other, like the
half-crab, half-circuit rust-ml mark. Standard library only.
"""
import math
import sys

INK = "#201C19"
CREAM = "#F8F2E7"
SAND = "#E9DFCC"
RUST = "#BB5015"
MUTED = "#74675B"


def f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def pts(points):
    return " ".join(f"{f(x)},{f(y)}" for x, y in points)


def mark(cx, cy, r, stroke):
    """The cube centred on (cx, cy) with circumradius r (to the middle of the outline)."""
    h = r * math.sqrt(3) / 2
    top, bot, c = (cx, cy - r), (cx, cy + r), (cx, cy)
    ur, lr = (cx + h, cy - r / 2), (cx + h, cy + r / 2)
    ul, ll = (cx - h, cy - r / 2), (cx - h, cy + r / 2)

    def face(s, t):
        # Right face: s runs from the centre edge to the right edge, t from top to bottom.
        return (c[0] + s * (ur[0] - c[0]), c[1] + s * (ur[1] - c[1]) + t * (bot[1] - c[1]))

    out = [
        f'<polygon points="{pts([top, ur, c, ul])}" fill="{CREAM}"/>',
        f'<polygon points="{pts([ul, c, bot, ll])}" fill="{RUST}"/>',
        f'<polygon points="{pts([c, ur, lr, bot])}" fill="{SAND}"/>',
    ]

    # Network 2 → 3 → 2 on the right face (rows slope with the face). Edges first.
    layers = [(0.22, [0.34, 0.66]), (0.5, [0.2, 0.5, 0.8]), (0.78, [0.34, 0.66])]
    nodes = [[face(s, t) for t in ts] for s, ts in layers]
    for a, b in zip(nodes, nodes[1:]):
        for p in a:
            for q in b:
                out.append(
                    f'<line x1="{f(p[0])}" y1="{f(p[1])}" x2="{f(q[0])}" y2="{f(q[1])}" '
                    f'stroke="{INK}" stroke-width="{f(stroke * 0.24)}" stroke-linecap="round"/>'
                )
    radius = r * 0.062
    for li, layer in enumerate(nodes):
        for ni, (x, y) in enumerate(layer):
            fill = RUST if li == len(nodes) - 1 else CREAM
            out.append(
                f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(radius)}" fill="{fill}" '
                f'stroke="{INK}" stroke-width="{f(stroke * 0.32)}"/>'
            )

    # Inner edges, then the outline on top so every join is clean.
    w = stroke * 0.62
    out.append(
        f'<path d="M{f(ul[0])},{f(ul[1])} L{f(c[0])},{f(c[1])} L{f(ur[0])},{f(ur[1])} '
        f'M{f(c[0])},{f(c[1])} L{f(bot[0])},{f(bot[1])}" fill="none" stroke="{INK}" '
        f'stroke-width="{f(w)}" stroke-linecap="round" stroke-linejoin="round"/>'
    )
    out.append(
        f'<polygon points="{pts([top, ur, lr, bot, ll, ul])}" fill="none" stroke="{INK}" '
        f'stroke-width="{f(stroke)}" stroke-linejoin="round"/>'
    )
    return out


def wordmark(x, baseline, xh, sw):
    """Monoline lowercase "rubigo" from strokes, starting at x. Returns (elements, right edge)."""
    rad = (xh - sw) / 2          # radius of the bowls, to the stroke centre
    top = baseline - xh + sw / 2  # stroke-centre y of the x-height
    bot = baseline - sw / 2
    mid = baseline - xh / 2
    asc = baseline - xh * 1.5 + sw / 2
    gap = sw * 1.35              # space between letters, edge to edge
    els = []

    def stroke(d, colour=INK):
        els.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{f(sw)}" '
                   f'stroke-linecap="round" stroke-linejoin="round"/>')

    def bowl(cx):
        els.append(f'<circle cx="{f(cx)}" cy="{f(mid)}" r="{f(rad)}" fill="none" '
                   f'stroke="{INK}" stroke-width="{f(sw)}"/>')

    # r: a stem and a quarter-circle shoulder.
    x0 = x + sw / 2
    arm = rad * 1.05
    stroke(f"M{f(x0)},{f(bot)} V{f(top + arm)} A{f(arm)},{f(arm)} 0 0 1 {f(x0 + arm)},{f(top)}")
    x = x0 + arm + sw / 2 + gap * 0.75  # the shoulder leaves open space below it
    # u: a cup and a stem.
    x0 = x + sw / 2
    x1 = x0 + 2 * rad
    stroke(f"M{f(x0)},{f(top)} V{f(mid)} A{f(rad)},{f(rad)} 0 0 0 {f(x1)},{f(mid)} M{f(x1)},{f(top)} V{f(bot)}")
    x = x1 + sw / 2 + gap
    # b: an ascender and a bowl.
    x0 = x + sw / 2
    stroke(f"M{f(x0)},{f(asc)} V{f(bot)}")
    bowl(x0 + rad)
    x = x0 + 2 * rad + sw / 2 + gap
    # i: a stem and a rust dot.
    x0 = x + sw / 2
    stroke(f"M{f(x0)},{f(top)} V{f(bot)}")
    els.append(f'<circle cx="{f(x0)}" cy="{f(asc)}" r="{f(sw * 0.62)}" fill="{RUST}"/>')
    x = x0 + sw / 2 + gap
    # g: a bowl and a stem that hooks back to the left.
    x0 = x + sw / 2
    x1 = x0 + 2 * rad
    bowl(x0 + rad)
    hook = rad * 0.95
    desc = baseline + xh * 0.3
    stroke(f"M{f(x1)},{f(top)} V{f(desc - hook)} A{f(hook)},{f(hook)} 0 0 1 {f(x1 - 2 * hook)},{f(desc - hook)}")
    x = x1 + sw / 2 + gap
    # o
    x0 = x + sw / 2
    bowl(x0 + rad)
    return els, x0 + 2 * rad + sw / 2


def svg(w, h, label, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{label}">\n  <title>Rubigo</title>\n  ' + "\n  ".join(body) + "\n</svg>\n"
    )


def logo():
    # r + half the outline must fit: 128 − (r + stroke/2) is the margin (4 px here).
    return svg(256, 256, "Rubigo logo", mark(128, 128, 118, 12))


def banner():
    w, h = 1280, 360
    xh, sw = 92, 20
    # Measure the wordmark, then centre mark + gap + wordmark horizontally.
    _, word_w = wordmark(0, 0, xh, sw)
    r, stroke = 118, 13
    mark_w = 2 * (r * math.sqrt(3) / 2) + stroke
    spacing = 72
    left = (w - (mark_w + spacing + word_w)) / 2
    cy = h / 2
    body = [f'<rect width="{w}" height="{h}" rx="32" fill="{CREAM}"/>']
    body += mark(left + mark_w / 2, cy, r, stroke)
    text_x = left + mark_w + spacing
    baseline = cy + 18
    words, _ = wordmark(text_x, baseline, xh, sw)
    body += words
    body.append(
        f'<text x="{f(text_x + 2)}" y="{f(baseline + 78)}" '
        f'font-family="\'Segoe UI\', Inter, Helvetica, Arial, sans-serif" font-size="27" '
        f'font-weight="600" fill="{MUTED}" letter-spacing="0.6">'
        "machine learning in pure Rust</text>"
    )
    return svg(w, h, "Rubigo: machine learning in pure Rust", body)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "assets"
    with open(f"{out}/logo.svg", "w") as fh:
        fh.write(logo())
    with open(f"{out}/banner.svg", "w") as fh:
        fh.write(banner())
