"""Generates the Rubigo logo and banner: python3 scripts/make_logo.py assets

The mark is a solid hexagon that reads as an isometric cube. The three inner edges of the
cube are cut out of it as a small network: one node connected to three others. It uses dark,
white and greys only, and nothing finer, so it stays readable as a favicon. Standard library
only.

assets/banner.png is banner.svg rendered in a browser at twice its size, with the Inter font.
This script does not write it: render it again after changing the banner.
"""
import math
import sys
from typing import NamedTuple

INK = "#14171C"
WHITE = "#FFFFFF"
MUTED = "#A3ABB8"


class Theme(NamedTuple):
    top: str    # the three faces, as lit from above
    left: str
    right: str
    line: str   # the network


# Lit from above; the network has the colour of the background, as if cut out.
WHITE_CUBE = Theme(top="#FFFFFF", left="#B4BCC8", right="#DCE0E7", line=INK)


def f(v):
    return f"{v:.2f}".rstrip("0").rstrip(".")


def pts(points):
    return " ".join(f"{f(x)},{f(y)}" for x, y in points)


def mark(cx, cy, r, theme):
    """The cube centred on (cx, cy); r is the distance from the centre to its corners."""
    line, node, hub = r * 0.1, r * 0.135, r * 0.2

    def at(degrees, distance):
        t = math.radians(degrees)
        return (cx + distance * math.cos(t), cy - distance * math.sin(t))

    # Each corner, clockwise from the top: a quadratic curve that starts `cut` of the way
    # along one edge and ends as far along the next.
    cut = 0.1
    corners = [at(90 - 60 * i, r) for i in range(6)]

    def between(p, q, t):
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

    curves = [(between(p, corners[i - 1], cut), p, between(p, corners[(i + 1) % 6], cut))
              for i, p in enumerate(corners)]

    def halves(i):
        """The curve at corner i split where two faces meet: (control, middle, control)."""
        start, p, end = curves[i]
        first, second = between(start, p, 0.5), between(p, end, 0.5)
        return first, between(first, second, 0.5), second

    def face(i, fill):
        """The face around corner i, between the centre and the corners next to it."""
        j, k = (i - 1) % 6, (i + 1) % 6
        _, start, leave = halves(j)
        arrive, end, _ = halves(k)
        d = (f"M{pts([(cx, cy)])} L{pts([start])} Q{pts([leave, curves[j][2]])} "
             f"L{pts([curves[i][0]])} Q{pts(curves[i][1:])} "
             f"L{pts([curves[k][0]])} Q{pts([arrive, end])} Z")
        return f'<path d="{d}" fill="{fill}"/>'

    out = [face(0, theme.top), face(4, theme.left), face(2, theme.right)]
    ends = [at(d, r * 0.62) for d in (150, 30, 270)]
    spokes = " ".join(f"M{f(cx)},{f(cy)} L{f(x)},{f(y)}" for x, y in ends)
    out.append(f'<path d="{spokes}" fill="none" stroke="{theme.line}" stroke-width="{f(line)}"/>')
    for (x, y), radius in [(p, node) for p in ends] + [((cx, cy), hub)]:
        out.append(f'<circle cx="{f(x)}" cy="{f(y)}" r="{f(radius)}" fill="{theme.line}"/>')
    return out


def wordmark(x, baseline, xh, sw, colour):
    """Monoline lowercase "rubigo" from strokes, starting at x. Returns (elements, right edge)."""
    rad = (xh - sw) / 2          # radius of the bowls, to the stroke centre
    top = baseline - xh
    mid = baseline - xh / 2
    asc = baseline - xh * 1.48
    gap = sw * 1.25              # space between letters, edge to edge
    els = []

    def stroke(d):
        els.append(f'<path d="{d}" fill="none" stroke="{colour}" stroke-width="{f(sw)}"/>')

    def bowl(cx):
        els.append(f'<circle cx="{f(cx)}" cy="{f(mid)}" r="{f(rad)}" fill="none" '
                   f'stroke="{colour}" stroke-width="{f(sw)}"/>')

    # r: a stem and a shoulder.
    x0 = x + sw / 2
    arm = rad * 0.92
    shoulder = top + sw / 2
    stroke(f"M{f(x0)},{f(top)} V{f(baseline)}")
    stroke(f"M{f(x0)},{f(shoulder + arm)} A{f(arm)},{f(arm)} 0 0 1 {f(x0 + arm)},{f(shoulder)} "
           f"h{f(sw * 0.3)}")
    x = x0 + arm + sw * 0.3 + gap * 0.8  # the shoulder leaves open space below it
    # u: a cup and a stem.
    x0 = x + sw / 2
    x1 = x0 + 2 * rad
    stroke(f"M{f(x0)},{f(top)} V{f(mid)} A{f(rad)},{f(rad)} 0 0 0 {f(x1)},{f(mid)}")
    stroke(f"M{f(x1)},{f(top)} V{f(baseline)}")
    x = x1 + sw / 2 + gap
    # b: an ascender and a bowl.
    x0 = x + sw / 2
    stroke(f"M{f(x0)},{f(asc)} V{f(baseline)}")
    bowl(x0 + rad)
    x = x0 + 2 * rad + sw / 2 + gap
    # i: a stem and a dot.
    x0 = x + sw / 2
    stroke(f"M{f(x0)},{f(top)} V{f(baseline)}")
    els.append(f'<circle cx="{f(x0)}" cy="{f(asc + sw * 0.66)}" r="{f(sw * 0.66)}" fill="{colour}"/>')
    x = x0 + sw / 2 + gap
    # g: a bowl and a stem that curves back to the left.
    x0 = x + sw / 2
    x1 = x0 + 2 * rad
    bowl(x0 + rad)
    drop, end = xh * 0.36, math.radians(148)
    stroke(f"M{f(x1)},{f(top)} V{f(baseline)} A{f(rad)},{f(drop)} 0 0 1 "
           f"{f(x0 + rad + rad * math.cos(end))},{f(baseline + drop * math.sin(end))}")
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
    # The dark tile keeps the white cube visible on light pages.
    tile = f'<rect width="256" height="256" rx="56" fill="{INK}"/>'
    return svg(256, 256, "Rubigo logo", [tile] + mark(128, 128, 98, WHITE_CUBE))


def banner():
    w, h = 1280, 360
    xh, sw = 96, 17
    # Measure the wordmark, then centre mark + gap + wordmark horizontally.
    _, word_w = wordmark(0, 0, xh, sw, WHITE)
    r, spacing = 116, 68
    mark_w = r * math.sqrt(3)
    left = (w - (mark_w + spacing + word_w)) / 2
    cy = h / 2
    text_x = left + mark_w + spacing
    baseline = cy + 26           # centres the ascender-to-tagline block on the mark
    body = [f'<rect width="{w}" height="{h}" rx="24" fill="{INK}"/>']
    body += mark(left + mark_w / 2, cy, r, WHITE_CUBE)
    body += wordmark(text_x, baseline, xh, sw, WHITE)[0]
    # textLength makes the tagline exactly as wide as the wordmark in any font.
    body.append(
        f'<text x="{f(text_x)}" y="{f(baseline + 90)}" textLength="{f(word_w)}" '
        f'font-family="Inter, \'Segoe UI\', Helvetica, Arial, sans-serif" font-size="33" '
        f'font-weight="500" fill="{MUTED}">machine learning in pure Rust</text>'
    )
    return svg(w, h, "Rubigo: machine learning in pure Rust", body)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "assets"
    with open(f"{out}/logo.svg", "w") as fh:
        fh.write(logo())
    with open(f"{out}/banner.svg", "w") as fh:
        fh.write(banner())
