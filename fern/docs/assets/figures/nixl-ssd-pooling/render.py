#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the NIXL SSD Pooling deployment scenario figures (light and dark SVG).

Edit this script and run it from any directory; it writes next to itself:

    scenario-etcd-{light,dark}.svg       NSP Agents use etcd (etcd at the bottom)
    scenario-framework-{light,dark}.svg  the framework owns the metadata (on top)

Solid arrows are requests and data transfers, dashed arrows are metadata.
No dependencies beyond the Python standard library.
"""
import os
from xml.sax.saxutils import escape

PALETTES = {
    "light": dict(
        node="#e3e9fb", box="#f7f8ff", stroke="#0d32b2", text="#0a0f25", label="#555b70"
    ),
    "dark": dict(
        node="#171f45", box="#232e5e", stroke="#8aa4ff", text="#eef1ff", label="#a9b1d3"
    ),
}
FONT = "font-family=\"'Source Sans 3', 'Segoe UI', Helvetica, Arial, sans-serif\""
BOX_W, BOX_H = 140, 50


class Svg:
    def __init__(self, width, height, pal):
        self.p, self.w, self.h, self.out = pal, width, height, []

    def rect(self, x, y, w, h, fill, bold_text=None, stroke_w=2):
        self.out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}" '
            f'stroke="{self.p["stroke"]}" stroke-width="{stroke_w}"/>'
        )
        if bold_text:
            self.text(
                x + w / 2, y + h / 2, bold_text, bold=True, anchor="middle", size=15
            )

    def cylinder(self, x, y, w, h, text):
        ry = 12
        s = self.p["stroke"]
        self.out.append(
            f'<path d="M{x},{y + ry} A{w / 2},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} '
            f'A{w / 2},{ry} 0 0 1 {x},{y + h - ry} Z" fill="{self.p["box"]}" stroke="{s}" stroke-width="2"/>'
            f'<path d="M{x},{y + ry} A{w / 2},{ry} 0 0 0 {x + w},{y + ry}" fill="none" stroke="{s}" stroke-width="2"/>'
        )
        self.text(
            x + w / 2, y + h / 2 + ry / 2, text, bold=True, anchor="middle", size=15
        )

    def text(
        self, x, y, text, bold=False, anchor="start", size=13, label=False, halo=None
    ):
        color = self.p["label"] if label else self.p["text"]
        style = ' font-style="italic"' if label else ""
        weight = ' font-weight="700"' if bold else ""
        lines = text.split("\n")
        y0 = y - (len(lines) - 1) * size * 0.6
        for i, line in enumerate(lines):
            common = (
                f'x="{x}" y="{y0 + i * size * 1.2:.1f}" {FONT} font-size="{size}"{style}{weight} '
                f'text-anchor="{anchor}" dominant-baseline="middle"'
            )
            if (
                halo
            ):  # background-colored outline under the text keeps it readable over arrows
                self.out.append(
                    f'<text {common} fill="{halo}" stroke="{halo}" stroke-width="5" '
                    f'stroke-linejoin="round">{escape(line)}</text>'
                )
            self.out.append(f'<text {common} fill="{color}">{escape(line)}</text>')

    def arrow(self, x1, y1, x2, y2, dashed=False, both=False):
        dash = ' stroke-dasharray="7 5"' if dashed else ""
        start = ' marker-start="url(#a)"' if both else ""
        self.out.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{self.p["stroke"]}" '
            f'stroke-width="2"{dash}{start} marker-end="url(#a)"/>'
        )

    def render(self):
        s = self.p["stroke"]
        defs = (
            f'<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{s}"/></marker></defs>'
        )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
            f'height="{self.h}">{defs}' + "".join(self.out) + "</svg>\n"
        )


def node_frame(g, x0, y0, w, h, title):
    g.rect(x0, y0, w, h, g.p["node"])
    g.text(x0 + 14, y0 + 22, title, bold=True, size=17)


def scenario_etcd(pal):
    g = Svg(1160, 620, pal)
    node_w, gap, y0, h = 280, 120, 30, 400
    titles = ["Node 1", "Node 2", "Node N"]
    agents = []
    for i, t in enumerate(titles):
        x0 = 40 + i * (node_w + gap)
        cx = x0 + node_w / 2
        node_frame(g, x0, y0, node_w, h, t)
        g.rect(cx - BOX_W / 2, 90, BOX_W, BOX_H, pal["box"], "Framework")
        g.rect(cx - BOX_W / 2, 200, BOX_W, BOX_H, pal["box"], "NSP Agent")
        g.cylinder(cx - 95, 320, 100, 80, "Local SSDs")
        g.arrow(cx, 140, cx, 200)
        g.text(cx + 8, 170, "store / load,\nno hints", label=True, halo=pal["node"])
        g.arrow(cx - 45, 250, cx - 45, 320)
        g.text(cx - 53, 285, "NIXL POSIX", label=True, anchor="end", halo=pal["node"])
        g.arrow(cx + 45, 250, cx + 45, 520, dashed=True)  # the Agent talks to etcd
        agents.append((cx, x0))
    for i in range(2):
        xa = agents[i][0] + BOX_W / 2
        xb = agents[i + 1][0] - BOX_W / 2
        g.arrow(xa, 225, xb, 225, both=True)
        g.text((xa + xb) / 2, 207, "UCX / RDMA", label=True, anchor="middle")
    g.text(agents[0][0] + 53, 480, "member record,\nkey locations", label=True)
    g.cylinder(40, 520, 1080, 80, "etcd (peer discovery and key lookup)")
    return g


def scenario_framework(pal):
    g = Svg(800, 600, pal)
    node_w, gap, y0, h = 280, 160, 130, 440
    g.rect(40, 20, 720, 60, pal["box"], None)
    g.text(
        400,
        50,
        "Framework metadata service\n(key index, peer transfer metadata)",
        bold=True,
        anchor="middle",
        size=15,
    )
    agents = []
    for i, t in enumerate(["Node 1", "Node 2"]):
        x0 = 40 + i * (node_w + gap)
        cx = x0 + node_w / 2
        node_frame(g, x0, y0, node_w, h, t)
        g.rect(cx - BOX_W / 2, 200, BOX_W, BOX_H, pal["box"], "Framework")
        g.rect(cx - BOX_W / 2, 320, BOX_W, BOX_H, pal["box"], "NSP Agent")
        g.cylinder(cx - 50, 460, 100, 80, "Local SSDs")
        g.arrow(
            cx, 200, cx, 80, dashed=True, both=True
        )  # the framework talks to its metadata service
        g.arrow(cx - 45, 250, cx - 45, 320)
        g.text(
            cx - 53,
            285,
            "store / load\nwith hints",
            label=True,
            anchor="end",
            halo=pal["node"],
        )
        g.arrow(cx + 45, 320, cx + 45, 250, dashed=True)
        g.text(cx + 53, 285, "key-change\ncallback", label=True, halo=pal["node"])
        g.arrow(cx, 370, cx, 460)
        g.text(cx + 8, 415, "NIXL POSIX", label=True, halo=pal["node"])
        agents.append(cx)
    g.text(agents[0] + 8, 105, "owners, add_peer", label=True)
    xa, xb = agents[0] + BOX_W / 2, agents[1] - BOX_W / 2
    g.arrow(xa, 345, xb, 345, both=True)
    g.text((xa + xb) / 2, 327, "UCX / RDMA", label=True, anchor="middle")
    return g


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    for name, fn in (
        ("scenario-etcd", scenario_etcd),
        ("scenario-framework", scenario_framework),
    ):
        for theme, pal in PALETTES.items():
            with open(os.path.join(here, f"{name}-{theme}.svg"), "w") as f:
                f.write(fn(pal).render())


if __name__ == "__main__":
    main()
