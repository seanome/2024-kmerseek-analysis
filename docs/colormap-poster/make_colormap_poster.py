"""Draw the colormap wall poster as vector PDF plus a PNG preview, in Letter and 11 x 17 inches."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn  # noqa: F401  (registers mako, rocket, crest, icefire, vlag)
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import Rectangle

HERE = Path(__file__).parent
STATA = json.loads((HERE / "stata_palettes.json").read_text())
INK, MUTED, HAIRLINE = "#1C211F", "#5E6663", "#C9CECB"

# The two hand-made ramps from the amino acid alphabet palette comparison.
CUSTOM = {
    "Seanome teals": ["#D4E6E4", "#89C2BA", "#45B1A8", "#206E82", "#18495A"],
    "current blue": ["#E3EBFA", "#8FAAE0", "#2F4F9E"],
}


def named(names):
    return [(n, mpl.colormaps[n]) for n in names.split()]


def stata(stem):
    return [(n.removeprefix("HCL "), ListedColormap(c)) for n, c in STATA[stem].items()]


# Section -> (left column, right column); a column is a list of (heading, maps).
SECTIONS = {
    "Sequential": (
        [
            (
                "matplotlib, perceptually uniform",
                named("viridis plasma inferno magma cividis"),
            ),
            ("seaborn, perceptually uniform", named("mako rocket crest")),
            ("Stata colorpalette HCL, 15 steps", stata("hclseq")),
        ],
        [
            ("matplotlib, one hue", named("Greys Purples Blues Greens Oranges Reds")),
            (
                "matplotlib, several hues",
                named(
                    "YlOrBr YlOrRd OrRd PuRd RdPu BuPu GnBu PuBu YlGnBu PuBuGn BuGn YlGn"
                ),
            ),
            (
                "Ours",
                [
                    (n, LinearSegmentedColormap.from_list(n, c))
                    for n, c in CUSTOM.items()
                ],
            ),
        ],
    ),
    "Diverging": (
        [
            (
                "matplotlib, light middle",
                named(
                    "PiYG PRGn BrBG PuOr RdGy RdBu RdYlBu RdYlGn Spectral coolwarm bwr seismic"
                ),
            ),
        ],
        [
            ("Stata colorpalette HCL, 15 steps", stata("hcldiv")),
            (
                "matplotlib and seaborn, dark middle",
                named("berlin managua vanimo icefire"),
            ),
            ("seaborn, light middle", named("vlag")),
        ],
    ),
    "Categorical": (
        [
            (
                "matplotlib",
                [(n, ListedColormap(STATA["tabold"][n])) for n in ("tab10", "tab20")],
            )
        ],
        [
            (
                "matplotlib, shades in groups of four",
                [(n, ListedColormap(STATA["tabold"][n])) for n in ("tab20b", "tab20c")],
            )
        ],
    ),
}

# Heights in units of one colour row.
HEADING, GAP, SECTION, SECTION_GAP = 0.95, 0.35, 1.75, 0.9


def column_height(column):
    return sum(HEADING + len(maps) for _, maps in column) + GAP * (len(column) - 1)


def draw(name, width, height):
    s = width / 8.5  # text and line sizes grow with the page
    margin, gutter, label = 0.5 * s, 0.3 * s, 0.98 * s
    head, foot = 0.52 * s, 0.24 * s
    col = (width - 2 * margin - gutter) / 2
    total = sum(SECTION + max(map(column_height, cols)) for cols in SECTIONS.values())
    total += SECTION_GAP * (len(SECTIONS) - 1)
    row = (height - 2 * margin - head - foot) / total

    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    def text(x, y, t, size, **kw):
        ax.text(x, y, t, fontsize=size * s, **{"color": INK, "va": "center", **kw})

    text(margin, margin + 0.17 * s, "Colormaps", 27, fontweight="bold")
    count = 0
    y = margin + head
    for section, cols in SECTIONS.items():
        ax.plot([margin, width - margin], [y, y], color=INK, lw=0.9 * s)
        text(margin, y + 0.85 * row, section, 14, fontweight="bold")
        y += SECTION * row
        for i, column in enumerate(cols):
            left = margin + i * (col + gutter)
            bar, bar_w, yy = left + label, col - label, y
            for heading, maps in column:
                text(bar, yy + 0.42 * row, heading, 7.2, color=MUTED)
                yy += HEADING * row
                for map_name, cmap in maps:
                    count += 1
                    text(
                        bar - 0.08 * s,
                        yy + 0.5 * row + 0.043 * s,
                        map_name,
                        8.6,
                        ha="right",
                        va="baseline",
                    )
                    top, h = yy + 0.09 * row, 0.82 * row
                    pixels = cmap(np.linspace(0, 1, 2400, endpoint=False))[None, :, :3]
                    image = ax.imshow(
                        np.repeat(pixels, 8, axis=0),
                        extent=(bar, bar + bar_w, top + h, top),
                        aspect="auto",
                        interpolation="none",
                    )
                    frame = ax.add_patch(
                        Rectangle(
                            (bar, top), bar_w, h, fc="none", ec=HAIRLINE, lw=0.4 * s
                        )
                    )
                    image.set_clip_path(frame)
                    yy += row
                yy += GAP * row
        y += (max(map(column_height, cols)) + SECTION_GAP) * row
    ax.set(xlim=(0, width), ylim=(height, 0))
    text(
        margin,
        height - margin,
        "matplotlib and seaborn: add _r to a name to reverse it, as in viridis_r. mako, rocket, crest, icefire and vlag need import seaborn.",
        7.2,
        color=MUTED,
    )
    fig.savefig(HERE / f"{name}.pdf", dpi=300)
    fig.savefig(HERE / f"{name}.png", dpi=200)
    plt.close(fig)
    print(name, count, "maps, row height", round(row, 3), "in")


if __name__ == "__main__":
    mpl.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    for map_name, colours in STATA[
        "tabold"
    ].items():  # the SVG and matplotlib must agree
        ours = np.array([to_rgb(c) for c in colours])
        assert np.allclose(ours, mpl.colormaps[map_name].colors, atol=1 / 255), map_name
    draw("colormap_poster_letter", 8.5, 11)
    draw("colormap_poster_11x17", 11, 17)
