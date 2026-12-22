"""Draw the colormap wall poster as a two-page 8.5 x 11 inch PDF plus PNG previews."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn  # noqa: F401  (registers mako, rocket, crest, icefire, vlag)
from matplotlib.backends.backend_pdf import PdfPages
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

# Page -> (sections on it, footnote)
PAGES = [
    (
        ["Sequential"],
        "Add _r to a matplotlib or seaborn name to reverse it, as in viridis_r. mako, rocket and crest need import seaborn.",
    ),
    (
        ["Diverging", "Categorical"],
        "Add _r to a matplotlib or seaborn name to reverse it, as in RdBu_r. icefire and vlag need import seaborn.",
    ),
]

WIDTH, HEIGHT = 8.5, 11
MARGIN, GUTTER, LABEL, FOOT = 0.5, 0.25, 1.22, 0.3  # inches
# Heights in units of one colour row.
HEADING, GAP, SECTION, SECTION_GAP = 0.85, 0.3, 1.6, 0.6


def column_height(column):
    return sum(HEADING + len(maps) for _, maps in column) + GAP * (len(column) - 1)


def draw_page(sections, footnote):
    bodies = {name: max(map(column_height, SECTIONS[name])) for name in sections}
    total = sum(SECTION + h for h in bodies.values()) + SECTION_GAP * (
        len(sections) - 1
    )
    row = (HEIGHT - 2 * MARGIN - FOOT) / total
    col = (WIDTH - 2 * MARGIN - GUTTER) / 2
    bar_w = col - LABEL

    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    def text(x, y, t, size, **kw):
        ax.text(x, y, t, fontsize=size, **{"color": INK, "va": "baseline", **kw})

    count = 0
    y = MARGIN
    for section in sections:
        text(MARGIN, y + 0.32, section, 25, fontweight="bold")
        ax.plot([MARGIN, WIDTH - MARGIN], [y + 0.45] * 2, color=INK, lw=1)
        y += SECTION * row
        for i, column in enumerate(SECTIONS[section]):
            bar, yy = MARGIN + i * (col + GUTTER) + LABEL, y
            for heading, maps in column:
                yy += HEADING * row
                text(bar, yy - 0.07, heading, 9, color=MUTED)
                for map_name, cmap in maps:
                    count += 1
                    text(bar - 0.09, yy + 0.5 * row + 0.06, map_name, 12, ha="right")
                    top, h = yy + 0.07 * row, 0.86 * row
                    pixels = cmap(np.linspace(0, 1, 2400, endpoint=False))[None, :, :3]
                    image = ax.imshow(
                        np.repeat(pixels, 8, axis=0),
                        extent=(bar, bar + bar_w, top + h, top),
                        aspect="auto",
                        interpolation="none",
                    )
                    frame = ax.add_patch(
                        Rectangle((bar, top), bar_w, h, fc="none", ec=HAIRLINE, lw=0.4)
                    )
                    image.set_clip_path(frame)
                    yy += row
                yy += GAP * row
        y += (bodies[section] + SECTION_GAP) * row
    text(MARGIN, HEIGHT - MARGIN, footnote, 9, color=MUTED)
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    print(", ".join(sections), count, "maps, row height", round(row, 3), "in")
    return fig


if __name__ == "__main__":
    mpl.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    for map_name, colours in STATA[
        "tabold"
    ].items():  # the SVG and matplotlib must agree
        ours = np.array([to_rgb(c) for c in colours])
        assert np.allclose(ours, mpl.colormaps[map_name].colors, atol=1 / 255), map_name
    with PdfPages(HERE / "colormap_poster.pdf") as pdf:
        for number, page in enumerate(PAGES, start=1):
            fig = draw_page(*page)
            pdf.savefig(fig, dpi=300)
            fig.savefig(HERE / f"colormap_poster_page{number}.png", dpi=200)
            plt.close(fig)
