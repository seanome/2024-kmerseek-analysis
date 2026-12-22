"""Draw the colormap wall poster as a three-page 8.5 x 11 inch PDF plus PNG previews."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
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


# matplotlib 3.11 added this one; its values are copied from there so that 3.10 can draw it.
OKABE_ITO = "#000000 #E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7".split()


def named(names):
    return [(n, mpl.colormaps[n]) for n in names.split()]


def stata(stem):
    return [(n.removeprefix("HCL "), ListedColormap(c)) for n, c in STATA[stem].items()]


def seaborn_ramps(names):
    return [(n, sns.color_palette(n, as_cmap=True)) for n in names.split()]


def seaborn_lists(names, size=None):
    return [(n, ListedColormap(sns.color_palette(n, size))) for n in names.split()]


# Section -> (left column, right column); a column is a list of (heading, maps).
SECTIONS = {
    "Sequential": (
        [
            (
                "matplotlib, perceptually uniform",
                named("viridis plasma inferno magma cividis"),
            ),
            ("seaborn, perceptually uniform", named("rocket mako flare crest")),
            (
                "seaborn, cubehelix",
                seaborn_ramps(
                    "ch: ch:s=.5,r=-.5 ch:s=.5,r=-.75 ch:s=2,r=0,d=0,l=.95_r ch:s=.2,r=-.3 ch:s=-.2,r=.6"
                ),
            ),
            (
                "seaborn, light to a color or dark to a color",
                seaborn_ramps("light:seagreen light:b dark:#69d_r dark:salmon_r"),
            ),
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
                "matplotlib, sequential (2)",
                named(
                    "gray bone pink spring summer autumn winter cool Wistia hot afmhot gist_heat copper"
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
            ("seaborn, light middle", named("vlag")),
        ],
        [
            ("Stata colorpalette HCL, 15 steps", stata("hcldiv")),
            (
                "matplotlib and seaborn, dark middle",
                named("berlin managua vanimo icefire"),
            ),
            (
                "seaborn diverging_palette( )",
                [
                    ("220, 20", sns.diverging_palette(220, 20, as_cmap=True)),
                    (
                        "145, 300, s=60",
                        sns.diverging_palette(145, 300, s=60, as_cmap=True),
                    ),
                    (
                        '250, 30, l=65, center="dark"',
                        sns.diverging_palette(
                            250, 30, l=65, center="dark", as_cmap=True
                        ),
                    ),
                ],
            ),
        ],
    ),
    "Cyclic": (
        [("matplotlib", named("twilight twilight_shifted"))],
        [("matplotlib", named("hsv"))],
    ),
    "Categorical": (
        [
            (
                "matplotlib",
                named("tab10 tab20 tab20b tab20c")
                + [("okabe_ito", ListedColormap(OKABE_ITO))],
            ),
            ("seaborn", seaborn_lists("deep muted pastel bright dark colorblind")),
        ],
        [
            (
                "matplotlib, ColorBrewer",
                named("Pastel1 Pastel2 Paired Accent Dark2 Set1 Set2 Set3"),
            ),
            ("seaborn, 8 colors around the color wheel", seaborn_lists("hls husl", 8)),
        ],
    ),
    "Miscellaneous": (
        [
            (
                "matplotlib",
                named(
                    "flag prism ocean gist_earth terrain gist_stern gnuplot gnuplot2 CMRmap"
                ),
            )
        ],
        [
            (
                "matplotlib",
                named(
                    "cubehelix brg gist_rainbow rainbow jet turbo nipy_spectral gist_ncar"
                ),
            )
        ],
    ),
}

# Page -> (sections on it, footnote)
PAGES = [
    (
        ["Sequential"],
        "Add _r to a matplotlib or seaborn name to reverse it, as in viridis_r. rocket, mako, flare and crest need import seaborn.\n"
        "Names starting ch:, light: or dark: go in sns.color_palette(name, as_cmap=True).",
    ),
    (
        ["Diverging", "Cyclic"],
        "Add _r to a matplotlib or seaborn name to reverse it, as in RdBu_r. icefire and vlag need import seaborn.",
    ),
    (
        ["Categorical", "Miscellaneous"],
        "seaborn lists: sns.color_palette(name), or sns.color_palette(name, 8) for hls and husl.\n"
        "okabe_ito needs matplotlib 3.11 or newer.",
    ),
]

WIDTH, HEIGHT = 8.5, 11
MARGIN, GUTTER, LABEL, FOOT, TITLE = 0.5, 0.2, 1.32, 0.42, 0.52  # inches
# Heights in units of one colour row.
HEADING, GAP, SECTION_GAP = 0.85, 0.3, 0.6


def column_height(column):
    return sum(HEADING + len(maps) for _, maps in column) + GAP * (len(column) - 1)


def draw_page(sections, footnote):
    bodies = {name: max(map(column_height, SECTIONS[name])) for name in sections}
    total = sum(bodies.values()) + SECTION_GAP * (len(sections) - 1)
    row = (HEIGHT - 2 * MARGIN - FOOT - TITLE * len(sections)) / total
    col = (WIDTH - 2 * MARGIN - GUTTER) / 2
    bar_w = col - LABEL

    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")

    def text(x, y, t, size, **kw):
        return ax.text(x, y, t, fontsize=size, **{"color": INK, "va": "baseline", **kw})

    count, names = 0, []
    y = MARGIN
    for section in sections:
        text(MARGIN, y + 0.32, section, 25, fontweight="bold")
        ax.plot([MARGIN, WIDTH - MARGIN], [y + 0.45] * 2, color=INK, lw=1)
        y += TITLE
        for i, column in enumerate(SECTIONS[section]):
            bar, yy = MARGIN + i * (col + GUTTER) + LABEL, y
            for heading, maps in column:
                yy += HEADING * row
                text(bar, yy - 0.07, heading, 9, color=MUTED)
                for map_name, cmap in maps:
                    count += 1
                    names.append(
                        text(
                            bar - 0.09, yy + 0.5 * row + 0.055, map_name, 12, ha="right"
                        )
                    )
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
    text(MARGIN, HEIGHT - MARGIN, footnote, 9, color=MUTED, va="bottom")
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    for label in names:  # shrink the few long names to fit their column
        width = label.get_window_extent().width / fig.dpi
        label.set_fontsize(min(12, 12 * (LABEL - 0.09) / width))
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
