"""Draw the colormap wall poster as a two-page 8.5 x 11 inch PDF plus PNG previews."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgb
from matplotlib.patches import Rectangle

HERE = Path(__file__).parent
for font in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(font)
mpl.rcParams.update({"font.family": "Fira Sans", "pdf.fonttype": 42})

STATA = json.loads((HERE / "stata_palettes.json").read_text())
# Official Seanome style guide. Names of colormaps are code, so they are in the code font.
TITLE_COLOUR, NAME_COLOUR, MUTED = (
    "#1E3D6B",
    "#18495A",
    "#206E82",
)  # Seanome Blue, Dark Marine, Deep Teal
HAIRLINE = "#C9CECB"  # neutral, so that it does not tint the colours beside it
TITLE_FONT, NAME_FONT = "Cinzel Decorative", "Fira Mono"
# Hand-made ramp from the amino acid alphabet palette comparison.
SEANOME_TEALS = ["#D4E6E4", "#89C2BA", "#45B1A8", "#206E82", "#18495A"]

# matplotlib 3.11 added this one; its values are copied from there so that 3.10 can draw it.
OKABE_ITO = "#000000 #E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7".split()


def named(names):
    return [(n, mpl.colormaps[n]) for n in names.split()]


def stata(stem):
    return [(n, ListedColormap(c)) for n, c in STATA[stem].items()]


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
            ("matplotlib, one hue", named("Greys Purples Blues Greens Oranges Reds")),
            (
                "matplotlib, several hues",
                named(
                    "YlOrBr YlOrRd OrRd PuRd RdPu BuPu GnBu PuBu YlGnBu PuBuGn BuGn YlGn"
                ),
            ),
            (
                "Seanome colors",
                [
                    (
                        "Seanome teals",
                        LinearSegmentedColormap.from_list(
                            "Seanome teals", SEANOME_TEALS
                        ),
                    )
                ],
            ),
        ],
        [
            ("seaborn, perceptually uniform", named("rocket mako flare crest")),
            (
                "seaborn, cubehelix",
                seaborn_ramps(
                    "ch: ch:s=.5,r=-.5 ch:s=.5,r=-.75 ch:s=2,r=0,d=0,l=.95_r ch:s=.2,r=-.3 ch:s=-.2,r=.6"
                ),
            ),
            (
                "seaborn, one color to light or dark",
                seaborn_ramps("light:seagreen light:b dark:#69d_r dark:salmon_r"),
            ),
            ("Stata colorpalette, 15 steps", stata("hclseq")),
        ],
    ),
    "Diverging": (
        [
            (
                "matplotlib, light middle",
                named("PiYG PRGn BrBG PuOr RdGy RdBu RdYlBu RdYlGn Spectral"),
            ),
            ("matplotlib and seaborn, blue to red", named("coolwarm bwr seismic vlag")),
        ],
        [
            ("Stata colorpalette, 15 steps", stata("hcldiv")),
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
                        '250, 30, l=65,\ncenter="dark"',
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
            ("seaborn, 8 evenly spaced hues", seaborn_lists("hls husl", 8)),
        ],
    ),
}

# Page -> (sections on it, footnote)
PAGES = [
    (
        ["Sequential"],
        "Reverse a matplotlib map by adding _r, as in viridis_r. This also works for rocket, mako, flare and crest, which need import seaborn.\n"
        "Names starting ch:, light: or dark: go in sns.color_palette(name, as_cmap=True); those ending _r are already reversed.",
    ),
    (
        ["Diverging", "Cyclic", "Categorical"],
        "Reverse a matplotlib map by adding _r, as in RdBu_r. This also works for vlag and icefire, which need import seaborn.\n"
        "seaborn categorical: sns.color_palette(name), or (name, 8) for hls and husl; no _r. okabe_ito needs matplotlib 3.11.",
    ),
]

WIDTH, HEIGHT = 8.5, 11
MARGIN, GUTTER, LABEL, FOOT, TITLE = 0.5, 0.2, 1.5, 0.42, 0.34  # inches
# Heights in units of one colour row.
HEADING, GAP, SECTION_GAP = 0.85, 0.3, 0.6


def column_height(column):
    return sum(HEADING + len(maps) for _, maps in column) + GAP * (len(column) - 1)


def label(map_name):
    """Break the one long cubehelix name over two lines."""
    return map_name.replace("r=0,d=0", "r=0,\nd=0")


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
        return ax.text(
            x, y, t, fontsize=size, **{"color": NAME_COLOUR, "va": "baseline", **kw}
        )

    count = 0
    y = MARGIN
    for section in sections:
        text(
            MARGIN,
            y + 0.17,
            section,
            15,
            color=TITLE_COLOUR,
            family=TITLE_FONT,
            fontweight="bold",
        )
        ax.plot([MARGIN, WIDTH - MARGIN], [y + 0.25] * 2, color=TITLE_COLOUR, lw=1)
        y += TITLE
        for i, column in enumerate(SECTIONS[section]):
            bar, yy = MARGIN + i * (col + GUTTER) + LABEL, y
            spare = bodies[section] - column_height(column)
            gap = GAP + min(1.1, spare / max(1, len(column) - 1))
            for heading, maps in column:
                yy += HEADING * row
                text(bar, yy - 0.07, heading, 9, color=MUTED)
                for map_name, cmap in maps:
                    count += 1
                    text(
                        bar - 0.09,
                        yy + 0.5 * row,
                        label(map_name),
                        8.5 if "\n" in label(map_name) else 10.5,
                        ha="right",
                        va="center_baseline",
                        family=NAME_FONT,
                        linespacing=1.0,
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
                yy += gap * row
        y += (bodies[section] + SECTION_GAP) * row
    text(MARGIN, HEIGHT - MARGIN, footnote, 9, color=MUTED, va="bottom")
    ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    for words in ax.texts:  # nothing may run past the margins or under a colour bar
        box = words.get_window_extent()
        left, right = box.x0 / fig.dpi, box.x1 / fig.dpi
        assert MARGIN - 0.03 < left and right < WIDTH - MARGIN + 0.01, words.get_text()
    print(", ".join(sections), count, "maps, row height", round(row, 3), "in")
    return fig


if __name__ == "__main__":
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
