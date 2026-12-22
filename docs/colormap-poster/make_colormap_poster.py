"""Draw the colormap wall poster as a two-page 8.5 x 11 inch PDF plus PNG previews.

Usage: python make_colormap_poster.py
Needs seaborn and matplotlib 3.10 or later (berlin, managua and vanimo are new in 3.10).
The committed files were drawn with matplotlib 3.10.8.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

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
TITLE_FONT, NAME_FONT, TEXT_FONT = "Cinzel Decorative", "Fira Mono", "Fira Sans"
FONTS = {TITLE_FONT: "bold", NAME_FONT: "medium", TEXT_FONT: "normal"}  # -> weight
# Use only the files in fonts/, not a copy installed on this computer.
installed = font_manager.fontManager.ttflist
installed[:] = [entry for entry in installed if entry.name not in FONTS]
for font in (HERE / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(font)
# Stop if a font is missing, instead of drawing the poster in matplotlib's default font.
for family, weight in FONTS.items():
    wanted = font_manager.FontProperties(family=family, weight=weight)
    font_manager.findfont(wanted, fallback_to_default=False)
if mpl.rcParams["image.lut"] != 256:  # already used to build the maps on import
    raise ValueError("remove image.lut from your matplotlibrc")
mpl.rcdefaults()  # ignore a personal matplotlibrc, which can change the page size
mpl.rcParams.update({"font.family": TEXT_FONT, "pdf.fonttype": 42})

STATA = json.loads((HERE / "stata_palettes.json").read_text())
# Official Seanome style guide. The names beside the bars are in the code font.
TITLE_COLOUR, NAME_COLOUR, MUTED = (
    "#1E3D6B",
    "#18495A",
    "#206E82",
)  # Seanome Blue, Dark Marine, Deep Teal
HAIRLINE = "#C9CECB"  # neutral, so that it does not tint the colours beside it
# Pale Aqua, Soft Teal, Ocean Teal, Deep Teal and Dark Marine from the same style guide.
SEANOME_TEALS = ["#D4E6E4", "#89C2BA", "#45B1A8", "#206E82", "#18495A"]

# matplotlib 3.11 added this one; its values are copied from there so that 3.10 can draw it.
OKABE_ITO = "#000000 #E69F00 #56B4E9 #009E73 #F0E442 #0072B2 #D55E00 #CC79A7".split()


def named(names):
    return [(n, mpl.colormaps[n]) for n in names.split()]


def stata(stem, rows):
    lengths = {n: len(c) for n, c in STATA[stem].items()}
    if list(lengths.values()) != [15] * rows:  # the poster says "15 steps"
        raise ValueError(f"{stem}: expected {rows} rows of 15 colours, not {lengths}")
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
                "seaborn, light to color, color to dark",
                seaborn_ramps("light:seagreen light:blue dark:#69d_r dark:salmon_r"),
            ),
            ("Stata colorpalette, 15 steps", stata("hclseq", 13)),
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
            ("Stata colorpalette, 15 steps", stata("hcldiv", 7)),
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

HCL_NOTE = (
    "HCL (hue, chroma, luminance) names work in Stata after ssc install palettes and ssc install colrspace, not in Python.\n"
    "Their colors: github.com/seanome/2024-kmerseek-analysis, docs/colormap-poster/stata_palettes.json"
)
# Page -> (sections on it, footnote)
PAGES = [
    (
        ["Sequential"],
        "Reverse a matplotlib map by adding _r, as in viridis_r. After import seaborn as sns, this works for rocket, mako, flare and crest too.\n"
        "Names starting ch:, light: or dark: go in sns.color_palette(name, as_cmap=True); those ending _r are already reversed.\n"
        "Perceptually uniform: equal steps in the data look like equal steps in color.\n"
        f"Seanome teals: sns.blend_palette('{' '.join(SEANOME_TEALS)}'.split(), as_cmap=True)\n"
        + HCL_NOTE
        + "\nHCL plasma really is green in Stata, unlike plasma in matplotlib.",
    ),
    (
        ["Diverging", "Cyclic", "Categorical"],
        "Reverse a matplotlib map by adding _r, as in RdBu_r. After import seaborn as sns, this works for vlag and icefire too.\n"
        "seaborn categorical: sns.color_palette(name), or (name, 8) for hls and husl; no _r.\n"
        "diverging_palette: add as_cmap=True, as in sns.diverging_palette(220, 20, as_cmap=True).\n"
        'berlin, managua and vanimo need matplotlib 3.10; okabe_ito needs 3.11 (in seaborn, sns.color_palette("okabe_ito", 8)).\n'
        + HCL_NOTE,
    ),
]

WIDTH, HEIGHT = 8.5, 11
MARGIN, GUTTER, LABEL, TITLE = 0.5, 0.2, 1.5, 0.34  # inches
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
    foot = 0.12 + 0.15 * len(footnote.splitlines())
    row = (HEIGHT - 2 * MARGIN - foot - TITLE * len(sections)) / total
    col = (WIDTH - 2 * MARGIN - GUTTER) / 2
    bar_w = col - LABEL

    # Text is measured at this dpi; at the default 100, matplotlib 3.11 rounds widths up.
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white", dpi=300)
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
            fontweight=FONTS[TITLE_FONT],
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
                        8 if "\n" in label(map_name) else 10.5,
                        ha="right",
                        va="center_baseline",
                        family=NAME_FONT,
                        fontweight=FONTS[NAME_FONT],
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
    words = [(t.get_text(), t.get_window_extent()) for t in ax.texts]
    bars = [("a colour bar", bar.get_window_extent()) for bar in ax.patches]
    # No text may pass the margins or touch other text or a bar. Not checked: two lines of one label.
    for i, (name, box) in enumerate(words):
        if box.x0 / fig.dpi < MARGIN - 0.03 or box.x1 / fig.dpi > WIDTH - MARGIN + 0.01:
            raise ValueError(f"{name!r} runs past the page margin")
        if (
            box.y0 / fig.dpi < MARGIN - 0.01
            or box.y1 / fig.dpi > HEIGHT - MARGIN + 0.04
        ):
            raise ValueError(f"{name!r} runs past the top or bottom margin")
        for other, taken in words[i + 1 :] + bars:
            if box.overlaps(taken):
                raise ValueError(f"{name!r} overlaps {other!r}")
    print(", ".join(sections), count, "maps, row height", round(row, 3), "in")
    return fig


if __name__ == "__main__":
    # The four rows that both the Stata SVG and matplotlib have must agree.
    for map_name in "tab10 tab20 tab20b tab20c".split():
        svg = np.array([to_rgb(c) for c in STATA["tabold"][map_name]])
        library = np.array(mpl.colormaps[map_name].colors)
        if svg.shape != library.shape or not np.allclose(svg, library, atol=1 / 255):
            raise ValueError(f"{map_name}: the Stata SVG and matplotlib differ")
    figures = [draw_page(*page) for page in PAGES]  # draw all before replacing any file
    # No creation time in the PDF, so that a rerun with the same versions changes nothing.
    # Replace the old files only once all the new ones are whole.
    with TemporaryDirectory(dir=HERE) as folder:
        new = Path(folder)
        with PdfPages(
            new / "colormap_poster.pdf", metadata={"CreationDate": None}
        ) as pdf:
            for number, fig in enumerate(figures, start=1):
                pdf.savefig(fig, dpi=300)
                fig.savefig(new / f"colormap_poster_page{number}.png", dpi=300)
        for done in new.iterdir():
            done.replace(HERE / done.name)
