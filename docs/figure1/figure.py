"""Draw Figure 1 as SVG: a, the CED-9/BCL2 extension; b, gain in class agreement over the 20 amino acids (Δκ) against pair identity;
c, bits per k-mer against k-mer length.

Run from this folder with Python 3.8 or later. `--svg-only` skips the Inkscape PDF/PNG export.
"""
import csv, hashlib, math, os, re, subprocess, sys
from html import escape

if not __debug__:
    sys.exit('Run without -O: the checks in this script are asserts.')
if set(sys.argv[1:]) - {'--svg-only'}:
    sys.exit(f'Unknown option: {" ".join(sys.argv[1:])}. The only option is --svg-only.')

# One colour, one meaning, across the panels (Seanome colours, per the seanome-style skill). Dusty rose is the
# Lehninger HP alphabet in all three: its match score in a, its lines in b and c.
ink = '#152d40'; muted = '#465d6e'; line = '#d1dce2'; faint = '#758796'
hyd = '#BFA065'; pol = '#2D7A8F'  # residue classes: hydrophobic (antique gold), polar (mid teal, white letters) (Olga, 2026-12-23)
S1J_HYD, S1J_POL = '#E69F00', '#56B4E9'  # the same classes in panel j of the older figures/SuppFig1.pdf, which keeps its colours
S1_HP, S1_DAYHOFF = '#CC79A7', '#009E73'  # HP and dayhoff6 in the older panels j and k, which keep theirs
hpc = '#C4A5B5'; hpc_pale = '#E7DBE1'; purple = '#8B7A9F'; other = '#BCC3C8'  # dusty rose, its tint, muted purple, light grey (Olga, 2026-12-23)
# alphabets: HP (Lehninger), the range of the 8 HP alphabets, dayhoff6, the other 14 (cys2 is one); protein20 is ink
bh1c = ink; BH1W = 1.6  # UniProt BH1 motif: the only box drawn as an outline with no fill, one width everywhere (panel c's open square, panel a's k on the HP line, is filled white)
seedc = '#F0E442'; seedline = '#b8ab00'  # exact seed (fill) and extension (outline)
barc = '#9aa5ad'  # pairs per bin (b)
bandc, band = '#465d6e', 0.15  # pale grey band joining the kept regions in step 3 and its key; no other area is this grey
# Nature Biotechnology: text 5-7 pt, panel letters 8 pt bold, at most 170 mm tall. At 183 mm wide one
# unit is 0.432 pt, so text is at most 16 units (6.9 pt) and panel letters 18.5 units (8 pt).
TEXT, LETTER = 16, 18.5
PDF_FONTS = {b'ArialMT', b'Arial-BoldMT', b'CourierNewPSMT', b'CourierNewPS-BoldMT', b'CourierNewPS-ItalicMT', b'Arial-ItalicMT'}
SANS = 'Liberation Sans, Arial, Helvetica, sans-serif'
MONO = 'Liberation Mono, Courier New, monospace'
ICON = {'search': 'M784-120 532-372q-30 24-69 38t-83 14q-109 0-184.5-75.5T120-580q0-109 75.5-184.5T380-840q109 0 184.5 75.5T640-580q0 44-14 83t-38 69l252 252-56 56ZM380-400q75 0 127.5-52.5T560-580q0-75-52.5-127.5T380-760q-75 0-127.5 52.5T200-580q0 75 52.5 127.5T380-400Z', 'database': 'M480-120q-151 0-255.5-46.5T120-280v-400q0-66 105.5-113T480-840q149 0 254.5 47T840-680v400q0 67-104.5 113.5T480-120Zm0-479q89 0 179-25.5T760-679q-11-29-100.5-55T480-760q-91 0-178.5 25.5T200-679q14 30 101.5 55T480-599Zm0 199q42 0 81-4t74.5-11.5q35.5-7.5 67-18.5t57.5-25v-120q-26 14-57.5 25t-67 18.5Q600-528 561-524t-81 4q-42 0-82-4t-75.5-11.5Q287-543 256-554t-56-25v120q25 14 56 25t66.5 18.5Q358-408 398-404t82 4Zm0 200q46 0 93.5-7t87.5-18.5q40-11.5 67-26t32-29.5v-98q-26 14-57.5 25t-67 18.5Q600-328 561-324t-81 4q-42 0-82-4t-75.5-11.5Q287-343 256-354t-56-25v99q5 15 31.5 29t66.5 25.5q40 11.5 88 18.5t94 7Z'}

s = []


def n(v):
    """Coordinates to two decimals, so the SVG does not depend on float noise."""
    return f'{v + 0.0:.2f}'.rstrip('0').rstrip('.')


def t(x, y, v, z=TEXT, c=ink, b=0, a='start', mono=False, it=False):
    assert z <= TEXT or z == LETTER, z
    s.append(f'<text x="{n(x)}" y="{n(y)}" font-family="{MONO if mono else SANS}" font-size="{z}" '
             f'font-weight="{700 if b else 400}"' + (' font-style="italic"' if it else '') + f' fill="{c}" text-anchor="{a}">{escape(str(v))}</text>')


def l(x, y, u, v, c=line, w=1.5, d=''):
    s.append(f'<line x1="{n(x)}" y1="{n(y)}" x2="{n(u)}" y2="{n(v)}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{d or "none"}"/>')


def poly(pts, c, w=3, d=''):
    s.append(f'<polyline points="{" ".join(f"{n(x)},{n(y)}" for x, y in pts)}" fill="none" stroke="{c}" '
             f'stroke-width="{w}" stroke-linejoin="round" stroke-dasharray="{d or "none"}"/>')


def r(x, y, w, h, c):
    assert w >= 0 and h >= 0
    s.append(f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" fill="{c}"/>')


def box(x, y, w, h, fill, stroke, sw=2):
    assert w >= 0 and h >= 0
    s.append(f'<rect x="{n(x)}" y="{n(y)}" width="{n(w)}" height="{n(h)}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def icon(name, x, y, size=20, c=ink):
    # Material Symbols Outlined (Apache 2.0), 960-unit viewBox with y from -960 to 0.
    s.append(f'<path transform="translate({n(x)} {n(y)}) scale({size / 960}) translate(0 960)" d="{ICON[name]}" fill="{c}"/>')


def ring(x, y, c, rad=6):
    s.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="{rad}" fill="white" stroke="{c}" stroke-width="2.4"/>')


def dot(x, y, c, rad=6):
    s.append(f'<circle cx="{n(x)}" cy="{n(y)}" r="{rad}" fill="{c}"/>')


def star(x, y, c, rad=9):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        rr = rad if i % 2 == 0 else rad * 0.42
        pts.append(f'{n(x + rr * math.cos(a))},{n(y - rr * math.sin(a))}')
    s.append(f'<polygon points="{" ".join(pts)}" fill="{c}" stroke="white" stroke-width="1"/>')


def group(transform):
    s.append(f'<g transform="{transform}">')


def title(x, y, label, txt='', shown=None):
    # Panel titles stay in the artwork while the figure is drafted (Olga, 2026-12-21); they will come out,
    # and the panels move up, once she says so. The same titles are in caption.md.
    # The figure's name holds the upper right corner (x 1119-1182, y 36): keep step 3's heading below it.
    s.append(f'<g id="panel-{label}">')
    # shown: the letter printed, when it differs from the id (the alphabets figure is panel j of the older figures/SuppFig1.pdf).
    t(x, y, shown or label, LETTER, ink, 1)
    if txt:
        t(x + 22, y, txt, TEXT, ink, 1)


def end():
    s.append('</g>')


def tiles(x, y, word, w=18):
    for j, c in enumerate(word):
        r(x + j * w, y - 19, w - 1, 25, hyd if c == 'H' else pol)
        t(x + j * w + w / 2 - .5, y, c, min(TEXT, w * 1.28), ink if c == 'H' else 'white', 1, 'middle', True)


# ---------------------------------------------------------------- Figure 1: kmerseek's steps
# Panel a of Figure 1. The example alphabets are a supplementary figure, drawn below into the same global
# list s and cut out of it before Figure 1 is written.
KMERSEEK_AT = len(s)
s.append('<g id="kmerseek-row" transform="translate(0 0)">')
title(18, 36, 'a', 'Kmerseek extends an exact match in a biochemical alphabet')
hp = ['AFGILMPVWY', 'CDEHKNQRST']


def enc(q):
    return ''.join('H' if x in hp[0] else 'P' for x in q)


with open('proteins.txt', encoding='utf-8') as handle:
    proteins = handle.read().splitlines()
assert [len(p) for p in proteins] == [280, 239]
# 1-based CED-9 coordinates, with BCL2 position = CED-9 position - 24.
A, B = map(enc, proteins)


def same(i):
    return A[i - 1] == B[i - 25]


# kmerseek v0.6.0 (src/rust/search.rs): find_matched_regions merges the overlapping exact
# 17-mer matches on one diagonal into one exact run; xdrop_walk then extends each side,
# +1 per HP match and -2 per mismatch, and stops once the score is more than 8 below its best.
ksize, C, XDROP = 17, 2, 8
seed_lo = 163
seed_hi = seed_lo
while same(seed_hi + 1):
    seed_hi += 1
assert not same(seed_lo - 1) and (seed_lo, seed_hi) == (163, 181)
L = seed_hi - seed_lo + 1
assert L - ksize + 1 == 3  # three shared 17-mers, as figures/fig1_values.json records
scores = {i: L for i in range(seed_lo, seed_hi + 1)}


def walk(i, d):
    best = score = L
    peak = i
    while True:
        i += d
        assert 25 <= i <= min(len(A), len(B) + 24)
        score += 1 if same(i) else -C
        scores[i] = score
        if score > best:
            peak, best = i, score
        elif best - score > XDROP:
            return peak, i


left, lo = walk(seed_lo, -1)
right, hi = walk(seed_hi, 1)
N = right - left + 1
M = sum(same(i) for i in range(left, right + 1))
S = M - C * (N - M)
assert (lo, left, right, hi, N, M, S) == (155, 163, 188, 194, 26, 24, 20)
assert S == scores[left] + scores[right] - L
ident = sum(proteins[0][i - 1] == proteins[1][i - 25] for i in range(left, right + 1))
ident_aa = ident
assert ident_aa == 5  # caption and results: five identical amino acids of 26
with open('extension.tsv', 'w', encoding='utf-8', newline='\n') as out:
    print('CED9', 'BCL2', 'CED9_AA', 'BCL2_AA', 'CED9_HP', 'BCL2_HP', 'score', 'seed', 'kept', 'stop', sep='\t', file=out)
    for i in sorted(scores):
        print(i, i - 24, proteins[0][i - 1], proteins[1][i - 25], A[i - 1], B[i - 25], scores[i],
              seed_lo <= i <= seed_hi, left <= i <= right, i in (lo, hi), sep='\t', file=out)

# Step headings, then the keys, before any mark they explain.
for x, num, txt in [(18, '1', 'Convert to HP classes'), (304, '2', 'Extend the exact match in both directions'), (924, '3', 'Map overlapping features')]:
    t(x, 80, num, TEXT, ink, 1)
    t(x + 16, 80, txt, TEXT, ink, 1)
tiles(18, 112, 'H', 23); t(47, 112, 'Hydrophobic', 16)
tiles(150, 112, 'P', 23); t(179, 112, 'Polar', 16)
t(18, 140, 'Lehninger HP alphabet', 16, muted)
t(18, 160, 'H AFGILMPVWY  P CDEHKNQRST', 13, muted, 0, 'start', True)  # kmerseek v0.6.0 alphabets.rs
l(310, 101, 310, 112, ink, 2); t(320, 112, 'Class match +1', 16)
t(448, 113, '×', 16, ink, 1, 'middle'); t(460, 112, f'Mismatch −{C}', 16)
l(574, 98, 574, 116, ink, 2, '2 3'); t(584, 112, f'X-drop stop: more than {XDROP} below best', 16)
l(310, 132, 310, 142, hpc, 1.2); ring(310, 132, hpc, 5.8); t(322, 138, 'Best endpoint', 16)
box(452, 128, 14, 11, seedc, seedline, 1.6); t(474, 138, f'Exact seed ({L} aa)', 16)
box(626, 128, 14, 11, 'white', seedline, 1.6); t(648, 138, f'Extension (+{N - L} aa)', 16)
# Two encodings each (Olga, 2026-12-21): kept amino acids black and bold, kept HP letters on their class colour, residues outside the kept region grey and italic.
t(800, 138, 'A', 16, ink, 1, 'middle', True); t(812, 138, 'Kept', 16)
t(800, 162, 'A', 16, faint, 0, 'middle', True, True); t(812, 162, 'Not kept', 16, faint, 0, 'start', False, True)
box(924, 101, 14, 11, 'none', bh1c, BH1W); t(946, 112, 'BH1 motif (20 aa)', 16)
s.append(f'<polygon points="930,128 944,128 938,139 924,139" fill="{bandc}" fill-opacity="{band}"/>')  # leans like the band
t(952, 138, 'Kept region in both proteins', 16)

D = 56  # everything below the keys
group(f'translate(0 {D})')
for i, (name, seq) in enumerate(zip(['CED-9', 'BCL2'], proteins)):
    y = 130 + i * 106
    t(18, y, name, 16, ink, 1); t(224, y + 29, '…', 16)
    icon(['search', 'database'][i], 88, y - 16, 20)
    t(113, y, ['Query', 'Target, in a database'][i], 16, muted)
    for j, c in enumerate(seq[:10]):
        t(27.5 + 20 * j, y + 29, c, 16, ink, 0, 'middle', True)
    s.append(f'<g id="step1-{name.lower()}">')  # verify.py reads these HP letters back
    tiles(18, y + 60, enc(seq[:10]), 20)
    end()
    t(224, y + 60, '…', 16)

w = 12.5
pos = lambda i: 398 + w * (i - lo)
Yscore = lambda v: 261 - (v - 8) * 10
assert pos(hi) + 7 < 924  # stays left of step 3
assert min(scores.values()) >= 8 and max(scores.values()) <= 20
t(304, 116, 'Score', 16, ink, 1)
s.append(f'<rect x="{n(pos(seed_lo - .5))}" y="130" width="{n(L * w)}" height="143" fill="{seedc}" fill-opacity="0.45"/>')
for v in [8, 12, 16, 20]:
    l(pos(lo) - 7, Yscore(v), pos(hi) + 7, Yscore(v), line, 1)
    t(378, Yscore(v) + 5, v, 15, muted, 0, 'end')
t(pos((seed_lo + seed_hi) / 2), 205, 'Exact seed', 16, ink, 1, 'middle')
t(pos((seed_lo + seed_hi) / 2), 226, f'{L - ksize + 1} shared {ksize}-mers', 16, ink, 0, 'middle')
for side, start in [(-1, seed_lo), (1, seed_hi)]:
    a = pos(start); b = a + side * 65
    l(a, 111, b, 111, ink, 2)
    l(b, 111, b - side * 8, 106, ink, 2); l(b, 111, b - side * 8, 116, ink, 2)
t(pos((seed_lo + seed_hi) / 2), 116, f'{L} HP matches', 16, ink, 1, 'middle')
for i in [lo, hi]:
    l(pos(i), 130, pos(i), 275, ink, 2, '2 3')
poly([(pos(i), Yscore(scores[i])) for i in range(lo, hi + 1)], hpc, 3)
for i in [left, right]:
    l(pos(i), Yscore(scores[i]), pos(i), 276, hpc, 1.2)
    ring(pos(i), Yscore(scores[i]), hpc, 5.8)
    t(pos(i), Yscore(scores[i]) - 12, scores[i], 16, ink, 1, 'middle')
# UniProt BH1 annotations share columns on this ungapped alignment.
bh1 = ((160, 179), (136, 155))
assert tuple(i + 24 for i in bh1[1]) == bh1[0]
assert bh1[0][1] - bh1[0][0] + 1 == 20
s.append('<g id="bh1-alignment">')
for j, (start, finish) in enumerate(bh1):
    x = pos(start + 24 * j - .5)
    width = (finish - start + 1) * w
    box(x, [297, 397][j], width, 20, 'none', bh1c, BH1W)
# Identity inside the BH1 motif, counted from the two sequences drawn (Olga, 2026-12-21: the Results say
# 25% amino acid identity but 90% in HP).
bh1_cols = range(bh1[0][0], bh1[0][1] + 1)
bh1_aa = sum(proteins[0][i - 1] == proteins[1][i - 1 - 24] for i in bh1_cols)
bh1_hp = sum(same(i) for i in bh1_cols)
assert (bh1_aa, bh1_hp) == (5, 18), (bh1_aa, bh1_hp)
t(x + width / 2, 435, f'BH1 motif ({len(bh1_cols)} aa): {bh1_aa / len(bh1_cols):.0%} same amino acid, '
  f'{bh1_hp / len(bh1_cols):.0%} same HP class', 16, ink, 1, 'middle')
end()
for i in range(lo, hi + 1):
    x = pos(i); keep = left <= i <= right
    for j, seq in enumerate(proteins):
        y = [313, 413][j]; z = [342, 384][j]
        aa1 = seq[i - 1 - j * 24]
        t(x, y, aa1, 16, ink if keep else faint, 1 if keep else 0, 'middle', True, not keep)
        if keep:
            tiles(x - w / 2 + .5, z, enc(aa1), w)
        else:
            t(x, z, enc(aa1), 16, faint, 0, 'middle', True, True)
    if same(i):
        l(x, 352, x, 361, ink if keep else faint, 2)
    else:
        t(x, 362, '×', 16, ink if keep else faint, 1, 'middle')
for y, name in [(313, 'CED-9'), (342, 'CED-9 HP'), (384, 'BCL2 HP'), (413, 'BCL2')]:
    t(294, y, name, 16, ink, 1)
box(pos(left - .5), 278, N * w, 7, 'white', seedline, 1.6)
r(pos(seed_lo - .5), 278, L * w, 7, seedc)
t(294, 286, 'Kept', 16, ink, 1)

# Step 3: whole proteins as lines, the BH1 motif as a box on the line, the kept region as a bar
# beside it (below CED-9, above BCL2) and a pale grey band joining the two kept bars.
x0 = 928; scale = .78
a = x0 + (left - 1) * scale; b = x0 + (left - 25) * scale; ww = N * scale
s.append(f'<polygon points="{n(a)},182 {n(a + ww)},182 {n(b + ww)},229 {n(b)},229" fill="{bandc}" fill-opacity="{band}" stroke="none"/>')
for name, plen, start, x, y, bh in [('CED-9', 280, left, a, 162, 160), ('BCL2', 239, left - 24, b, 249, 136)]:
    direction = -1 if name == 'CED-9' else 1
    assert start - bh == 3 and bh + 19 == start + ksize - 1
    by = y + 10 if direction < 0 else y - 20
    l(x0, y, x0 + plen * scale, y, muted, 4)
    box(x0 + (bh - 1) * scale, y - 7, 20 * scale, 14, 'none', bh1c, BH1W)
    box(x, by, ww, 10, 'white', seedline, 1.6); box(x + (seed_lo - left) * scale, by, L * scale, 10, seedc, seedline, 1.6)
    ty = y + direction * 38 + 6
    t(x0, ty, name, 16, ink, 1)
    t(x0 + 64, ty, f'BH1 {bh}–{bh + 19}', 16, ink, 1)
    t(x0 + plen * scale + 6, y + 6, plen, 16, muted)
    t(x + ww + 6, by + 10, f'{start}–{start + N - 1}', 16, ink, 1)
t(1050, 350, f'{M} of {N} HP matches', 16, ink, 1, 'middle')
t(1050, 380, f'{ident_aa} of {N} same amino acid', 16, ink, 1, 'middle')
t(1050, 410, f'S = {M} − {C} × {N - M} = {S}', 16, ink, 1, 'middle')
end()  # translate
end()  # panel a
end()  # kmerseek row
KMERSEEK_END = len(s)
KMERSEEK_H = 506  # the panel's height
PB = 0  # the supplementary figure's panels a and b start at its top

# ---------------------------------------------------------------- supplementary figure: alphabets and κ

# ---------------------------------------------------------------- panel a (example alphabets, top left)
# Four example alphabets: each box is one class, so one letter. Dots: bits per letter, -sum p log2 p over
# the class frequencies, in three databases (PR 257's seqkit counts) and with every amino acid at 5%.
with open('alphabets_v060.tsv', encoding='utf-8') as handle:
    classes = {}
    for r_ in csv.DictReader(handle, delimiter='\t'):
        classes.setdefault(r_['alphabet'], []).append(r_['residues'])
with open('bits_per_letter_wide.tsv', encoding='utf-8') as handle:
    bits_db = {r_['kmerseek_moltype']: r_ for r_ in csv.DictReader(handle, delimiter='\t')}
ex = [('protein20', 'protein20', 'Amino acids', ink), ('dayhoff6', 'dayhoff6', 'Substitution groups', S1_DAYHOFF),
      ('hp_lehninger2', 'HP', 'Hydrophobic or polar', S1_HP)]  # cys2 left out of b (Olga, 2026-12-21)
for a_, *_ in ex:  # every alphabet is a partition of the 20 amino acids
    assert sorted(''.join(classes[a_])) == sorted('ACDEFGHIKLMNPQRSTVWY'), a_
assert classes['hp_lehninger2'] == hp
uniform = {a_: -sum(len(g) / 20 * math.log2(len(g) / 20) for g in classes[a_]) for a_, *_ in ex}
# v14 printed these uniform values; they follow from the class sizes alone.
assert [f'{uniform[a_]:.3f}' for a_, *_ in ex] == ['4.322', '2.466', '1.000']
dbs = [('UniRef50', 'UniRef50 (2026_04)'), ('Swiss-Prot', 'Swiss-Prot (2026_03)'),
       ('Human proteome', 'Human (2026_03)'), ('Uniform', None)]
bits_of = lambda a_, col: uniform[a_] if col is None else float(bits_db[a_][col])

group(f'translate(0 {PB})')
title(18, 36, 'a', 'Biochemical alphabets differ in the information one letter carries', 'j')
t(18, 60, 'Each box is one class, written as one letter', 16, muted)
RB = [94, 124, 154]  # row baselines
for (a_, name, desc, c), y in zip(ex, RB):
    t(18, y, name, 16, c, 1)
    t(112, y, desc, 15, muted)
    x = 270
    for g in classes[a_]:
        w = 14 if a_ == 'protein20' else 8.4 * len(g) + 8
        if a_ == 'hp_lehninger2':
            fill = S1J_HYD if g == hp[0] else S1J_POL
        else:
            fill = line
        r(x, y - 17, w, 24, fill)
        t(x + w / 2, y, g, 14, ink, 1, 'middle', True)
        x += w + (1 if a_ == 'protein20' else 3)
    assert x < 600, (a_, x)
t(18, 202, 'Bits per letter in each database; each alphabet on its own scale', 16, muted)


def nice_step(span):
    """The 1, 2 or 5 times a power of ten nearest above span / 3, for 3 or 4 ticks."""
    raw = span / 3
    mag = 10 ** math.floor(math.log10(raw))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)


PT, PBOT, PW = 246, 450, 120  # subpanel plot top, bottom and width
for k, (a_, name, desc, c) in enumerate(ex):
    px = 60 + k * 180  # left edge of the plot; its tick labels sit in the 36 units before it
    vals = [bits_of(a_, col) for _, col in dbs]
    step = nice_step(max(vals) - min(vals))
    lo, hi = math.floor(min(vals) / step) * step, math.ceil(max(vals) / step) * step
    digits = max(0, -math.floor(math.log10(step)))
    Y = lambda v, lo=lo, hi=hi: PBOT - (v - lo) / (hi - lo) * (PBOT - PT)
    t(px + PW / 2, 228, name, 15, c, 1, 'middle')
    v = lo
    while v <= hi + step / 2:
        l(px, Y(v), px + PW, Y(v), line, 1)
        t(px - 5, Y(v) + 5, f'{v:.{digits}f}', 13, muted, 0, 'end')
        v += step
    for j, ((label, col), val) in enumerate(zip(dbs, vals)):
        x = px + (j + 0.5) * PW / len(dbs)
        assert PT - 0.01 <= Y(val) <= PBOT + 0.01, (a_, label, val)
        dot(x, Y(val), c, 5)
        group(f'translate({n(x + 4)} {PBOT + 10}) rotate(-60)')
        t(0, 0, label.replace(' proteome', ''), 13, ink, 0, 'end')
        end()
    assert px + PW < 588, px
end()  # panel a
end()  # translate
CX = 600  # where the Δκ plot (panel b) is drawn; assembling Figure 1 moves it to the left edge

# ---------------------------------------------------------------- panel b (gain in kappa over protein20, against identity)
with open('sf1_pfam_class_agreement_by_identity.csv', encoding='utf-8') as handle:
    rows = list(csv.DictReader(handle))
bins = [b for b in dict.fromkeys(r_['identity_bin'] for r_ in rows) if b != 'all']
assert len(bins) == 10
alph = list(dict.fromkeys(r_['alphabet'] for r_ in rows))
assert len(alph) == 24
hp_alph = [x for x in alph if x.startswith('hp_')]
assert len(hp_alph) == 8 and 'hp_lehninger2' in hp_alph
main = [('protein20', ink), ('hp_lehninger2', hpc), ('dayhoff6', purple)]  # cys2 is a grey line (Olga, 2026-12-21)
# Drawing order: protein20 last, because four grey lines lie close to it and the title compares
# HP with protein20. The pale band goes first, so gbmr4's line shows inside it.
on_top_last = main[::-1]
rest = [x for x in alph if x not in hp_alph and x not in dict(main)]
assert len(rest) == 14
val = {(r_['alphabet'], r_['identity_bin']): r_ for r_ in rows}


def gain(x, bn):
    """Δκ: an alphabet's mean κ minus protein20's in the same identity bin (Olga, 2026-12-22)."""
    return float(val[x, bn]['kappa']) - float(val['protein20', bn]['kappa'])


counts = [int(val['protein20', bn]['n_pairs']) for bn in bins]
assert sum(counts) == 148482 == int(val['protein20', 'all']['n_pairs'])
assert all(int(val[x, bn]['n_pairs']) == c for x in alph for bn, c in zip(bins, counts))
ident = [float(val['protein20', bn]['mean_identity']) * 100 for bn in bins]
with open('sf1_ced9_bcl2_pfam_pair.csv', encoding='utf-8') as handle:
    pair = {r_['alphabet']: r_ for r_ in csv.DictReader(handle)}
assert set(pair) == set(alph) and all(p['n_cols'] == '99' for p in pair.values())
pid = float(pair['protein20']['seqid_ali']) * 100
assert round(pid * 99 / 100) == 21

with open('Figure1-v15-values.tsv', 'w', encoding='utf-8', newline='\n') as out:
    # One row per alphabet and identity bin, then the three stars of panel b. kappa is a mean over n_kappa_defined pairs (fewer than n_pairs only
    # for cys2); observed and chance agreement are drawn, for the three main alphabets, in the supplementary figure.
    print('alphabet', 'identity_bin', 'mean_identity', 'n_pairs', 'n_kappa_defined', 'n_kappa_zero', 'kappa', 'kappa_minus_protein20',
          'observed_agreement', 'chance_agreement', 'drawn', sep='\t', file=out)
    for x in [x for x, _ in main] + [x for x in alph if x not in dict(main)]:
        drawn = ('gain; observed and chance in SuppFig-same-class.svg (not in the paper)' if x in dict(main)
                 else 'gain, inside the pale band' if x in hp_alph else 'gain')
        for bn in bins:
            v = val[x, bn]
            print(x, bn, v['mean_identity'], v['n_pairs'], v['n_kappa_defined'], v['n_kappa_zero'], v['kappa'], f'{gain(x, bn):.6f}',
                  v['observed_agreement'], v['chance_agreement'], drawn, sep='\t', file=out)
    for x, _ in main:  # the stars: one pair, 99 aligned positions
        p = pair[x]
        print(x, 'CED-9 vs BCL2', p['seqid_ali'], 1, 1, int(float(p['kappa']) == 0), p['kappa'],
              f"{float(p['kappa']) - float(pair['protein20']['kappa']):.6f}",
              p['observed_agreement'], p['chance_agreement'], 'star', sep='\t', file=out)

KAPPA_AT = len(s)  # Figure 1b, under panel a. Olga, 2026-12-22: the gain over protein20 (Δκ), not κ itself
group(f'translate({CX} {PB})')
title(0, 36, 'b', 'HP classes agree beyond chance more than amino acids do')
t(0, 58, 'Pfam-A 38.2 seed alignments (hand-curated family alignments):', 15, muted)
t(0, 76, f'{sum(counts):,} pairs with at least 50 aligned positions, in 10-point identity bins', 15, muted)


def key(x, y, c, label, marker=True, dash='', w=2.4):
    l(x, y - 5, x + 28, y - 5, c, w, dash)
    if marker:
        dot(x + 14, y - 5, c, 4)
    t(x + 36, y, label, 15)


key(0, 98, ink, 'protein20 (amino acids), at 0')
key(276, 98, hpc, 'HP (hydrophobic or polar)')
key(0, 118, purple, 'dayhoff6 (6 substitution groups)')
key(276, 118, other, '14 other alphabets', False, w=1.6)
r(0, 127, 28, 12, hpc_pale)
t(36, 138, 'Range of HP and 7 other HP alphabets (2 keep C apart)', 15)
t(0, 160, 'κ (Cohen’s kappa): 0 = chance agreement, 1 = every position in the same class.', 15, muted)
t(0, 178, 'Δκ: an alphabet’s mean κ minus protein20’s in the same bin.', 15, muted)
for k, (_, c) in enumerate(main):  # the same filled stars as in the plot, one per highlighted alphabet
    star(6 + 13 * k, 195, c, 7)
t(50, 200, 'CED-9 vs BCL2, Bcl-2 domain (99 positions): this pair’s own Δκ', 15)
# One κ and Δκ worked out under the plot (Olga, 2026-12-22), with a bracket on HP's point; the same bin as in
# SuppFig-same-class.svg, whose bracket is the gap between observed and chance agreement.
EXB = '(0.2, 0.3]'
ex_v = val['hp_lehninger2', EXB]
obs, chance, kap = (float(ex_v[c_]) for c_ in ('observed_agreement', 'chance_agreement', 'kappa'))
gap = 100 * (obs - chance)
assert abs(gap / (100 - 100 * chance) - kap) < 0.002, (gap, chance, kap)  # the example's arithmetic is κ
kap20 = float(val['protein20', EXB]['kappa'])
EXAMPLE = [f'Bracket: HP at >20% to 30% identity. Observed {100 * obs:.1f}%, chance {100 * chance:.1f}%,',
           f'gap {gap:.1f} points. κ = gap / (100 − chance) = {gap:.1f} / {100 - 100 * chance:.1f} = {gap / (100 - 100 * chance):.2f}',
           f'(mean κ over the {int(ex_v["n_pairs"]):,} pairs: {kap:.3f}). Δκ = {kap:.3f} − {kap20:.3f} (protein20) = {kap - kap20:.2f}']

top, bot, btop, bbot = 218, 424, 446, 502
X0, XS = 70, 4.6  # x of 0% identity, units per percentage point
Yk = lambda v: bot - (v + 0.02) / 0.42 * (bot - top)  # Δκ from -0.02 to 0.4
Yb = lambda c: bbot - c / 40000 * (bbot - btop)
X = lambda p: X0 + p * XS
assert all(-0.02 <= gain(x, bn) <= 0.4 for x in alph for bn in bins)
hp_range = [[f(gain(x, bn) for x in hp_alph) for bn in bins] for f in (max, min)]
upper, lower = ([(X(p), Yk(v)) for p, v in zip(ident, vs)] for vs in hp_range)
s.append(f'<polygon points="{" ".join(f"{n(x)},{n(y)}" for x, y in upper + lower[::-1])}" fill="{hpc_pale}"/>')
for v in [0, .1, .2, .3, .4]:
    l(X(0), Yk(v), X(100), Yk(v), line, 1)
    t(X(0) - 10, Yk(v) + 5, f'{v:.1f}', 15, muted, 0, 'end')
group(f'translate({X0 - 56},{(top + bot) / 2}) rotate(-90)'); t(0, 0, 'Δκ, gain over protein20', 15, ink, 0, 'middle'); end()
l(X(0), Yb(0), X(100), Yb(0), line, 1)
for c in [0, 20000, 40000]:
    l(X(0) - 5, Yb(c), X(0), Yb(c), muted, 1)
    t(X(0) - 10, Yb(c) + 5, f'{c // 1000}k' if c else 0, 15, muted, 0, 'end')
group(f'translate({X0 - 56},{(btop + bbot) / 2}) rotate(-90)'); t(0, 0, 'Pairs', 15, ink, 0, 'middle'); end()
for p, c in zip(ident, counts):
    r(X(p) - 11, Yb(c), 22, bbot - Yb(c), barc)
    t(X(p), Yb(c) - 5, f'{c:,}', 13, ink, 0, 'middle')
for p in range(0, 101, 20):
    t(X(p), bbot + 19, p, 15, muted, 0, 'middle')
t(X(50), bbot + 38, 'Sequence identity of the pair (%)', 15, ink, 0, 'middle')
for x in rest:
    poly([(X(p), Yk(gain(x, bn))) for p, bn in zip(ident, bins)], other, 1.6)
g4 = X(ident[5]), Yk(gain('gbmr4', bins[5]))
l(g4[0], g4[1], g4[0] + 24, g4[1] - 36, muted, 1.2)
t(g4[0] + 28, g4[1] - 38, 'gbmr4', 15, muted)
for x, c in on_top_last:
    pts = [(X(p), Yk(gain(x, bn))) for p, bn in zip(ident, bins)]
    poly(pts, c, 2.4)
    for px_, py_ in pts:
        dot(px_, py_, c, 4)
bx = X(ident[bins.index(EXB)]) + 12
s.append('<g id="gain-bracket">')
l(bx, Yk(kap - kap20), bx, Yk(0), ink, 1.6)
l(bx - 6, Yk(kap - kap20), bx + 6, Yk(kap - kap20), ink, 1.6)
l(bx - 6, Yk(0), bx + 6, Yk(0), ink, 1.6)
t(bx + 7, Yk(0.166) + 5, f'{kap - kap20:.2f}', 15, ink, 1)  # between HP's line and dayhoff6's
end()
for k, words in enumerate(EXAMPLE):
    t(0, bbot + 60 + 18 * k, words, 15, ink)
for x, c in on_top_last:
    star(X(pid), Yk(float(pair[x]['kappa']) - float(pair['protein20']['kappa'])), c)
t(X(pid) + 14, Yk(float(pair['hp_lehninger2']['kappa']) - float(pair['protein20']['kappa'])) + 5, 'CED-9 vs BCL2', 15)
end()  # panel b
end()  # translate
KAPPA_END = len(s)
KAPPA_H = bbot + 106  # height of the Δκ panel
AH = PBOT + 100  # height of the supplementary alphabets figure (panel j only)

# ---------------------------------------------------------------- Figure 1c: bits per k-mer (Olga, 2026-12-21)
# k × H with UniRef50 2026_04 Shannon bits per letter (bits_per_letter_wide.tsv, PR 257), residues treated as
# independent; UniRef50 and no cys2 at Olga's request (2026-12-21). Dashed line: the bits of a 7-letter
# protein20 word. Each filled point is the first whole k that reaches it (the same rule as panel h of the older figures/SuppFig1.pdf).
CDB = 'UniRef50 (2026_04)'
H_c = {a_: float(bits_db[a_][CDB]) for a_ in ['protein20', 'dayhoff6', 'hp_lehninger2']}
target_c = 7 * H_c['protein20']
first_k_c = {a_: math.ceil(round(target_c / h_, 9)) for a_, h_ in H_c.items()}
assert first_k_c == {'protein20': 7, 'dayhoff6': 13, 'hp_lehninger2': 30}, first_k_c  # as quoted in the legend
for db_ in ('Swiss-Prot (2026_03)', 'Human (2026_03)'):  # the legend and Results say these give the same three lengths
    first_k_db = {a_: math.ceil(round(7 * float(bits_db['protein20'][db_]) / float(bits_db[a_][db_]), 9)) for a_ in H_c}
    assert first_k_db == first_k_c, (db_, first_k_db)
bits_a = ksize * H_c['hp_lehninger2']  # panel a's k-mer length, marked on the HP line
print(f'panel c: HP at k = {ksize} carries {bits_a:.2f} bits; the dashed line is {target_c:.2f} bits')
C_AT = len(s)
group(f'translate(618 {KMERSEEK_H})')
title(0, 36, 'c', 'A 7-letter protein20 word is equivalent to a 30-letter HP word')
t(0, 60, 'Bits per k-mer = k × bits per letter (UniRef50 2026_04 frequencies,', 15, muted)
t(0, 80, 'letters treated as independent)', 15, muted)
lines_c = [('protein20', ink, 'protein20'), ('dayhoff6', purple, 'dayhoff6'), ('hp_lehninger2', hpc, 'HP')]
for k, (a_, c_, lab) in enumerate(lines_c):
    xx = [0, 160, 320][k]
    l(xx, 101, xx + 28, 101, c_, 2.4); t(xx + 36, 106, lab, 15)
l(0, 130, 28, 130, muted, 1.6, '7 5'); t(36, 135, f'{target_c:.2f} bits: a 7-letter protein20 word (k-mer)', 15)
dot(14, 159, muted, 5); t(36, 164, 'First whole k that reaches it', 15)
box(9, 183, 10, 10, 'white', hpc); t(36, 193, f'k = {ksize}, the k-mer length in panel a', 15)
ctop, cbot, CX0, CXS, KMAX, BMAX = 244, 560, 70, 15, 32, 40
Xc = lambda k: CX0 + k * CXS
Yc = lambda b: cbot - b / BMAX * (cbot - ctop)
for v in range(0, BMAX + 1, 10):
    l(Xc(0), Yc(v), Xc(KMAX), Yc(v), line, 1)
    t(Xc(0) - 10, Yc(v) + 5, v, 15, muted, 0, 'end')
for k in range(0, KMAX + 1, 8):
    t(Xc(k), cbot + 22, k, 15, muted, 0, 'middle')
t(Xc(KMAX / 2), cbot + 42, 'k-mer length (residues)', 15, ink, 0, 'middle')
group(f'translate({CX0 - 50},{(ctop + cbot) / 2}) rotate(-90)'); t(0, 0, 'Mean bits per k-mer', 15, ink, 0, 'middle'); end()
l(Xc(0), Yc(target_c), Xc(KMAX), Yc(target_c), muted, 1.6, '7 5')
for a_, c_, lab in lines_c[::-1]:
    kend = min(KMAX, BMAX / H_c[a_])
    l(Xc(0), Yc(0), Xc(kend), Yc(kend * H_c[a_]), c_, 2.4)
for a_, c_, lab in lines_c:
    k_ = first_k_c[a_]
    dot(Xc(k_), Yc(k_ * H_c[a_]), c_, 5)
    t(Xc(k_) - 8, Yc(k_ * H_c[a_]) - 12, f'k = {k_}', 15, ink, 1, 'end')  # dark: dusty rose is too pale for text
box(Xc(ksize) - 5, Yc(bits_a) - 5, 10, 10, 'white', hpc)  # the white fill hides the HP line behind it
t(Xc(ksize) + 10, Yc(bits_a) + 16, f'{bits_a:.2f} bits', 15, ink, 1)
end()  # panel c
end()  # translate
# The figure's name in the upper right corner (Olga, 2026-12-22), on the line of panel a's title. It is a
# group of its own on the page, not part of a panel, so moving a panel leaves it in the corner.
s.append('<g id="figure-name">')
t(1182, 36, 'Figure 1', TEXT, ink, 1, 'end')
end()
NAME_END = len(s)
# Figure 1: kmerseek's steps (a), then Δκ against identity (b) below, its left edge at panel a's (x 18),
# with bits per k-mer (c) beside it, and the figure's name last, so nothing is drawn over it.
kmerseek_part = (s[KMERSEEK_AT:KMERSEEK_END] + [f'<g id="kappa-row" transform="translate({18 - CX} {KMERSEEK_H})">']
                 + s[KAPPA_AT:KAPPA_END] + ['</g>'] + s[C_AT:NAME_END])
alphabet_part = s[:KMERSEEK_AT] + s[KMERSEEK_END:KAPPA_AT]


def svg_doc(parts, height):
    assert height * 183 / 1200 <= 170, height  # Nature Biotechnology: at most 170 mm tall
    head_ = f'<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="{n(height * 183 / 1200)}mm" viewBox="0 0 1200 {height}">'
    return '\n'.join([head_, f'<rect x="0" y="0" width="1200" height="{height}" fill="white"/>'] + parts + ['</svg>']) + '\n'


def write(prefix, svg_text):
    """Write the SVG, its Illustrator copy and (without --svg-only) the PDF, preview and their hashes."""
    with open(prefix + '.svg', 'w', encoding='utf-8', newline='\n') as out:
        out.write(svg_text)
    # Copy for Adobe Illustrator, which reads only the first font name: Arial and Courier New,
    # which have the same letter widths as Liberation Sans and Mono, so nothing moves.
    ill = svg_text.replace(SANS, 'Arial').replace(MONO, 'Courier New')
    with open(prefix + '-illustrator.svg', 'w', encoding='utf-8', newline='\n') as out:
        out.write(ill)
    if '--svg-only' in sys.argv:
        return
    # Export from the Illustrator copy: Inkscape embeds the first installed font in a list, so the main
    # SVG would give a Liberation PDF wherever Liberation is installed. A fixed creation date (one
    # second into 1970) makes two exports of the same SVG identical. Inkscape 1.4.4 ignores 0 and
    # writes the current time instead.
    env = dict(os.environ, SOURCE_DATE_EPOCH='1')
    for opt in [['--export-filename=' + prefix + '.pdf'], ['--export-filename=' + prefix + '-preview.png', '--export-width=2400',
                 '--export-background=white', '--export-background-opacity=1']]:  # else a page height rounded to 0.01 mm leaves see-through edges, and shrink_png.py shifts the colours
        subprocess.run(['inkscape', prefix + '-illustrator.svg'] + opt, check=True, env=env)
    # The repository's pre-commit hook stores PNGs with 256 colours; do it here so the hash below
    # is the hash of the committed file.
    subprocess.run([sys.executable, '../../scripts/shrink_png.py', prefix + '-preview.png'], check=True)
    with open(prefix + '.pdf', 'rb') as handle:
        fonts = set(re.findall(rb'/BaseFont /[A-Z]{6}\+([\w-]+)', handle.read()))
    # Inkscape silently uses another font where Arial or Courier New is not installed.
    # Only Arial and Courier New; a figure with no sequence letters has no Courier New.
    assert b'ArialMT' in fonts and fonts <= PDF_FONTS, f'PDF fonts are {sorted(fonts)}: install Arial and Courier New and export again'
    # verify.py checks the three hashes, so a PDF or preview from an older drawing fails it.
    with open(prefix + '-exports.txt', 'w', encoding='utf-8', newline='\n') as out:
        print(hashlib.sha256(ill.encode('utf-8')).hexdigest(), prefix + '-illustrator.svg', file=out)
        for name in [prefix + '.pdf', prefix + '-preview.png']:
            with open(name, 'rb') as handle:
                print(hashlib.sha256(handle.read()).hexdigest(), name, file=out)


write('Figure1-v15', svg_doc(kmerseek_part, KMERSEEK_H + KAPPA_H))
write('SuppFig-alphabets', svg_doc(alphabet_part, AH))

# ------------------------------------------- supplementary figure: same-class share, and what κ measures
# Olga, 2026-12-21: the observed and chance shares move out of Figure 1c into the supplement, with one
# worked example: the gap between observed and chance, divided by (100 - chance), is κ.
s = []
main = [('protein20', ink), ('hp_lehninger2', S1_HP), ('dayhoff6', S1_DAYHOFF)]
on_top_last = main[::-1]
SW_ = 584  # 89 mm, one column, at the same units per point as Figure 1
s.append('<g id="panel-k">'); t(4, 30, 'k', LETTER, ink, 1); end()
t(26, 30, f'Pfam-A 38.2 seed alignments: {sum(counts):,} pairs, 10-point identity bins', 15, muted)
for k, (x, c) in enumerate(main):
    lab = {'protein20': 'protein20', 'hp_lehninger2': 'HP', 'dayhoff6': 'dayhoff6'}[x]
    xx = 18 + k * 150
    l(xx, 52, xx + 28, 52, c, 2.4); dot(xx + 14, 52, c, 4); t(xx + 34, 57, lab, 15)
l(18, 76, 46, 76, muted, 2.4); t(52, 81, 'Observed', 15)
l(150, 76, 178, 76, muted, 2.2, '7 5'); t(184, 81, 'Expected by chance', 15)
star(340, 76, muted, 7); t(352, 81, 'CED-9 vs BCL2', 15)
STOP, SBOT, SX0, SXS = 110, 380, 70, 4.9
Ys_ = lambda v: SBOT - v / 100 * (SBOT - STOP)
Xs_ = lambda p: SX0 + p * SXS
for v in [0, 20, 40, 60, 80, 100]:
    l(Xs_(0), Ys_(v), Xs_(100), Ys_(v), line, 1)
    t(Xs_(0) - 10, Ys_(v) + 5, v, 15, muted, 0, 'end')
group(f'translate({SX0 - 52},{(STOP + SBOT) / 2}) rotate(-90)'); t(0, 0, 'Same class (% of aligned positions)', 15, ink, 0, 'middle'); end()
for p in range(0, 101, 20):
    t(Xs_(p), SBOT + 20, p, 15, muted, 0, 'middle')
t(Xs_(50), SBOT + 40, 'Sequence identity of the pair (%)', 15, ink, 0, 'middle')
for x, c in on_top_last:
    poly([(Xs_(p), Ys_(float(val[x, bn]['chance_agreement']) * 100)) for p, bn in zip(ident, bins)], c, 2.2, '7 5')
for x, c in on_top_last:
    pts = [(Xs_(p), Ys_(float(val[x, bn]['observed_agreement']) * 100)) for p, bn in zip(ident, bins)]
    poly(pts, c, 2.4)
    for px_, py_ in pts:
        dot(px_, py_, c, 4)
for x, c in on_top_last:
    star(Xs_(pid), Ys_(float(pair[x]['observed_agreement']) * 100), c)
# The worked example: HP in the 20-30% bin, a measuring bracket from the chance line to the observed point.
# Its numbers (EXB, obs, chance, gap, kap) are the ones printed in Figure 1b.
bx = Xs_(ident[bins.index(EXB)]) + 12
y_o, y_c = Ys_(obs * 100), Ys_(chance * 100)
s.append(f'<g id="kappa-bracket">')
l(bx, y_o, bx, y_c, ink, 1.6)
l(bx - 6, y_o, bx + 6, y_o, ink, 1.6)
l(bx - 6, y_c, bx + 6, y_c, ink, 1.6)
t(bx - 10, (y_o + y_c) / 2 + 5, f'{100 * (obs - chance):.1f}', 15, ink, 1, 'end')
end()
t(18, SBOT + 74, f'Bracket: HP at >20% to 30% identity. Observed {100 * obs:.1f}%, chance {100 * chance:.1f}%,', 15)
t(18, SBOT + 94, f'gap {gap:.1f} points. κ = gap / (100 − chance) = {gap:.1f} / {100 - 100 * chance:.1f} = {gap / (100 - 100 * chance):.3f}', 15)
t(18, SBOT + 114, f'(mean κ over the {int(ex_v["n_pairs"]):,} pairs: {kap:.3f}).', 15, muted)
SH = SBOT + 126
head = f'<svg xmlns="http://www.w3.org/2000/svg" width="89mm" height="{n(SH * 89 / SW_)}mm" viewBox="0 0 {SW_} {SH}">'
write('SuppFig-same-class', '\n'.join([head, f'<rect x="0" y="0" width="{SW_}" height="{SH}" fill="white"/>'] + s + ['</svg>']) + '\n')
