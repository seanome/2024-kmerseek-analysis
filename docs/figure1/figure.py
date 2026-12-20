"""Draw Figure 1 as SVG: a, the CED-9/BCL2 extension; b, class agreement against pair identity.

Run from this folder. `--svg-only` skips the Inkscape PDF/PNG export.
"""
import csv, math, subprocess, sys
from html import escape

if not __debug__:
    sys.exit('Run without -O: the checks in this script are asserts.')

# One colour, one meaning, across both panels (Okabe-Ito, per the seanome-style skill).
ink = '#152d40'; muted = '#465d6e'; line = '#d1dce2'; faint = '#758796'
hyd = '#E69F00'; pol = '#56B4E9'  # residue classes: hydrophobic, polar (panel a)
hpc = '#CC79A7'; hpc_pale = '#E8BCD6'; teal = '#009E73'; cysc = '#0072B2'; other = '#c4c4c4'
# alphabets: H/P (Lehninger), the other H/P alphabets, Dayhoff6, Cys2, the other 13; Protein20 is ink
bh1c = ink  # UniProt BH1 motif: the only box drawn as an outline with no fill
seedc = '#F0E442'; seedline = '#b8ab00'  # exact seed (fill) and extension (outline)
dropc = '#b9c4cb'; barc = '#9aa5ad'  # endpoint drop lines (a); pairs per bin (b)
SANS = 'Liberation Sans, Arial, Helvetica, sans-serif'
MONO = 'Liberation Mono, Courier New, monospace'
ICON = {'search': 'M784-120 532-372q-30 24-69 38t-83 14q-109 0-184.5-75.5T120-580q0-109 75.5-184.5T380-840q109 0 184.5 75.5T640-580q0 44-14 83t-38 69l252 252-56 56ZM380-400q75 0 127.5-52.5T560-580q0-75-52.5-127.5T380-760q-75 0-127.5 52.5T200-580q0 75 52.5 127.5T380-400Z', 'database': 'M480-120q-151 0-255.5-46.5T120-280v-400q0-66 105.5-113T480-840q149 0 254.5 47T840-680v400q0 67-104.5 113.5T480-120Zm0-479q89 0 179-25.5T760-679q-11-29-100.5-55T480-760q-91 0-178.5 25.5T200-679q14 30 101.5 55T480-599Zm0 199q42 0 81-4t74.5-11.5q35.5-7.5 67-18.5t57.5-25v-120q-26 14-57.5 25t-67 18.5Q600-528 561-524t-81 4q-42 0-82-4t-75.5-11.5Q287-543 256-554t-56-25v120q25 14 56 25t66.5 18.5Q358-408 398-404t82 4Zm0 200q46 0 93.5-7t87.5-18.5q40-11.5 67-26t32-29.5v-98q-26 14-57.5 25t-67 18.5Q600-328 561-324t-81 4q-42 0-82-4t-75.5-11.5Q287-343 256-354t-56-25v99q5 15 31.5 29t66.5 25.5q40 11.5 88 18.5t94 7Z'}

s = []


def n(v):
    """Coordinates to two decimals, so the SVG does not depend on float noise."""
    return f'{v + 0.0:.2f}'.rstrip('0').rstrip('.')


def t(x, y, v, z=21, c=ink, b=0, a='start', mono=False):
    s.append(f'<text x="{n(x)}" y="{n(y)}" font-family="{MONO if mono else SANS}" font-size="{z}" '
             f'font-weight="{700 if b else 400}" fill="{c}" text-anchor="{a}">{escape(str(v))}</text>')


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


def star(x, y, c, rad=9, outline=False):
    pts = []
    for i in range(10):
        a = math.pi / 2 + i * math.pi / 5
        rr = rad if i % 2 == 0 else rad * 0.42
        pts.append(f'{n(x + rr * math.cos(a))},{n(y - rr * math.sin(a))}')
    paint = f'fill="white" stroke="{c}" stroke-width="1.6"' if outline else f'fill="{c}" stroke="white" stroke-width="1"'
    s.append(f'<polygon points="{" ".join(pts)}" {paint}/>')


def group(transform):
    s.append(f'<g transform="{transform}">')


def title(x, y, label, txt):
    s.append(f'<g id="panel-{label}">')
    t(x, y, label, 32, ink, 1)
    t(x + 38, y, txt, 26, ink, 1)


def end():
    s.append('</g>')


def tiles(x, y, word, w=18):
    for j, c in enumerate(word):
        r(x + j * w, y - 19, w - 1, 25, hyd if c == 'H' else pol)
        t(x + j * w + w / 2 - .5, y, c, min(19, w * 1.4), ink, 1, 'middle', True)


# ---------------------------------------------------------------- panel a
title(18, 36, 'a', 'Kmerseek extends an exact seed in a two-letter hydrophobic–polar alphabet')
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
# +1 per H/P match and -2 per mismatch, and stops once the score is more than 8 below its best.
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
assert ident == 5  # caption and results: five identical amino acids of 26
with open('extension.tsv', 'w', encoding='utf-8', newline='\n') as out:
    print('CED9', 'BCL2', 'CED9_AA', 'BCL2_AA', 'CED9_HP', 'BCL2_HP', 'score', 'seed', 'kept', 'stop', sep='\t', file=out)
    for i in sorted(scores):
        print(i, i - 24, proteins[0][i - 1], proteins[1][i - 25], A[i - 1], B[i - 25], scores[i],
              seed_lo <= i <= seed_hi, left <= i <= right, i in (lo, hi), sep='\t', file=out)

# Step headings, then the keys, before any mark they explain.
for x, num, txt in [(18, '1', 'Encode each protein'), (304, '2', 'Extend the exact match in both directions'), (924, '3', 'Map the match to BH1')]:
    t(x, 80, num, 20, ink, 1)
    t(x + 22, 80, txt, 20, ink, 1)
tiles(18, 112, 'H', 23); t(47, 112, 'Hydrophobic', 17)
tiles(150, 112, 'P', 23); t(179, 112, 'Polar', 17)
t(18, 140, 'Lehninger H/P alphabet', 16, muted)
l(310, 101, 310, 112, ink, 2); t(320, 112, 'H/P match +1', 16)
t(440, 113, '×', 17, ink, 1, 'middle'); t(452, 112, f'mismatch −{C}', 16)
l(574, 98, 574, 116, ink, 2, '2 3'); t(584, 112, f'X-drop stop: more than {XDROP} below best', 16)
l(310, 132, 310, 142, dropc, 1.2); ring(310, 132, hpc, 5.8); t(322, 138, 'Best endpoint', 16)
box(452, 128, 14, 11, seedc, seedline, 1.6); t(474, 138, f'Exact seed ({L} aa)', 16)
box(626, 128, 14, 11, 'white', seedline, 1.6); t(648, 138, f'Extension (+{N - L} aa)', 16)
t(806, 138, 'A', 17, faint, 0, 'middle', True); t(818, 138, 'not kept', 16)
box(924, 101, 14, 11, 'none', bh1c, 1.6); t(946, 112, 'BH1 motif (20 aa)', 16)
s.append(f'<polygon points="924,128 938,128 944,139 930,139" fill="{line}" fill-opacity="0.6"/>'); t(952, 138, 'Same columns in both', 16)

D = 56  # everything below the keys
group(f'translate(0 {D})')
for i, (name, seq) in enumerate(zip(['CED-9', 'BCL2'], proteins)):
    y = 130 + i * 106
    t(18, y, name, 19, ink, 1); t(224, y + 29, '…', 18)
    icon(['search', 'database'][i], 88, y - 16, 20)
    t(113, y, ['Query', 'Target, in a database'][i], 16, muted)
    for j, c in enumerate(seq[:10]):
        t(27.5 + 20 * j, y + 29, c, 21, ink, 0, 'middle', True)
    tiles(18, y + 60, enc(seq[:10]), 20)
    t(224, y + 60, '…', 18)

w = 12.5
pos = lambda i: 398 + w * (i - lo)
Yscore = lambda v: 261 - (v - 8) * 10
assert pos(hi) + 7 < 924  # stays left of step 3
assert min(scores.values()) >= 8 and max(scores.values()) <= 20
t(304, 116, 'Score', 17, ink, 1)
s.append(f'<rect x="{n(pos(seed_lo - .5))}" y="130" width="{n(L * w)}" height="143" fill="{seedc}" fill-opacity="0.45"/>')
for v in [8, 12, 16, 20]:
    l(pos(lo) - 7, Yscore(v), pos(hi) + 7, Yscore(v), line, 1)
    t(378, Yscore(v) + 5, v, 15, muted, 0, 'end')
t(pos((seed_lo + seed_hi) / 2), 215, 'Exact seed', 17, ink, 1, 'middle')
for side, start in [(-1, seed_lo), (1, seed_hi)]:
    a = pos(start); b = a + side * 65
    l(a, 111, b, 111, ink, 2)
    l(b, 111, b - side * 8, 106, ink, 2); l(b, 111, b - side * 8, 116, ink, 2)
t(pos((seed_lo + seed_hi) / 2), 116, f'{L} H/P matches', 16, ink, 1, 'middle')
for i in [lo, hi]:
    l(pos(i), 130, pos(i), 275, ink, 2, '2 3')
poly([(pos(i), Yscore(scores[i])) for i in range(lo, hi + 1)], hpc, 3)
for i in [left, right]:
    l(pos(i), Yscore(scores[i]), pos(i), 276, dropc, 1.2)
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
    box(x, [297, 397][j], width, 20, 'none', bh1c, 1.4)
box(x, 420, width, 20, 'none', bh1c, 1.4)
t(x + width / 2, 435, f'BH1 motif ({bh1[0][1] - bh1[0][0] + 1} aa)', 16, ink, 1, 'middle')
end()
for i in range(lo, hi + 1):
    x = pos(i); keep = left <= i <= right
    for j, seq in enumerate(proteins):
        y = [313, 413][j]; z = [342, 384][j]
        aa1 = seq[i - 1 - j * 24]
        t(x, y, aa1, 17, ink if keep else faint, 0, 'middle', True)
        if keep:
            tiles(x - w / 2 + .5, z, enc(aa1), w)
        else:
            t(x, z, enc(aa1), 16, faint, 0, 'middle', True)
    if same(i):
        l(x, 352, x, 361, ink if keep else faint, 2)
    else:
        t(x, 362, '×', 17, ink if keep else faint, 1, 'middle')
for y, name in [(313, 'CED-9'), (342, 'CED-9 H/P'), (384, 'BCL2 H/P'), (413, 'BCL2')]:
    t(294, y, name, 16, ink, 1)
box(pos(left - .5), 278, N * w, 7, 'white', seedline, 1.6)
r(pos(seed_lo - .5), 278, L * w, 7, seedc)
t(294, 286, 'Kept', 16, ink, 1)

# Step 3: whole proteins as lines, the BH1 motif as a box on the line, the kept region as a bar
# beside it (below CED-9, above BCL2) and a grey band joining the two kept bars.
x0 = 928; scale = .78
a = x0 + (left - 1) * scale; b = x0 + (left - 25) * scale; ww = N * scale
s.append(f'<polygon points="{n(a)},182 {n(a + ww)},182 {n(b + ww)},229 {n(b)},229" fill="{line}" fill-opacity="0.6" stroke="none"/>')
for name, plen, start, x, y, bh in [('CED-9', 280, left, a, 162, 160), ('BCL2', 239, left - 24, b, 249, 136)]:
    direction = -1 if name == 'CED-9' else 1
    assert start - bh == 3 and bh + 19 == start + ksize - 1
    by = y + 10 if direction < 0 else y - 20
    l(x0, y, x0 + plen * scale, y, muted, 4)
    box(x0 + (bh - 1) * scale, y - 7, 20 * scale, 14, 'none', bh1c, 1.8)
    box(x, by, ww, 10, 'white', seedline, 1.6); box(x + (seed_lo - left) * scale, by, L * scale, 10, seedc, seedline, 1.6)
    ty = y + direction * 38 + 6
    t(x0, ty, name, 19, ink, 1)
    t(x0 + 72, ty, f'BH1 {bh}–{bh + 19}', 18, ink, 1)
    t(x0 + plen * scale + 6, y + 6, plen, 16, muted)
    t(x + ww + 6, by + 10, f'{start}–{start + N - 1}', 17, ink, 1)
t(1050, 350, f'{M} of {N} H/P matches', 19, ink, 1, 'middle')
t(1050, 384, f'S = {M} − {C} × {N - M} = {S}', 20, ink, 1, 'middle')
end()  # translate
end()  # panel a
PB = 506
l(18, PB - 1, 1182, PB - 1)

# ---------------------------------------------------------------- panel b
with open('sf1_pfam_class_agreement_by_identity.csv', encoding='utf-8') as handle:
    rows = list(csv.DictReader(handle))
bins = [b for b in dict.fromkeys(r_['identity_bin'] for r_ in rows) if b != 'all']
assert len(bins) == 10
alph = list(dict.fromkeys(r_['alphabet'] for r_ in rows))
assert len(alph) == 24
hp_alph = [x for x in alph if x.startswith('hp_')]
assert len(hp_alph) == 8 and 'hp_lehninger2' in hp_alph
# Drawing order: Cys2 and Dayhoff6 last, because their lines lie on Protein20's and H/P's.
main = [('protein20', ink), ('hp_lehninger2', hpc), ('dayhoff6', teal), ('cys2', cysc)]
rest = [x for x in alph if x not in hp_alph and x not in dict(main)]
assert len(rest) == 13
val = {(r_['alphabet'], r_['identity_bin']): r_ for r_ in rows}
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
    print('alphabet', 'identity_bin', 'mean_identity', 'n_pairs', 'kappa', 'observed_agreement', 'chance_agreement', sep='\t', file=out)
    for x, _ in main:
        for bn in bins:
            v = val[x, bn]
            print(x, bn, v['mean_identity'], v['n_pairs'], v['kappa'], v['observed_agreement'], v['chance_agreement'], sep='\t', file=out)
    for x, _ in main:
        p = pair[x]
        print(x, 'CED-9 vs BCL2', p['seqid_ali'], 1, p['kappa'], p['observed_agreement'], p['chance_agreement'], sep='\t', file=out)

group(f'translate(0 {PB})')
title(18, 40, 'b', 'Hydrophobic–polar classes agree beyond chance more than amino acids do')
t(18, 68, f'Pfam-A 38.2 seed alignments (hand-curated family alignments): {sum(counts):,} pairs with at least 50 aligned positions, in 10-point identity bins', 16, muted)


def key(x, y, c, label, marker=True, dash='', w=2.4):
    l(x, y - 5, x + 28, y - 5, c, w, dash)
    if marker:
        dot(x + 14, y - 5, c, 4.5)
    t(x + 36, y, label, 16)


key(18, 100, ink, 'Protein20 (amino acids)')
key(300, 100, hpc, 'H/P, Lehninger (hydrophobic or polar)')
key(690, 100, hpc_pale, '7 other H/P alphabets (2 keep C apart)', False, w=1.6)
key(18, 126, teal, 'Dayhoff6 (6 substitution groups)')
key(300, 126, cysc, 'Cys2 (cysteine or not)')
key(690, 126, other, '13 other alphabets', False, w=1.6)
star(30, 147, muted, outline=True); t(48, 152, 'CED-9 vs BCL2, Bcl-2 domain (99 positions), in each alphabet’s colour', 16)
t(690, 152, 'Right plot:', 16, muted)
l(780, 147, 808, 147, muted, 2.4); t(816, 152, 'observed', 16)
l(900, 147, 928, 147, muted, 2.2, '7 5'); t(936, 152, 'expected by chance', 16)
t(18, 180, 'κ (Cohen’s kappa): 0 = agreement expected by chance; 1 = every aligned position in the same class', 16, muted)

top, bot, btop, bbot = 215, 455, 495, 565


def pointer(x, y, up):
    # Label above the H/P star, `up` units higher, with a plain line down to it.
    t(x, y - up, 'CED-9 vs BCL2', 16, ink, 0, 'middle')
    l(x, y - up + 6, x, y - 13, ink, 1.2)


Yk = lambda v: bot - (v + 0.06) / 1.06 * (bot - top)
Ys = lambda v: bot - v / 100 * (bot - top)
Yb = lambda c: bbot - c / 40000 * (bbot - btop)
for x0, lab in [(100, 'κ, mean over pairs'), (700, 'Same class (% of aligned positions)')]:
    X = lambda p, x0=x0: x0 + p * 4.6
    if x0 == 100:
        for v in [0, .2, .4, .6, .8, 1]:
            l(X(0), Yk(v), X(100), Yk(v), line, 1)
            t(X(0) - 10, Yk(v) + 5, f'{v:.1f}', 15, muted, 0, 'end')
    else:
        for v in [0, 20, 40, 60, 80, 100]:
            l(X(0), Ys(v), X(100), Ys(v), line, 1)
            t(X(0) - 10, Ys(v) + 5, v, 15, muted, 0, 'end')
    group(f'translate({x0 - 62},{(top + bot) / 2}) rotate(-90)'); t(0, 0, lab, 17, ink, 0, 'middle'); end()
    l(X(0), Yb(0), X(100), Yb(0), line, 1)
    for c in [0, 20000, 40000]:
        l(X(0) - 5, Yb(c), X(0), Yb(c), muted, 1)
        t(X(0) - 10, Yb(c) + 5, f'{c // 1000}k' if c else 0, 15, muted, 0, 'end')
    group(f'translate({x0 - 62},{(btop + bbot) / 2}) rotate(-90)'); t(0, 0, 'Pairs', 17, ink, 0, 'middle'); end()
    for p, c in zip(ident, counts):
        r(X(p) - 11, Yb(c), 22, bbot - Yb(c), barc)
        t(X(p), Yb(c) - 5, f'{c:,}', 13, ink, 0, 'middle')
    for p in range(0, 101, 20):
        t(X(p), bbot + 22, p, 15, muted, 0, 'middle')
    t(X(50), bbot + 48, 'Sequence identity of the pair (%)', 17, ink, 0, 'middle')
    if x0 == 100:
        for x in rest:
            poly([(X(p), Yk(float(val[x, bn]['kappa']))) for p, bn in zip(ident, bins)], other, 1.6)
        for x in hp_alph:
            if x != 'hp_lehninger2':
                poly([(X(p), Yk(float(val[x, bn]['kappa']))) for p, bn in zip(ident, bins)], hpc_pale, 1.6)
        for x, c in main:
            pts = [(X(p), Yk(float(val[x, bn]['kappa']))) for p, bn in zip(ident, bins)]
            poly(pts, c, 2.4)
            for px, py in pts:
                dot(px, py, c, 4)
        for x, c in main:
            star(X(pid), Yk(float(pair[x]['kappa'])), c)
        pointer(X(pid), Yk(float(pair['hp_lehninger2']['kappa'])), 72)
    else:
        for x, c in main:
            poly([(X(p), Ys(float(val[x, bn]['chance_agreement']) * 100)) for p, bn in zip(ident, bins)], c, 2.2, '7 5')
        for x, c in main:
            pts = [(X(p), Ys(float(val[x, bn]['observed_agreement']) * 100)) for p, bn in zip(ident, bins)]
            poly(pts, c, 2.4)
            for px, py in pts:
                dot(px, py, c, 4)
        for x, c in main:
            star(X(pid), Ys(float(pair[x]['observed_agreement']) * 100), c)
end()  # panel b
end()  # translate
HEIGHT = PB + bbot + 70
head = f'<svg xmlns="http://www.w3.org/2000/svg" width="183mm" height="{n(HEIGHT * 183 / 1200)}mm" viewBox="0 0 1200 {HEIGHT}">'
body = [head, f'<rect x="0" y="0" width="1200" height="{HEIGHT}" fill="white"/>'] + s + ['</svg>']
prefix = 'Figure1-v15'
svg = '\n'.join(body) + '\n'
with open(prefix + '.svg', 'w', encoding='utf-8', newline='\n') as out:
    out.write(svg)
# Copy for Adobe Illustrator, which reads only the first font name: Arial and Courier New,
# which have the same letter widths as Liberation Sans and Mono, so nothing moves.
with open(prefix + '-illustrator.svg', 'w', encoding='utf-8', newline='\n') as out:
    out.write(svg.replace(SANS, 'Arial').replace(MONO, 'Courier New'))
if '--svg-only' not in sys.argv:
    for opt in [['--export-filename=' + prefix + '.pdf'], ['--export-filename=' + prefix + '.png', '--export-width=4320']]:
        subprocess.run(['inkscape', prefix + '.svg'] + opt, check=True)
