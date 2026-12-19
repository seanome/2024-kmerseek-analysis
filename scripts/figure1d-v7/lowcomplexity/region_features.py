"""Per-region A, alpha, B, w, rebuilt Pr(same) and SEG overlap, for millions of regions at once.

The arithmetic is kmerseek_pr_same.region_parts (pure Python, checked against kmerseek 0.6.0 on
5,066,808 regions), done with numpy so a whole search can be reduced as it streams:

  A        positions with the same class symbol on the region's first diagonal,
           query [region_start, region_end) against target [target_start, ...), the shorter
           side setting the length (search.rs:530-559)
  a_c      the same count split by class symbol
  f_q, f_t class shares of the whole query and target (search.rs:304-314)
  s_c      f_q,c f_t,c / sum_c f_q,c f_t,c; n_classes = classes with s_c > 0
  alpha    2 x n_classes
  B        (sum_c sqrt(f_q,c f_t,c))^2
  w        alpha / (A + alpha)
  p_region min(1, 1 / (sum_c sqrt((a_c + alpha s_c) / (A + alpha)))^2)
  p        pair: sum_c f_q,c f_t,c; region: p_region; region-scaled: min(1, p_region B);
           region-length-scaled: min(1, p_region B^w)

The class make-up of the compared positions on each side is summarised by the share of its most
common class symbol (dominant_q, dominant_t; dominant_max is the larger) and its Shannon entropy in
bits (entropy_q, entropy_t). These measure low complexity after alphabet reduction, which SEG on
the 20 amino acids can miss.

SEG overlap of a region is the share of its query span [region_start, region_end), or of its
target span [target_start, target_end), that segmasker masked; the "more-masked side" is the
larger of the two.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import polars as pl

from kmerseek_pr_same import PSEUDOCOUNTS_PER_CLASS, class_sequence

RULES = ("pair", "region", "region-scaled", "region-length-scaled")
MAX_POSITIONS = 20_000_000  # positions compared at once; about 0.5 GB of index arrays


def read_fasta(path) -> dict[str, str]:
    """FASTA as {first word of header: sequence}; duplicate ids raise."""
    opener = gzip.open if str(path).endswith(".gz") else open
    out: dict[str, str] = {}
    name, parts = None, []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    out[name] = "".join(parts)
                name, parts = line[1:].split()[0], []
                if name in out:
                    raise ValueError(f"duplicate id {name} in {path}")
            elif line:
                parts.append(line)
    if name is not None:
        out[name] = "".join(parts)
    return out


def parse_intervals(text: str | None) -> list[tuple[int, int]]:
    """"s-e;s-e" (0-based, end exclusive, as scope40_seg_by_sequence writes them)."""
    if not text:
        return []
    return [tuple(int(x) for x in iv.split("-")) for iv in text.split(";")]


class SequenceTable:
    """Class sequences of one side (queries or targets) in one alphabet, concatenated."""

    def __init__(self, seqs: dict[str, str], alphabet: str, seg: dict[str, list[tuple[int, int]]] | None = None):
        self.names = list(seqs)
        self.index = {n: i for i, n in enumerate(self.names)}
        encoded = [class_sequence(seqs[n], alphabet).encode("latin-1") for n in self.names]
        self.lengths = np.array([len(e) for e in encoded], dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)[:-1]]).astype(np.int64)
        self.codes = np.frombuffer(b"".join(encoded), dtype=np.uint8)
        counts = np.zeros((len(encoded), 256), dtype=np.float64)
        for i, e in enumerate(encoded):
            counts[i] = np.bincount(np.frombuffer(e, dtype=np.uint8), minlength=256)
        self.shares = counts / np.maximum(self.lengths, 1)[:, None]
        self.seg_cumsum = None
        if seg is not None:
            missing = [n for n in self.names if n not in seg]
            if missing:
                raise ValueError(f"{len(missing)} sequences have no SEG label, e.g. {missing[0]}")
            mask = np.zeros(self.codes.size, dtype=np.int64)
            for i, n in enumerate(self.names):
                off, length = self.offsets[i], self.lengths[i]
                for s, e in seg[n]:
                    s, e = max(0, s), min(e, length)
                    if e > s:
                        mask[off + s:off + e] = 1
            # cumsum with a leading 0, so covered(a, b) = c[off + b] - c[off + a]
            self.seg_cumsum = np.concatenate([[0], np.cumsum(mask)])

    def lookup(self, names: pl.Series) -> np.ndarray:
        idx = names.replace_strict(self.index, default=-1, return_dtype=pl.Int64).to_numpy()
        if (idx < 0).any():
            bad = names.filter(pl.Series(idx < 0)).head(1).to_list()
            raise ValueError(f"name {bad[0]!r} is not in the FASTA")
        return idx


def seg_fraction(tab: SequenceTable, i: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Masked share of [start, end) in sequence i; NaN for an empty span or no labels."""
    if tab.seg_cumsum is None:
        return np.full(i.size, np.nan)
    length = tab.lengths[i]
    s = np.clip(start, 0, length)
    e = np.clip(end, 0, length)
    covered = tab.seg_cumsum[tab.offsets[i] + e] - tab.seg_cumsum[tab.offsets[i] + s]
    span = end - start
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(span > 0, covered / np.where(span > 0, span, 1), np.nan)


def _agree_counts(qtab, ttab, qi, ti, qs, ts, span, lut, n_cols):
    """A and a_c per row, plus the class counts of the compared query and target positions
    (qn, tn), comparing positions in pieces of at most MAX_POSITIONS."""
    rows = qi.size
    A = np.zeros(rows, dtype=np.int64)
    ac = np.zeros((rows, n_cols), dtype=np.float64)
    qn = np.zeros((rows, n_cols), dtype=np.float64)
    tn = np.zeros((rows, n_cols), dtype=np.float64)
    ends = np.cumsum(span)
    start_row = 0
    while start_row < rows:
        base = ends[start_row - 1] if start_row else 0
        stop = int(np.searchsorted(ends, base + MAX_POSITIONS, side="right"))
        stop = max(stop, start_row + 1)
        sl = slice(start_row, stop)
        sp = span[sl]
        total = int(sp.sum())
        if total:
            local = np.repeat(np.arange(stop - start_row), sp)
            first = np.concatenate([[0], np.cumsum(sp)[:-1]])
            within = np.arange(total) - np.repeat(first, sp)
            qpos = np.repeat(qtab.offsets[qi[sl]] + qs[sl], sp) + within
            tpos = np.repeat(ttab.offsets[ti[sl]] + ts[sl], sp) + within
            qc = qtab.codes[qpos]
            tc = ttab.codes[tpos]
            eq = qc == tc
            size = (stop - start_row) * n_cols
            A[sl] = np.bincount(local[eq], minlength=stop - start_row)
            flat = local[eq] * n_cols + lut[qc[eq]]
            ac[sl] = np.bincount(flat, minlength=size).reshape(-1, n_cols)
            qn[sl] = np.bincount(local * n_cols + lut[qc], minlength=size).reshape(-1, n_cols)
            tn[sl] = np.bincount(local * n_cols + lut[tc], minlength=size).reshape(-1, n_cols)
        start_row = stop
    return A, ac, qn, tn


def _composition_stats(counts: np.ndarray, span: np.ndarray):
    """Share of the most common class symbol, and Shannon entropy in bits, of each row."""
    with np.errstate(invalid="ignore", divide="ignore"):
        f = counts / span[:, None]
        dominant = np.where(span > 0, counts.max(1) / span, np.nan)
        logs = np.where(f > 0, np.log2(np.where(f > 0, f, 1.0)), 0.0)
        entropy = np.where(span > 0, -(f * logs).sum(1), np.nan)
    return dominant, entropy


def region_features(df: pl.DataFrame, qtab: SequenceTable, ttab: SequenceTable) -> pl.DataFrame:
    """Columns A, alpha, w, B, n_classes, p_pair, p_region, p_region_scaled, p_length_scaled,
    seg_q, seg_t, seg_max for every row of df (kmerseek's region CSV columns)."""
    n = df.height
    qi = qtab.lookup(df["query_name"])
    ti = ttab.lookup(df["target_name"])
    qs = df["region_start"].to_numpy().astype(np.int64)
    qe = df["region_end"].to_numpy().astype(np.int64)
    ts = df["target_start"].to_numpy().astype(np.int64)
    te = df["target_end"].to_numpy().astype(np.int64)
    qlen, tlen = qtab.lengths[qi], ttab.lengths[ti]
    # region_parts returns None outside these bounds (search.rs:536-537)
    valid = (qs >= 0) & (ts >= 0) & (qs <= qe) & (qe <= qlen) & (ts <= tlen)
    span = np.where(valid, np.minimum(qe - qs, tlen - ts), 0)

    present = (qtab.shares.sum(0) > 0) | (ttab.shares.sum(0) > 0)
    cols = np.nonzero(present)[0]
    lut = np.zeros(256, dtype=np.int64)
    lut[cols] = np.arange(cols.size)
    A, ac, qn, tn = _agree_counts(qtab, ttab, qi, ti, qs, ts, span, lut, cols.size)
    dom_q, ent_q = _composition_stats(qn, span)
    dom_t, ent_t = _composition_stats(tn, span)

    fq = qtab.shares[:, cols][qi]
    ft = ttab.shares[:, cols][ti]
    prod = fq * ft
    p_pair = prod.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = prod / p_pair[:, None]
        n_classes = (s > 0).sum(1)
        B = np.sqrt(prod).sum(1) ** 2
        alpha = PSEUDOCOUNTS_PER_CLASS * n_classes
        total = A + alpha
        root = np.sqrt((ac + alpha[:, None] * s) / total[:, None]).sum(1)
        p_region = np.minimum(1.0 / (root * root), 1.0)
        w = alpha / total
        p_rs = np.minimum(p_region * B, 1.0)
        p_rls = np.minimum(p_region * B ** w, 1.0)
    ok = valid & (p_pair > 0) & (total > 0)
    nan = np.nan
    return pl.DataFrame({
        "A": np.where(valid, A, -1),
        "n_classes": np.where(ok, n_classes, -1),
        "alpha": np.where(ok, alpha, nan),
        "w": np.where(ok, w, nan),
        "B": np.where(ok, B, nan),
        "p_pair": np.where(p_pair > 0, p_pair, nan),
        "p_region": np.where(ok, p_region, nan),
        "p_region_scaled": np.where(ok, p_rs, nan),
        "p_length_scaled": np.where(ok, p_rls, nan),
        "seg_q": seg_fraction(qtab, qi, qs, qe),
        "seg_t": seg_fraction(ttab, ti, ts, te),
        "dominant_q": dom_q,
        "dominant_t": dom_t,
        "entropy_q": ent_q,
        "entropy_t": ent_t,
    }).with_columns(
        pl.max_horizontal(pl.col("dominant_q").fill_nan(None), pl.col("dominant_t").fill_nan(None)).alias("dominant_max"),
        pl.when(pl.col("A") < 0).then(None).otherwise(pl.col("A")).alias("A"),
        pl.when(pl.col("n_classes") < 0).then(None).otherwise(pl.col("n_classes")).alias("n_classes"),
        pl.max_horizontal(pl.col("seg_q").fill_nan(None), pl.col("seg_t").fill_nan(None)).alias("seg_max"),
    ).with_columns(pl.all().fill_nan(None))


def rebuilt_p(rule: str) -> str:
    return {"pair": "p_pair", "region": "p_region", "region-scaled": "p_region_scaled",
            "region-length-scaled": "p_length_scaled"}[rule]


def load_seg(path: Path, kind: str) -> dict[str, list[tuple[int, int]]]:
    d = pl.read_parquet(path, columns=["set", "domain_id", "seg_intervals"]).filter(pl.col("set") == kind)
    return {n: parse_intervals(s) for n, s in d.select("domain_id", "seg_intervals").iter_rows()}
