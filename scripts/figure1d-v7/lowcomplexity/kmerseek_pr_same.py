"""Rebuild kmerseek 0.6.0's per-region Pr(same) and its parts from the two sequences.

kmerseek writes `region_pr_same` (p) but not the numbers it is built from: the agreeing
count A, the pseudo-count mass alpha, the composition overlap B and the exponent w. This
module recomputes them the way the release code does, so each region can be binned by A/k
and w, and so the rebuilt p can be checked against the reported `region_pr_same`.

Every rule below follows kmerseek tag v0.6.0 (7adb89a; src/ identical to defb2b0).
Line numbers are at that tag:

- residues are upper-cased before indexing (index.rs:2195), then checked and resolved:
  the sequence is cut after the first `*`, and under any alphabet but protein20 U is
  read as C and O as K (aminoacid.rs:173, 232-276);
- the stored class sequence is `encode_sequence` with `residue_encoder`
  (sketch.rs:511, aminoacid.rs:86-94, hash_functions.rs:142-152). protein20 stores no
  class sequence and counts on the residues themselves (search.rs:330-339);
- a letter the alphabet cannot place (X, or B under sdm12) is kept as itself, so it is a
  class of its own in both compositions (aminoacid.rs:86-94);
- class shares, Pr(same) of the pair, the agreeing shares, the class count and the
  overlap B (search.rs:304-324, 436-454);
- p for the region rules, with A, alpha and w (search.rs:413, 530-559, 573-579, 613-620),
  and which rule writes which value (search.rs:2643-2670);
- the longest agreeing run L, where an ambiguous letter agrees with either of its
  readings (search.rs:662-680, 3110-3113, aminoacid.rs:100-106);
- the run E-value, step factor and Karlin-Altschul E-value (evalue.rs:590-593, 624-631,
  645-647; search.rs:185-187, 693-725, 2556-2567).

Standard library only, so it runs anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CANONICAL = "ACDEFGHIKLMNPQRSTVWY"

# Letters kmerseek accepts (aminoacid.rs:6-34, 173): the 20, X and the stop, the three
# ambiguous letters, and U and O.
VALID = set(CANONICAL) | set("X*BJZUO")
AMBIGUOUS = {"B": "DN", "J": "IL", "Z": "EQ"}  # aminoacid.rs:30-31
NONCANONICAL = {"U": "C", "O": "K"}  # aminoacid.rs:173

PSEUDOCOUNTS_PER_CLASS = 2.0  # search.rs:413

# Two-class and three-class tables (alphabets.rs:361-497), as (symbol, residues).
_HP = {
    "hp_lehninger2": [("h", "AFGILMPVWY"), ("p", "CDEHKNQRST")],
    "hp_thomas_dill2": [("h", "ACFILMVWY"), ("p", "DEGHKNPQRST")],
    "hp_kyte_doolittle2": [("h", "ACFILMV"), ("p", "DEGHKNPQRSTWY")],
    "hp_thomas_dill_no_c2": [("h", "AFILMVWY"), ("p", "CDEGHKNPQRST")],
    "hp_lehninger_c_nonpolar2": [("h", "ACFGILMPVWY"), ("p", "DEHKNQRST")],
    "hp_lehninger_hpc3": [("h", "AFGILMPVWY"), ("p", "DEHKNQRST"), ("c", "C")],
    "hp_pbotc_1st_ed2": [("h", "ACFILMPVWY"), ("p", "DEGHKNQRST")],
    "hp_pbotc_1st_ed_hpc3": [("h", "AFILMPVWY"), ("p", "DEGHKNQRST"), ("c", "C")],
    "cys2": [("c", "C"), ("x", "ADEFGHIKLMNPQRSTVWY")],
}

# Multi-letter alphabets (alphabets.rs:935-1087). The symbol is the cluster's first
# residue in lower case (alphabets.rs:893-898).
_CLUSTERS = {
    "gbmr4": ["ADKERNTSQ", "YFLIVMCWH", "G", "P"],
    "polarity4": ["GAVLIFWMP", "STCYNQ", "DE", "HKR"],
    "aro_hyd_chg_pol4": ["FWY", "AILMV", "DEKR", "SCGHNPQT"],
    "aro_hyd_arg_chg_pol5": ["FWY", "AILMV", "R", "DEK", "SCGHNPQT"],
    "wwmj5": ["CMFILVWY", "ATH", "GP", "DE", "SNQRK"],
    "gbmr7": ["DN", "AEFIKLMQRVWY", "CH", "T", "S", "G", "P"],
    "funcgroups8": ["GVALI", "ST", "CM", "FY", "WHP", "NQ", "DE", "KR"],
    "sdm12": ["A", "D", "KER", "N", "TSQ", "YF", "LIVM", "C", "W", "H", "G", "P"],
    "mmseqs12": ["AST", "LM", "IV", "KR", "EQ", "ND", "FY", "C", "G", "H", "P", "W"],
    "wass14": ["WM", "DI", "P", "C", "AV", "K", "T", "RE", "G", "L", "Y", "SH", "F", "NQ"],
    "hsdm17": ["A", "D", "KE", "R", "N", "T", "S", "Q", "Y", "F", "LIV", "M", "C", "W", "H", "G", "P"],
    "uniprot18": ["A", "R", "N", "D", "C", "Q", "EP", "G", "HL", "I", "K", "M", "F", "S", "T", "W", "Y", "V"],
    "massspec18": ["A", "C", "D", "E", "F", "G", "H", "IL", "QK", "M", "N", "P", "R", "S", "T", "V", "W", "Y"],
}

# sourmash 0.20.0 encodings.rs:245-288 (Dayhoff); kmerseek uses it for dayhoff6
# (hash_functions.rs:91-92). Unknown letters become 'X' (encodings.rs:350-355).
_DAYHOFF = [("a", "C"), ("b", "AGPST"), ("c", "DENQ"), ("d", "HKR"), ("e", "ILMV"), ("f", "FWY")]


def _table(pairs: list[tuple[str, str]]) -> dict[str, str]:
    table = {aa: symbol for symbol, residues in pairs for aa in residues}
    assert sorted(table) == sorted(CANONICAL), pairs
    table["*"] = "*"  # stop passes through (alphabets.rs:316, 922)
    return table


TABLES: dict[str, dict[str, str]] = {name: _table(p) for name, p in _HP.items()}
TABLES.update({name: _table([(c[0].lower(), c) for c in cl]) for name, cl in _CLUSTERS.items()})
TABLES["dayhoff6"] = _table(_DAYHOFF)
# hp_lehninger2 goes through sourmash's aa_to_hp (encodings.rs:290-348), the same
# partition as kmerseek's LEHNINGER_HP table; only the unknown-letter rule differs.
SOURMASH_ENCODED = {"dayhoff6", "hp_lehninger2"}
ALPHABETS = sorted(TABLES) + ["protein20"]


def alphabet_of_setting(setting: str) -> str:
    """`hp_lehninger2.k15.c2` -> `hp_lehninger2`."""
    return setting.split(".")[0]


def ksize_of_setting(setting: str) -> int:
    """`hp_lehninger2.k15.c2` -> 15."""
    return int(setting.split(".")[1].lstrip("k"))


def resolve(sequence: str, alphabet: str) -> str:
    """Upper-case, check, cut after the first stop, and read U as C and O as K unless the
    alphabet is protein20, as kmerseek does before storing a sequence."""
    seq = sequence.upper()
    out = []
    for position, aa in enumerate(seq, start=1):
        if aa not in VALID:
            raise ValueError(f"kmerseek refuses letter {aa!r} at position {position}")
        out.append(NONCANONICAL.get(aa, aa) if alphabet != "protein20" else aa)
        if aa == "*":
            break
    return "".join(out)


def _encode_one(aa: str, alphabet: str) -> str:
    """`residue_encoder` for one upper-case letter."""
    table = TABLES[alphabet]
    if alphabet in SOURMASH_ENCODED:
        return table.get(aa, "X")
    return table.get(aa, aa)


def encode_residue(aa: str, alphabet: str) -> tuple[str, ...]:
    """The class symbols one letter can stand for: one, or two for an ambiguous letter
    whose readings fall in different classes (aminoacid.rs:68-80)."""
    if alphabet == "protein20":
        return tuple(AMBIGUOUS[aa]) if aa in AMBIGUOUS else (aa,)
    if aa in AMBIGUOUS:
        a, b = (_encode_one(r, alphabet) for r in AMBIGUOUS[aa])
        return (a,) if a == b else (a, b)
    return (_encode_one(aa, alphabet),)


def class_sequence(sequence: str, alphabet: str) -> str:
    """The sequence kmerseek counts matches on (`class_sequence`)."""
    seq = resolve(sequence, alphabet)
    if alphabet == "protein20":
        return seq
    out = []
    for aa in seq:
        symbols = encode_residue(aa, alphabet)
        out.append(symbols[0] if len(symbols) == 1 else aa)
    return "".join(out)


def residues_agree(a: str, b: str, alphabet: str) -> bool:
    """Same symbol, or an ambiguous letter one of whose readings is the other's class."""

    def could_be(ambiguous: str, symbol: str) -> bool:
        if ambiguous not in AMBIGUOUS:
            return False
        readings = encode_residue(ambiguous, alphabet)
        return len(readings) == 2 and symbol in readings

    return a == b or could_be(a, b) or could_be(b, a)


def composition(encoded: str) -> list[float]:
    """Share of each byte value 0..255 (search.rs:304-314)."""
    counts = [0.0] * 256
    for ch in encoded:
        counts[ord(ch)] += 1.0
    n = float(max(len(encoded), 1))
    return [c / n for c in counts]


@dataclass(frozen=True)
class PairClasses:
    """Whole-protein numbers of one query-target pair (search.rs:424-454)."""

    pr_same_pair: float  # sum_c f_q,c f_t,c
    agree_shares: list[float]  # s_c = f_q,c f_t,c / pr_same_pair
    n_classes: int  # classes present in both proteins
    overlap: float  # B = (sum_c sqrt(f_q,c f_t,c))^2


def pair_classes(q_encoded: str, t_encoded: str) -> PairClasses | None:
    fq, ft = composition(q_encoded), composition(t_encoded)
    pr_same = 0.0
    for a, b in zip(fq, ft):
        pr_same += a * b
    if pr_same <= 0.0:
        return None
    shares = [a * b / pr_same for a, b in zip(fq, ft)]
    root = 0.0
    for a, b in zip(fq, ft):
        root += math.sqrt(a * b)
    return PairClasses(pr_same, shares, sum(s > 0.0 for s in shares), root * root)


@dataclass(frozen=True)
class RegionParts:
    """What p is built from for one region."""

    n_agree: int  # A: positions with the same symbol on the region's first diagonal
    alpha: float  # 2 x classes present in both proteins
    w: float  # alpha / (A + alpha)
    overlap: float  # B
    pr_same_pair: float
    pr_same_region: float  # `region`
    pr_same_region_scaled: float  # `region-scaled`
    pr_same_length_scaled: float  # `region-length-scaled`

    def pr_same(self, rule: str) -> float:
        return {
            "pair": self.pr_same_pair,
            "protein": self.pr_same_pair,
            "region": self.pr_same_region,
            "region-scaled": self.pr_same_region_scaled,
            "region-length-scaled": self.pr_same_length_scaled,
        }[rule]


def region_parts(
    q_encoded: str, t_encoded: str, start: int, end: int, target_start: int, pair: PairClasses
) -> RegionParts | None:
    """A, alpha, w, B and p under every rule, for the region [start, end) on the query
    that starts at target_start on the target (0-based). A region that runs past the target's
    end is cut there. None when it runs past the query's end or starts past the target's
    (search.rs:536-537)."""
    if start > end or end > len(q_encoded) or target_start > len(t_encoded):
        return None
    counts = [0] * 256
    n_agree = 0
    for a, b in zip(q_encoded[start:end], t_encoded[target_start:]):
        if a == b:
            counts[ord(a)] += 1
            n_agree += 1
    alpha = PSEUDOCOUNTS_PER_CLASS * pair.n_classes
    total = n_agree + alpha
    if total <= 0.0:
        return None
    root_sum = 0.0
    for a, s in zip(counts, pair.agree_shares):
        root_sum += math.sqrt((a + alpha * s) / total)
    p_region = min(1.0 / (root_sum * root_sum), 1.0)
    w = alpha / total
    return RegionParts(
        n_agree=n_agree,
        alpha=alpha,
        w=w,
        overlap=pair.overlap,
        pr_same_pair=pair.pr_same_pair,
        pr_same_region=p_region,
        pr_same_region_scaled=min(p_region * pair.overlap, 1.0),
        pr_same_length_scaled=min(p_region * pair.overlap**w, 1.0),
    )


def longest_agreeing_run(
    q_encoded: str, t_encoded: str, start: int, end: int, target_start: int, alphabet: str
) -> int | None:
    """L: the longest stretch of agreeing positions inside the region (search.rs:662-680)."""
    if start > end or end > len(q_encoded):
        return None
    t_end = target_start + (end - start)
    if t_end > len(t_encoded):
        return None
    best = current = 0
    for a, b in zip(q_encoded[start:end], t_encoded[target_start:t_end]):
        current = current + 1 if residues_agree(a, b, alphabet) else 0
        best = max(best, current)
    return best


def run_evalue(p: float, run_length: int, m: float, n: float, n_targets: float) -> float:
    """((1 - p) m n + N (m - 1) + n) p^L (evalue.rs:590-593)."""
    return ((1.0 - p) * m * n + n_targets * (m - 1.0) + n) * p**run_length


def run_step_factor(p: float) -> float:
    """(1 - p) / ln(1 / p), 1 when 1 - p < 1e-12 (evalue.rs:624-631, release build)."""
    one_minus = 1.0 - p
    if one_minus < 1e-12:  # NaN fails this test, as in Rust
        return 1.0
    if p == 0.0:
        return 0.0  # Rust: one_minus / inf
    if not p > 0.0:
        return float("nan")
    return one_minus / -math.log(p)


def karlin_altschul_lambda(match_prob: float, penalty: float) -> float:
    """Positive root of u e^x + (1 - u) e^(-C x) = 1 by the same bisection
    (search.rs:693-725); 0 when there is none."""
    mismatch_prob = 1.0 - match_prob
    if match_prob <= 0.0 or math.isnan(match_prob) or match_prob - penalty * mismatch_prob >= 0.0:
        return 0.0

    def f(x: float) -> float:
        return match_prob * math.exp(x) + mismatch_prob * math.exp(-penalty * x)

    upper = 1.0
    while f(upper) <= 1.0:
        upper *= 2.0
    lower = 0.0
    for _ in range(80):
        mid = 0.5 * (lower + upper)
        if f(mid) > 1.0:
            upper = mid
        else:
            lower = mid
    root = 0.5 * (lower + upper)
    return 0.0 if root < 1e-6 else root


def ka_evalue(
    p: float, length: int, n_mismatches: int, penalty: float, k: float, r_database: float, m: float, n: float
) -> float | None:
    """K m n exp(-lambda S), S = matches - C mismatches, for one unchained region
    (search.rs:185-187, 2556-2567). None when lambda or K is not positive."""
    lam = karlin_altschul_lambda(p, penalty) * r_database
    if not (lam > 0.0 and k > 0.0):
        return None
    score = (length - n_mismatches) - penalty * n_mismatches
    return k * m * n * math.exp(-lam * score)
