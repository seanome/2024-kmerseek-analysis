//! Exact k-mer occupancy and nullpeptide counts for reduced amino-acid alphabets.
//!
//! Words used here:
//! * possible k-mers: `a^k`, where `a` is the number of letters in the alphabet.
//! * window: one k-mer position inside one protein record. A window is valid only if all
//!   `k` residues are among the 20 standard amino acids `ACDEFGHIKLMNPQRSTVWY` (after
//!   upper-casing). Windows never run across two records.
//! * n_windows: number of valid windows in the database for one `k`. It does not depend on
//!   the alphabet.
//! * observed k-mers (`n_observed`): distinct k-mers seen in at least one valid window.
//! * nullpeptides: possible k-mers that never appear in the database.
//! * occupancy: the share of possible k-mers that appear in the database.
//!
//! A k-mer is encoded exactly as `sum_i letter[i] * a^(k-1-i)` in a `u64`; no hashing or
//! sampling is used anywhere.

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// The 20 standard amino acids, in the order used for residue counts.
pub const STANDARD: &[u8; 20] = b"ACDEFGHIKLMNPQRSTVWY";

/// Largest k for which `windows` counts n_windows.
pub const K_WINDOWS_MAX: usize = 64;

/// Version of the counting rules. Raise it by one when a change can alter a count: which
/// windows are valid, how a k-mer is encoded, or where counting stops. Each `count` log
/// records it, and the driver records it for `windows.tsv` in input.tsv. The driver makes both
/// again when it differs, and the merge refuses old counts.
pub const COUNTING_VERSION: u32 = 1;

/// Index (0..20) of a residue in [`STANDARD`] after upper-casing, or `None` if the residue
/// is non-standard (B, J, O, U, X, Z, `*`, `-`, or anything else).
#[inline]
pub fn standard_index(b: u8) -> Option<usize> {
    STANDARD_LOOKUP[b as usize].map(usize::from)
}

const STANDARD_LOOKUP: [Option<u8>; 256] = {
    let mut t = [None; 256];
    let mut i = 0;
    while i < 20 {
        let up = STANDARD[i];
        t[up as usize] = Some(i as u8);
        t[(up + 32) as usize] = Some(i as u8); // lower case
        i += 1;
    }
    t
};

/// A reduced alphabet: each of the 20 standard residues maps to one letter `0..n_letters`.
#[derive(Debug, Clone)]
pub struct Alphabet {
    pub name: String,
    pub n_letters: usize,
    /// Letter index for each byte value; 255 marks a non-standard residue.
    letter_of_byte: [u8; 256],
}

impl Alphabet {
    /// Build an alphabet from space-separated groups, e.g. `"AFGILMPVWY CDEHKNQRST"`.
    /// Group `j` becomes letter `j`. Fails unless the groups hold each of the 20 standard
    /// residues exactly once.
    pub fn from_classes(name: &str, classes: &str) -> Result<Self> {
        let groups: Vec<&str> = classes.split_whitespace().collect();
        ensure!(
            groups.len() >= 2,
            "alphabet {name}: needs at least 2 groups"
        );
        let mut letter_of_byte = [u8::MAX; 256];
        let mut seen = [false; 20];
        for (j, group) in groups.iter().enumerate() {
            for b in group.bytes() {
                let Some(i) = standard_index(b) else {
                    bail!("alphabet {name}: '{}' is not a standard residue", b as char)
                };
                ensure!(
                    !seen[i],
                    "alphabet {name}: residue {} is in two groups",
                    STANDARD[i] as char
                );
                seen[i] = true;
                letter_of_byte[STANDARD[i] as usize] = j as u8;
                letter_of_byte[(STANDARD[i] + 32) as usize] = j as u8;
            }
        }
        if let Some(i) = seen.iter().position(|s| !s) {
            bail!(
                "alphabet {name}: residue {} is in no group",
                STANDARD[i] as char
            );
        }
        Ok(Self {
            name: name.to_string(),
            n_letters: groups.len(),
            letter_of_byte,
        })
    }

    /// Letter index of a residue, or `None` if it is non-standard.
    #[inline]
    pub fn letter(&self, b: u8) -> Option<u64> {
        let l = self.letter_of_byte[b as usize];
        (l != u8::MAX).then_some(u64::from(l))
    }
}

/// Counts made by the `windows` subcommand for one database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowStats {
    pub n_records: u64,
    /// Count of each standard residue, in [`STANDARD`] order.
    pub residue_counts: [u64; 20],
    /// Count of each non-standard byte value (after upper-casing).
    pub nonstandard_counts: Vec<(u8, u64)>,
    /// `n_windows[k]` for k = 0..=64 (index 0 unused, always 0).
    pub n_windows: Vec<u64>,
}

/// Per-thread accumulator for [`WindowStats`].
#[derive(Clone)]
struct WindowAcc {
    n_records: u64,
    residues: [u64; 20],
    other: [u64; 256],
    n_windows: [u64; K_WINDOWS_MAX + 1],
}

impl WindowAcc {
    fn new() -> Self {
        Self {
            n_records: 0,
            residues: [0; 20],
            other: [0; 256],
            n_windows: [0; K_WINDOWS_MAX + 1],
        }
    }

    fn add_run(&mut self, run: u64) {
        // A run of L standard residues holds L - k + 1 windows for every k <= L.
        for k in 1..=K_WINDOWS_MAX.min(run as usize) {
            self.n_windows[k] += run - k as u64 + 1;
        }
    }

    fn add_record(&mut self, seq: &[u8]) {
        self.n_records += 1;
        let mut run = 0u64;
        for &b in seq {
            match standard_index(b) {
                Some(i) => {
                    self.residues[i] += 1;
                    run += 1;
                }
                None => {
                    self.other[b.to_ascii_uppercase() as usize] += 1;
                    self.add_run(run);
                    run = 0;
                }
            }
        }
        self.add_run(run);
    }

    fn merge(mut self, o: Self) -> Self {
        self.n_records += o.n_records;
        for i in 0..20 {
            self.residues[i] += o.residues[i];
        }
        for i in 0..256 {
            self.other[i] += o.other[i];
        }
        for k in 0..=K_WINDOWS_MAX {
            self.n_windows[k] += o.n_windows[k];
        }
        self
    }

    fn finish(self) -> WindowStats {
        WindowStats {
            n_records: self.n_records,
            residue_counts: self.residues,
            nonstandard_counts: (0..256)
                .filter(|&b| self.other[b] > 0)
                .map(|b| (b as u8, self.other[b]))
                .collect(),
            n_windows: self.n_windows.to_vec(),
        }
    }
}

/// Count records, residues and n_windows(k) for k = 1..=64 over a set of sequences.
pub fn window_stats<S: AsRef<[u8]> + Sync>(seqs: &[S]) -> WindowStats {
    window_stats_acc(seqs).finish()
}

fn window_stats_acc<S: AsRef<[u8]> + Sync>(seqs: &[S]) -> WindowAcc {
    seqs.par_iter()
        .fold(WindowAcc::new, |mut acc, s| {
            acc.add_record(s.as_ref());
            acc
        })
        .reduce(WindowAcc::new, WindowAcc::merge)
}

/// Read a FASTA (plain or gzip) in batches of about `batch_residues` residues and call
/// `f` on each batch. Records are copied so each batch can be processed in parallel.
pub fn for_each_batch(
    path: &str,
    batch_residues: usize,
    mut f: impl FnMut(&[Vec<u8>]) -> Result<()>,
) -> Result<()> {
    let mut reader =
        needletail::parse_fastx_file(path).with_context(|| format!("opening {path}"))?;
    let mut batch: Vec<Vec<u8>> = Vec::new();
    let mut held = 0usize;
    while let Some(rec) = reader.next() {
        let rec = rec.with_context(|| format!("reading {path}"))?;
        let seq = rec.seq().into_owned();
        held += seq.len();
        batch.push(seq);
        if held >= batch_residues {
            f(&batch)?;
            batch.clear();
            held = 0;
        }
    }
    if !batch.is_empty() {
        f(&batch)?;
    }
    Ok(())
}

/// The `windows` subcommand on a FASTA file.
pub fn window_stats_file(path: &str) -> Result<WindowStats> {
    let mut acc = WindowAcc::new();
    for_each_batch(path, 64 << 20, |batch| {
        let part = window_stats_acc(batch);
        acc = std::mem::replace(&mut acc, WindowAcc::new()).merge(part);
        Ok(())
    })?;
    Ok(acc.finish())
}

/// Write [`WindowStats`] as a long table: `quantity`, `key`, `value`.
pub fn write_window_stats(ws: &WindowStats, out: &mut impl std::io::Write) -> Result<()> {
    writeln!(out, "quantity\tkey\tvalue")?;
    writeln!(out, "records\t\t{}", ws.n_records)?;
    let standard: u64 = ws.residue_counts.iter().sum();
    writeln!(out, "standard_residues\t\t{standard}")?;
    let other: u64 = ws.nonstandard_counts.iter().map(|x| x.1).sum();
    writeln!(out, "nonstandard_residues\t\t{other}")?;
    for (i, c) in ws.residue_counts.iter().enumerate() {
        writeln!(out, "residue\t{}\t{c}", STANDARD[i] as char)?;
    }
    for (b, c) in &ws.nonstandard_counts {
        let key = if b.is_ascii_graphic() {
            (*b as char).to_string()
        } else {
            format!("byte_{b}")
        };
        writeln!(out, "nonstandard\t{key}\t{c}")?;
    }
    for k in 1..=K_WINDOWS_MAX {
        writeln!(out, "n_windows\t{k}\t{}", ws.n_windows[k])?;
    }
    Ok(())
}

/// Read n_windows(k), k = 1..=64, from a `windows` table. Index 0 is 0.
pub fn read_n_windows(path: &str) -> Result<Vec<u64>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let mut n = vec![0u64; K_WINDOWS_MAX + 1];
    let mut found = 0;
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() == 3 && f[0] == "n_windows" {
            let k: usize = f[1].parse()?;
            ensure!((1..=K_WINDOWS_MAX).contains(&k), "bad k {k} in {path}");
            n[k] = f[2].parse()?;
            found += 1;
        }
    }
    ensure!(
        found == K_WINDOWS_MAX,
        "{path}: expected {K_WINDOWS_MAX} n_windows rows, got {found}"
    );
    Ok(n)
}

/// `a^k` as u128, or `None` if it overflows.
pub fn pow_u128(a: u64, k: usize) -> Option<u128> {
    let mut p: u128 = 1;
    for _ in 0..k {
        p = p.checked_mul(u128::from(a))?;
    }
    Some(p)
}

/// Why counting stopped at k_max.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    WindowsBelowHalfOfPossible,
    MemoryLimit,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WindowsBelowHalfOfPossible => "windows_below_half_of_possible",
            Self::MemoryLimit => "memory_limit",
        }
    }
}

/// The k range for one (database, alphabet) run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KPlan {
    /// First k with n_windows(k) / a^k < 0.5, if any k <= 64 has it.
    pub k_bound: Option<usize>,
    /// Largest k whose bitmaps for 1..=k fit in `max_bits` (0 if not even k = 1 fits).
    pub k_fit: usize,
    pub k_max: usize,
    pub stop_reason: StopReason,
    /// a + a^2 + ... + a^k_max.
    pub total_bits: u128,
}

/// Work out k_bound, k_fit and k_max. k_max is k_bound, or k_fit when the memory limit comes
/// first: past k_bound at least half of the possible k-mers must be nullpeptides.
pub fn plan_k(a: u64, n_windows: &[u64], max_bits: u128) -> Result<KPlan> {
    let k_bound = (1..=K_WINDOWS_MAX).find(|&k| match pow_u128(a, k) {
        Some(p) => 2 * u128::from(n_windows[k]) < p,
        None => true,
    });
    let mut k_fit = 0;
    let mut sum: u128 = 0;
    for k in 1..=K_WINDOWS_MAX {
        let Some(p) = pow_u128(a, k) else { break };
        // A bitmap index must fit a u64.
        if p > u128::from(u64::MAX) || sum + p > max_bits {
            break;
        }
        sum += p;
        k_fit = k;
    }
    ensure!(
        k_fit >= 1,
        "--max-bits {max_bits} is too small for even k = 1 (a = {a})"
    );
    let (k_max, stop_reason) = match k_bound {
        Some(kb) if kb <= k_fit => (kb, StopReason::WindowsBelowHalfOfPossible),
        _ => (k_fit, StopReason::MemoryLimit),
    };
    let total_bits = (1..=k_max).map(|k| pow_u128(a, k).unwrap()).sum();
    Ok(KPlan {
        k_bound,
        k_fit,
        k_max,
        stop_reason,
        total_bits,
    })
}

/// One presence bitmap per k = 1..=k_max, `a^k` bits each.
pub struct Bitmaps {
    a: u64,
    k_max: usize,
    /// `pow[k] = a^k`, k = 0..=k_max.
    pow: Vec<u64>,
    maps: Vec<Vec<AtomicU64>>,
}

impl Bitmaps {
    pub fn new(a: u64, k_max: usize) -> Self {
        let pow: Vec<u64> = (0..=k_max)
            .map(|k| pow_u128(a, k).unwrap() as u64)
            .collect();
        let maps = (0..=k_max)
            .map(|k| {
                if k == 0 {
                    Vec::new()
                } else {
                    let words = pow[k].div_ceil(64) as usize;
                    (0..words).map(|_| AtomicU64::new(0)).collect()
                }
            })
            .collect();
        Self {
            a,
            k_max,
            pow,
            maps,
        }
    }

    #[inline]
    fn set(&self, k: usize, idx: u64) {
        let word = &self.maps[k][(idx >> 6) as usize];
        let bit = 1u64 << (idx & 63);
        // Read first: most bits in small bitmaps are already set, and a plain load avoids
        // threads fighting over the cache line.
        if word.load(Ordering::Relaxed) & bit == 0 {
            word.fetch_or(bit, Ordering::Relaxed);
        }
    }

    /// Set the bit of every valid window in one record. Returns windows per k
    /// (index 0 unused).
    pub fn add_record(&self, alphabet: &Alphabet, seq: &[u8], windows: &mut [u64]) {
        let top = self.pow[self.k_max];
        let a = self.a;
        let mut run = 0usize;
        // Rolling index of the last k_max letters; the last k letters are `h % a^k`,
        // because the newest letter is the lowest base-a digit.
        let mut h: u64 = 0;
        for &b in seq {
            let Some(l) = alphabet.letter(b) else {
                run = 0;
                h = 0;
                continue;
            };
            h = (h * a + l) % top;
            run += 1;
            let kk = run.min(self.k_max);
            for (k, w) in windows.iter_mut().enumerate().take(kk + 1).skip(1) {
                self.set(k, h % self.pow[k]);
                *w += 1;
            }
        }
    }

    /// n_observed(k) for k = 0..=k_max (index 0 unused).
    pub fn n_observed(&self) -> Vec<u64> {
        self.maps
            .iter()
            .map(|m| {
                m.par_iter()
                    .map(|w| u64::from(w.load(Ordering::Relaxed).count_ones()))
                    .sum()
            })
            .collect()
    }

    /// Process one batch of records in parallel; returns windows per k.
    pub fn add_batch<S: AsRef<[u8]> + Sync>(&self, alphabet: &Alphabet, seqs: &[S]) -> Vec<u64> {
        let k_max = self.k_max;
        seqs.par_iter()
            .fold(
                || vec![0u64; k_max + 1],
                |mut w, s| {
                    self.add_record(alphabet, s.as_ref(), &mut w);
                    w
                },
            )
            .reduce(
                || vec![0u64; k_max + 1],
                |mut x, y| {
                    for (a, b) in x.iter_mut().zip(y) {
                        *a += b;
                    }
                    x
                },
            )
    }
}

/// One output row of `count`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CountRow {
    pub k: usize,
    pub possible_kmers: u64,
    pub n_windows: u64,
    pub n_observed: u64,
}

/// Count observed k-mers for k = 1..=k_max over in-memory sequences (used by tests).
pub fn count_seqs<S: AsRef<[u8]> + Sync>(
    alphabet: &Alphabet,
    seqs: &[S],
    k_max: usize,
) -> Vec<CountRow> {
    let bm = Bitmaps::new(alphabet.n_letters as u64, k_max);
    let w = bm.add_batch(alphabet, seqs);
    let obs = bm.n_observed();
    (1..=k_max)
        .map(|k| CountRow {
            k,
            possible_kmers: bm.pow[k],
            n_windows: w[k],
            n_observed: obs[k],
        })
        .collect()
}

/// Binomial coefficient C(n, r) as f64 (exact while it is below 2^53).
fn binom_f64(n: usize, r: usize) -> f64 {
    let r = r.min(n - r);
    let mut c = 1.0f64;
    for i in 0..r {
        c = c * (n - i) as f64 / (i + 1) as f64;
    }
    c
}

/// Result of the random-letters model for one (shares, k, n_windows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Expected {
    pub expected_observed_random: f64,
    pub expected_nullpeptides_random: f64,
}

/// Number of count vectors (c_1..c_a) with sum k: C(k + a - 1, a - 1).
pub fn n_count_vectors(a: usize, k: usize) -> f64 {
    binom_f64(k + a - 1, a - 1)
}

/// Above this many count vectors the model is not computed (NA, "too_many_count_vectors").
pub const MAX_COUNT_VECTORS: f64 = 1e9;

/// Random-letters model. Letters are drawn independently with the
/// given shares; `n_windows` independent windows of length `k`. Returns `None` when the
/// number of count vectors exceeds [`MAX_COUNT_VECTORS`].
pub fn expected_random(shares: &[f64], k: usize, n_windows: u64) -> Option<Expected> {
    let a = shares.len();
    if n_count_vectors(a, k) > MAX_COUNT_VECTORS {
        return None;
    }
    let ln_f: Vec<f64> = shares.iter().map(|f| f.ln()).collect();
    let n = n_windows as f64;
    // Compensated (Kahan) sums: up to 1e9 terms of very different sizes.
    fn kahan(sum: &mut f64, c: &mut f64, x: f64) {
        let y = x - *c;
        let t = *sum + y;
        *c = (t - *sum) - y;
        *sum = t;
    }
    #[allow(clippy::too_many_arguments)]
    fn rec(
        j: usize,
        free: usize,
        coef: f64,
        ln_p: f64,
        ln_f: &[f64],
        n: f64,
        acc: &mut (f64, f64, f64, f64),
    ) {
        let a = ln_f.len();
        if j == a - 1 {
            let c = free;
            let ln_p = if c == 0 {
                ln_p
            } else {
                ln_p + c as f64 * ln_f[j]
            };
            let p = ln_p.exp();
            let (miss, seen) = if n == 0.0 {
                (1.0, 0.0)
            } else {
                let x = n * (-p).ln_1p();
                (x.exp(), -x.exp_m1())
            };
            kahan(&mut acc.0, &mut acc.1, coef * seen);
            kahan(&mut acc.2, &mut acc.3, coef * miss);
            return;
        }
        for c in 0..=free {
            let lp = if c == 0 {
                ln_p
            } else {
                ln_p + c as f64 * ln_f[j]
            };
            rec(j + 1, free - c, coef * binom_f64(free, c), lp, ln_f, n, acc);
        }
    }
    // (observed sum, its Kahan carry, nullpeptide sum, its Kahan carry)
    let mut acc = (0.0, 0.0, 0.0, 0.0);
    rec(0, k, 1.0, 0.0, &ln_f, n, &mut acc);
    Some(Expected {
        expected_observed_random: acc.0,
        expected_nullpeptides_random: acc.2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};
    use std::collections::HashSet;

    const HP: &str = "AFGILMPVWY CDEHKNQRST";
    const P20: &str = "A C D E F G H I K L M N P Q R S T V W Y";

    /// C1: a hand example, MKVLA and MKVXLA.
    #[test]
    fn c1_hand_example() {
        let alpha = Alphabet::from_classes("hp_lehninger2", HP).unwrap();
        let rows = count_seqs(&alpha, &[b"MKVLA".as_slice(), b"MKVXLA".as_slice()], 2);
        let r = &rows[1];
        assert_eq!(r.k, 2);
        assert_eq!(r.n_windows, 7);
        assert_eq!(r.possible_kmers, 4);
        assert_eq!(r.n_observed, 3);
        assert_eq!(r.possible_kmers - r.n_observed, 1);
        let ws = window_stats(&[b"MKVLA".as_slice(), b"MKVXLA".as_slice()]);
        assert_eq!(ws.n_windows[2], 7);
        assert_eq!(ws.n_records, 2);
        assert_eq!(ws.nonstandard_counts, vec![(b'X', 1)]);
    }

    /// Plain-set count of one alphabet at one k, written without the rolling index.
    fn brute(alpha: &Alphabet, seqs: &[Vec<u8>], k: usize) -> (u64, u64) {
        let mut set = HashSet::new();
        let mut n = 0u64;
        for s in seqs {
            if s.len() < k {
                continue;
            }
            for w in s.windows(k) {
                let letters: Option<Vec<u64>> = w.iter().map(|&b| alpha.letter(b)).collect();
                if let Some(l) = letters {
                    n += 1;
                    set.insert(l);
                }
            }
        }
        (n, set.len() as u64)
    }

    fn random_seqs(seed: u64, n: usize, max_len: usize, alphabet: &[u8]) -> Vec<Vec<u8>> {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                let len = rng.gen_range(0..=max_len);
                (0..len)
                    .map(|_| alphabet[rng.gen_range(0..alphabet.len())])
                    .collect()
            })
            .collect()
    }

    /// Brute-force cross-check on random proteins that include non-standard residues and
    /// lower case, for a 2-letter and a 20-letter alphabet at several k.
    #[test]
    fn matches_brute_force_2_and_20_letters() {
        let chars = b"ACDEFGHIKLMNPQRSTVWYacdefXBZUO*";
        let seqs = random_seqs(7, 300, 80, chars);
        for (name, classes, k_max) in [("hp_lehninger2", HP, 14), ("protein20", P20, 4)] {
            let alpha = Alphabet::from_classes(name, classes).unwrap();
            let rows = count_seqs(&alpha, &seqs, k_max);
            let ws = window_stats(&seqs);
            for r in &rows {
                let (n, obs) = brute(&alpha, &seqs, r.k);
                assert_eq!(r.n_windows, n, "{name} k={}", r.k);
                assert_eq!(r.n_observed, obs, "{name} k={}", r.k);
                assert_eq!(ws.n_windows[r.k], n, "windows {name} k={}", r.k);
                assert!(r.n_observed <= r.possible_kmers);
                assert!(r.n_observed <= r.n_windows);
            }
        }
    }

    /// Small alphabet, large k: every possible k-mer present (de Bruijn-like input), so
    /// n_observed must reach exactly a^k and never exceed it.
    #[test]
    fn full_occupancy_reaches_exactly_a_to_k() {
        let alpha = Alphabet::from_classes("hp_lehninger2", HP).unwrap();
        // All 2^8 binary strings of length 8, written as A (letter 0) and C (letter 1).
        let seqs: Vec<Vec<u8>> = (0u32..256)
            .map(|x| {
                (0..8)
                    .rev()
                    .map(|i| if x >> i & 1 == 0 { b'A' } else { b'C' })
                    .collect()
            })
            .collect();
        let rows = count_seqs(&alpha, &seqs, 8);
        for r in &rows {
            assert_eq!(r.n_observed, r.possible_kmers, "k={}", r.k);
        }
    }

    #[test]
    fn alphabet_validation() {
        assert!(Alphabet::from_classes("x", "ACDEFGHIKLMNPQRSTVW Y").is_ok());
        assert!(Alphabet::from_classes("x", "ACDEFGHIKLMNPQRSTVW").is_err()); // Y missing
        assert!(Alphabet::from_classes("x", "ACDEFGHIKLMNPQRSTVWY A").is_err()); // A twice
        assert!(Alphabet::from_classes("x", "ACDEFGHIKLMNPQRSTVWX Y").is_err());
        // X
    }

    #[test]
    fn plan_k_rules() {
        // a = 2, n_windows = 100 for all k: 2*100 < 2^k first at k = 8.
        let nw = vec![100u64; K_WINDOWS_MAX + 1];
        let p = plan_k(2, &nw, 1 << 20).unwrap();
        assert_eq!(p.k_bound, Some(8));
        assert_eq!(p.k_max, 8);
        assert_eq!(p.stop_reason, StopReason::WindowsBelowHalfOfPossible);
        // Bits for k = 1..=5 are 62; k = 6 needs 126.
        let p = plan_k(2, &nw, 100).unwrap();
        assert_eq!(p.k_fit, 5);
        assert_eq!(p.k_max, 5);
        assert_eq!(p.stop_reason, StopReason::MemoryLimit);
        assert_eq!(p.total_bits, 62);
    }

    fn approx(x: f64, y: f64, tol: f64) -> bool {
        (x - y).abs() <= tol
    }

    #[test]
    fn m1_saturated() {
        let e = expected_random(&[0.5, 0.5], 10, 1_000_000_000).unwrap();
        assert!(approx(e.expected_observed_random, 1024.0, 1e-6), "{e:?}");
    }

    #[test]
    fn m2_one_window() {
        for (shares, k) in [
            (vec![0.5, 0.5], 3),
            (vec![0.1, 0.2, 0.7], 5),
            (vec![0.05; 20], 3),
            (vec![0.0139, 0.9861], 12),
        ] {
            let e = expected_random(&shares, k, 1).unwrap();
            assert!(
                approx(e.expected_observed_random, 1.0, 1e-9),
                "{shares:?} {k} {e:?}"
            );
        }
    }

    #[test]
    fn m3_two_windows_k1() {
        let e = expected_random(&[0.5, 0.5], 1, 2).unwrap();
        assert!(approx(e.expected_observed_random, 1.5, 1e-12), "{e:?}");
        assert!(approx(e.expected_nullpeptides_random, 0.5, 1e-12), "{e:?}");
    }

    #[test]
    fn m4_m5_sum_and_bound() {
        let shares20: Vec<f64> = {
            let raw: Vec<f64> = (1..=20).map(f64::from).collect();
            let s: f64 = raw.iter().sum();
            raw.iter().map(|x| x / s).collect()
        };
        for (shares, k, n) in [
            (vec![0.5, 0.5], 20, 1_000_000u64),
            (vec![0.0139, 0.9861], 30, 200_000_000),
            (vec![0.1, 0.2, 0.3, 0.4], 9, 5_000),
            (shares20.clone(), 5, 200_000_000),
            (shares20, 7, 10),
        ] {
            let a = shares.len() as f64;
            let total = a.powi(k as i32);
            let e = expected_random(&shares, k, n).unwrap();
            let sum = e.expected_observed_random + e.expected_nullpeptides_random;
            assert!(
                ((sum - total) / total).abs() <= 1e-9,
                "M4 {k} {n}: {sum} vs {total}"
            );
            let bound = total.min(n as f64);
            assert!(
                e.expected_observed_random <= bound * (1.0 + 1e-9),
                "M5 {k} {n} {e:?}"
            );
        }
    }

    #[test]
    fn too_many_count_vectors_is_none() {
        assert!(expected_random(&[0.05; 20], 40, 10).is_none());
    }
}
