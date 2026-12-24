use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand};
use kmer_occupancy::{
    expected_random, n_count_vectors, plan_k, read_n_windows, window_stats_file,
    write_window_stats, Alphabet, Bitmaps, COUNTING_VERSION, K_WINDOWS_MAX, MAX_COUNT_VECTORS,
};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

/// Exact k-mer occupancy and nullpeptide counts for reduced amino-acid alphabets.
/// Nullpeptides are possible k-mers that never appear in the database.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Count records, the 20 standard residues, non-standard residues, and n_windows(k)
    /// for k = 1..64. Run once per database.
    Windows {
        #[arg(long)]
        fasta: String,
        #[arg(long)]
        out: String,
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
    /// Count observed k-mers for one alphabet, k = 1..k_max, with one exact bitmap per k.
    Count {
        #[arg(long)]
        fasta: String,
        #[arg(long)]
        alphabet_name: String,
        /// Space-separated residue groups; group j is letter j.
        #[arg(long)]
        classes: String,
        /// Output of `windows` for the same FASTA.
        #[arg(long)]
        windows: String,
        /// Total bitmap bits across all k (2^35 = 4 GiB).
        #[arg(long, default_value_t = 1u64 << 35)]
        max_bits: u64,
        #[arg(long, default_value_t = 0)]
        threads: usize,
        #[arg(long)]
        out: String,
        /// Optional TSV of run time and speed.
        #[arg(long)]
        log: Option<String>,
    },
    /// Random-letters model: expected observed k-mers and nullpeptides for n_windows
    /// independent windows of letters drawn with the given shares.
    Expected {
        /// Letter shares, space-separated; they must sum to 1.
        #[arg(long, allow_hyphen_values = true)]
        shares: String,
        #[arg(long)]
        k: usize,
        #[arg(long)]
        n_windows: u64,
    },
    /// Print the version of the counting rules.
    CountingVersion,
}

fn set_threads(t: usize) -> Result<()> {
    if t > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(t)
            .build_global()?;
    }
    Ok(())
}

/// Fail before a long count, not after it, when an output folder does not exist.
fn check_folder(path: &str) -> Result<()> {
    let parent = Path::new(path).parent().unwrap_or(Path::new(""));
    ensure!(
        parent.as_os_str().is_empty() || parent.is_dir(),
        "the folder of {path} does not exist"
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Windows {
            fasta,
            out,
            threads,
        } => {
            set_threads(threads)?;
            check_folder(&out)?;
            let t0 = Instant::now();
            let ws = window_stats_file(&fasta)?;
            let mut f = std::io::BufWriter::new(
                std::fs::File::create(&out).with_context(|| format!("creating {out}"))?,
            );
            write_window_stats(&ws, &mut f)?;
            f.flush()?;
            eprintln!(
                "windows: {} records, {} standard residues in {:.1} s",
                ws.n_records,
                ws.residue_counts.iter().sum::<u64>(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Count {
            fasta,
            alphabet_name,
            classes,
            windows,
            max_bits,
            threads,
            out,
            log,
        } => {
            set_threads(threads)?;
            check_folder(&out)?;
            if let Some(log) = &log {
                check_folder(log)?;
            }
            let alpha = Alphabet::from_classes(&alphabet_name, &classes)?;
            let a = alpha.n_letters as u64;
            let nw = read_n_windows(&windows)?;
            let plan = plan_k(a, &nw, u128::from(max_bits))?;
            let gib = plan.total_bits as f64 / 8.0 / (1u64 << 30) as f64;
            eprintln!(
                "count {alphabet_name} (a = {a}): k_bound = {:?}, k_fit = {}, k_max = {} ({}), \
                 bitmaps {:.3} GiB",
                plan.k_bound,
                plan.k_fit,
                plan.k_max,
                plan.stop_reason.as_str(),
                gib
            );
            let t0 = Instant::now();
            let bm = Bitmaps::new(a, plan.k_max);
            let mut win = vec![0u64; plan.k_max + 1];
            let mut residues = 0u64;
            kmer_occupancy::for_each_batch(&fasta, 16 << 20, |batch| {
                residues += batch.iter().map(|s| s.len() as u64).sum::<u64>();
                for (w, x) in win.iter_mut().zip(bm.add_batch(&alpha, batch)) {
                    *w += x;
                }
                Ok(())
            })?;
            let obs = bm.n_observed();
            let secs = t0.elapsed().as_secs_f64();
            // Every check comes before the output is touched, and the output is renamed into
            // place, so a failure leaves an earlier file as it was.
            for k in 1..=plan.k_max {
                ensure!(
                    win[k] == nw[k],
                    "k = {k}: counted {} windows here but the windows file says {}",
                    win[k],
                    nw[k]
                );
                ensure!(
                    obs[k] <= a.pow(k as u32) && obs[k] <= win[k],
                    "k = {k}: n_observed too large"
                );
            }
            let tmp = format!("{out}.partial");
            let mut f = std::io::BufWriter::new(
                std::fs::File::create(&tmp).with_context(|| format!("creating {tmp}"))?,
            );
            writeln!(
                f,
                "alphabet\tn_letters\tk\tpossible_kmers\tn_windows\tn_observed\tstop_reason"
            )?;
            for k in 1..=plan.k_max {
                let possible = a.pow(k as u32);
                let stop = if k == plan.k_max {
                    plan.stop_reason.as_str()
                } else {
                    ""
                };
                writeln!(
                    f,
                    "{alphabet_name}\t{a}\t{k}\t{possible}\t{}\t{}\t{stop}",
                    win[k], obs[k]
                )?;
            }
            f.flush()?;
            std::fs::rename(&tmp, &out).with_context(|| format!("moving {tmp} to {out}"))?;
            let threads_used = rayon::current_num_threads();
            eprintln!(
                "count {alphabet_name}: {residues} residues in {secs:.1} s on {threads_used} threads \
                 ({:.3e} residues/s/thread)",
                residues as f64 / secs / threads_used as f64
            );
            if let Some(log) = log {
                let mut g =
                    std::fs::File::create(&log).with_context(|| format!("creating {log}"))?;
                writeln!(g, "alphabet\tn_letters\tk_max\tbitmap_gib\tresidues\tseconds\tthreads\tresidues_per_second_per_thread\tcounting_version")?;
                writeln!(
                    g,
                    "{alphabet_name}\t{a}\t{}\t{gib:.6}\t{residues}\t{secs:.3}\t{threads_used}\t{:.1}\t{COUNTING_VERSION}",
                    plan.k_max,
                    residues as f64 / secs / threads_used as f64
                )?;
            }
        }
        Cmd::Expected {
            shares,
            k,
            n_windows,
        } => {
            let f: Vec<f64> = shares
                .split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()
                .context("parsing --shares")?;
            ensure!(f.len() >= 2, "need at least 2 shares");
            ensure!(
                (1..=K_WINDOWS_MAX).contains(&k),
                "--k must be 1 to {K_WINDOWS_MAX}"
            );
            let s: f64 = f.iter().sum();
            ensure!((s - 1.0).abs() < 1e-9, "shares sum to {s}, not 1");
            ensure!(
                f.iter().all(|x| (0.0..=1.0).contains(x)),
                "shares must be in [0, 1]"
            );
            match expected_random(&f, k, n_windows) {
                Some(e) => println!(
                    "{k}\t{n_windows}\t{:.10e}\t{:.10e}\t",
                    e.expected_observed_random, e.expected_nullpeptides_random
                ),
                None => {
                    debug_assert!(n_count_vectors(f.len(), k) > MAX_COUNT_VECTORS);
                    println!("{k}\t{n_windows}\tNA\tNA\ttoo_many_count_vectors")
                }
            }
        }
        Cmd::CountingVersion => println!("{COUNTING_VERSION}"),
    }
    Ok(())
}
