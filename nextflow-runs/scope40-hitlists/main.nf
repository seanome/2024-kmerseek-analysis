#!/usr/bin/env nextflow

/*
 * SCOPe40 all-against-all for the leaderboard's SCOPe40 page, keeping every hit list.
 *
 * Every search here writes its full hit list (query, target, bit score, E-value), and
 * bin/score_hitlist.py turns it into one row per (query, level): Foldseek's benchmark rules
 * (bench.noselfhit.awk), checked against that script in tests/test_score_hitlist.py. Both
 * the hit list and the scored rows are published, so a score can always be traced back to
 * the hits it came from. The earlier SCOPe40 pipelines kept only an area per search
 * (scope40-alphabet-ksize-v040) or ran on AWS Batch (scope40-benchmark-aws); this one runs
 * on Sherlock with the containers, commands and settings of qfo-pfam-region-benchmark.
 *
 * Set: ASTRAL SCOPe 2.08, 40% identity, 15,177 domains, searched against itself.
 * Inputs: Foldseek on the domain structures (pdbstyle-2.08, experimental coordinates from
 * the PDB); ProstT5 + Foldseek on the domain sequences; every other tool on the sequences.
 * kmerseek is not here: its SCOPe40 pair tables already exist on Sherlock and are scored by
 * score_existing_kmerseek.sbatch.
 *
 * Chance level (--shuffle, on by default): every sequence tool searches the queries again,
 * each shuffled on its own keeping its dipeptide counts (k = 2, seed 1), against the real
 * set. Foldseek on structures has no shuffled version: a shuffled sequence has no structure.
 *
 * Reversed queries (--reverse true, off by default): the same sequence tools search every
 * query written backwards (bin/reverse_fasta.py), against the real set. A reversed query is
 * a query only, never a target, like a shuffled one. It is off by default so that resuming
 * an earlier run does not start the two GPU steps (ProstT5, TEA) for a set nobody asked for.
 *
 * Usage (see the Makefile): make run-sbatch
 */

// $SCRATCH on Sherlock.
params.scratch   = System.getenv('SCRATCH') ?: "${System.getProperty('user.home')}/data"
params.fasta     = "${params.scratch}/scope/astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.fa"
params.pdbstyle  = "${params.scratch}/scope/pdbstyle-2.08"
params.outdir    = "${params.scratch}/scope/results-scope40-hitlists"
params.db_cache  = "${params.scratch}/scope/results-scope40-hitlists/db_cache"
// Python with polars 1.x for the scoring step (no container: Sherlock's module python plus
// the venv the notebooks use).
params.python    = "${params.scratch}/venvs/nb275/bin/python"
params.python_module = 'python/3.12.1'
params.shuffle_script = "${projectDir}/../scope40-lowcomplexity-null/bin/shuffle_fasta.py"
params.shuffle   = true
params.shuffle_k = 2
params.shuffle_seed = 1
params.reverse   = false
params.reverse_script = "${projectDir}/bin/reverse_fasta.py"

// Settings of the Foldseek paper's SCOPe benchmark where it gives them (Methods, "Tools and
// options"): Foldseek -s 9.5 -e 10 --max-seqs 2000; MMseqs2 -s 7.5 --max-seqs 2000. -e 10
// for every tool here so the hit lists reach well past the first false positive.
params.evalue    = 10
// MMseqs2 alone uses -e 10000: that is what the benchmark's own script has
// (steineggerlab/foldseek-analysis, scopbenchmark/scripts/runMMseqs.sh at 654100b:
// "mmseqs search ... -a -s 7.5 -e 10000 --max-seqs 2000"). With -e 10 the mean family
// score was 0.328, against 0.403 in the paper's own mmseqs.rocx (run of 2026-12-04).
params.mmseqs_evalue = 10000
params.max_seqs  = 2000
params.jackhmmer_iterations = 3
params.mmseqs_iterations    = 3
params.prostt5_weights = null   // a directory of ProstT5 weights; null = fetch once
params.tools = 'foldseek,prostt5,mmseqs2_seqseq,mmseqs2_iterative,hmmer3_phmmer,hmmer3_jackhmmer,hhblits,tea_sensitive,tea_exact,foldseek_tm,3di_sensitive,3di_exact'
// TEA (Pantolini et al. 2026, bioRxiv 10.1101/2025.11.27.690975): tea_convert rewrites each
// sequence in the 20-letter TEA alphabet with ESM-2 (needs a GPU), then MMseqs2 searches the
// rewritten sequences with TEA's own substitution matrix (matcha.out, shipped in the tea
// package). TEA has no published container and cannot be installed on a bare Sherlock node
// (see the Makefile), so `make tea-env` installs it inside the PyTorch image below, into a
// virtual environment on scratch, and teaConvert runs in that image.
// The search command and the MMseqs2 version are the paper's (Methods 6.5).
params.tea_env = "${params.scratch}/venvs/tea"
params.tea_hf_cache = "${params.db_cache}/huggingface"
params.tea_image = 'docker.io/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime'
params.tea_mmseqs_image = 'quay.io/biocontainers/mmseqs2:18.8cc5c--hd6d6fdc_0'
// Foldseek's 3Di substitution matrix, from the source of the release in foldseek_image.
params.mat3di_url = 'https://raw.githubusercontent.com/steineggerlab/foldseek/10-941cd33/data/mat3di.out'

// Containers: the pinned digests of qfo-pfam-region-benchmark.
params.foldseek_image = 'quay.io/biocontainers/foldseek@sha256:1156a052f31b2afb85257c02e83a962f559c9752273fe1064ab735f90ac29d1a'
params.mmseqs_image   = 'quay.io/biocontainers/mmseqs2@sha256:3503bfe576d560e550df2872af86a1ad1bcc1c06cfb7caadd3e7a95649f5f0ef'
params.hmmer_image    = 'quay.io/biocontainers/hmmer@sha256:7a2b317b8d2fd3650b4924a8482cddeb940d4a0746c6a1501ff03ac1b7439e0c'
params.hhsuite_image  = 'quay.io/biocontainers/hhsuite@sha256:4bf9bb5229de18f522a94f4443c19fdcbb0f0cb0e6ea92f5390aa170bcb0a24f'

process prepareScope {
    publishDir params.outdir, mode: 'copy'
    cpus 1
    memory '2 GB'
    time '20m'

    input:
    path fasta

    output:
    path 'scope_domains.tsv', emit: domains
    path 'scope40.ids.fa',    emit: fasta

    script:
    """
    set -euo pipefail
    awk 'BEGIN{print "domain_id\\tscop_id"} /^>/{sub(/^>/, ""); print \$1 "\\t" \$2}' ${fasta} > scope_domains.tsv
    awk '/^>/{split(\$1, a, " "); print a[1]; next} {print toupper(\$0)}' ${fasta} > scope40.ids.fa
    n=\$(grep -c '^>' scope40.ids.fa)
    [ "\$n" -eq "\$((\$(wc -l < scope_domains.tsv) - 1))" ] || { echo "domain count mismatch" >&2; exit 1; }
    echo "\$n domains"
    """
}

process shuffleQueries {
    publishDir params.outdir, mode: 'copy'
    cpus 1
    memory '4 GB'
    time '1h'
    beforeScript "ml ${params.python_module}"

    input:
    path fasta
    path shuffle_script

    output:
    path "scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}.fa"

    script:
    """
    ${params.python} ${shuffle_script} --input ${fasta} \\
        --output scope40.shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}.fa \\
        --seed ${params.shuffle_seed} --shuffle-k ${params.shuffle_k}
    """
}

// Every query written backwards, header unchanged. The script reads its output back and
// stops if the number of sequences or any length differs from the input.
process reverseQueries {
    publishDir params.outdir, mode: 'copy'
    cpus 1
    memory '4 GB'
    time '1h'
    beforeScript "ml ${params.python_module}"

    input:
    path fasta
    path reverse_script

    output:
    path 'scope40.reversed.fa'

    script:
    """
    ${params.python} ${reverse_script} --input ${fasta} --output scope40.reversed.fa
    """
}

// ------------------------------------------------------------------ Foldseek, structures

process foldseekStructureDb {
    container params.foldseek_image
    storeDir "${params.db_cache}/foldseek_structures"
    cpus 8
    memory '8 GB'
    time '2h'

    input:
    path structures

    output:
    path 'scope40_fsdb_model1'

    script:
    // Some domains are NMR structures with many models (d2affa_ has 100), and createdb makes one entry
    // per model (39,611 entries for 15,177 files). Then one domain fills many of a query's
    // 2,000 hit places and its best model is the one scored. Only the first model is kept,
    // which is also what TM-align reads. One file, d6a1ia1, has no coordinates at all, so the
    // database has 15,176 domains. The folder name is new so that storeDir does not hand
    // back the all-models database built before this fix.
    """
    set -euo pipefail
    mkdir -p first_model scope40_fsdb_model1
    find -L ${structures}/ -name '*.ent' | while read -r f; do
        awk '/^ENDMDL/{exit} {print}' "\$f" > first_model/\$(basename "\$f")
    done
    with_atoms=\$(grep -l -m1 '^ATOM' first_model/*.ent | wc -l)
    foldseek createdb first_model/ scope40_fsdb_model1/db --threads ${task.cpus}
    n=\$(cut -f2 scope40_fsdb_model1/db.lookup | cut -c1-7 | sort -u | wc -l)
    entries=\$(wc -l < scope40_fsdb_model1/db.lookup)
    echo "\$n domains, \$entries entries (chains), \$with_atoms files with coordinates"
    [ "\$n" -eq "\$with_atoms" ] && [ "\$n" -ge 15000 ] || { echo "domains in the database and files with coordinates differ" >&2; exit 1; }
    [ "\$entries" -le \$((n + 200)) ] || { echo "\$entries entries for \$n domains: more than one model was read" >&2; exit 1; }
    rm -r first_model
    """
}

process foldseekSearch {
    tag "real"
    container params.foldseek_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 16
    memory '8 GB'
    time '2h'

    input:
    path db

    output:
    tuple val('foldseek'), val('default'), val('real'), path('foldseek.default.real.hits.tsv.gz')

    script:
    // Rows are named by structure file, with a chain suffix for the 48 domains that span
    // more than one chain ("d1w2w.1_A"; Foldseek 10.941cd33 writes no ".ent"). A SCOPe
    // The sequence file names these domains g1w2w.1 and the structure file d1w2w.1.ent, so
    // sid() also turns the leading d into g when character 6 is a dot (48 domains). Without
    // that the scorer counts every hit to them as a false positive.
    // domain id is always 7 characters, so the first 7 are the id. The scorer keeps the
    // best row of a pair that then appears twice.
    """
    set -euo pipefail
    mkdir -p tmp
    foldseek search ${db}/db ${db}/db result tmp --threads ${task.cpus} \\
        -s 9.5 -e ${params.evalue} --max-seqs ${params.max_seqs}
    foldseek convertalis ${db}/db ${db}/db result out.tsv --threads ${task.cpus} \\
        --format-output "query,target,bits,evalue"
    awk -F'\\t' 'function sid(x) {x = substr(x, 1, 7); if (substr(x, 6, 1) == ".") x = "g" substr(x, 2); return x} BEGIN{OFS="\\t"} {\$1 = sid(\$1); \$2 = sid(\$2); print}' out.tsv \\
        | gzip -c > foldseek.default.real.hits.tsv.gz
    """
}

// Foldseek's prefilter, then TM-align on what passes (--alignment-type 1), the paper's
// "Foldseek-TM". Foldseek sorts these hits by the TM-score normalised by query length, so
// that score (qtmscore) is the ranking column here; the fourth column is the mean of the
// query- and target-normalised TM-scores, which Foldseek reports in its E-value field.
// -a keeps the alignment, which the TM-score columns need.
process foldseekTmSearch {
    tag 'real'
    container params.foldseek_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 32
    memory '32 GB'
    time '12h'

    input:
    path db

    output:
    tuple val('foldseek_tm'), val('default'), val('real'), path('foldseek_tm.default.real.hits.tsv.gz')

    script:
    """
    set -euo pipefail
    mkdir -p tmp
    foldseek search ${db}/db ${db}/db result tmp --threads ${task.cpus} \\
        -s 9.5 -e ${params.evalue} --max-seqs ${params.max_seqs} --alignment-type 1 -a
    foldseek convertalis ${db}/db ${db}/db result out.tsv --threads ${task.cpus} \\
        --format-output "query,target,qtmscore,evalue"
    awk -F'\\t' 'function sid(x) {x = substr(x, 1, 7); if (substr(x, 6, 1) == ".") x = "g" substr(x, 2); return x} BEGIN{OFS="\\t"} {\$1 = sid(\$1); \$2 = sid(\$2); print}' out.tsv \\
        | gzip -c > foldseek_tm.default.real.hits.tsv.gz
    """
}

// The 3Di text of every structure, for the TEA paper's "3Di" searches: MMseqs2 on 3Di
// strings with Foldseek's 3Di matrix. A domain on two chains has its chains joined in order.
process threeDiFasta {
    container params.foldseek_image
    storeDir "${params.db_cache}/3di_fasta"
    cpus 2
    memory '4 GB'
    time '30m'

    input:
    path db

    output:
    tuple val('real'), path('real.3di.fa'), path('mat3di.out')

    script:
    """
    set -euo pipefail
    cp -L ${db}/db* .
    foldseek lndb db_h db_ss_h
    foldseek convert2fasta db_ss db_ss.fasta
    awk 'function sid(x) {x = substr(x, 1, 7); if (substr(x, 6, 1) == ".") x = "g" substr(x, 2); return x} /^>/{id = sid(substr(\$1, 2)); if (!(id in seq)) order[++n] = id; next} {seq[id] = seq[id] \$0}
         END {for (i = 1; i <= n; i++) print ">" order[i] "\\n" seq[order[i]]}' db_ss.fasta > real.3di.fa
    n=\$(grep -c '>' real.3di.fa)
    expected=\$(cut -f2 db.lookup | cut -c1-7 | sort -u | wc -l)
    test "\$n" -eq "\$expected" || { echo "\$n 3Di sequences, \$expected domains in the database" >&2; exit 1; }
    wget -q -O mat3di.out ${params.mat3di_url}
    grep -q '3Di' mat3di.out || { echo "mat3di.out is not the 3Di matrix" >&2; exit 1; }
    rm -f db db.* db_* db_ss.fasta
    """
}

// ------------------------------------------------------------------ ProstT5 + Foldseek

process prostt5Weights {
    container params.foldseek_image
    storeDir "${params.db_cache}/prostt5"
    cpus 2
    memory '8 GB'
    time '2h'

    output:
    path 'weights'

    script:
    """
    set -euo pipefail
    mkdir -p tmp
    foldseek databases ProstT5 weights tmp
    """
}

process prostt5Db {
    tag "${qset}"
    container params.foldseek_image
    storeDir "${params.db_cache}/prostt5_db"
    cpus 8
    memory '32 GB'
    time '2h'

    input:
    tuple val(qset), path(fasta), path(weights)

    output:
    tuple val(qset), path("${qset}_prostt5")

    script:
    """
    set -euo pipefail
    mkdir -p ${qset}_prostt5
    foldseek createdb ${fasta} ${qset}_prostt5/db --prostt5-model ${weights} --gpu 1 --threads ${task.cpus}
    """
}

process prostt5Search {
    tag "${qset}"
    container params.foldseek_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 16
    memory '8 GB'
    time '2h'

    input:
    tuple val(qset), path(query_db), path(target_db, stageAs: 'target/*')

    output:
    tuple val('prostt5'), val('3di_from_seq'), val(qset), path("prostt5.3di_from_seq.${qset}.hits.tsv.gz")

    script:
    """
    set -euo pipefail
    mkdir -p tmp
    foldseek search ${query_db}/db ${target_db}/db result tmp --threads ${task.cpus} \\
        -s 9.5 -e ${params.evalue} --max-seqs ${params.max_seqs}
    foldseek convertalis ${query_db}/db ${target_db}/db result out.tsv --threads ${task.cpus} \\
        --format-output "query,target,bits,evalue"
    gzip -c out.tsv > prostt5.3di_from_seq.${qset}.hits.tsv.gz
    """
}

// ------------------------------------------------------------------ MMseqs2

process mmseqsDb {
    tag "${qset}"
    container params.mmseqs_image
    storeDir "${params.db_cache}/mmseqs_db"
    cpus 4
    memory '4 GB'
    time '30m'

    input:
    tuple val(qset), path(fasta)

    output:
    tuple val(qset), path("${qset}_mmdb")

    script:
    """
    set -euo pipefail
    mkdir -p ${qset}_mmdb
    mmseqs createdb ${fasta} ${qset}_mmdb/db
    """
}

process mmseqsSearch {
    tag "${variant} ${qset}"
    container params.mmseqs_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 16
    memory '8 GB'
    time '2h'

    input:
    tuple val(variant), val(qset), path(query_db), path(target_db, stageAs: 'target/*')

    output:
    tuple val(variant), val('s7.5'), val(qset), path("${variant}.s7.5.${qset}.hits.tsv.gz")

    script:
    def iter = variant == 'mmseqs2_iterative' ? "--num-iterations ${params.mmseqs_iterations}" : ''
    """
    set -euo pipefail
    mkdir -p tmp
    mmseqs search ${query_db}/db ${target_db}/db result tmp --threads ${task.cpus} \\
        -s 7.5 ${iter} --max-seqs ${params.max_seqs} -e ${params.mmseqs_evalue}
    mmseqs convertalis ${query_db}/db ${target_db}/db result out.tsv --threads ${task.cpus} \\
        --format-output "query,target,bits,evalue"
    gzip -c out.tsv > ${variant}.s7.5.${qset}.hits.tsv.gz
    """
}

// ------------------------------------------------------------------ TEA

process teaConvert {
    tag "${qset}"
    storeDir "${params.db_cache}/tea_fasta"
    container params.tea_image
    cpus 4
    memory '32 GB'
    time '2h'

    input:
    tuple val(qset), path(fasta)

    output:
    tuple val(qset), path("${qset}.tea.fa"), path("${qset}.matcha.out")

    script:
    """
    set -euo pipefail
    export HF_HOME=${params.tea_hf_cache}
    mkdir -p \$HF_HOME
    ${params.tea_env}/bin/tea_convert -f ${fasta} -o ${qset}.tea.fa
    n_in=\$(grep -c '>' ${fasta})
    n_out=\$(grep -c '>' ${qset}.tea.fa)
    test "\$n_in" -eq "\$n_out" || { echo "tea_convert wrote \$n_out of \$n_in sequences" >&2; exit 1; }
    # A failed conversion can write almost one letter throughout: a converted SCOPe40 file
    # dated 2025-12-27 on the laptop is 66% E and 34% N, and searching it scored 0.002 where
    # the paper has 0.80. Real TEA text uses all 20 letters, so stop if one letter is over half.
    grep -v '>' ${qset}.tea.fa | fold -w 1 | sort | uniq -c | sort -rn \\
        | awk '{n[NR] = \$1; t += \$1} END {printf "%d letters, most common %.1f%%\\n", NR, 100 * n[1] / t; exit !(NR >= 15 && n[1] / t < 0.5)}' \\
        || { echo "${qset}.tea.fa does not look like TEA text" >&2; exit 1; }
    # TEA's substitution matrix, from the installed package, so the matrix and the model
    # that wrote the sequences are the same release.
    ${params.tea_env}/bin/python -c "import os, shutil, tea; shutil.copy(os.path.join(os.path.dirname(tea.__file__), 'matcha.out'), '${qset}.matcha.out')"
    """
}

// MMseqs2 on text in another 20-letter alphabet with that alphabet's own matrix: TEA text
// with matcha.out, 3Di text with mat3di.out.
process matrixSearch {
    tag "${variant} ${qset}"
    container params.tea_mmseqs_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 16
    memory '16 GB'
    time '4h'

    input:
    tuple val(variant), val(qset), path(query_fa), path(matrix), path(target_fa, stageAs: 'target/*')

    output:
    tuple val(variant), val('default'), val(qset), path("${variant}.default.${qset}.hits.tsv.gz")

    script:
    def exact = variant.endsWith('_exact') ? '--exact-kmer-matching 1' : ''
    // The paper's gap costs: 18 and 3 for TEA text, 12 and 1 for 3Di text (Methods 6.5).
    def gaps = variant.startsWith('3di') ? '--gap-open 12 --gap-extend 1' : '--gap-open 18 --gap-extend 3'
    """
    set -euo pipefail
    mkdir -p tmp
    mmseqs easy-search ${query_fa} ${target_fa} out.tsv tmp --threads ${task.cpus} \\
        --comp-bias-corr 0 --mask 0 ${gaps} \\
        --sub-mat ${matrix} --seed-sub-mat ${matrix} ${exact} \\
        --max-seqs ${params.max_seqs} -e ${params.evalue} --format-output "query,target,bits,evalue"
    gzip -c out.tsv > ${variant}.default.${qset}.hits.tsv.gz
    """
}

// ------------------------------------------------------------------ HMMER

process hmmerSearch {
    tag "${tool} ${qset}"
    container params.hmmer_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 8
    memory '8 GB'
    time { tool == 'hmmer3_jackhmmer' ? '6h' : '2h' }

    input:
    tuple val(tool), val(setting), val(qset), path(queries), path(targets, stageAs: 'target/*')

    output:
    tuple val(tool), val(setting), val(qset), path("${tool}.${setting}.${qset}.hits.tsv.gz")

    script:
    def prog = tool == 'hmmer3_jackhmmer' ? "jackhmmer -N ${params.jackhmmer_iterations}" : 'phmmer'
    // --tblout: \$1 target, \$3 query, \$5 full-sequence E-value, \$6 full-sequence bit score.
    // jackhmmer's --tblout holds the final round only (as in qfo-pfam-region-benchmark).
    """
    set -euo pipefail
    ${prog} --tblout tbl.txt -o /dev/null --noali -E ${params.evalue} --cpu ${task.cpus} ${queries} ${targets}
    grep -v '^#' tbl.txt | awk 'BEGIN{OFS="\\t"} {print \$3, \$1, \$6, \$5}' > all.tsv
    gzip -c all.tsv > ${tool}.${setting}.${qset}.hits.tsv.gz
    """
}

// ------------------------------------------------------------------ HH-suite

process hhDb {
    tag "${qset}"
    container params.hhsuite_image
    storeDir "${params.db_cache}/hh_db"
    cpus 8
    memory '8 GB'
    time '2h'

    input:
    tuple val(qset), path(fasta), val(is_target)

    output:
    tuple val(qset), path("${qset}_hhdb")

    script:
    """
    set -euo pipefail
    mkdir -p ${qset}_hhdb
    ffindex_from_fasta -s ${qset}_hhdb/seq.ffdata ${qset}_hhdb/seq.ffindex ${fasta}
    ffindex_apply ${qset}_hhdb/seq.ffdata ${qset}_hhdb/seq.ffindex \\
        -d ${qset}_hhdb/db_a3m.ffdata -i ${qset}_hhdb/db_a3m.ffindex \\
        -- awk '/^>/{print} !/^>/{print toupper(\$0)}'
    if [ "${is_target}" = "true" ]; then
        ffindex_apply ${qset}_hhdb/db_a3m.ffdata ${qset}_hhdb/db_a3m.ffindex \\
            -d ${qset}_hhdb/db_hhm.ffdata -i ${qset}_hhdb/db_hhm.ffindex -- hhmake -i stdin -o stdout -v 0
        cstranslate -f -x 0.3 -c 4 -I a3m -i ${qset}_hhdb/db_a3m -o ${qset}_hhdb/db_cs219
    fi
    # ffindex_apply exits 0 even when every child failed, so check the files.
    for f in ${qset}_hhdb/db_a3m.ffdata \$( [ "${is_target}" = "true" ] && echo ${qset}_hhdb/db_hhm.ffdata ${qset}_hhdb/db_cs219.ffdata ); do
        [ -s "\$f" ] || { echo "\$f empty: hhmake or cstranslate failed on every entry" >&2; exit 1; }
    done
    """
}

process hhSearch {
    tag "${qset}"
    container params.hhsuite_image
    publishDir "${params.outdir}/hits", mode: 'copy'
    cpus 16
    memory '48 GB'
    time '12h'

    input:
    tuple val(qset), path(query_db), path(target_db, stageAs: 'target/*')

    output:
    tuple val('hhblits'), val('single_seq'), val(qset), path("hhblits.single_seq.${qset}.hits.tsv.gz")

    script:
    // -blasttab: 1 query, 2 target, 11 E-value, 12 score. The last ten fields are fixed, so
    // read them from the end (a target name with spaces shifts the front ones).
    """
    set -euo pipefail
    ffindex_apply ${query_db}/db_a3m.ffdata ${query_db}/db_a3m.ffindex -d res.ffdata -i res.ffindex \\
        -- hhsearch -i stdin -d ${target_db}/db -blasttab /dev/stdout -cpu ${task.cpus} -v 0 \\
           -E ${params.evalue} -Z ${params.max_seqs} -B ${params.max_seqs}
    ffindex_apply res.ffdata res.ffindex -- cat \\
        | awk 'NF >= 12 {print \$1 "\\t" \$2 "\\t" \$NF "\\t" \$(NF-1)}' > hits.tsv
    [ -s hits.tsv ] || { echo "hhsearch wrote no hits at all: check one entry by hand" >&2; exit 1; }
    gzip -c hits.tsv > hhblits.single_seq.${qset}.hits.tsv.gz
    """
}

// ------------------------------------------------------------------ scoring

process scoreHits {
    tag "${tool} ${setting} ${qset}"
    publishDir "${params.outdir}/scored", mode: 'copy'
    cpus 2
    memory '16 GB'
    time '1h'
    beforeScript "ml ${params.python_module}"

    input:
    tuple val(tool), val(setting), val(qset), path(hits), path(domains)

    output:
    path "${tool}.${setting}.${qset}.per_query.parquet"
    path "${tool}.${setting}.${qset}.hits_to_first_fp.parquet"

    script:
    def name = qset == 'real' ? tool : "${tool}_shuffled"
    """
    ${params.python} ${projectDir}/bin/score_hitlist.py --domains ${domains} --hits ${hits} \\
        --columns query,target,bits,evalue --score bits --higher-first \\
        --tool ${name} --setting ${setting} --out-prefix ${tool}.${setting}.${qset}
    """
}

// The same scoring for the reversed queries, named "<tool>_reversed". It is its own process
// so that scoreHits above stays as it was, word for word: Nextflow's resume cache depends on
// the text of a script block, and an edit there would score every finished search again.
process scoreReversedHits {
    tag "${tool} ${setting} ${qset}"
    publishDir "${params.outdir}/scored", mode: 'copy'
    cpus 2
    memory '16 GB'
    time '1h'
    beforeScript "ml ${params.python_module}"

    input:
    tuple val(tool), val(setting), val(qset), path(hits), path(domains)

    output:
    path "${tool}.${setting}.${qset}.per_query.parquet"
    path "${tool}.${setting}.${qset}.hits_to_first_fp.parquet"

    script:
    """
    ${params.python} ${projectDir}/bin/score_hitlist.py --domains ${domains} --hits ${hits} \\
        --columns query,target,bits,evalue --score bits --higher-first \\
        --tool ${tool}_reversed --setting ${setting} --out-prefix ${tool}.${setting}.${qset}
    """
}

workflow {

    def TOOLS = params.tools.tokenize(',') as Set
    prep = prepareScope(file(params.fasta, checkIfExists: true))
    real = prep.fasta.map { f -> tuple('real', f) }
    qsets = real
    if (params.shuffle) {
        shuf = shuffleQueries(prep.fasta, file(params.shuffle_script, checkIfExists: true))
        qsets = real.mix(shuf.map { f -> tuple("shuffled_k${params.shuffle_k}_seed${params.shuffle_seed}", f) })
    }
    // Every step below takes its targets from the set named 'real' only, so the reversed set,
    // like the shuffled one, is searched as queries and never built into a target database.
    if (params.reverse) {
        rev = reverseQueries(prep.fasta, file(params.reverse_script, checkIfExists: true))
        qsets = qsets.mix(rev.map { f -> tuple('reversed', f) })
    }
    target_fa = prep.fasta.first()
    hits = channel.empty()
    matrix_in = channel.empty()

    def threeDi = ['3di_sensitive', '3di_exact'].findAll { t -> t in TOOLS }
    if ('foldseek' in TOOLS || 'foldseek_tm' in TOOLS || threeDi) {
        fsdb = foldseekStructureDb(file(params.pdbstyle, checkIfExists: true))
        if ('foldseek' in TOOLS) hits = hits.mix(foldseekSearch(fsdb))
        if ('foldseek_tm' in TOOLS) hits = hits.mix(foldseekTmSearch(fsdb))
        if (threeDi) {
            d3 = threeDiFasta(fsdb)
            matrix_in = matrix_in.mix(channel.fromList(threeDi).combine(d3).combine(d3.map { _q, f, _m -> f }))
        }
    }
    if ('prostt5' in TOOLS) {
        w = params.prostt5_weights ? channel.value(file(params.prostt5_weights)) : prostt5Weights().first()
        pdb = prostt5Db(qsets.combine(w))
        tdb = pdb.filter { q, d -> q == 'real' }.map { q, d -> d }.first()
        hits = hits.mix(prostt5Search(pdb.combine(tdb)))
    }
    if ('mmseqs2_seqseq' in TOOLS || 'mmseqs2_iterative' in TOOLS) {
        mdb = mmseqsDb(qsets)
        mtdb = mdb.filter { q, d -> q == 'real' }.map { q, d -> d }.first()
        variants = channel.fromList(['mmseqs2_seqseq', 'mmseqs2_iterative'].findAll { t -> t in TOOLS })
        hits = hits.mix(mmseqsSearch(variants.combine(mdb).combine(mtdb)))
    }
    def teaVariants = ['tea_sensitive', 'tea_exact'].findAll { t -> t in TOOLS }
    if (teaVariants) {
        tfa = teaConvert(qsets)
        ttarget = tfa.filter { q, _f, _m -> q == 'real' }.map { _q, f, _m -> f }.first()
        matrix_in = matrix_in.mix(channel.fromList(teaVariants).combine(tfa).combine(ttarget))
    }
    hits = hits.mix(matrixSearch(matrix_in))
    hm = ['hmmer3_phmmer', 'hmmer3_jackhmmer'].findAll { t -> t in TOOLS }
    if (hm) {
        hs = channel.fromList(hm).map { t -> tuple(t, t == 'hmmer3_jackhmmer' ? "n${params.jackhmmer_iterations}" : 'default') }
        hits = hits.mix(hmmerSearch(hs.combine(qsets).combine(target_fa)))
    }
    if ('hhblits' in TOOLS) {
        hq = hhDb(qsets.map { q, f -> tuple(q, f, q == 'real') })
        htdb = hq.filter { q, d -> q == 'real' }.map { q, d -> d }.first()
        hits = hits.mix(hhSearch(hq.combine(htdb)))
    }
    to_score = hits.combine(prep.domains.first()).branch { _tool, _setting, q, _hits, _domains ->
        reversed: q == 'reversed'
        other: true
    }
    scoreHits(to_score.other)
    scoreReversedHits(to_score.reversed)
}
