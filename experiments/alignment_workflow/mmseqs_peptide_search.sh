#!/usr/bin/env bash
#
# Search short peptides against a reference protein FASTA using MMseqs2.
#
# Usage:
#   ./mmseqs_peptide_search.sh <queries.fasta> <reference.fasta> <output.tsv> [options]
#
# Arguments:
#   queries.fasta     Query peptide FASTA (headers are preserved as query names).
#   reference.fasta   Reference protein FASTA (targets).
#   output.tsv        Output TSV with alignment results.
#
# Options:
#   --target-db DIR   Directory for the reusable target DB (default: ./mmseqs_targetdb).
#                     Created once, reused on subsequent runs. Delete to force rebuild.
#   --top-n N         Number of top hits per query (default: 1). Ranked by bit score.
#
# Output columns:
#   query, target, pident, alnlen, mismatch, gapopen,
#   qstart, qend, qlen, tstart, tend, tlen,
#   evalue, bits, qcov, tcov, qaln, taln, theader
#
# WARNING — E-value interpretation for short peptides:
#   E-values are unreliable for peptides <20 AA. The search space is small relative to
#   database size, producing inflated E-values even for perfect matches. Use pident, qcov,
#   and bits for ranking. We set -e 10 to avoid discarding real hits prematurely.
#
# Coverage behavior:
#   Requires >=80% query coverage (-c 0.8 --cov-mode 2). Peptides where NO target protein
#   meets this threshold are absent from the output. The script reports these on stderr.
#
# MMseqs2 parameter rationale for short peptides (8-20 AA):
#   https://github.com/soedinglab/MMseqs2/wiki#search
#
#   -s 7.5                Max sensitivity; short seqs produce fewer k-mer seeds.
#   -k 5                  Shorter k-mers needed to seed alignments from 8-mers.
#   --min-ungapped-score 1  Default (15) filters out valid short-peptide prefilter hits.
#   --mask 0              Disable low-complexity masking; masks too much of short peptides.
#   --comp-bias-corr 0    Composition bias correction unreliable on <20 AA.
#   -e 10                 Relaxed E-value cutoff (see warning above).
#   -c 0.8 --cov-mode 2   >=80% of the query peptide must be aligned.
#   -a 1                  Store backtrace for aligned sequence output.
set -euo pipefail

CLEANUP_FILES=()
cleanup() { rm -rf "${CLEANUP_FILES[@]}"; }
trap cleanup EXIT

make_tempdir() {
    local d; d=$(mktemp -d); CLEANUP_FILES+=("$d"); echo "$d"
}

make_tempfile() {
    local f; f=$(mktemp --suffix="${1:-.tmp}"); CLEANUP_FILES+=("$f"); echo "$f"
}

create_target_db() {
    local fasta="$1" db_dir="$2"
    if [[ -f "${db_dir}/targetdb" ]]; then
        echo "Reusing existing target DB: ${db_dir}" >&2
        return
    fi
    mkdir -p "$db_dir"
    mmseqs createdb "$fasta" "${db_dir}/targetdb"
}

run_search() {
    local query_fasta="$1" target_db="$2" output_tsv="$3" top_n="$4"
    local work_dir tmp_dir query_db result_db raw_tsv
    work_dir=$(make_tempdir)
    tmp_dir=$(make_tempdir)
    query_db="${work_dir}/querydb"
    result_db="${work_dir}/resultdb"
    raw_tsv=$(make_tempfile .tsv)

    mmseqs createdb "$query_fasta" "$query_db"

    mmseqs search "$query_db" "$target_db" "$result_db" "$tmp_dir" \
        -s 7.5 \
        -k 5 \
        --min-ungapped-score 1 \
        --mask 0 \
        --comp-bias-corr 0 \
        -e 10 \
        -c 0.8 \
        --cov-mode 2 \
        -a 1

    mmseqs convertalis "$query_db" "$target_db" "$result_db" "$raw_tsv" \
        --format-mode 4 \
        --format-output "query,target,pident,alnlen,mismatch,gapopen,qstart,qend,qlen,tstart,tend,tlen,evalue,bits,qcov,tcov,qaln,taln,theader"

    filter_top_n "$raw_tsv" "$output_tsv" "$top_n"
}

filter_top_n() {
    local input="$1" output="$2" n="$3"
    head -1 "$input" > "$output"
    tail -n+2 "$input" | sort -t$'\t' -k1,1 -k14,14rn | \
        awk -F'\t' -v n="$n" '{if(q[$1]<n){print; q[$1]++}}' >> "$output"
}

report_missing() {
    local peptide_fasta="$1" output_tsv="$2"
    local n_query n_matched n_missing
    n_query=$(grep -c '^>' "$peptide_fasta")
    n_matched=$(tail -n+2 "$output_tsv" | cut -f1 | sort -u | wc -l)
    n_missing=$((n_query - n_matched))

    echo "Queries: ${n_query}, Matched: ${n_matched}, No hit: ${n_missing}" >&2
    if [[ "$n_missing" -gt 0 ]]; then
        echo "Unmatched peptides:" >&2
        comm -23 \
            <(grep '^>' "$peptide_fasta" | sed 's/^>//' | sort) \
            <(tail -n+2 "$output_tsv" | cut -f1 | sort -u) >&2
    fi
}

main() {
    if [[ $# -lt 3 ]]; then
        sed -n '3,7p' "$0" >&2
        exit 1
    fi

    local query_fasta="$1" reference="$2" output="$3"
    shift 3
    local target_db_dir="./mmseqs_targetdb" top_n=1
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --target-db) target_db_dir="$2"; shift 2 ;;
            --top-n)     top_n="$2"; shift 2 ;;
            *)           echo "Unknown option: $1" >&2; exit 1 ;;
        esac
    done

    create_target_db "$reference" "$target_db_dir"
    run_search "$query_fasta" "${target_db_dir}/targetdb" "$output" "$top_n"
    report_missing "$query_fasta" "$output"
}

main "$@"
