#!/usr/bin/env python3
"""
Analyze sequence overlap between sequence.fasta and reference fasta files.

Computes:
- Exact sequence matches
- Substring containment (reference in query or query in reference)
- Shared k-mer statistics

Uses parallel processing with joblib and rich progress bars.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from joblib import Parallel, delayed
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

console = Console()


@dataclass
class SubstringMatch:
    """Details of a substring match."""

    query_header: str
    query_seq: str
    ref_gene: str
    ref_seq: str
    match_length: int
    match_type: str  # "ref_in_query" or "query_in_ref"


@dataclass
class ReferenceData:
    """Container for reference file analysis data."""

    name: str
    sequences: dict[str, str] = field(default_factory=dict)
    kmers: set[str] = field(default_factory=set)
    total_seqs: int = 0
    exact_matches: int = 0
    substring_matches: int = 0
    kmer_overlaps: int = 0
    matched_refs: set[str] = field(default_factory=set)
    shared_kmers: int = 0
    top_substring_matches: list[SubstringMatch] = field(default_factory=list)


def parse_fasta(filepath: str) -> Iterator[tuple[str, str]]:
    """Yield (header, sequence) tuples from a FASTA file."""
    header = None
    sequence_lines = []

    with open(filepath) as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence_lines).upper().replace(".", "")
                header = stripped[1:]
                sequence_lines = []
            else:
                sequence_lines.append(stripped)

        if header is not None:
            yield header, "".join(sequence_lines).upper().replace(".", "")


def parse_fasta_to_list(filepath: str) -> list[tuple[str, str]]:
    """Parse entire fasta file into a list."""
    return list(parse_fasta(filepath))


def extract_kmers(sequence: str, k: int) -> set[str]:
    """Extract all k-mers from a sequence."""
    return {sequence[i : i + k] for i in range(len(sequence) - k + 1)}


def load_reference(ref_path: str, kmer_size: int) -> ReferenceData:
    """Load a single reference file and build k-mer index."""
    ref_name = Path(ref_path).stem
    ref_data = ReferenceData(name=ref_name)

    for header, seq in parse_fasta(ref_path):
        parts = header.split("|")
        gene_name = parts[1] if len(parts) > 1 else header
        ref_data.sequences[gene_name] = seq
        ref_data.kmers.update(extract_kmers(seq, kmer_size))

    ref_data.total_seqs = len(ref_data.sequences)
    return ref_data


def analyze_sequence_batch(  # noqa: C901
    batch: list[tuple[str, str]],
    ref_sequences_list: list[tuple[str, dict[str, str]]],
    ref_kmers_list: list[tuple[str, set[str]]],
    kmer_size: int,
    top_n: int = 10,
) -> dict:
    """Analyze a batch of sequences against all references."""
    batch_results = {
        name: {"exact": 0, "substring": 0, "kmer_overlap": 0, "matched_refs": set(), "top_substrings": []}
        for name, _ in ref_sequences_list
    }
    batch_kmers = set()
    sequences_with_matches = 0

    for header, seq in batch:
        query_kmers = extract_kmers(seq, kmer_size)
        batch_kmers.update(query_kmers)
        has_match = False

        for ref_name, ref_sequences in ref_sequences_list:
            for gene_name, ref_seq in ref_sequences.items():
                if seq == ref_seq:
                    batch_results[ref_name]["exact"] += 1
                    batch_results[ref_name]["matched_refs"].add(gene_name)
                    has_match = True
                elif ref_seq in seq:
                    batch_results[ref_name]["substring"] += 1
                    batch_results[ref_name]["matched_refs"].add(gene_name)
                    has_match = True
                    # Track this match
                    match_info = (len(ref_seq), header, seq, gene_name, ref_seq, "ref_in_query")
                    batch_results[ref_name]["top_substrings"].append(match_info)
                elif seq in ref_seq:
                    batch_results[ref_name]["substring"] += 1
                    batch_results[ref_name]["matched_refs"].add(gene_name)
                    has_match = True
                    # Track this match
                    match_info = (len(seq), header, seq, gene_name, ref_seq, "query_in_ref")
                    batch_results[ref_name]["top_substrings"].append(match_info)

        for ref_name, ref_kmers in ref_kmers_list:
            if query_kmers & ref_kmers:
                batch_results[ref_name]["kmer_overlap"] += 1
                has_match = True

        if has_match:
            sequences_with_matches += 1

    # Keep only top N substring matches per reference
    for ref_result in batch_results.values():
        ref_result["top_substrings"] = sorted(ref_result["top_substrings"], key=lambda x: x[0], reverse=True)[:top_n]

    return {"results": batch_results, "kmers": batch_kmers, "matched_count": sequences_with_matches}


def analyze_overlap(
    main_fasta: str, reference_fastas: list[str], kmer_size: int = 15, n_jobs: int = -1, batch_size: int = 1000
) -> tuple[dict, int, int, set[str]]:
    """Analyze sequence overlap between main file and reference files."""

    # Load reference sequences in parallel
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("[cyan]Loading reference files...", total=len(reference_fastas))

        ref_data_list = []
        for ref_path in reference_fastas:
            ref_data = load_reference(ref_path, kmer_size)
            ref_data_list.append(ref_data)
            progress.advance(task)

    # Display reference stats
    ref_table = Table(title="Reference Files Loaded")
    ref_table.add_column("File", style="cyan")
    ref_table.add_column("Sequences", justify="right")
    ref_table.add_column("K-mers", justify="right")

    for ref_data in ref_data_list:
        ref_table.add_row(ref_data.name, str(ref_data.total_seqs), f"{len(ref_data.kmers):,}")

    console.print(ref_table)

    # Prepare reference data for parallel processing (as serializable structures)
    ref_sequences_list = [(r.name, r.sequences) for r in ref_data_list]
    ref_kmers_list = [(r.name, r.kmers) for r in ref_data_list]

    # Load main sequences
    console.print(f"\n[yellow]Loading sequences from {Path(main_fasta).name}...[/yellow]")
    all_sequences = parse_fasta_to_list(main_fasta)
    total_sequences = len(all_sequences)
    console.print(f"[green]Loaded {total_sequences:,} sequences[/green]")

    # Create batches
    batches = [all_sequences[i : i + batch_size] for i in range(0, total_sequences, batch_size)]

    # Process batches in parallel
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task(f"[cyan]Analyzing sequences ({n_jobs} workers)...", total=len(batches))

        batch_results = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(analyze_sequence_batch)(batch, ref_sequences_list, ref_kmers_list, kmer_size) for batch in batches
        )

        # Aggregate results
        all_query_kmers = set()
        sequences_with_matches = 0
        aggregated = {
            r.name: {"exact": 0, "substring": 0, "kmer_overlap": 0, "matched_refs": set(), "top_substrings": []}
            for r in ref_data_list
        }

        for result in batch_results:
            all_query_kmers.update(result["kmers"])
            sequences_with_matches += result["matched_count"]

            for ref_name, counts in result["results"].items():
                aggregated[ref_name]["exact"] += counts["exact"]
                aggregated[ref_name]["substring"] += counts["substring"]
                aggregated[ref_name]["kmer_overlap"] += counts["kmer_overlap"]
                aggregated[ref_name]["matched_refs"].update(counts["matched_refs"])
                # Merge top substring matches
                aggregated[ref_name]["top_substrings"].extend(counts["top_substrings"])
                aggregated[ref_name]["top_substrings"] = sorted(
                    aggregated[ref_name]["top_substrings"], key=lambda x: x[0], reverse=True
                )[:10]

            progress.advance(task)

    # Build final results
    results = {}
    for ref_data in ref_data_list:
        agg = aggregated[ref_data.name]
        # Convert top_substrings tuples to SubstringMatch objects
        top_matches = [
            SubstringMatch(
                query_header=t[1], query_seq=t[2], ref_gene=t[3], ref_seq=t[4], match_length=t[0], match_type=t[5]
            )
            for t in agg["top_substrings"]
        ]
        results[ref_data.name] = {
            "sequences": ref_data.sequences,
            "kmers": ref_data.kmers,
            "total_seqs": ref_data.total_seqs,
            "exact_matches": agg["exact"],
            "substring_matches": agg["substring"],
            "kmer_overlaps": agg["kmer_overlap"],
            "matched_refs": agg["matched_refs"],
            "shared_kmers": len(all_query_kmers & ref_data.kmers),
            "top_substring_matches": top_matches,
        }

    return results, total_sequences, sequences_with_matches, all_query_kmers


def print_report(results: dict, total_seqs: int, matched_seqs: int, query_kmers: set) -> None:
    """Print overlap analysis report using rich."""

    # Main stats panel
    stats_text = (
        f"[bold]Total sequences:[/bold] {total_seqs:,}\n"
        f"[bold]Sequences with matches:[/bold] {matched_seqs:,} ({100 * matched_seqs / total_seqs:.1f}%)\n"
        f"[bold]Unique k-mers:[/bold] {len(query_kmers):,}"
    )
    console.print(Panel(stats_text, title="Main File Statistics", border_style="green"))

    # Sort by number of k-mer overlaps
    sorted_refs = sorted(results.items(), key=lambda x: x[1]["kmer_overlaps"], reverse=True)

    # Detailed results
    for ref_name, data in sorted_refs:
        coverage = f"{100 * data['shared_kmers'] / len(data['kmers']):.1f}%" if data["kmers"] else "N/A"
        detail_text = (
            f"[bold]Reference sequences:[/bold] {data['total_seqs']}\n"
            f"[bold]Exact matches:[/bold] {data['exact_matches']}\n"
            f"[bold]Substring matches:[/bold] {data['substring_matches']}\n"
            f"[bold]K-mer overlaps:[/bold] {data['kmer_overlaps']}\n"
            f"[bold]Shared k-mers:[/bold] {data['shared_kmers']:,} / {len(data['kmers']):,}\n"
            f"[bold]K-mer coverage:[/bold] {coverage}"
        )
        if data["matched_refs"] and len(data["matched_refs"]) <= 10:
            detail_text += f"\n[bold]Matched genes:[/bold] {', '.join(sorted(data['matched_refs']))}"
        elif data["matched_refs"]:
            detail_text += f"\n[bold]Matched genes:[/bold] {len(data['matched_refs'])} genes"

        console.print(Panel(detail_text, title=f"[cyan]{ref_name}[/cyan]", border_style="blue"))

    # Print top substring matches across all references
    all_top_matches = [
        (ref_name, match) for ref_name, data in results.items() for match in data.get("top_substring_matches", [])
    ]

    all_top_matches.sort(key=lambda x: x[1].match_length, reverse=True)

    if all_top_matches:
        console.print("\n")
        match_table = Table(title="Top 20 Longest Substring Matches")
        match_table.add_column("Ref", style="cyan")
        match_table.add_column("Gene", style="green")
        match_table.add_column("Length", justify="right")
        match_table.add_column("Type")
        match_table.add_column("Query Header")
        match_table.add_column("Query Seq")

        for ref_name, match in all_top_matches[:20]:
            match_table.add_row(
                ref_name,
                match.ref_gene,
                str(match.match_length),
                match.match_type,
                match.query_header[:40] + "..." if len(match.query_header) > 40 else match.query_header,
                match.query_seq[:30] + "..." if len(match.query_seq) > 30 else match.query_seq,
            )

        console.print(match_table)

    # Summary table
    summary_table = Table(title="Summary")
    summary_table.add_column("Reference", style="cyan")
    summary_table.add_column("Ref Seqs", justify="right")
    summary_table.add_column("Exact", justify="right")
    summary_table.add_column("Substring", justify="right")
    summary_table.add_column("K-mer", justify="right")
    summary_table.add_column("Coverage", justify="right")

    for ref_name, data in sorted_refs:
        coverage = f"{100 * data['shared_kmers'] / len(data['kmers']):.1f}%" if data["kmers"] else "N/A"
        summary_table.add_row(
            ref_name,
            str(data["total_seqs"]),
            str(data["exact_matches"]),
            str(data["substring_matches"]),
            str(data["kmer_overlaps"]),
            coverage,
        )

    console.print(summary_table)


def main() -> None:
    # Define paths
    data_dir = Path(__file__).parent / "data"
    main_fasta = data_dir / "sequence.fasta"

    # Find all reference fasta files (exclude the main sequence file)
    reference_fastas = [str(f) for f in data_dir.glob("*.fasta") if f.name != "sequence.fasta"]

    if not main_fasta.exists():
        console.print(f"[red]Error: Main fasta file not found: {main_fasta}[/red]")
        return

    if not reference_fastas:
        console.print("[red]Error: No reference fasta files found[/red]")
        return

    console.print(
        Panel(
            f"[bold]Main file:[/bold] {main_fasta.name}\n[bold]Reference files:[/bold] {len(reference_fastas)}",
            title="Sequence Overlap Analysis",
            border_style="green",
        )
    )

    # Run analysis
    results, total_seqs, matched_seqs, query_kmers = analyze_overlap(
        str(main_fasta), sorted(reference_fastas), kmer_size=15, n_jobs=-1, batch_size=1000
    )

    # Print report
    print_report(results, total_seqs, matched_seqs, query_kmers)


if __name__ == "__main__":
    main()
