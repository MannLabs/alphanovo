#!/usr/bin/env python3
"""Concatenate all FASTA files into a single file."""

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_FILE = "ncbi_imgt_sequences.fasta"
NCBI_FILE = "sequence.fasta"


def main() -> None:
    output_path = DATA_DIR / OUTPUT_FILE

    # Find all fasta files (exclude the output file)
    fasta_files = sorted(f for f in DATA_DIR.glob("*.fasta") if f.name != OUTPUT_FILE)

    total_seqs = 0
    with open(output_path, "w") as out:
        for fasta_path in fasta_files:
            is_imgt = fasta_path.name != NCBI_FILE
            with open(fasta_path) as f:
                for line in f:
                    out_line = line
                    if line.startswith(">"):
                        total_seqs += 1
                        # Ensure IMGT sequences have names starting with IMGT
                        if is_imgt:
                            seq_name = line[1:].strip()
                            if not seq_name.startswith("IMGT"):
                                out_line = f">IMGT|{seq_name}\n"
                    out.write(out_line)

    print(f"Combined {len(fasta_files)} files into {OUTPUT_FILE}")
    print(f"Total sequences: {total_seqs}")


if __name__ == "__main__":
    main()
