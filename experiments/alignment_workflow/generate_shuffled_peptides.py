"""Generate shuffled decoy peptides for null distribution estimation.

Takes a peptide list, shuffles each sequence N times (preserving amino acid
composition and length), and writes the result as a new peptide list.
"""

import argparse
import random
from pathlib import Path


def shuffle_peptide(seq: str, rng: random.Random) -> str:
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("peptides", type=Path, help="Input peptide list (one per line)")
    parser.add_argument("output", type=Path, help="Output shuffled peptide list")
    parser.add_argument("--n-shuffles", type=int, default=10, help="Shuffles per peptide (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    peptides = args.peptides.read_text().strip().splitlines()

    with open(args.output, "w") as f:
        for seq in peptides:
            for _ in range(args.n_shuffles):
                f.write(shuffle_peptide(seq.strip(), rng) + "\n")

    print(f"Wrote {len(peptides) * args.n_shuffles} shuffled peptides to {args.output}")


if __name__ == "__main__":
    main()
