from pathlib import Path

import pandas as pd
from tqdm import tqdm


def main() -> None:
    alphanovo_df = pd.DataFrame()
    files = list(Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/").glob("*.csv"))
    for file in tqdm(files, desc="Reading alphanovo files"):
        df = pd.read_csv(file)
        alphanovo_df = pd.concat([alphanovo_df, df])
    value_counts = alphanovo_df.peptide_prediction_detokenized.value_counts()
    unique_peptides = alphanovo_df.peptide_prediction_detokenized.dropna().unique().tolist()

    value_counts.to_csv("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo_peptide_value_counts.csv")
    with open("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo_peptide_unique.txt", "w") as f:
        f.writelines(peptide + "\n" for peptide in unique_peptides)


if __name__ == "__main__":
    main()
