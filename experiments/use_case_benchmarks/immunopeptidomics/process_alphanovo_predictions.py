"""Processes and summarizes AlphaNovo immunopeptidomics predictions.

This script performs the following steps:
- Finds AlphaNovo prediction files (`_predictions.csv`) that have a corresponding InstaNovo prediction.
- Loads predictions and filters them by a confidence score of > 0.5.
- Decodes the sequences from token indices into de-modified, plain peptide sequences.
- Aggregates the de-modified peptides from all processed files.
- Outputs two summary files:
    - A CSV file with the frequency counts of each unique de-modified peptide.
    - A text file listing each unique de-modified peptide.
"""

import ast
from pathlib import Path

import pandas as pd
import torch
from loguru import logger
from tqdm import tqdm

from alphanovo.constants import TOKENS
from alphanovo.tokenizers import Alphabet

alphabet = Alphabet(TOKENS)


def _decode_to_sequence(prediction: str) -> str:
    if isinstance(prediction, (list, tuple)):
        indices_list = prediction
    else:
        try:
            indices_list = ast.literal_eval(prediction)
        except (ValueError, SyntaxError):
            return ""
        if not isinstance(indices_list, (list, tuple)):
            return ""
    indices = torch.tensor(indices_list, dtype=torch.long)
    indices_processed = alphabet._remove_special_tokens(indices)
    if not isinstance(indices_processed, torch.Tensor):
        logger.warning("Skipping decoding for a token, _remove_special_tokens returned a list")
        return ""
    indices = indices_processed
    indices = alphabet._remove_modified_residues(indices)
    indices = alphabet._decode_to_mass_equivalent(indices)
    return "".join(alphabet.idx_to_tok[int(i.item())] for i in indices)


def main() -> None:
    alphanovo_df = pd.DataFrame()
    prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/")
    instanovo_prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/instanovo/")

    all_alphanovo_files = list(prediction_dir.glob("*_predictions.csv"))
    instanovo_stems = {p.stem for p in instanovo_prediction_dir.glob("*.csv")}

    files_to_process = []
    logger.info("Checking for corresponding InstaNovo files...")
    for file in all_alphanovo_files:
        found = False
        for stem in instanovo_stems:
            if file.name.startswith(stem):
                files_to_process.append(file)
                found = True
                break
        if not found:
            logger.warning(f"No corresponding InstaNovo file found for {file.name}, skipping.")

    logger.info(f"Found {len(files_to_process)} files with corresponding InstaNovo predictions.")

    dfs = []
    for file in tqdm(files_to_process, desc="Reading Alphanovo files"):
        df = pd.read_csv(file)
        if "peptide_prediction" in df.columns:
            df["peptide_prediction_detokenized_demodified"] = df["peptide_prediction"].apply(_decode_to_sequence)
            df = df[df["score"] > 0.5]
            dfs.append(df)
    alphanovo_df = pd.concat(dfs, ignore_index=True)
    if alphanovo_df.empty:
        print("No valid prediction data found; nothing to process.")
        return
    value_counts = alphanovo_df.peptide_prediction_detokenized_demodified.value_counts()
    unique_peptides = alphanovo_df.peptide_prediction_detokenized_demodified.dropna().unique().tolist()
    output_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/")
    value_counts.to_csv(output_dir / "alphanovo_peptide_demodified_value_counts.csv")
    with open(output_dir / "alphanovo_peptide_demodified_unique.txt", "w") as f:
        f.writelines(peptide + "\n" for peptide in unique_peptides)


if __name__ == "__main__":
    main()
