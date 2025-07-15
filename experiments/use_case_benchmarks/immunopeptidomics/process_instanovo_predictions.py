"""Processes and summarizes InstaNovo immunopeptidomics predictions.

This script performs the following steps:
- Finds InstaNovo prediction files (`.csv`) that have a corresponding AlphaNovo prediction.
- Loads predictions and filters them by a confidence threshold of > 0.5.
- Decodes the sequences to remove any modifications, yielding plain peptide sequences.
- Aggregates the de-modified peptides from all processed files.
- Outputs two summary files:
    - A CSV file with the frequency counts of each unique de-modified peptide.
    - A text file listing each unique de-modified peptide.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm

from alphanovo.constants import TOKENS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.evals.eval_instanovo_predictions import _load_instanovo_predictions_helper
from alphanovo.utils.evals.external_model_helpers import tokenize_sequences

alphabet = Alphabet(TOKENS)


def main() -> None:
    instanovo_df = pd.DataFrame()
    prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/instanovo/")
    alphanovo_prediction_dir = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo/")
    if len(sys.argv) > 1:
        prediction_dir = Path(sys.argv[1])

    all_instanovo_files = list(prediction_dir.glob("*.csv"))
    files_to_process = []
    logger.info("Checking for corresponding AlphaNovo files...")
    for file in all_instanovo_files:
        if any(alphanovo_prediction_dir.glob(f"{file.stem}*_predictions.csv")):
            files_to_process.append(file)
        else:
            logger.warning(f"No corresponding AlphaNovo file found for {file.name}, skipping.")
    logger.info(f"Found {len(files_to_process)} files with corresponding AlphaNovo predictions.")

    dfs = []
    for file in tqdm(files_to_process, desc="Reading InstaNovo files"):
        df = pd.read_csv(file)
        result = _load_instanovo_predictions_helper(str(file), "transformer_predictions")
        if result is None:
            continue
        sequences, mods, mod_sites, conf_tensor = result
        if conf_tensor is not None:
            conf_array = np.exp(conf_tensor.numpy())
            sequences = [seq for seq, conf in zip(sequences, conf_array, strict=False) if conf > 0.5]
            mods = [mod for mod, conf in zip(mods, conf_array, strict=False) if conf > 0.5]
            mod_sites = [site for site, conf in zip(mod_sites, conf_array, strict=False) if conf > 0.5]
        else:
            logger.warning(f"No confidence tensor found for {file}")
        tokens = tokenize_sequences(sequences, mods, mod_sites)
        df["peptide_prediction_detokenized_demodified"] = [
            alphabet.decode(t, remove_special_tokens=True, remove_modifications=True) for t in tokens
        ]
        df["file_name"] = file.stem
        dfs.append(df)
    instanovo_df = pd.concat(dfs, ignore_index=True)
    if instanovo_df.empty:
        print("No valid prediction data found; nothing to process.")
        return
    instanovo_df.to_csv("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/instanovo_df.csv", index=False)


if __name__ == "__main__":
    main()
