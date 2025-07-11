#!/usr/bin/env python3
"""
Minimal working example for inference.

"""

import ast
import re
from pathlib import Path

import hydra
import torch
import tqdm
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.model.runner import ModelRunner

# TODO: we probably need to have this mapping somewhere in the alphabet class
token_mapping = {
    "<pad>": "",
    "<unk>": "",
    "<cls>": "",
    "<sep>": "",
    "<eos>": "",
    "<mask>": "",
    "A": "A",
    "C": "C",
    "D": "D",
    "E": "E",
    "F": "F",
    "G": "G",
    "H": "H",
    "I": "I",
    "K": "K",
    "L": "L",
    "M": "M",
    "N": "N",
    "O": "O",
    "P": "P",
    "Q": "Q",
    "R": "R",
    "S": "S",
    "T": "T",
    "U": "U",
    "V": "V",
    "W": "W",
    "Y": "Y",
    "[Acetyl@Protein_N-term]": "",
    "[Acetyl@Any_N-term]": "",
    "[Acetyl@K]": "K",
    "[Amidated@Any_C-term]": "",
    "[Carbamidomethyl@C]": "C",
    "[Deamidated@Q]": "Q",
    "[Deamidated@N]": "N",
    "[Phospho@T]": "T",
    "[Phospho@S]": "S",
    "[Glu->pyro-Glu@E^Any_N-term]": "E",
    "[Gln->pyro-Glu@Q^Any_N-term]": "Q",
    "[Oxidation@M]": "M",
    "[GG@K]": "K",
    "[GG@Protein_N-term]": "",
}


def replace_mods(peptide_string: str) -> str:
    """Replace modifications with their unmodified counterpart."""

    def repl(matchobj: re.Match) -> str:
        return token_mapping.get(matchobj.group(0), "")

    return re.sub(r"\[.*?\]", repl, peptide_string)


@hydra.main(version_base="1.3", config_path=str(here() / "config"), config_name="config")
def main(config: DictConfig) -> None:
    """
    Main function to run inference.
    """
    logger.info(f"Config: {OmegaConf.to_yaml(config)}")

    if config.inference.model.checkpoint is None:
        raise ValueError(
            "Checkpoint is required for inference, add it with python inference.py inference.model.checkpoint=..."
        )
    if config.inference.peak_path is None:
        raise ValueError("Peak path is required for inference, add it with python inference.py inference.peak_path=...")

    model_runner = ModelRunner(config)
    if Path(config.inference.peak_path).is_dir():
        hdf_files = list(Path(config.inference.peak_path).glob("*.hdf"))
    else:
        hdf_files = [config.inference.peak_path]

    results = model_runner.evaluate(hdf_files, name=Path(config.inference.peak_path).stem)
    alphabet = model_runner.model.alphabet
    tqdm.pandas(desc="INFO: Detokenizing peptides")
    results.predictions["peptide_prediction_detokenized"] = results.predictions["peptide_prediction"].progress_apply(
        lambda x: alphabet.decode(torch.tensor(ast.literal_eval(x)), remove_special_tokens=True)
    )
    tqdm.pandas(desc="INFO: Detokenizing unmodified peptides")
    results.predictions["peptide_prediction_detokenized_unmodified"] = (
        results.predictions["peptide_prediction_detokenized"]
        .progress_apply(lambda x: "".join(x))
        .progress_apply(replace_mods)
    )
    results.save(Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/alphanovo/"))


if __name__ == "__main__":
    main()
