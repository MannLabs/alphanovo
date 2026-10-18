"""Export HDF spectral libraries as MGF files."""

import math
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from loguru import logger
from tqdm import tqdm

from alphanovo.constants import MODIFICATIONS
from alphanovo.utils.converters.modification_parser import _literal_mass_shift


def _get_mass_shift(mod_name: str) -> float:
    """Return a modification's declared delta mass in Da.

    Parameters
    ----------
    mod_name : str
        Alphabase annotation, such as ``"Oxidation@M"``, or a literal ``MassShift``.

    Returns
    -------
    float
        Delta mass without rounding.

    Raises
    ------
    ValueError
        If the annotation is unknown or its mass is nonfinite.
    """

    mass_shift = _literal_mass_shift(mod_name)
    if mass_shift is None:
        mass_shift = MODIFICATIONS.get(f"[{mod_name}]")
    if mass_shift is None:
        raise ValueError(f"Unknown modification '{mod_name}' cannot be exported")
    if not math.isfinite(mass_shift):
        raise ValueError(f"Nonfinite modification mass for '{mod_name}'")
    return mass_shift


def _normalized_n_terminal_residue_site(sequence: str, mod_name: str, site: int) -> int:
    """Accept site 0 or 1 for a modification of the first residue."""
    residue = mod_name.split("@", 1)[-1].split("^", 1)[0]
    if not sequence.startswith(residue) or site not in {0, 1}:
        raise ValueError(f"Modification '{mod_name}' requires the first residue to be {residue}")
    return 1


def _normalized_c_terminal_residue_site(sequence: str, mod_name: str, site: int) -> int:
    """Accept site -1 or the final residue's index for its modification."""
    residue = mod_name.split("@", 1)[-1].split("^", 1)[0]
    last_site = len(sequence)
    if not sequence.endswith(residue) or site not in {-1, last_site}:
        raise ValueError(f"Modification '{mod_name}' requires the last residue to be {residue}")
    return last_site


def _normalized_modification_site(sequence: str, mod_name: str, site: int) -> int:
    """Normalize residue-terminal aliases and validate annotation placement."""
    location = mod_name.split("@", 1)[-1]
    if location.endswith("^Any_N-term"):
        return _normalized_n_terminal_residue_site(sequence, mod_name, site)
    if location.endswith("^Any_C-term"):
        return _normalized_c_terminal_residue_site(sequence, mod_name, site)
    if location.endswith("N-term"):
        if site != 0:
            raise ValueError(f"Modification '{mod_name}' requires N-terminal site 0")
    elif location.endswith("C-term"):
        if site != -1:
            raise ValueError(f"Modification '{mod_name}' requires C-terminal site -1")
    elif site < 1 or site > len(sequence) or sequence[site - 1] != location:
        raise ValueError(f"Modification '{mod_name}' does not match site {site} of '{sequence}'")
    return site


def _modification_sites(sequence: str, mods: list[str], sites: list[int]) -> dict[int, str]:
    """Map annotations to normalized sites, rejecting overlapping modifications."""
    site_to_mod = {}
    for site, mod_name in zip(sites, mods, strict=True):
        normalized_site = _normalized_modification_site(sequence, mod_name, site)
        if normalized_site in site_to_mod:
            raise ValueError(
                f"Multiple modifications at site {normalized_site} cannot be exported as a single mass delta"
            )
        site_to_mod[normalized_site] = mod_name
    return site_to_mod


def format_sequence_with_mods(sequence: str, mods_str: str, mod_sites_str: str) -> str:
    """Format a peptide and its modification deltas for the MGF ``SEQ`` field.

    Parameters
    ----------
    sequence : str
        Unmodified amino-acid sequence.
    mods_str : str
        Semicolon-separated modification annotations.
    mod_sites_str : str
        Semicolon-separated sites: 0 for N-terminal, -1 for C-terminal,
        and one-based residue positions.

    Returns
    -------
    str
        Peptide with numeric deltas. Literal ``MassShift`` annotations and C-terminal
        tags use brackets to preserve their mass and site; other peptides use
        bare deltas rounded to three decimal places.

    Raises
    ------
    ValueError
        If annotations, masses, or sites are invalid, or modifications overlap.
    """
    if not mods_str:
        if mod_sites_str:
            raise ValueError("Modification sites were supplied without annotations")
        return sequence

    mods = mods_str.split(";")
    sites = [int(s) for s in mod_sites_str.split(";")]

    site_to_mod = _modification_sites(sequence, mods, sites)
    masses = {site: _get_mass_shift(name) for site, name in site_to_mod.items()}
    bracketed = -1 in site_to_mod or any(name.startswith("MassShift:") for name in mods)
    tags = {
        site: name.partition("@")[0] if name.startswith("MassShift:") else f"{masses[site]:+.17g}"
        for site, name in site_to_mod.items()
    }
    result_sequence = ""
    if 0 in tags:
        result_sequence = f"[{tags[0]}]-" if bracketed else f"{masses[0]:+.3f}"
    for i, residue in enumerate(sequence):
        position = i + 1
        result_sequence += residue
        if position in site_to_mod:
            result_sequence += f"[{tags[position]}]" if bracketed else f"{masses[position]:+.3f}"
    if -1 in tags:
        result_sequence += f"-[{tags[-1]}]"
    return result_sequence


def convert_speclib_to_mgf(input_hdf: Path, output_mgf: Path) -> None:
    """
    Loads a SpecLibFlat from HDF and writes it to an MGF file.

    Parameters
    ----------
    input_hdf : Path
        Path to the input HDF spectral library file.
    output_mgf : Path
        Path for the output MGF file.
    mode : ConversionMode, optional
        Preserve usable labels by default, or omit all peptide
        annotations in ``spectra-only`` mode.

    Notes
    -----
    Export the library's ``precursor_mz`` and ``charge`` columns and retain its
    peptide annotations. Populate ``charge`` upstream with acquisition charge;
    search-engine assignments can differ.
    """
    logger.info(f"Loading spectral library from {input_hdf}...")
    speclib = SpecLibFlat()
    try:
        speclib.load_hdf(str(input_hdf))
    except Exception as e:
        logger.error(f"Error loading HDF file: {e}")
        raise typer.Exit(code=1) from e

    logger.info(f"Loaded {len(speclib.precursor_df)} precursors.")
    logger.info(f"Writing MGF to {output_mgf}...")

    mode = ConversionMode(mode)
    precursor_df = mode.apply_labels(speclib.precursor_df, source=str(input_hdf))
    fragment_df = speclib._fragment_df
    if "precursor_mz_observed" not in precursor_df:
        raise ValueError(
            "MGF export requires precursor_mz_observed; rebuild from the acquisition without peptide-derived masses"
        )
    if "charge_observed" not in precursor_df:
        raise ValueError(
            "MGF export requires charge_observed; rebuild from the acquisition without search-assigned charges"
        )
    observed_mzs = precursor_df["precursor_mz_observed"]
    if any(not math.isfinite(float(mz)) or float(mz) <= 0 for mz in observed_mzs):
        raise ValueError("MGF export requires finite positive observed precursor m/z values")
    observed_charges = precursor_df["charge_observed"]
    if any(
        not math.isfinite(float(charge)) or float(charge) <= 0 or float(charge) != int(charge)
        for charge in observed_charges
    ):
        raise ValueError("MGF export requires finite positive integer observed charges")

    output_mgf.parent.mkdir(parents=True, exist_ok=True)

    with open(output_mgf, "w") as outfile:
        for _idx, precursor in tqdm(
            precursor_df.iterrows(),
            total=len(precursor_df),
            desc="Writing MGF entries",
        ):
            pepmass = precursor["precursor_mz_observed"]
            charge = int(precursor["charge_observed"])
            rt = precursor["rt"]
            sequence = precursor["sequence"]
            mods = precursor["mods"]
            mod_sites = precursor["mod_sites"]
            frag_start = int(precursor["flat_frag_start_idx"])
            frag_end = int(precursor["flat_frag_stop_idx"])
            spec_idx = precursor["spec_idx"]
            source_file = precursor.get("source_file", input_hdf.name)
            title = precursor.get("spectrum_title", f"Index={spec_idx},SourceFile={input_hdf.stem}")

            fragments = fragment_df.iloc[frag_start:frag_end]

            outfile.write("BEGIN IONS\n")
            outfile.write(f"TITLE={title}\nSCANS={spec_idx}\n")
            outfile.write(f"SOURCE_FILE={source_file}\n")
            outfile.write(f"PEPMASS={pepmass}\n")
            if pd.notna(charge) and charge > 0:
                outfile.write(f"CHARGE={int(charge)}+\n")
            if rt > 0:
                outfile.write(f"RTINSECONDS={rt}\n")
            if mode.preserves_labels:
                formatted_seq = format_sequence_with_mods(sequence, mods, mod_sites)
                outfile.write(f"SEQ={formatted_seq}\n")
            for name in ISOLATION_WINDOW_COLUMNS:
                if name in precursor and pd.notna(precursor[name]):
                    outfile.write(f"{name.upper()}={precursor[name]}\n")

            fragment_lines = [f"{frag.mz} {frag.intensity}\n" for frag in fragments.itertuples()]
            outfile.write("".join(fragment_lines))

            outfile.write("END IONS\n\n")

    logger.info(f"Successfully wrote {len(precursor_df)} spectra to {output_mgf}")


def process_folder(
    input_folder: Path,
    output_folder: Path,
    *,
    mode: ConversionMode = ConversionMode.LABELED,
) -> None:
    """
    Process all HDF files in a folder and convert them to MGF format.

    Parameters
    ----------
    input_folder : Path
        Path to folder containing HDF files
    output_folder : Path
        Output directory for MGF files
    mode : ConversionMode, optional
        Preserve usable labels by default, or discard all labels.
    """
    hdf_files = list(input_folder.glob("*.hdf"))
    if not hdf_files:
        raise ValueError(f"No HDF files found in {input_folder}")

    logger.info(f"Found {len(hdf_files)} HDF files to process")

    for hdf_file in tqdm(hdf_files, desc="Converting HDF files to MGF"):
        output_mgf = output_folder / f"{hdf_file.stem}.mgf"
        convert_speclib_to_mgf(hdf_file, output_mgf, mode=mode)


def main() -> None:
    """Run the HDF-to-MGF conversion CLI."""
    app = typer.Typer(help="Convert HDF spectral library files back to MGF format.")

    @app.command()
    def convert(
        input_path: Annotated[
            Path,
            typer.Argument(
                exists=True,
                readable=True,
                resolve_path=True,
                help="Path to input HDF file or directory containing HDF files.",
            ),
        ],
        output_path: Annotated[
            Path,
            typer.Argument(
                resolve_path=True,
                help="Path for output MGF file (for single file) or directory (for folder processing).",
            ),
        ],
        mode: Annotated[
            ConversionMode,
            typer.Option("--mode", help="Preserve usable peptide labels or discard all labels"),
        ] = ConversionMode.LABELED,
    ) -> None:
        """Converts HDF spectral library file(s) to MGF format."""
        if input_path.is_file():
            if not output_path.suffix:
                output_path.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path / f"{input_path.stem}.mgf"
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_mgf = output_path

            convert_speclib_to_mgf(input_path, output_mgf, mode=mode)

        elif input_path.is_dir():
            output_path.mkdir(parents=True, exist_ok=True)
            process_folder(input_path, output_path, mode=mode)
        else:
            raise typer.BadParameter(f"Input path does not exist: {input_path}")

    app()


if __name__ == "__main__":
    main()
