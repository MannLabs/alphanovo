"""
Module for converting HDF spectral library files to MGF format.
"""

import warnings
from pathlib import Path

import pandas as pd
import typer
from alphabase.spectral_library.flat import SpecLibFlat
from tqdm import tqdm
from typing_extensions import Annotated

warnings.filterwarnings("ignore")

# Map modification names back to mass shifts and residues/positions
# Position None implies internal modification, 0 implies N-terminal
# Note: This needs to be comprehensive based on expected modifications in HDF
MODIFICATION_MAP = {
    "Oxidation@M": (15.995, "M", None),
    "Deamidated@N": (0.984, "N", None),
    "Deamidated@Q": (0.984, "Q", None),
    "Carbamidomethyl@C": (57.021, "C", None),
    "Acetyl@Any_N-term": (42.011, None, 0),
    "Carbamyl@Any_N-term": (43.006, None, 0),
    "Gln->pyro-Glu@Q^Any_N-term": (-17.027, "Q", 0),
    # Add more mappings as needed based on your HDF library contents
}


def reconstruct_modified_sequence(
    base_sequence: str, mod_names_str: str, mod_sites_str: str
) -> str:
    """
    Reconstructs the MGF-style modified sequence string.

    Parameters
    ----------
    base_sequence : str
        The unmodified amino acid sequence.
    mod_names_str : str
        Semicolon-separated string of modification names.
    mod_sites_str : str
        Semicolon-separated string of modification positions (1-based for residues, 0 for N-term).

    Returns
    -------
    str
        MGF-formatted sequence string with modifications.
    """
    if not mod_names_str or pd.isna(mod_names_str):
        return base_sequence

    mod_names = mod_names_str.split(";")
    try:
        # Ensure mod_sites are integers, handle potential float conversion issues
        mod_sites = [
            int(float(s)) for s in mod_sites_str.split(";") if s
        ]
    except ValueError:
        # Handle cases where mod_sites might be empty or malformed
        warnings.warn(f"Could not parse mod_sites: '{mod_sites_str}' for sequence {base_sequence}. Skipping mods.")
        return base_sequence

    if len(mod_names) != len(mod_sites):
        warnings.warn(f"Mismatch between mod names and sites for sequence {base_sequence}. Skipping mods.")
        return base_sequence

    mods_by_site = {}
    for name, site in zip(mod_names, mod_sites):
        if name not in MODIFICATION_MAP:
            warnings.warn(f"Unknown modification '{name}' found. Skipping.")
            continue
        mass_shift, _, _ = MODIFICATION_MAP[name]
        if site not in mods_by_site:
            mods_by_site[site] = []
        mods_by_site[site].append(mass_shift)

    # Build the sequence string
    mgf_sequence = ""

    # Add N-terminal modifications (site 0)
    if 0 in mods_by_site:
        for mass_shift in sorted(mods_by_site[0]): # Sort for consistency
            mgf_sequence += f"{mass_shift:+.3f}" # Format mass shift

    # Add residues and internal modifications
    for i, aa in enumerate(base_sequence):
        mgf_sequence += aa
        site_1_based = i + 1
        if site_1_based in mods_by_site:
            for mass_shift in sorted(mods_by_site[site_1_based]):
                 mgf_sequence += f"{mass_shift:+.3f}" # Format mass shift

    return mgf_sequence


def convert_speclib_to_mgf(
    input_hdf_path: Path, output_mgf_path: Path
) -> None:
    """
    Converts a SpecLibFlat HDF file to an MGF file.

    Parameters
    ----------
    input_hdf_path : Path
        Path to the input HDF spectral library file.
    output_mgf_path : Path
        Path to the output MGF file.
    """
    print(f"Loading spectral library from {input_hdf_path}...")
    speclib = SpecLibFlat()
    try:
        speclib.load_hdf(input_hdf_path)
    except Exception as e:
        print(f"Error loading HDF file: {e}")
        raise

    precursor_df = speclib.precursor_df
    fragment_df = speclib._fragment_df # Access internal fragment df

    print(f"Found {len(precursor_df)} precursors.")
    print(f"Writing to MGF file: {output_mgf_path}...")

    with open(output_mgf_path, "w") as mgf_file:
        for idx, precursor in tqdm(
            precursor_df.iterrows(),
            total=len(precursor_df),
            desc="Converting spectra",
        ):
            # Required fields
            pepmass = precursor["precursor_mz"]
            charge_state = precursor["charge"]
            rt = precursor.get("rt", 0.0)  # Use get with default for optional RT

            # Sequence reconstruction
            base_sequence = precursor["sequence"]
            mod_names = precursor.get("mods", "")
            mod_sites = precursor.get("mod_sites", "")
            mgf_sequence = reconstruct_modified_sequence(
                base_sequence, mod_names, mod_sites
            )

            # Fragment ions
            frag_start = precursor["flat_frag_start_idx"]
            frag_end = precursor["flat_frag_stop_idx"]
            fragments = fragment_df.iloc[frag_start:frag_end]

            # Construct MGF entry
            mgf_file.write("BEGIN IONS\n")
            mgf_file.write(f"TITLE=Index_{idx}_{base_sequence}\n") # Simple title
            mgf_file.write(f"PEPMASS={pepmass}\n")
            mgf_file.write(f"RTINSECONDS={rt}\n")
            mgf_file.write(f"CHARGE={charge_state}+\n")
            mgf_file.write(f"SEQ={mgf_sequence}\n")

            # Write fragment ions
            for _, frag in fragments.iterrows():
                mz = frag["mz"]
                intensity = frag["intensity"]
                # Ensure intensity is not negative or zero which might cause issues
                intensity = max(intensity, 1e-9)
                mgf_file.write(f"{mz}\t{intensity}\n")

            mgf_file.write("END IONS\n\n")

    print(f"Successfully converted {len(precursor_df)} spectra to {output_mgf_path}")


def main():
    """Main function to handle command-line arguments."""
    app = typer.Typer(
        help="Convert AlphaPeptSeq HDF spectral libraries back to MGF format."
    )

    @app.command()
    def convert(
        input_hdf: Annotated[
            Path,
            typer.Argument(
                exists=True,
                file_okay=True,
                dir_okay=False,
                writable=False,
                readable=True,
                resolve_path=True,
                help="Path to the input HDF spectral library file.",
            ),
        ],
        output_mgf: Annotated[
            Path,
            typer.Argument(
                file_okay=True,
                dir_okay=False,
                writable=True,
                readable=False,
                resolve_path=True,
                help="Path for the output MGF file.",
            ),
        ],
    ):
        """
        Converts a single HDF spectral library file to MGF format.
        """
        if not input_hdf.name.lower().endswith(".hdf"):
             print(f"Warning: Input file '{input_hdf}' does not have a .hdf extension.")

        output_mgf.parent.mkdir(parents=True, exist_ok=True)

        try:
            convert_speclib_to_mgf(input_hdf, output_mgf)
        except Exception as e:
            print(f"An error occurred during conversion: {e}")
            raise typer.Exit(code=1)

    app()


if __name__ == "__main__":
    main()
