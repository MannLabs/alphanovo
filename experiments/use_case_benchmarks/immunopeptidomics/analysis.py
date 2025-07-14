import matplotlib.pyplot as plt
import pandas as pd
from matplotlib_venn import venn3
from pyprojroot import here
from upsetplot import from_contents, plot


def main() -> None:
    search_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/msfragger_search/peptide.tsv", sep="\t"
    )
    alphanovo_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo_peptide_demodified_value_counts.csv"
    )

    search_df = search_df[["Peptide"]].rename(columns={"Peptide": "peptide"})
    alphanovo_df = alphanovo_df[["peptide_prediction_detokenized_demodified"]].rename(
        columns={"peptide_prediction_detokenized_demodified": "peptide"}
    )

    instanovo_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/instanovo_peptide_demodified_value_counts.csv"
    )
    instanovo_df = instanovo_df[["peptide_prediction_detokenized_demodified"]].rename(
        columns={"peptide_prediction_detokenized_demodified": "peptide"}
    )

    search_peptides = set(search_df.peptide)
    search_peptides = {peptide.replace("L", "I") for peptide in search_peptides}
    alphanovo_peptides = set(alphanovo_df.peptide)
    instanovo_peptides = set(instanovo_df.peptide)
    instanovo_peptides = {peptide.replace("L", "I") for peptide in instanovo_peptides}

    upset_data = from_contents(
        {"Search": search_peptides, "AlphaNovo": alphanovo_peptides, "InstaNovo": instanovo_peptides}
    )

    plt.figure(figsize=(10, 5))
    plot(upset_data)
    plt.title("UpSet Plot of Search, AlphaNovo, and InstaNovo Peptides for the immunopeptidomics dataset PXD006939")
    plt.savefig(
        here() / "experiments/use_case_benchmarks/immunopeptidomics/upset_plot_demodified.pdf", bbox_inches="tight"
    )

    plt.figure(figsize=(8, 8))
    venn3(
        (search_peptides, alphanovo_peptides, instanovo_peptides),
        set_labels=("Search", "AlphaNovo", "InstaNovo"),
    )
    plt.title("Venn Diagram of Search, AlphaNovo, and InstaNovo Peptides for the immunopeptidomics dataset PXD006939")
    plt.savefig(
        here() / "experiments/use_case_benchmarks/immunopeptidomics/venn_diagram_demodified.pdf", bbox_inches="tight"
    )


if __name__ == "__main__":
    main()
