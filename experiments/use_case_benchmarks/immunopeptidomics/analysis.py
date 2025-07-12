import matplotlib.pyplot as plt
import pandas as pd
from matplotlib_venn import venn2
from pyprojroot import here
from upsetplot import from_contents, plot


def main() -> None:
    search_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/msfragger_search/peptide.tsv", sep="\t"
    )
    alphanovo_df = pd.read_csv(
        "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/alphanovo_peptide_value_counts.csv"
    )

    search_df = search_df[["Peptide"]].rename(columns={"Peptide": "peptide"})
    alphanovo_df = alphanovo_df[["peptide_prediction_detokenized"]].rename(
        columns={"peptide_prediction_detokenized": "peptide"}
    )

    search_peptides = set(search_df.peptide)
    alphanovo_peptides = set(alphanovo_df.peptide)

    upset_data = from_contents({"Search": search_peptides, "AlphaNovo": alphanovo_peptides})

    plt.figure(figsize=(10, 5))
    plot(upset_data)
    plt.title("UpSet Plot of Search and AlphaNovo Peptides for the immunopeptidomics dataset PXD006939")
    plt.savefig(here() / "experiments/use_case_benchmarks/immunopeptidomics/upset_plot.pdf", bbox_inches="tight")

    plt.figure(figsize=(8, 8))
    venn2([search_peptides, alphanovo_peptides], set_labels=("Search", "AlphaNovo"))
    plt.title("Venn Diagram of Search and AlphaNovo Peptides for the immunopeptidomics dataset PXD006939")
    plt.savefig(here() / "experiments/use_case_benchmarks/immunopeptidomics/venn_diagram.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
