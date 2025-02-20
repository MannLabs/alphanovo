import matplotlib.pyplot as plt
import pandas as pd
from pyprojroot import here

# Read the data
df = pd.read_csv(here() / "figures/ms_peaks_illustration/ms_peak_data.csv")
df = df[df["spec_id"] == "ACDEFGK_2"]
# Create figure and axis
fig, ax = plt.subplots(figsize=(6, 6))

# Plot B ions
b_ions = df[df["ion"] == "B"]
ax.vlines(
    x=b_ions["mz"],
    ymin=0,
    ymax=b_ions["prediction"],
    color="#2252A3",
    alpha=0.5,
)
ax.scatter(
    b_ions["mz"],
    b_ions["prediction"],
    color="#2252A3",
    label="B ions",
)

# Plot Y ions
y_ions = df[df["ion"] == "Y"]
ax.vlines(
    x=y_ions["mz"],
    ymin=0,
    ymax=y_ions["prediction"],
    color="#A32252",
    alpha=0.5,
)
ax.scatter(
    y_ions["mz"],
    y_ions["prediction"],
    color="#A32252",
    label="Y ions",
)

# Customize plot
ax.set_xlabel("m/z", fontsize=12)
ax.set_ylabel("Intensity", fontsize=12)
ax.set_title("MS/MS Peaks", fontsize=12)
ax.legend(fontsize=12)
ax.grid(True, alpha=0.3)
ax.tick_params(axis="both", labelsize=12)
# Save plot
plt.rcParams["figure.figsize"] = [3, 3]
plt.savefig(
    here() / "figures/ms_peaks_illustration/ms_peaks_illustration.svg",
    bbox_inches="tight",
)
plt.close()
