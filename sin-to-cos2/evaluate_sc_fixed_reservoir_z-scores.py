import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# -------------------------------------------------------------
# SETTINGS
# -------------------------------------------------------------

SET_CONSTRAINT = "1"

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-reservoir"
)

# -------------------------------------------------------------
# Load Excel
# -------------------------------------------------------------

excel = os.path.join(
    RESULTS_DIR,
    f"sc{SET_CONSTRAINT}_r2_fixed-reservoir.xlsx"
)

df = pd.read_excel(excel)

distribution = "Uniform"

# -------------------------------------------------------------
# Compute global z-score
# -------------------------------------------------------------

mu = df[distribution].mean()
sigma = df[distribution].std()

df["zscore"] = (df[distribution] - mu) / sigma

# -------------------------------------------------------------
# Build matrix
#
# Rows    -> fixed reservoirs
# Columns -> random read-in samples
#
# NOTE:
# Read-in #k is NOT the same object across reservoirs.
# Therefore, columns should NOT be averaged.
# -------------------------------------------------------------

Z = df.pivot(
    index="Fixed-Reservoir Nr.",
    columns="Readin Nr.",
    values="zscore"
)

# Mean performance of each reservoir
reservoir_mean = Z.mean(axis=1)

# -------------------------------------------------------------
# Figure layout
# -------------------------------------------------------------

fig = plt.figure(figsize=(12, 8))

gs = GridSpec(
    1,
    2,
    width_ratios=[12, 2],
    wspace=0.05
)

ax_heat = fig.add_subplot(gs[0, 0])
ax_right = fig.add_subplot(gs[0, 1])

# -------------------------------------------------------------
# Heatmap
# -------------------------------------------------------------

im = ax_heat.imshow(
    Z.values,
    cmap="RdBu_r",
    aspect="auto",
    interpolation="nearest",
    vmin=-3,
    vmax=3
)

ax_heat.set_xlabel(
    "Independent read-in realization per reservoir" # "Random read-in sample\n(independently generated for each reservoir)"
)

ax_heat.set_ylabel("Fixed reservoir")

ax_heat.set_xticks(np.arange(Z.shape[1]))
ax_heat.set_xticklabels([])

ax_heat.set_yticks(np.arange(Z.shape[0]))
ax_heat.set_yticklabels([])

# -------------------------------------------------------------
# Reservoir mean panel
# -------------------------------------------------------------

ax_right.plot(
    reservoir_mean,
    np.arange(len(reservoir_mean)),
    linewidth=2
)

ax_right.axvline(
    0,
    color="black",
    linestyle="--",
    linewidth=1
)

ax_right.set_ylim(
    len(reservoir_mean) - 0.5,
    -0.5
)

#ax_right.set_xlabel("Mean $z_{R^2}$")

ax_right.set_title("Reservoir\nMean $z_{R^2}$",fontsize=10)

ax_right.set_yticks([])

# -------------------------------------------------------------
# Colorbar
# -------------------------------------------------------------

cbar = fig.colorbar(
    im,
    ax=[ax_heat, ax_right],
    shrink=0.9,
    pad=0.02
)

cbar.set_label(r"$z_{R^2}$")

# -------------------------------------------------------------
# Overall title (optional)
# -------------------------------------------------------------

"""
fig.suptitle(
    f"SC{SET_CONSTRAINT} — {distribution}\n"
    "Normalized prediction performance across fixed reservoirs\n"
    "and independently generated random read-ins",
    fontsize=14
)
"""

# -------------------------------------------------------------
# Save
# -------------------------------------------------------------

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_uniform_zscore_overview.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_uniform_zscore_overview.pdf"
    ),
    bbox_inches="tight"
)

plt.show()