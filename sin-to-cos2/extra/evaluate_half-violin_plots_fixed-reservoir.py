"""
Evaluation: Half-violin plot for the Fixed-Reservoir experiment.

For each selected reservoir and input-weight distribution, the figure
compares:

    Left half  = R² distribution for the selected fixed reservoir
    Right half = R² distribution pooled across all fixed reservoirs

Each R² distribution contains the independently generated read-in
realizations.

This combines the reservoir-specific and global analyses in one figure,
as suggested by the reviewer.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score


# ------------------------------------------------------------------ #
# Settings
# ------------------------------------------------------------------ #

SET_CONSTRAINT = "1"

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-reservoir"
)

WASHOUT = 0

DISTRIBUTIONS = [
    "uniform",
    "gaussian",
    "double_gaussian",
    "laplace",
    "power_law"
]

DIST_LABELS = {
    "uniform":         "Uniform",
    "gaussian":        "Gaussian",
    "double_gaussian": "Double Gaussian",
    "laplace":         "Laplace",
    "power_law":       "Power Law",
}

DIST_COLORS = {
    "uniform":         "steelblue",
    "gaussian":        "seagreen",
    "double_gaussian": "darkorange",
    "laplace":         "mediumpurple",
    "power_law":       "crimson",
}

# Reservoirs shown explicitly in the figure
SELECTED_RESERVOIRS = [10, 18, 49]


# ------------------------------------------------------------------ #
# Load ground truth
# ------------------------------------------------------------------ #

gt_path = os.path.join(
    RESULTS_DIR,
    f"sc{SET_CONSTRAINT}_ground_truth.npy"
)

gt = np.load(gt_path)
gt_seq = gt[:, 0]

print(f"Ground truth shape: {gt.shape}")


# ------------------------------------------------------------------ #
# Load predictions
# ------------------------------------------------------------------ #

preds = {}

for dist in DISTRIBUTIONS:

    path = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_timeseries_{dist}.npy"
    )

    preds[dist] = np.load(path)

    print(
        f"{dist:20s}: "
        f"{preds[dist].shape[0]} prediction rows"
    )


# ------------------------------------------------------------------ #
# Compute R² per reservoir and read-in realization
# ------------------------------------------------------------------ #

outer_ids = sorted(
    set(
        preds[DISTRIBUTIONS[0]][:, 0].astype(int)
    )
)

r2_data = {
    dist: {}
    for dist in DISTRIBUTIONS
}


for dist in DISTRIBUTIONS:

    data = preds[dist]

    for oid in outer_ids:

        rows = data[
            data[:, 0] == oid
        ]

        scores = np.array([
            r2_score(
                gt_seq,
                row[2:],
                washout=WASHOUT
            )
            for row in rows
        ])

        r2_data[dist][oid] = scores


# ------------------------------------------------------------------ #
# Construct global distributions
#
# For each distribution, pool all R² values from all reservoirs.
# ------------------------------------------------------------------ #

global_r2 = {}

for dist in DISTRIBUTIONS:

    global_r2[dist] = np.concatenate([
        r2_data[dist][oid]
        for oid in outer_ids
    ])

    print(
        f"{dist:20s}: "
        f"{len(global_r2[dist])} global R² values"
    )


# ------------------------------------------------------------------ #
# Check selected reservoirs
# ------------------------------------------------------------------ #

selected_ids = [
    oid
    for oid in SELECTED_RESERVOIRS
    if oid in outer_ids
]

if len(selected_ids) == 0:
    raise ValueError(
        "None of the selected reservoirs were found."
    )


missing_ids = [oid for oid in SELECTED_RESERVOIRS if oid not in selected_ids]

if missing_ids:
    raise ValueError(f"Selected reservoirs not found: {missing_ids}")

print(
    f"\nSelected reservoirs: {selected_ids}"
)


# ------------------------------------------------------------------ #
# Helper function: create a half violin
# ------------------------------------------------------------------ #

def add_half_violin(
    ax,
    data,
    position,
    side,
    width,
    color,
    alpha=0.6
):
    """
    Add a half violin at a given x-position.

    Parameters
    ----------
    ax : matplotlib axis
    data : array-like
        Data used for the violin.
    position : float
        Centre x-position of the complete violin.
    side : str
        'left' or 'right'.
    width : float
        Full violin width.
    color : str
        Violin color.
    alpha : float
        Transparency.
    """

    vp = ax.violinplot(
        [data],
        positions=[position],
        widths=width,
        showmeans=False,
        showmedians=False,
        showextrema=False
    )

    # Width of the complete violin
    half_width = width / 2

    # Clip the violin to one half
    if side == "left":

        clip_x = position - half_width
        clip_width = half_width

    elif side == "right":

        clip_x = position
        clip_width = half_width

    else:

        raise ValueError(
            "side must be either 'left' or 'right'"
        )

    # Rectangle used to clip the violin
    # The y-axis limits are already fixed before this function is called.
    clip_rect = Rectangle(
        (
            clip_x,
            ax.get_ylim()[0]
        ),
        clip_width,
        ax.get_ylim()[1] - ax.get_ylim()[0],
        transform=ax.transData
    )

    for body in vp["bodies"]:

        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(alpha)

        body.set_clip_path(clip_rect)

    return vp


# ------------------------------------------------------------------ #
# Determine global y-axis range
# ------------------------------------------------------------------ #

all_r2 = np.concatenate([
    global_r2[dist]
    for dist in DISTRIBUTIONS
])

if not np.all(np.isfinite(all_r2)):
    raise ValueError("R² values must be finite to construct the violins.")

r2_min = np.min(all_r2)
r2_max = np.max(all_r2)
r2_range = r2_max - r2_min

padding = 0.025 * r2_range if r2_range > 0 else 0.01

y_bottom = r2_min - padding
y_top = r2_max + padding


# ------------------------------------------------------------------ #
# Create figure
# ------------------------------------------------------------------ #

n_reservoirs = len(selected_ids)
n_distributions = len(DISTRIBUTIONS)

# Keep the figure compact enough that the plot occupies a large
# fraction of the available width when scaled to \textwidth.
group_gap = 0.8
group_width = n_distributions + group_gap

fig, ax = plt.subplots(
    figsize=(12, 5.2)
)

# Set limits before creating the clipped half-violins.
ax.set_ylim(
    y_bottom,
    y_top
)


# ------------------------------------------------------------------ #
# Add half-violins
# ------------------------------------------------------------------ #

for i, oid in enumerate(selected_ids):

    for j, dist in enumerate(DISTRIBUTIONS):

        # Centre of this reservoir/distribution group
        position = (
            i * group_width
            + j
        )

        color = DIST_COLORS[dist]

        # ----------------------------------------------------------
        # LEFT HALF:
        # Selected reservoir
        # ----------------------------------------------------------

        reservoir_scores = r2_data[dist][oid]

        add_half_violin(
            ax=ax,
            data=reservoir_scores,
            position=position,
            side="left",
            width=0.9,
            color=color,
            alpha=0.65
        )

        # ----------------------------------------------------------
        # RIGHT HALF:
        # All reservoirs
        # ----------------------------------------------------------

        add_half_violin(
            ax=ax,
            data=global_r2[dist],
            position=position,
            side="right",
            width=0.9,
            color=color,
            alpha=0.30
        )

        # ----------------------------------------------------------
        # Median lines
        # ----------------------------------------------------------

        median_reservoir = np.median(
            reservoir_scores
        )

        median_global = np.median(
            global_r2[dist]
        )

        # Left median
        ax.plot(
            [
                position - 0.40,
                position
            ],
            [
                median_reservoir,
                median_reservoir
            ],
            color=color,
            linewidth=1.5,
            zorder=10
        )

        # Right median
        ax.plot(
            [
                position,
                position + 0.40
            ],
            [
                median_global,
                median_global
            ],
            color=color,
            linewidth=1.5,
            linestyle="--",
            alpha=0.9,
            zorder=10
        )


# ------------------------------------------------------------------ #
# X-axis
# ------------------------------------------------------------------ #

group_centers = [
    i * group_width
    + (n_distributions - 1) / 2
    for i in range(n_reservoirs)
]

ax.set_xticks(group_centers)

ax.set_xticklabels([
    f"Reservoir {oid}"
    for oid in selected_ids],
    fontsize=13
)

ax.set_xlim(-0.65, (n_reservoirs - 1) * group_width + n_distributions - 1 + 0.65)
ax.tick_params(axis="x", length=0, pad=6)


# ------------------------------------------------------------------ #
# Axes
# ------------------------------------------------------------------ #

ax.set_ylabel(
    r"$R^2$",
    fontsize=14
)

ax.tick_params(
    axis="y",
    labelsize=12
)

ax.set_ylim(
    y_bottom,
    y_top
)

if y_bottom <= 0 <= y_top:
    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
        linestyle="--",
        alpha=0.4
    )


# ------------------------------------------------------------------ #
# Distribution legend
# ------------------------------------------------------------------ #

distribution_handles = [
    mpatches.Patch(
        facecolor=DIST_COLORS[d],
        alpha=0.65,
        label=DIST_LABELS[d]
    )
    for d in DISTRIBUTIONS
]


# ------------------------------------------------------------------ #
# Add explanatory legend entries for left/right halves
# ------------------------------------------------------------------ #

reservoir_patch = mpatches.Patch(
    facecolor="gray",
    alpha=0.65,
    label="Selected reservoir"
)

global_patch = mpatches.Patch(
    facecolor="gray",
    alpha=0.30,
    label="All reservoirs"
)


legend_handles = (
    distribution_handles
    + [
        reservoir_patch,
        global_patch
    ]
)


ax.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=7,
    frameon=False,
    fontsize=12,
    columnspacing=0.9,
    handlelength=1.4,
    handletextpad=0.5,
    borderaxespad=0.0
)


# ------------------------------------------------------------------ #
# Additional explanation
# ------------------------------------------------------------------ #
'''
ax.text(
    0.5,
    1.015,
    "Left half: selected reservoir  |  "
    "Right half: all reservoirs",
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=9
)
'''

# ------------------------------------------------------------------ #
# Title
# ------------------------------------------------------------------ #
'''
ax.set_title(
    f"SC{SET_CONSTRAINT} Fixed-Reservoir — "
    "Reservoir-specific vs. global R² distributions\n"
    f"(washout = {WASHOUT} timesteps)"
)
'''

# ------------------------------------------------------------------ #
# Layout
# ------------------------------------------------------------------ #

plt.tight_layout(
    pad=0.6
)


# ------------------------------------------------------------------ #
# Save
# ------------------------------------------------------------------ #

output_png = os.path.join(
    RESULTS_DIR,
    f"Fig_sc{SET_CONSTRAINT}_r2_half_violin_selected_sin.png"
)

output_pdf = os.path.join(
    RESULTS_DIR,
    f"Fig_sc{SET_CONSTRAINT}_r2_half_violin_selected_sin.pdf"
)

plt.savefig(
    output_png,
    dpi=150,
    bbox_inches="tight",
    pad_inches=0.05
)

plt.savefig(
    output_pdf,
    bbox_inches="tight",
    pad_inches=0.05
)


# ------------------------------------------------------------------ #
# Show
# ------------------------------------------------------------------ #

plt.show()

print(
    f"\nSaved plot → {output_png}"
)

print(
    f"Saved plot → {output_pdf}"
)