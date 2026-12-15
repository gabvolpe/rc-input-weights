"""
Evaluation: Fixed-Reservoir experiment for specified SC — sin-to-cos2.

Loads results from sin-to-cos2/outputs/, computes R² scores per
(reservoir, read-in sample, distribution), and produces a grouped violin
plot showing per-reservoir score distributions coloured by distribution.

Please specify which set constraint (SC1, SC2, or SC3) you want to evaluate by inizializing the following variable SET_CONSTRAINT (e.g. "1" for SC1).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score

# ------------------------------------------------------------------ #
# Settings
# ------------------------------------------------------------------ #
EXCEL_WISHED = True # R^2 and variance related computations saved in Excel files

SET_CONSTRAINT = "2"
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "outputs", "fixed-reservoir")
WASHOUT     = 0  # transient timesteps excluded from scoring

DISTRIBUTIONS = ["uniform", "gaussian", "double_gaussian", "laplace", "power_law"]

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

# ------------------------------------------------------------------ #
# Load data
# ------------------------------------------------------------------ #
gt_path = os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_ground_truth.npy")
gt = np.load(gt_path)          # shape: (n_time, n_states)
gt_seq = gt[:, 0]              # channel 0, full length — washout applied in r2_score

preds = {}
for dist in DISTRIBUTIONS:
    path = os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+f"_timeseries_{dist}.npy")
    preds[dist] = np.load(path)  # shape: (n_rows, 2 + n_time); cols: outer, inner, t0...

print(f"Ground truth shape : {gt.shape}")
for dist in DISTRIBUTIONS:
    print(f"  {dist:20s}: {preds[dist].shape[0]} rows")

# ------------------------------------------------------------------ #
# Compute R² per (outer trial, inner trial, distribution)
# ------------------------------------------------------------------ #
outer_ids = sorted(set(preds[DISTRIBUTIONS[0]][:, 0].astype(int)))

# r2_data[dist][outer_id] = 1-D array of R² scores (one per inner trial)
r2_data = {dist: {} for dist in DISTRIBUTIONS}

for dist in DISTRIBUTIONS:
    data = preds[dist]
    for oid in outer_ids:
        rows  = data[data[:, 0] == oid]           # all inner trials for this reservoir
        scores = np.array([
            r2_score(gt_seq, row[2:], washout=WASHOUT)
            for row in rows
        ])
        r2_data[dist][oid] = scores

# ------------------------------------------------------------------ #
# Violin plot: one group per reservoir, one violin per distribution
# ------------------------------------------------------------------ #
n_dists   = len(DISTRIBUTIONS)
n_outer   = len(outer_ids)
group_gap = 3                          # extra space between reservoir groups
group_w   = n_dists + group_gap

fig, ax = plt.subplots(figsize=(max(8, 1.5 * n_outer * n_dists), 5))

for j, dist in enumerate(DISTRIBUTIONS):
    positions   = [i * group_w + j for i in range(n_outer)]
    score_lists = [r2_data[dist][oid] for oid in outer_ids]

    vp = ax.violinplot(score_lists, positions=positions, widths=0.8,
                       showmedians=True, showextrema=True)

    color = DIST_COLORS[dist]
    for pc in vp["bodies"]:
        pc.set_facecolor(color)
        pc.set_alpha(0.6)
    for part in ("cmedians", "cmaxes", "cmins", "cbars"):
        vp[part].set_color(color)
        vp[part].set_linewidth(1.5)

# x-axis: tick at the centre of each reservoir group
group_centers = [i * group_w + (n_dists - 1) / 2 for i in range(n_outer)]
ax.set_xticks(group_centers)
ax.set_xticklabels([f"Reservoir {oid}" for oid in outer_ids])

ax.set_ylabel("R²")
ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Reservoir — R² per reservoir and read-in distribution\n"
             f"(washout = {WASHOUT} timesteps, inner trials shown as violins)")
ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
all_r2 = np.concatenate([
    scores for dist in DISTRIBUTIONS for scores in r2_data[dist].values()
])
r2_min = all_r2.min()
ax.set_ylim(bottom=r2_min - 0.01 * abs(r2_min), top=1.0)

legend_patches = [
    mpatches.Patch(facecolor=DIST_COLORS[d], alpha=0.6, label=DIST_LABELS[d])
    for d in DISTRIBUTIONS
]
ax.legend(handles=legend_patches, loc="lower right", framealpha=0.9)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_violin.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_violin.pdf"))
plt.show()
print(f"Saved plot → {os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_violin.png")}")


# ------------------------------------------------------------------ #
# Violin plot for selected reservoirs only
# ------------------------------------------------------------------ #

# Reservoirs to highlight
SELECTED_RESERVOIRS = [10, 18, 28, 49]

selected_ids = [oid for oid in SELECTED_RESERVOIRS if oid in outer_ids]

n_outer_sel = len(selected_ids)
group_gap = 2
group_w = len(DISTRIBUTIONS) + group_gap

fig, ax = plt.subplots(figsize=(10, 5))

for j, dist in enumerate(DISTRIBUTIONS):

    positions = [
        i * group_w + j
        for i in range(n_outer_sel)
    ]

    score_lists = [
        r2_data[dist][oid]
        for oid in selected_ids
    ]

    vp = ax.violinplot(
        score_lists,
        positions=positions,
        widths=0.8,
        showmedians=True,
        showextrema=True
    )

    color = DIST_COLORS[dist]

    for pc in vp["bodies"]:
        pc.set_facecolor(color)
        pc.set_alpha(0.6)

    for part in ("cmedians", "cmaxes", "cmins", "cbars"):
        vp[part].set_color(color)
        vp[part].set_linewidth(1.5)

# ------------------------------------------------------------------ #
# Axes
# ------------------------------------------------------------------ #

group_centers = [
    i * group_w + (len(DISTRIBUTIONS) - 1) / 2
    for i in range(n_outer_sel)
]

ax.set_xticks(group_centers)
ax.set_xticklabels(
    [f"Reservoir {oid}" for oid in selected_ids]
)

ax.set_ylabel(r"$R^2$")
ax.set_ylim(
    bottom=r2_min - 0.01 * abs(r2_min),
    top=1.0
)

ax.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=0.8,
    alpha=0.4
)

# ------------------------------------------------------------------ #
# Legend
# ------------------------------------------------------------------ #

legend_patches = [
    mpatches.Patch(
        facecolor=DIST_COLORS[d],
        alpha=0.6,
        label=DIST_LABELS[d]
    )
    for d in DISTRIBUTIONS
]

ax.legend(
    handles=legend_patches,
    loc="lower right",
    bbox_to_anchor=(1.00, 0.02),   # closer to the bottom-right corner
    borderaxespad=0.15,            # reduce whitespace
    framealpha=0.9
)

# ------------------------------------------------------------------ #
# Layout & Save
# ------------------------------------------------------------------ #

plt.tight_layout(pad=0.4)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_violin_selected.png"
    ),
    dpi=150,
    bbox_inches="tight"
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_violin_selected.pdf"
    ),
    bbox_inches="tight"
)

plt.show()

print(
    f"Saved plot → "
    f"{os.path.join(RESULTS_DIR, f'sc{SET_CONSTRAINT}_r2_violin_selected.png')}"
)

# ------------------------------------------------------------------ #
# Best-prediction plot: ground truth + best prediction per distribution
# with shaded range and median across all trials
# ------------------------------------------------------------------ #
# For each distribution:
#   - best prediction: row with highest R² across all outer/inner trials
#   - shaded band: min–max range across all rows per timestep (post-washout)
#   - dashed line: median across all rows per timestep (post-washout)
best_preds = {}
for dist in DISTRIBUTIONS:
    data   = preds[dist]                    # (n_rows, 2 + n_time)
    ts_all = data[:, 2:]                    # (n_rows, n_time)
    scores = np.array([
        r2_score(gt_seq, row, washout=WASHOUT)
        for row in ts_all
    ])
    best_preds[dist] = {
        "best":   (ts_all[np.argmax(scores)], scores.max()),
        "median": np.median(ts_all, axis=0),
        "lo":     ts_all.min(axis=0),
        "hi":     ts_all.max(axis=0),
    }

timesteps = np.arange(len(gt_seq))
t = timesteps[WASHOUT:]

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(t, gt_seq[WASHOUT:],
        color="black", linewidth=1.5, label="Ground truth", zorder=10)

for dist in DISTRIBUTIONS:
    d     = best_preds[dist]
    color = DIST_COLORS[dist]
    ts, r2 = d["best"]

    # shaded range: full spread of all predictions
    ax.fill_between(t, d["lo"][WASHOUT:], d["hi"][WASHOUT:],
                    color=color, alpha=0.15)

    # median across all trials
    ax.plot(t, d["median"][WASHOUT:],
            color=color, linewidth=1.0, linestyle="--", alpha=0.7)

    # best single prediction
    ax.plot(t, ts[WASHOUT:],
            color=color, linewidth=1.0, alpha=0.9,
            label=f"{DIST_LABELS[dist]} (best R²={r2:.3f})")

ax.set_xlabel("Timestep")
ax.set_ylabel("Output")
ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Reservoir — Ground truth vs. predictions per distribution\n"
             "solid: best | dashed: median | shaded: full range")
ax.legend(loc="upper right", framealpha=0.9, fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_best_predictions.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_best_predictions.pdf"))
plt.show()
print(f"Saved plot → {os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_best_predictions.png")}")

# ------------------------------------------------------------------ #
# Variance decomposition: reservoir vs. read-in contribution
#
# Fixed-Reservoir (FR) experiment:
#   N = 50 fixed reservoirs
#   M = 100 randomly generated read-in matrices per reservoir
#
# One-way ANOVA decomposition per distribution:
#   B_R — variance of per-reservoir mean R² across reservoirs
#         (how much the reservoir choice shifts average performance)
#
#   T_I — mean of per-reservoir R² sample variances across inner trials
#         (how much the read-in weights shift performance for a
#          fixed reservoir)
#
# Finite-sampling-corrected variance components:
#   var_between = V_reservoir = B_R - T_I / M
#   var_within  = T_I = V_readin + V_interaction
#
# Both are normalised to their sum so that the two contributions
# add up to 100%.
# ------------------------------------------------------------------ #

from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

def lighten_color(color, alpha):
    rgb = np.array(to_rgb(color))
    return tuple(alpha * rgb + (1 - alpha) * np.ones(3))


# ------------------------------------------------------------
# EXPERIMENTAL DESIGN
# ------------------------------------------------------------

N_OUTER = 50     # Number of fixed reservoirs
M_INNER = 100    # Number of random read-ins per reservoir


# ------------------------------------------------------------
# FINITE-SAMPLING-CORRECTED VARIANCE COMPONENTS
# ------------------------------------------------------------

var_between = {}  # Reservoir effect
var_within  = {}  # Read-in effect including interaction

for dist in DISTRIBUTIONS:

    # Check number of fixed reservoirs
    if len(outer_ids) != N_OUTER:
        raise ValueError(
            f"{dist}: expected {N_OUTER} fixed reservoirs, "
            f"but found {len(outer_ids)}."
        )

    # Check number and validity of read-in realizations
    for oid in outer_ids:

        scores = r2_data[dist][oid]

        if len(scores) != M_INNER:
            raise ValueError(
                f"{dist}, reservoir {oid}: expected {M_INNER} "
                f"read-in realizations, but found {len(scores)}."
            )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                f"{dist}, reservoir {oid}: non-finite R² scores."
            )

    # --------------------------------------------------------
    # Mean performance per fixed reservoir
    # (averaged over the 100 read-in realizations)
    # --------------------------------------------------------

    outer_means = np.array([
        np.mean(r2_data[dist][oid])
        for oid in outer_ids
    ])

    # --------------------------------------------------------
    # Between-reservoir sample variance
    # --------------------------------------------------------

    B_R = np.var(outer_means, ddof=1)

    # --------------------------------------------------------
    # Within-reservoir sample variances
    # --------------------------------------------------------

    outer_vars = np.array([
        np.var(r2_data[dist][oid], ddof=1)
        for oid in outer_ids
    ])

    # Average within-reservoir sample variance
    T_I = np.mean(outer_vars)

    # --------------------------------------------------------
    # Finite-sampling-corrected reservoir contribution
    #
    # Removes the variance caused by estimating each
    # reservoir-specific mean from only M read-in realizations.
    # --------------------------------------------------------

    V_reservoir = B_R - T_I / M_INNER

    # Store variance components
    var_between[dist] = V_reservoir
    var_within[dist] = T_I

    # Check for negative variance estimates
    if V_reservoir < 0:
        print(
            f"WARNING: Negative corrected reservoir variance "
            f"for {DIST_LABELS[dist]}: {V_reservoir:.8e}"
        )

    print(
        f"{DIST_LABELS[dist]}: "
        f"B_R = {B_R:.8e}, "
        f"T_I = {T_I:.8e}, "
        f"V_reservoir = {V_reservoir:.8e}"
    )


# ------------------------------------------------------------
# NORMALIZATION OF VARIANCE COMPONENTS
# ------------------------------------------------------------

totals = np.array([
    var_between[d] + var_within[d]
    for d in DISTRIBUTIONS
])

# Check that the estimated total variance is positive
for d, total in zip(DISTRIBUTIONS, totals):

    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            f"Invalid total variance for {DIST_LABELS[d]}: "
            f"{total:.8e}"
        )

reservoir_frac = np.array([
    var_between[d]
    for d in DISTRIBUTIONS
]) / totals * 100

readin_frac = np.array([
    var_within[d]
    for d in DISTRIBUTIONS
]) / totals * 100

# Verify that both contributions sum to 100%
if not np.allclose(
    reservoir_frac + readin_frac,
    100.0,
    atol=1e-8
):
    raise ValueError(
        "Normalized variance contributions do not sum to 100%."
    )

# Print normalized variance contributions
for d, reservoir_pct, readin_pct in zip(
    DISTRIBUTIONS,
    reservoir_frac,
    readin_frac
):
    print(
        f"{DIST_LABELS[d]}: "
        f"Reservoir (between) = {reservoir_pct:.2f}%, "
        f"Read-in (within) = {readin_pct:.2f}%"
    )


# ------------------------------------------------------------
# PLOT VARIANCE DECOMPOSITION
# ------------------------------------------------------------

# --- Plot 1: grouped bar chart of variance fractions ---
fig, ax = plt.subplots(figsize=(8, 4))

x = np.arange(len(DISTRIBUTIONS))
width = 0.40

for i, (label, fractions, hatch) in enumerate([
    ("Reservoir (between)", reservoir_frac, ""),
    ("Read-in (within)", readin_frac, "///"),
]):

    bars = ax.bar(
        x + (i - 0.5) * width,
        fractions,
        width=width,
        color=[
            lighten_color(
                DIST_COLORS[d],
                alpha=0.85 if i == 0 else 0.30
            )
            for d in DISTRIBUTIONS
        ],
        hatch=hatch,
        label=label,
        edgecolor="dimgray",
        linewidth=0.6,
        zorder=2
    )


# ------------------------------------------------------------
# AXIS FORMATTING
# ------------------------------------------------------------

ax.set_xticks(x)

ax.set_xticklabels(
    [DIST_LABELS[d] for d in DISTRIBUTIONS],
    #[DIST_LABELS[d].replace("Double Gaussian", "Double\nGaussian")
     #for d in DISTRIBUTIONS],
    fontsize=12
)

#ax.set_xlabel("Input-weight distribution", fontsize=15, labelpad=6)
ax.set_ylabel("Variance contribution (%)", fontsize=15, labelpad=6)


# ------------------------------------------------------------
# Y-AXIS LIMITS
#
# Normally, both contributions lie between 0 and 100%.
# Extend the axis if finite-sampling correction produces
# negative estimates or contributions exceeding 100%.
# ------------------------------------------------------------

all_fractions = np.concatenate([
    reservoir_frac,
    readin_frac
])

y_min = min(
    0,
    25 * np.floor(np.min(all_fractions) / 25)
)

y_max = max(
    100,
    25 * np.ceil(np.max(all_fractions) / 25)
)

ax.set_ylim(y_min, y_max)
ax.set_yticks(np.arange(y_min, y_max + 1, 25))

# Zero reference line when negative estimates occur
if y_min < 0:
    ax.axhline(
        0,
        color="dimgray",
        linewidth=0.8,
        linestyle="-",
        zorder=3
    )

ax.tick_params(
    axis="both",
    which="major",
    labelsize=13,
    length=4,
    width=0.9
)

ax.margins(x=0.025)


# ------------------------------------------------------------
# EQUAL CONTRIBUTIONS REFERENCE LINE
# ------------------------------------------------------------

ax.axhline(
    50,
    color="black",
    linewidth=1.1,
    linestyle="--",
    alpha=0.7,
    zorder=3
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Reservoir — Variance decomposition: reservoir vs. read-in weights\n"
#              "solid fill = reservoir effect | hatched = read-in effect")


# ------------------------------------------------------------
# LEGEND
# ------------------------------------------------------------

legend_handles = [
    mpatches.Patch(
        facecolor=lighten_color("dimgray", 0.85),
        edgecolor="dimgray",
        linewidth=0.6,
        label="Reservoir (between)"
    ),
    mpatches.Patch(
        facecolor=lighten_color("0.6", 0.30),
        hatch="///",
        edgecolor="dimgray",
        linewidth=0.6,
        label="Read-in (within)"
    ),
    Line2D(
        [0], [0],
        color="black",
        linewidth=1.1,
        linestyle="--",
        alpha=0.7,
        label="Equal contributions (50%)"
    )
]

#ax.legend(framealpha=0.9)
ax.legend(
    handles=legend_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.025),
    ncol=3,
    fontsize=12,
    frameon=False,
    columnspacing=1.0,
    handlelength=1.8,
    handletextpad=0.5,
    borderaxespad=0.0
)


# ------------------------------------------------------------
# LAYOUT
# ------------------------------------------------------------

plt.tight_layout(pad=0.5)


# ------------------------------------------------------------
# SAVE FIGURE
# ------------------------------------------------------------

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "sc" + SET_CONSTRAINT + "_variance_decomposition.png"
    ),
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.05
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "sc" + SET_CONSTRAINT + "_variance_decomposition.pdf"
    ),
    bbox_inches="tight",
    pad_inches=0.05
)

plt.show()

print(f"Saved plot → {os.path.join(RESULTS_DIR, 'sc' + SET_CONSTRAINT + '_variance_decomposition.png')}")

# --- Plot 2: R² heatmap (outer × inner) per distribution ---
n_inner_max = max(len(r2_data[DISTRIBUTIONS[0]][oid]) for oid in outer_ids)

fig, axes = plt.subplots(1, len(DISTRIBUTIONS),
                         figsize=(3 * len(DISTRIBUTIONS), max(3, 0.5 * len(outer_ids))),
                         sharey=True)

# Shared colour scale across all distributions for comparability
all_vals = np.concatenate([
    r2_data[dist][oid] for dist in DISTRIBUTIONS for oid in outer_ids
])
vmin, vmax = all_vals.min(), 1.0

im = None
for ax, dist in zip(axes, DISTRIBUTIONS):
    # Build matrix: rows = reservoirs, columns = inner trials
    matrix = np.full((len(outer_ids), n_inner_max), np.nan)
    for i, oid in enumerate(outer_ids):
        scores = r2_data[dist][oid]
        matrix[i, :len(scores)] = scores

    im = ax.imshow(matrix, aspect="auto", vmin=vmin, vmax=vmax,
                   cmap="RdYlGn", interpolation="nearest")
    ax.set_title(DIST_LABELS[dist], fontsize=9, color=DIST_COLORS[dist], fontweight="bold")
    ax.set_xlabel("Read-in samples", fontsize=8)
    ax.set_xticks(range(n_inner_max))
    #ax.set_xticklabels(range(1, n_inner_max + 1), fontsize=7)
    ax.set_xticklabels([])

axes[0].set_ylabel("Reservoirs")
axes[0].set_yticks(range(len(outer_ids)))
axes[0].set_yticklabels([f"R{oid}" for oid in outer_ids], fontsize=8)

assert im is not None, "No heatmap was created — DISTRIBUTIONS must not be empty"
fig.colorbar(im, ax=axes[-1], label="R²", shrink=0.8)
'''
fig.suptitle(f"SC{SET_CONSTRAINT} — R² heatmap: each row = one reservoir, each column = one read-in sample\n"
             "Row-to-row variation → reservoir effect  |  Column-to-column variation → read-in effect",
             fontsize=9)
'''
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_heatmap.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_heatmap.pdf"))
plt.show()
print(f"Saved plot → {os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_heatmap.png")}")


# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
# Number of outer and inner trials
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #

N_OUTER = 50     # Number of fixed reservoirs
M_INNER = 100    # Number of read-in realizations per reservoir


# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
# Build Excel table: R² per (reservoir, read-in sample, distribution)
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #

if EXCEL_WISHED:

    import pandas as pd
    import numpy as np
    import os

    rows = []

    for dist in DISTRIBUTIONS:
        for oid in outer_ids:

            scores = r2_data[dist][oid]   # 1D array: inner trials

            for inner_id, r2 in enumerate(scores):

                rows.append({
                    "Fixed-Reservoir Nr.": oid,
                    "Readin Nr.": inner_id,
                    dist: r2
                })

    df_long = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Pivot to required format
    # ------------------------------------------------------------------ #

    df_wide = df_long.pivot_table(
        index=[
            "Fixed-Reservoir Nr.",
            "Readin Nr."
        ],
        values=DISTRIBUTIONS,
        aggfunc="first"
    ).reset_index()

    # ------------------------------------------------------------------ #
    # Rename distribution columns for nicer output
    # ------------------------------------------------------------------ #

    df_wide = df_wide.rename(columns={
        "uniform": "Uniform",
        "gaussian": "Gaussian",
        "double_gaussian": "Double Gaussian",
        "laplace": "Laplace",
        "power_law": "Power-Law",
    })

    # ------------------------------------------------------------------ #
    # Save main R² Excel file
    # ------------------------------------------------------------------ #

    excel_path = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_fixed-reservoir_NEW.xlsx"
    )

    df_wide.to_excel(
        excel_path,
        index=False
    )

    print(f"Saved Excel → {excel_path}")


    # ------------------------------------------------------------------ #
    # Load main R² Excel
    # ------------------------------------------------------------------ #

    input_excel = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_fixed-reservoir_NEW.xlsx"
    )

    df = pd.read_excel(input_excel)

    df.columns = df.columns.str.strip()


    # ------------------------------------------------------------------ #
    # Distribution columns
    # ------------------------------------------------------------------ #

    DISTRIBUTION_COLUMNS = [
        "Uniform",
        "Gaussian",
        "Double Gaussian",
        "Laplace",
        "Power-Law"
    ]


    # ------------------------------------------------------------------ #
    # Enforce numeric values
    # ------------------------------------------------------------------ #

    for col in DISTRIBUTION_COLUMNS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )


    # ------------------------------------------------------------------ #
    # Check number of outer trials
    # ------------------------------------------------------------------ #

    reservoir_ids = (
        df["Fixed-Reservoir Nr."]
        .dropna()
        .unique()
    )

    n_outer_actual = len(reservoir_ids)

    if n_outer_actual != N_OUTER:

        print(
            f"Warning: expected {N_OUTER} reservoirs, "
            f"but found {n_outer_actual}."
        )


    # ------------------------------------------------------------------ #
    # Check number of inner trials for every reservoir
    # ------------------------------------------------------------------ #

    for r_id in reservoir_ids:

        n_inner_actual = (
            df.loc[
                df["Fixed-Reservoir Nr."] == r_id,
                "Readin Nr."
            ]
            .nunique()
        )

        if n_inner_actual != M_INNER:

            print(
                f"Warning: reservoir {r_id} contains "
                f"{n_inner_actual} read-in realizations "
                f"instead of {M_INNER}."
            )


    # ------------------------------------------------------------------ #
    # Output Excel
    # ------------------------------------------------------------------ #

    output_excel = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_variance_fixed-reservoir_NEW.xlsx"
    )


    # ------------------------------------------------------------------ #
    # Compute fixed-reservoir variance components
    # ------------------------------------------------------------------ #

    summary_rows = []


    for dist in DISTRIBUTION_COLUMNS:

        # -------------------------------------------------------------- #
        # Storage for reservoir-specific quantities
        # -------------------------------------------------------------- #

        within_vars = []
        reservoir_means = []


        # -------------------------------------------------------------- #
        # Loop over fixed reservoirs
        # -------------------------------------------------------------- #

        for r_id in reservoir_ids:

            vals = (
                df.loc[
                    df["Fixed-Reservoir Nr."] == r_id,
                    dist
                ]
                .dropna()
                .values
            )

            # ---------------------------------------------------------- #
            # Only calculate sample variance when at least two
            # read-in realizations are available.
            # ---------------------------------------------------------- #

            if len(vals) > 1:

                # ------------------------------------------------------ #
                # Reservoir-specific mean:
                #
                # \bar{Y}_i^{FR}
                # ------------------------------------------------------ #

                reservoir_mean = np.mean(vals)

                # ------------------------------------------------------ #
                # Within-reservoir sample variance:
                #
                # S_{I,i}²
                #
                # This corresponds to the sample variance with
                # denominator M - 1.
                # ------------------------------------------------------ #

                within_var = np.var(
                    vals,
                    ddof=1
                )

                reservoir_means.append(
                    reservoir_mean
                )

                within_vars.append(
                    within_var
                )


        # -------------------------------------------------------------- #
        # T_I
        #
        # Average within-reservoir sample variance:
        #
        # T_I = E_X2[
        #          Var_X1(E | X2)
        #       ]
        #
        # = V_read-in + V_interaction
        #
        # -------------------------------------------------------------- #

        if len(within_vars) > 0:

            T_I = np.mean(
                within_vars
            )

        else:

            T_I = np.nan


        # -------------------------------------------------------------- #
        # B_R
        #
        # Variance of the reservoir-specific sample means:
        #
        # B_R =
        # 1/(N-1) sum_i
        # (
        #     \bar{Y}_i^{FR}
        #     -
        #     \bar{\bar{Y}}^{FR}
        # )²
        #
        # -------------------------------------------------------------- #

        if len(reservoir_means) > 1:

            B_R = np.var(
                reservoir_means,
                ddof=1
            )

        else:

            B_R = np.nan


        # -------------------------------------------------------------- #
        # V_reservoir
        #
        # Finite-sampling-corrected reservoir contribution:
        #
        # V_reservoir =
        # B_R - T_I / M
        #
        # The correction removes the variance caused by estimating
        # each reservoir-specific mean from only M read-in samples.
        # -------------------------------------------------------------- #

        if (
            np.isfinite(B_R)
            and np.isfinite(T_I)
            and M_INNER > 0
        ):

            V_reservoir = (
                B_R
                - T_I / M_INNER
            )

        else:

            V_reservoir = np.nan


        # -------------------------------------------------------------- #
        # All observed R² values
        # -------------------------------------------------------------- #

        all_values = (
            df[dist]
            .dropna()
            .values
        )


        # -------------------------------------------------------------- #
        # Mean R²
        # -------------------------------------------------------------- #

        if len(all_values) > 0:

            mean_r2 = np.mean(
                all_values
            )

        else:

            mean_r2 = np.nan


        # -------------------------------------------------------------- #
        # V_total_FR
        #
        # Total sample variance of all R² observations in the
        # fixed-reservoir experiment.
        #
        # This is the directly observed total variance in the FR
        # experiment and is kept separately from the three-component
        # variance decomposition because the latter requires the
        # complementary fixed-read-in experiment.
        # -------------------------------------------------------------- #

        if len(all_values) > 1:

            V_total_FR = np.var(
                all_values,
                ddof=1
            )

        else:

            V_total_FR = np.nan


        # -------------------------------------------------------------- #
        # Store results
        #
        # Only quantities that can be calculated from the
        # fixed-reservoir experiment are included.
        #
        # V_total_FR is intentionally placed after V_reservoir.
        # -------------------------------------------------------------- #

        summary_rows.append({

            "Distribution": dist,

            "N_outer": N_OUTER,

            "M_inner": M_INNER,

            "Mean R2": mean_r2,

            "T_I": T_I,

            "B_R": B_R,

            "V_reservoir": V_reservoir,

            "V_total_FR": V_total_FR

        })


    # ------------------------------------------------------------------ #
    # Create summary DataFrame
    # ------------------------------------------------------------------ #

    df_summary = pd.DataFrame(
        summary_rows
    )


    # ------------------------------------------------------------------ #
    # Explicitly enforce column order
    # ------------------------------------------------------------------ #

    summary_columns = [

        "Distribution",

        "N_outer",

        "M_inner",

        "Mean R2",

        "T_I",

        "B_R",

        "V_reservoir",

        "V_total_FR"

    ]

    df_summary = df_summary[
        summary_columns
    ]


    # ------------------------------------------------------------------ #
    # Save variance summary
    # ------------------------------------------------------------------ #

    df_summary.to_excel(
        output_excel,
        index=False
    )

    print(
        f"Variance summary saved → {output_excel}"
    )


    # ------------------------------------------------------------------ #
    # Further Variance Sheets per Distribution
    # ------------------------------------------------------------------ #

    with pd.ExcelWriter(
        output_excel,
        engine="openpyxl",
        mode="a",
        if_sheet_exists="replace"
    ) as writer:

        for dist in DISTRIBUTION_COLUMNS:

            rows = []


            for r_id in reservoir_ids:

                vals = (
                    df.loc[
                        df["Fixed-Reservoir Nr."] == r_id,
                        dist
                    ]
                    .dropna()
                    .values
                )


                if len(vals) == 0:

                    min_r2 = np.nan
                    max_r2 = np.nan
                    var_r2 = np.nan

                elif len(vals) == 1:

                    min_r2 = np.min(vals)
                    max_r2 = np.max(vals)
                    var_r2 = np.nan

                else:

                    min_r2 = np.min(vals)
                    max_r2 = np.max(vals)

                    var_r2 = np.var(
                        vals,
                        ddof=1
                    )


                rows.append({

                    "Fixed-Reservoir Nr.": r_id,

                    "Min R2": min_r2,

                    "Max R2": max_r2,

                    "Variance": var_r2

                })


            # ---------------------------------------------------------- #
            # Create per-distribution DataFrame
            # ---------------------------------------------------------- #

            df_stats = pd.DataFrame(
                rows
            )


            # ---------------------------------------------------------- #
            # Excel sheet name
            # ---------------------------------------------------------- #

            sheet_name = (
                f"{dist}_minmax"
            )[:31]


            # ---------------------------------------------------------- #
            # Save sheet
            # ---------------------------------------------------------- #

            df_stats.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )


    print(
        f"Min/Max variance sheets saved → {output_excel}"
    )