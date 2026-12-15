"""
Evaluation: Fixed Read-In | Variable Reservoir (sin-to-cos2) for specified SC

Loads SC outputs from:
    outputs/fixed-readin/

Computes:
- R² per (read-in set, reservoir, distribution)
- Violin plot grouped by read-in (outer)
- Best prediction plots
- Variance decomposition (read-in vs reservoir)

Please specify which set constraint (SC1, SC2, or SC3) you want to evaluate by inizializing the following variable SET_CONSTRAINT (e.g. "1" for SC1).
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score

# ------------------------------------------------------------
# PATH
# ------------------------------------------------------------
EXCEL_WISHED = True # R^2 and variance related computations saved in Excel files
SET_CONSTRAINT = "2"
RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-readin"
)

WASHOUT = 0

DISTRIBUTIONS = [
    "uniform",
    "gaussian",
    "double_gaussian",
    "laplace",
    "power_law",
]

DIST_LABELS = {
    "uniform": "Uniform",
    "gaussian": "Gaussian",
    "double_gaussian": "Double Gaussian",
    "laplace": "Laplace",
    "power_law": "Power Law",
}

DIST_COLORS = {
    "uniform": "steelblue",
    "gaussian": "seagreen",
    "double_gaussian": "darkorange",
    "laplace": "mediumpurple",
    "power_law": "crimson",
}

# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
gt_path = os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_ground_truth.npy")
gt = np.load(gt_path)[:, 0]

preds = {
    d: np.load(os.path.join(RESULTS_DIR, f"sc{SET_CONSTRAINT}_timeseries_{d}.npy"))
    for d in DISTRIBUTIONS
}

print("Loaded:")
print("GT:", gt.shape)
for d in DISTRIBUTIONS:
    print(d, preds[d].shape)

# ------------------------------------------------------------
# IDS (outer = read-in, inner = reservoir)
# ------------------------------------------------------------
outer_ids = np.unique(preds[DISTRIBUTIONS[0]][:, 0]).astype(int)

# ------------------------------------------------------------
# R² COMPUTATION
# ------------------------------------------------------------
r2_data = {d: {} for d in DISTRIBUTIONS}

for d in DISTRIBUTIONS:
    data = preds[d]

    for oid in outer_ids:
        rows = data[data[:, 0] == oid]

        scores = np.array([
            r2_score(gt, row[2:], washout=WASHOUT)
            for row in rows
        ])

        r2_data[d][oid] = scores

# ------------------------------------------------------------
# VIOLIN PLOT (outer = read-in, inner = reservoirs)
# ------------------------------------------------------------
n_dists = len(DISTRIBUTIONS)
n_outer = len(outer_ids)

group_gap = 3
group_w = n_dists + group_gap

fig, ax = plt.subplots(figsize=(max(8, 1.5 * n_outer * n_dists), 5))

for j, dist in enumerate(DISTRIBUTIONS):
    positions = [i * group_w + j for i in range(n_outer)]
    score_lists = [r2_data[dist][oid] for oid in outer_ids]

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

centers = [i * group_w + (n_dists - 1) / 2 for i in range(n_outer)]
ax.set_xticks(centers)
ax.set_xticklabels([f"Read-in set {i}" for i in outer_ids])

ax.set_ylabel("R²")
ax.set_title(
    f"SC{SET_CONSTRAINT} Fixed-Read-in — R² per read-in distribution and reservoirs\n"
    f"(washout = {WASHOUT} timesteps, outer trials shown as violins)"
)

ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.4)

legend = [
    mpatches.Patch(color=DIST_COLORS[d], label=DIST_LABELS[d], alpha=0.6)
    for d in DISTRIBUTIONS
]
ax.legend(handles=legend, loc="lower right", framealpha=0.9)

all_r2 = np.concatenate([
    scores for dist in DISTRIBUTIONS for scores in r2_data[dist].values()
])
r2_min = all_r2.min()
ax.set_ylim(bottom=r2_min - 0.01 * abs(r2_min), top=1.0)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_violin.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_violin.pdf"))
plt.show()

print("Saved violin plot")

# ------------------------------------------------------------
# BEST PREDICTIONS
# ------------------------------------------------------------
best_preds = {}

for d in DISTRIBUTIONS:
    data = preds[d]
    ts = data[:, 2:]

    scores = np.array([
        r2_score(gt, row, washout=WASHOUT)
        for row in ts
    ])

    best_idx = np.argmax(scores)

    best_preds[d] = {
        "best": ts[best_idx],
        "score": scores[best_idx],
        "median": np.median(ts, axis=0),
        "lo": ts.min(axis=0),
        "hi": ts.max(axis=0),
    }

t = np.arange(len(gt))[WASHOUT:]
gt_plot = gt[WASHOUT:]

fig, ax = plt.subplots(figsize=(12, 4))

ax.plot(t, gt_plot, color="black", linewidth=1.5, label="Ground truth")

for d in DISTRIBUTIONS:
    color = DIST_COLORS[d]
    dres = best_preds[d]

    ax.fill_between(t, dres["lo"][WASHOUT:], dres["hi"][WASHOUT:], alpha=0.15, color=color)
    ax.plot(t, dres["median"][WASHOUT:], linestyle="--", color=color, alpha=0.7)
    ax.plot(t, dres["best"][WASHOUT:], color=color,
            label=f"{DIST_LABELS[d]} (best {dres['score']:.3f})")

ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Read-in — Ground truth vs. predictions per distribution\n"
             "solid: best | dashed: median | shaded: full range")
ax.set_xlabel("Timestep")
ax.set_ylabel("Output")
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_best_predictions.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_best_prediction.pdf"))
plt.show()

print("Saved best prediction plot")

# ------------------------------------------------------------
# VARIANCE DECOMPOSITION (CORRECTED)
# ------------------------------------------------------------
# ------------------------------------------------------------------ #
# Variance decomposition:  read-in vs. reservoir contribution
#
# One-way ANOVA decomposition per distribution:
#   var_between — variance of per-read-in mean R² across read-ins
#                 (how much the read-in choice shifts average performance)
#   var_within  — mean of per-read-in R² variances across inner trials
#                 (how much the reservoir choice shift performance for a
#                  fixed read-in set)
# Both are normalised to their sum so the bars reach 100%.
# ------------------------------------------------------------------ #

from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb

def lighten_color(color, alpha):
    rgb = np.array(to_rgb(color))
    return tuple(alpha * rgb + (1 - alpha) * np.ones(3))

readin_effect = {}      # variance BETWEEN read-in sets
reservoir_effect = {}   # variance WITHIN read-in sets

for d in DISTRIBUTIONS:

    # mean performance per read-in set (averaged over reservoirs)
    outer_means = np.array([r2_data[d][oid].mean() for oid in outer_ids])

    # variability across read-in sets
    readin_effect[d] = outer_means.var()

    # variability across reservoirs within each read-in
    outer_vars = np.array([r2_data[d][oid].var() for oid in outer_ids])
    reservoir_effect[d] = outer_vars.mean()

# ------------------------------------------------------------
# PLOT VARIANCE DECOMPOSITION
# ------------------------------------------------------------

# ------------------------------------------------------------
# Finite-sampling-corrected variance components
#
# Fixed-Read-in (FI) experiment:
# N = 50 fixed read-in matrices
# M = 100 random reservoir realizations per read-in
#
# B_I      = variance of read-in-specific sample means
# T_R      = average within-read-in sample variance
# V_readin = B_I - T_R / M
#
# T_R includes the reservoir and interaction contributions.
# ------------------------------------------------------------

N_OUTER = 50
M_INNER = 100

readin_effect = {}      # variance BETWEEN read-in sets
reservoir_effect = {}   # variance WITHIN read-in sets

for d in DISTRIBUTIONS:

    # Check number of fixed read-in matrices
    if len(outer_ids) != N_OUTER:
        raise ValueError(
            f"{d}: expected {N_OUTER} fixed read-in matrices, "
            f"but found {len(outer_ids)}."
        )

    # Check number and validity of reservoir realizations
    for oid in outer_ids:

        scores = r2_data[d][oid]

        if len(scores) != M_INNER:
            raise ValueError(
                f"{d}, read-in {oid}: expected {M_INNER} "
                f"reservoir realizations, but found {len(scores)}."
            )

        if not np.all(np.isfinite(scores)):
            raise ValueError(
                f"{d}, read-in {oid}: non-finite R² scores."
            )

    # --------------------------------------------------------
    # Mean performance per fixed read-in matrix
    # --------------------------------------------------------

    outer_means = np.array([
        np.mean(r2_data[d][oid])
        for oid in outer_ids
    ])

    # --------------------------------------------------------
    # Between-read-in sample variance
    # --------------------------------------------------------

    B_I = np.var(outer_means, ddof=1)

    # --------------------------------------------------------
    # Within-read-in sample variances
    # --------------------------------------------------------

    outer_vars = np.array([
        np.var(r2_data[d][oid], ddof=1)
        for oid in outer_ids
    ])

    # Average within-read-in sample variance
    T_R = np.mean(outer_vars)

    # --------------------------------------------------------
    # Finite-sampling-corrected read-in contribution
    # --------------------------------------------------------

    V_readin = B_I - T_R / M_INNER

    # Store variance components
    readin_effect[d] = V_readin
    reservoir_effect[d] = T_R

    # Check for negative variance estimates
    if V_readin < 0:
        print(
            f"WARNING: Negative corrected read-in variance "
            f"for {DIST_LABELS[d]}: {V_readin:.8e}"
        )

    print(
        f"{DIST_LABELS[d]}: "
        f"B_I = {B_I:.8e}, "
        f"T_R = {T_R:.8e}, "
        f"V_readin = {V_readin:.8e}"
    )


# ------------------------------------------------------------
# NORMALIZATION OF VARIANCE COMPONENTS
# ------------------------------------------------------------

totals = np.array([
    readin_effect[d] + reservoir_effect[d]
    for d in DISTRIBUTIONS
])

# Check that the estimated total variance is positive
for d, total in zip(DISTRIBUTIONS, totals):

    if not np.isfinite(total) or total <= 0:
        raise ValueError(
            f"Invalid total variance for {DIST_LABELS[d]}: "
            f"{total:.8e}"
        )

readin_frac = np.array([
    readin_effect[d]
    for d in DISTRIBUTIONS
]) / totals * 100

reservoir_frac = np.array([
    reservoir_effect[d]
    for d in DISTRIBUTIONS
]) / totals * 100

# Verify that both contributions sum to 100%
if not np.allclose(
    readin_frac + reservoir_frac,
    100.0,
    atol=1e-8
):
    raise ValueError(
        "Normalized variance contributions do not sum to 100%."
    )


# ------------------------------------------------------------
# FIGURE
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 4))

x = np.arange(len(DISTRIBUTIONS))
width = 0.40

for i, (label, frac, hatch) in enumerate([
    ("Read-in (between)", readin_frac, ""),
    ("Reservoir (within)", reservoir_frac, "///"),
]):

    ax.bar(
        x + (i - 0.5) * width,
        frac,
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
    fontsize=12
)

#ax.set_xlabel("Input-weight distribution", fontsize=15, labelpad=6)
ax.set_ylabel("Variance contribution (%)", fontsize=15, labelpad=6)

# ------------------------------------------------------------
# Y-axis limits
#
# Normally, both contributions lie between 0 and 100%.
# Extend the axis if finite-sampling correction produces
# negative estimates or contributions exceeding 100%.
# ------------------------------------------------------------

all_fractions = np.concatenate([
    readin_frac,
    reservoir_frac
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

# ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Read-in set — Variance decomposition: read-in vs. reservoir weights\n"
#              "solid fill = read-in effect | hatched = reservoir effect")


# ------------------------------------------------------------
# LEGEND
# ------------------------------------------------------------

legend_handles = [
    mpatches.Patch(
        facecolor=lighten_color("dimgray", 0.85),
        edgecolor="dimgray",
        linewidth=0.6,
        label="Read-in (between)"
    ),
    mpatches.Patch(
        facecolor=lighten_color("0.6", 0.30),
        hatch="///",
        edgecolor="dimgray",
        linewidth=0.6,
        label="Reservoir (within)"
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

print("Saved variance plot")

# ------------------------------------------------------------
# HEATMAP (outer × inner)
# ------------------------------------------------------------
n_inner = max(len(r2_data[DISTRIBUTIONS[0]][oid]) for oid in outer_ids)

fig, axes = plt.subplots(
    1, len(DISTRIBUTIONS),
    figsize=(3 * len(DISTRIBUTIONS), 3 + len(outer_ids)),
    sharey=True
)

all_vals = np.concatenate([
    r2_data[d][oid] for d in DISTRIBUTIONS for oid in outer_ids
])

vmin, vmax = all_vals.min(), 1.0

for ax, d in zip(axes, DISTRIBUTIONS):

    mat = np.full((len(outer_ids), n_inner), np.nan)

    for i, oid in enumerate(outer_ids):
        vals = r2_data[d][oid]
        mat[i, :len(vals)] = vals

    im = ax.imshow(mat, aspect="auto", vmin=vmin, vmax=vmax, cmap="RdYlGn")

    ax.set_title(DIST_LABELS[d], color=DIST_COLORS[d], fontsize=9)
    ax.set_xlabel("Reservoirs")
    ax.set_xticks(range(n_inner))
    #ax.set_xticklabels(range(1, n_inner + 1), fontsize=7)
    ax.set_xticklabels([])

axes[0].set_ylabel("Read-in samples")
axes[0].set_yticks(range(len(outer_ids)))
axes[0].set_yticklabels([f"R-in{oid}" for oid in outer_ids], fontsize=7)

fig.colorbar(im, ax=axes[-1], label="R²")
fig.suptitle(f"SC{SET_CONSTRAINT} — R² heatmap: each row = one read-in set, each column = one reservoir\n"
             "Row-to-row variation → read-in effect  |  Column-to-column variation → reservoir effect",
             fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_heatmap.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_r2_heatmap.pdf"))
plt.show()

print("Saved heatmap")


# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
# Number of outer and inner trials
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #

N_OUTER = 50     # Number of fixed read-in matrices
M_INNER = 100    # Number of random reservoir realizations per read-in


# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #
# Build Excel table: R² per (read-in, reservoir, distribution)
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

            for reservoir_id, r2 in enumerate(scores):

                rows.append({
                    "Fixed-Readin Nr.": oid,
                    "Reservoir Nr.": reservoir_id,
                    dist: r2
                })

    df_long = pd.DataFrame(rows)


    # ------------------------------------------------------------------ #
    # Pivot to required format
    # ------------------------------------------------------------------ #

    df_wide = df_long.pivot_table(
        index=[
            "Fixed-Readin Nr.",
            "Reservoir Nr."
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
        f"sc{SET_CONSTRAINT}_r2_fixed-readin_NEW.xlsx"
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
        f"sc{SET_CONSTRAINT}_r2_fixed-readin_NEW.xlsx"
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

    readin_ids = (
        df["Fixed-Readin Nr."]
        .dropna()
        .unique()
    )

    n_outer_actual = len(readin_ids)

    if n_outer_actual != N_OUTER:

        print(
            f"Warning: expected {N_OUTER} fixed read-ins, "
            f"but found {n_outer_actual}."
        )


    # ------------------------------------------------------------------ #
    # Check number of inner trials for every fixed read-in
    # ------------------------------------------------------------------ #

    for readin_id in readin_ids:

        n_inner_actual = (
            df.loc[
                df["Fixed-Readin Nr."] == readin_id,
                "Reservoir Nr."
            ]
            .nunique()
        )

        if n_inner_actual != M_INNER:

            print(
                f"Warning: fixed read-in {readin_id} contains "
                f"{n_inner_actual} reservoir realizations "
                f"instead of {M_INNER}."
            )


    # ------------------------------------------------------------------ #
    # Output Excel
    # ------------------------------------------------------------------ #

    output_excel = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_variance_fixed-readin_NEW.xlsx"
    )


    # ------------------------------------------------------------------ #
    # Compute fixed-read-in variance components
    # ------------------------------------------------------------------ #

    summary_rows = []


    for dist in DISTRIBUTION_COLUMNS:

        # -------------------------------------------------------------- #
        # Storage for read-in-specific quantities
        # -------------------------------------------------------------- #

        within_vars = []
        readin_means = []


        # -------------------------------------------------------------- #
        # Loop over fixed read-in matrices
        # -------------------------------------------------------------- #

        for readin_id in readin_ids:

            vals = (
                df.loc[
                    df["Fixed-Readin Nr."] == readin_id,
                    dist
                ]
                .dropna()
                .values
            )


            # ---------------------------------------------------------- #
            # Only calculate sample variance when at least two
            # reservoir realizations are available.
            # ---------------------------------------------------------- #

            if len(vals) > 1:

                # ------------------------------------------------------ #
                # Read-in-specific mean:
                #
                # \bar{Y}_i^{FI}
                # ------------------------------------------------------ #

                readin_mean = np.mean(vals)


                # ------------------------------------------------------ #
                # Within-read-in sample variance:
                #
                # S_{R,i}²
                #
                # This corresponds to the sample variance with
                # denominator M - 1.
                # ------------------------------------------------------ #

                within_var = np.var(
                    vals,
                    ddof=1
                )

                readin_means.append(
                    readin_mean
                )

                within_vars.append(
                    within_var
                )


        # -------------------------------------------------------------- #
        # T_R
        #
        # Average within-read-in sample variance:
        #
        # T_R = E_X1[
        #          Var_X2(E | X1)
        #       ]
        #
        # = V_reservoir + V_interaction
        # -------------------------------------------------------------- #

        if len(within_vars) > 0:

            T_R = np.mean(
                within_vars
            )

        else:

            T_R = np.nan


        # -------------------------------------------------------------- #
        # B_I
        #
        # Variance of the read-in-specific sample means:
        #
        # B_I =
        # 1/(N-1) sum_i
        # (
        #     \bar{Y}_i^{FI}
        #     -
        #     \bar{\bar{Y}}^{FI}
        # )²
        # -------------------------------------------------------------- #

        if len(readin_means) > 1:

            B_I = np.var(
                readin_means,
                ddof=1
            )

        else:

            B_I = np.nan


        # -------------------------------------------------------------- #
        # V_readin
        #
        # Finite-sampling-corrected read-in contribution:
        #
        # V_readin =
        # B_I - T_R / M
        #
        # The correction removes the variance caused by estimating
        # each read-in-specific mean from only M reservoir samples.
        # -------------------------------------------------------------- #

        if (
            np.isfinite(B_I)
            and np.isfinite(T_R)
            and M_INNER > 0
        ):

            V_readin = (
                B_I
                - T_R / M_INNER
            )

        else:

            V_readin = np.nan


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
        # V_total_FI
        #
        # Total sample variance of all R² observations in the
        # fixed-read-in experiment.
        #
        # This is the directly observed total variance in the FI
        # experiment.
        # -------------------------------------------------------------- #

        if len(all_values) > 1:

            V_total_FI = np.var(
                all_values,
                ddof=1
            )

        else:

            V_total_FI = np.nan


        # -------------------------------------------------------------- #
        # Store results
        #
        # Only quantities that can be calculated from the
        # fixed-read-in experiment are included.
        # -------------------------------------------------------------- #

        summary_rows.append({

            "Distribution": dist,

            "N_outer": N_OUTER,

            "M_inner": M_INNER,

            "Mean R2": mean_r2,

            "T_R": T_R,

            "B_I": B_I,

            "V_readin": V_readin,

            "V_total_FI": V_total_FI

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

        "T_R",

        "B_I",

        "V_readin",

        "V_total_FI"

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
    # Further Variance Sheets per Fixed Read-in
    # ------------------------------------------------------------------ #

    with pd.ExcelWriter(
        output_excel,
        engine="openpyxl",
        mode="a",
        if_sheet_exists="replace"
    ) as writer:

        for dist in DISTRIBUTION_COLUMNS:

            rows = []


            for readin_id in readin_ids:

                vals = (
                    df.loc[
                        df["Fixed-Readin Nr."] == readin_id,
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

                    "Fixed-Readin Nr.": readin_id,

                    "Min R2": min_r2,

                    "Max R2": max_r2,

                    "Variance": var_r2

                })


            # ---------------------------------------------------------- #
            # Create per-read-in DataFrame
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