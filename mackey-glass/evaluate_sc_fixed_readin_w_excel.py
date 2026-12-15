"""
Evaluation: Fixed Read-In | Variable Reservoir (Mackey-Glass) for specified SC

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
SET_CONSTRAINT = "3"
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
fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(len(DISTRIBUTIONS))
width = 0.35

for i, (label, source, hatch) in enumerate([
    ("Read-in (between)", readin_effect, ""),
    ("Reservoir (within)", reservoir_effect, "///"),
]):
    totals = np.array([
        readin_effect[d] + reservoir_effect[d]
        for d in DISTRIBUTIONS
    ])

    vals = np.array([source[d] for d in DISTRIBUTIONS])

    frac = np.where(totals > 0, vals / totals * 100, 0)

    ax.bar(
        x + (i - 0.5) * width,
        frac,
        width=width,
        alpha=0.85 if i == 0 else 0.5,
        hatch=hatch,
        label=label,
        color=[DIST_COLORS[d] for d in DISTRIBUTIONS],
        edgecolor="white"
    )

ax.set_xticks(x)
ax.set_xticklabels([DIST_LABELS[d] for d in DISTRIBUTIONS])
ax.set_ylabel("Variance explained (%)")
ax.set_ylim(0, 100)
ax.axhline(50, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
ax.set_title(f"SC{SET_CONSTRAINT} Fixed-Read-in set — Variance decomposition: read-in vs. reservoir weights\n"
             "solid fill = read-in effect | hatched = reservoir effect")

legend_handles = [
    mpatches.Patch(
        facecolor="dimgray",   
        alpha=0.9,
        label="Read-in effect (between)"
    ),
    mpatches.Patch(
        facecolor="0.6",   # lighter for contrast
        hatch="///",
        edgecolor="white",
        alpha=0.7,
        label="Reservoir effect (within)"
    ),
]
#ax.legend(framealpha=0.9)
ax.legend(handles=legend_handles, framealpha=0.9)

ax.legend(handles=legend_handles, framealpha=0.9)
plt.tight_layout()

plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_variance_decomposition.png"), dpi=150)
plt.savefig(os.path.join(RESULTS_DIR, "sc"+SET_CONSTRAINT+"_variance_decomposition.pdf"))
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
# Build Excel table: R² per (read-in, reservoir, distribution)
# ------------------------------------------------------------------ #
# ------------------------------------------------------------------ #

if EXCEL_WISHED:

    import pandas as pd

    rows = []

    for dist in DISTRIBUTIONS:
        for oid in outer_ids:
            scores = r2_data[dist][oid]      # one value per reservoir

            for reservoir_id, r2 in enumerate(scores):
                rows.append({
                    "Fixed-Readin Nr.": oid,
                    "Reservoir Nr.": reservoir_id,
                    dist: r2
                })

    df_long = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Pivot
    # ------------------------------------------------------------------ #

    df_wide = df_long.pivot_table(
        index=["Fixed-Readin Nr.", "Reservoir Nr."],
        values=DISTRIBUTIONS,
        aggfunc="first"
    ).reset_index()

    df_wide = df_wide.rename(columns={
        "uniform": "Uniform",
        "gaussian": "Gaussian",
        "double_gaussian": "Double Gaussian",
        "laplace": "Laplace",
        "power_law": "Power-Law",
    })

    excel_path = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_fixed-readin.xlsx"
    )

    df_wide.to_excel(excel_path, index=False)

    print(f"Saved Excel → {excel_path}")

    # ------------------------------------------------------------------ #
    # Variance summary
    # ------------------------------------------------------------------ #

    import pandas as pd
    import numpy as np
    import os

    input_excel = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_fixed-readin.xlsx"
    )

    df = pd.read_excel(input_excel)
    df.columns = df.columns.str.strip()

    DISTRIBUTION_COLUMNS = [
        "Uniform",
        "Gaussian",
        "Double Gaussian",
        "Laplace",
        "Power-Law"
    ]

    for col in DISTRIBUTION_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    output_excel = os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_variance_fixed-readin.xlsx"
    )

    summary_rows = []

    for dist in DISTRIBUTION_COLUMNS:

        # ----------------------------------------------------------
        # Reservoir effect (within read-ins)
        # ----------------------------------------------------------

        within_vars = []

        for readin_id in df["Fixed-Readin Nr."].unique():

            vals = df.loc[
                df["Fixed-Readin Nr."] == readin_id,
                dist
            ].dropna().values

            if len(vals) > 1:
                v_within = np.var(vals)
            else:
                v_within = np.nan

            within_vars.append(v_within)

        v_reservoir = np.nanmean(within_vars)

        # ----------------------------------------------------------
        # Read-in effect (across read-ins)
        # ----------------------------------------------------------

        readin_means = df.groupby("Fixed-Readin Nr.")[dist].mean()

        v_readin = np.var(readin_means.values)

        # ----------------------------------------------------------
        # Remaining statistics
        # ----------------------------------------------------------

        mean_r2 = np.mean(df[dist].dropna())

        v_total = np.var(df[dist].dropna())

        v_interaction = v_total - v_readin - v_reservoir

        alpha = (
            v_reservoir / (v_reservoir + v_readin)
            if (v_reservoir + v_readin) > 0
            else np.nan
        )

        summary_rows.append({
            "Distribution": dist,
            "Mean R2": mean_r2,
            "V_readin (across)": v_readin,
            "V_reservoir (within)": v_reservoir,
            "V_interaction": v_interaction,
            "V_total": v_total,
            "alpha": alpha
        })

    df_summary = pd.DataFrame(summary_rows)

    df_summary.to_excel(output_excel, index=False)

    print(f"Variance summary saved → {output_excel}")

    # ------------------------------------------------------------------ #
    # Per-read-in statistics
    # ------------------------------------------------------------------ #

    with pd.ExcelWriter(
        output_excel,
        engine="openpyxl",
        mode="a",
        if_sheet_exists="replace"
    ) as writer:

        for dist in DISTRIBUTION_COLUMNS:

            rows = []

            for readin_id in df["Fixed-Readin Nr."].unique():

                vals = df.loc[
                    df["Fixed-Readin Nr."] == readin_id,
                    dist
                ].dropna().values

                if len(vals) == 0:
                    min_r2 = np.nan
                    max_r2 = np.nan
                    var_r2 = np.nan
                else:
                    min_r2 = np.min(vals)
                    max_r2 = np.max(vals)
                    var_r2 = np.var(vals)

                rows.append({
                    "Fixed-Readin Nr.": readin_id,
                    "Min R2": min_r2,
                    "Max R2": max_r2,
                    "Variance": var_r2
                })

            df_stats = pd.DataFrame(rows)

            sheet_name = f"{dist}_minmax"[:31]

            df_stats.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

    print(f"Min/Max variance sheets saved → {output_excel}")