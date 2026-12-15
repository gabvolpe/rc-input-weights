"""
Evaluation: Fixed Read-In | Variable Reservoir (NARMA10) for specified SC

Loads results from narma10/outputs/, computes R² scores per
(reservoir, read-in sample, distribution), and produces a grouped violin
plot showing per-reservoir score distributions coloured by distribution.

Please specify which set constraint (SC1, SC2, or SC3) you want to evaluate by inizializing the following variable SET_CONSTRAINT (e.g. "1" for SC1).

This evaluation script is structurally slightly different from the others, in order to match the NARMA-10 generated .npy shapes.
"""

"""
Evaluation: Fixed Read-In | Variable Reservoir (NARMA10)

Corrected for actual saved structure:

sc1_ground_truth.npy:
    shape (400,10)

sc1_timeseries_{dist}.npy:
    rows:
       (outer_id, inner_id, pred)

where:
    pred.shape == (10,)

Thus evaluation is done against one matching GT sequence:
    gt[0]
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score


# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
SET_CONSTRAINT="1"

RESULTS_DIR=os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-readin"
)

WASHOUT=0

EXCEL_WISHED = True

DISTRIBUTIONS=[
    "uniform",
    "gaussian",
    "double_gaussian",
    "laplace",
    "power_law"
]


DIST_LABELS={
    "uniform":"Uniform",
    "gaussian":"Gaussian",
    "double_gaussian":"Double Gaussian",
    "laplace":"Laplace",
    "power_law":"Power Law"
}


DIST_COLORS={
    "uniform":"steelblue",
    "gaussian":"seagreen",
    "double_gaussian":"darkorange",
    "laplace":"mediumpurple",
    "power_law":"crimson"
}



# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
gt=np.load(

    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_ground_truth.npy"
    ),

    allow_pickle=True

)

# correct GT shape -> (10,)
gt=np.asarray(
    gt[0]
).reshape(-1)


preds={

    d:np.load(

        os.path.join(
            RESULTS_DIR,
            f"sc{SET_CONSTRAINT}_timeseries_{d}.npy"
        ),

        allow_pickle=True

    )

    for d in DISTRIBUTIONS
}


print("Loaded:")
print("GT:",gt.shape)

for d in DISTRIBUTIONS:
    print(
        d,
        preds[d].shape
    )



# ------------------------------------------------------------
# OUTER IDS
# ------------------------------------------------------------
outer_ids=np.unique(
    [row[0] for row in preds[DISTRIBUTIONS[0]]]
).astype(int)



# ------------------------------------------------------------
# R² COMPUTATION
# ------------------------------------------------------------
r2_data={
    d:{} for d in DISTRIBUTIONS
}


for d in DISTRIBUTIONS:

    rows=preds[d]

    for oid in outer_ids:

        these=[

            row for row in rows

            if row[0]==oid

        ]

        scores=[]

        for row in these:

            pred=np.asarray(
                row[2]
            ).reshape(-1)

            scores.append(

                r2_score(
                    gt,
                    pred,
                    washout=WASHOUT
                )

            )

        r2_data[d][oid]=np.array(
            scores
        )



# ------------------------------------------------------------
# VIOLIN PLOT
# ------------------------------------------------------------
n_dists=len(DISTRIBUTIONS)
n_outer=len(outer_ids)

group_gap=3
group_w=n_dists+group_gap

fig,ax=plt.subplots(
    figsize=(max(
        8,
        1.5*n_outer*n_dists
    ),5)
)


for j,dist in enumerate(
    DISTRIBUTIONS
):

    positions=[
        i*group_w+j
        for i in range(n_outer)
    ]

    vals=[

        r2_data[dist][oid]

        for oid in outer_ids

    ]

    vp=ax.violinplot(
        vals,
        positions=positions,
        widths=.8,
        showmedians=True,
        showextrema=True
    )

    c=DIST_COLORS[dist]

    for pc in vp["bodies"]:

        pc.set_facecolor(c)
        pc.set_alpha(.6)

    for part in (
        "cmedians",
        "cmaxes",
        "cmins",
        "cbars"
    ):
        vp[part].set_color(c)


centers=[
    i*group_w+(n_dists-1)/2
    for i in range(n_outer)
]


ax.set_xticks(
    centers
)

ax.set_xticklabels(
    [
        f"Read-in {i}"
        for i in outer_ids
    ]
)

ax.set_ylabel("R²")

ax.set_title(
    f"SC{SET_CONSTRAINT} Fixed Read-In\n"
    "R² across reservoirs"
)


legend=[

    mpatches.Patch(
        color=DIST_COLORS[d],
        label=DIST_LABELS[d]
    )

    for d in DISTRIBUTIONS

]

ax.legend(
    handles=legend
)


all_r2=np.concatenate([

    vals

    for d in DISTRIBUTIONS
    for vals in r2_data[d].values()

])


ax.set_ylim(
    all_r2.min()-0.01*abs(
        all_r2.min()
    ),
    1.0
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_violin.png"
    ),
    dpi=150
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_r2_violin.pdf"
    )
)

plt.show()

print(
    "Saved violin plot"
)



# ------------------------------------------------------------
# BEST PREDICTIONS
# ------------------------------------------------------------
best_preds={}


for d in DISTRIBUTIONS:

    ts=np.array([

        np.asarray(
            row[2]
        ).reshape(-1)

        for row in preds[d]

    ])


    scores=np.array([

        r2_score(
            gt,
            t,
            washout=WASHOUT
        )

        for t in ts

    ])


    best_idx=np.argmax(
        scores
    )


    best_preds[d]={

        "best":ts[best_idx],

        "score":scores[best_idx],

        "median":np.median(
            ts,
            axis=0
        ),

        "lo":ts.min(axis=0),

        "hi":ts.max(axis=0)

    }



t=np.arange(
    len(gt)
)


fig,ax=plt.subplots(
    figsize=(12,4)
)

ax.plot(
    t,
    gt,
    color="black",
    label="Ground truth"
)


for d in DISTRIBUTIONS:

    c=DIST_COLORS[d]

    r=best_preds[d]

    ax.fill_between(
        t,
        r["lo"],
        r["hi"],
        alpha=.15,
        color=c
    )

    ax.plot(
        t,
        r["median"],
        linestyle="--",
        color=c
    )

    ax.plot(
        t,
        r["best"],
        color=c,
        label=f"{DIST_LABELS[d]} ({r['score']:.3f})"
    )


ax.legend(
    fontsize=8
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_best_predictions.png"
    ),
    dpi=150
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_best_predictions.pdf"
    )
)

plt.show()

print(
    "Saved best predictions"
)



# ------------------------------------------------------------
# VARIANCE DECOMPOSITION
# ------------------------------------------------------------
readin_effect = {}      # variance BETWEEN read-in sets
reservoir_effect = {}   # variance WITHIN read-in sets

for d in DISTRIBUTIONS:

    # mean performance per read-in set (averaged over reservoirs)
    outer_means = np.array([
        r2_data[d][oid].mean()
        for oid in outer_ids
    ])

    # variability across read-in sets
    readin_effect[d] = outer_means.var()

    # variability across reservoirs within each read-in
    outer_vars = np.array([
        r2_data[d][oid].var()
        for oid in outer_ids
    ])

    reservoir_effect[d] = outer_vars.mean()


# ------------------------------------------------------------
# PLOT VARIANCE DECOMPOSITION (MATCHED STYLE)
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

    vals = np.array([
        source[d]
        for d in DISTRIBUTIONS
    ])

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

ax.axhline(
    50,
    color="black",
    linewidth=0.8,
    linestyle="--",
    alpha=0.4
)

ax.set_title(
    f"SC{SET_CONSTRAINT} Fixed-Read-in — Variance decomposition: read-in vs. reservoir\n"
    "solid fill = read-in effect | hatched = reservoir effect"
)


# ------------------------------------------------------------
# LEGEND (EXACT STYLE AS REQUESTED)
# ------------------------------------------------------------
legend_handles = [
    mpatches.Patch(
        facecolor="dimgray",
        alpha=0.9,
        label="Read-in effect (between)"
    ),
    mpatches.Patch(
        facecolor="0.6",
        hatch="///",
        edgecolor="white",
        alpha=0.7,
        label="Reservoir effect (within)"
    ),
]

ax.legend(handles=legend_handles, framealpha=0.9)


plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_variance_decomposition.png"
    ),
    dpi=150
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_variance_decomposition.pdf"
    )
)

plt.show()

print("Saved variance plot")


# ------------------------------------------------------------
# HEATMAP
# ------------------------------------------------------------
n_inner=max(

    len(
        r2_data[DISTRIBUTIONS[0]][oid]
    )

    for oid in outer_ids

)


fig,axes=plt.subplots(
    1,
    len(DISTRIBUTIONS),
    figsize=(15,6),
    sharey=True
)


all_vals=np.concatenate([

    r2_data[d][oid]

    for d in DISTRIBUTIONS
    for oid in outer_ids

])


vmin=all_vals.min()
vmax=1.0


for ax,d in zip(
    axes,
    DISTRIBUTIONS
):

    mat=np.full(
        (
            len(outer_ids),
            n_inner
        ),
        np.nan
    )

    for i,oid in enumerate(
        outer_ids
    ):

        vals=r2_data[d][oid]

        mat[i,:len(vals)]=vals


    im=ax.imshow(
        mat,
        aspect="auto",
        cmap="RdYlGn",
        vmin=vmin,
        vmax=vmax
    )


    ax.set_title(
        DIST_LABELS[d]
    )

    ax.set_xlabel(
        "Reservoir"
    )


axes[0].set_ylabel(
    "Read-in"
)


fig.colorbar(
    im,
    ax=axes[-1],
    label="R²"
)


plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_heatmap.png"
    ),
    dpi=150
)

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        f"sc{SET_CONSTRAINT}_heatmap.pdf"
    )
)

plt.show()

print(
    "Saved heatmap"
)

print(
    "DONE"
)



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