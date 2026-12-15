import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# ==========================================================
# INPUT / OUTPUT
# ==========================================================

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "variances-alphas"
)

OUTPUT_PDF = os.path.join(
    RESULTS_DIR,
    "Fig-variance-decomposition.pdf"
)

OUTPUT_PNG = os.path.join(
    RESULTS_DIR,
    "Fig-variance-decomposition.png"
)


# ==========================================================
# TASKS AND CONSTRAINTS
# ==========================================================

tasks = {
    "sin": "Sin-to-Cos$^2$",
    "mg": "Mackey-Glass",
    "lor": "Lorenz"
}

constraints = [
    "sc1",
    "sc2",
    "sc3"
]

distributions = [
    "Uniform",
    "Gaussian",
    "Double Gaussian",
    "Laplace",
    "Power-Law"
]

distribution_labels = {
    "Uniform": "U",
    "Gaussian": "G",
    "Double Gaussian": "DG",
    "Laplace": "L",
    "Power-Law": "PL"
}


# ==========================================================
# COLORS
# ==========================================================

color_readin = "steelblue"
color_reservoir = "#E57373"
color_interaction = "#E1AD01"
color_interaction_hatch = "#8A6800"


# ==========================================================
# READ ALPHA VALUES
# ==========================================================

alpha_data = {}

for task_key, task_label in tasks.items():

    alpha_data[task_key] = {}

    for sc in constraints:

        filename = f"{sc}_variance_combined_{task_key}.xlsx"

        filepath = os.path.join(
            RESULTS_DIR,
            filename
        )

        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"Could not find input file:\n{filepath}"
            )

        df = pd.read_excel(filepath)

        required_columns = [
            "Distribution",
            "alpha_readin",
            "alpha_reservoir",
            "alpha_interaction"
        ]

        missing_columns = [
            col
            for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {filename}: "
                f"{missing_columns}"
            )

        alpha_data[task_key][sc] = {}

        for distribution in distributions:

            row = df.loc[
                df["Distribution"] == distribution
            ]

            if row.empty:
                raise ValueError(
                    f"Distribution '{distribution}' "
                    f"not found in {filename}"
                )

            row = row.iloc[0]

            # --------------------------------------------------
            # ORIGINAL SIGNED ALPHA VALUES
            # --------------------------------------------------

            alpha_readin = float(row["alpha_readin"])
            alpha_reservoir = float(row["alpha_reservoir"])
            alpha_interaction = float(row["alpha_interaction"])

            original = np.array([
                alpha_readin,
                alpha_reservoir,
                alpha_interaction
            ])

            # --------------------------------------------------
            # CHECK ORIGINAL DECOMPOSITION
            # --------------------------------------------------

            alpha_sum = original.sum()

            if not np.isclose(
                alpha_sum,
                1.0,
                atol=1e-6
            ):
                print(
                    f"WARNING: alpha values do not sum to 1 "
                    f"for {task_key}, {sc}, {distribution}: "
                    f"{alpha_sum:.9f}"
                )

            # --------------------------------------------------
            # NORMALIZED MAGNITUDE
            #
            # This is ONLY for visualization.
            #
            # It preserves the magnitude of each estimated
            # component while removing the sign so that all
            # displayed contributions lie in [0, 1].
            # --------------------------------------------------

            absolute_values = np.abs(original)

            absolute_sum = absolute_values.sum()

            if absolute_sum == 0:
                normalized_magnitude = np.zeros(3)

            else:
                normalized_magnitude = (
                    absolute_values / absolute_sum
                )

            alpha_data[task_key][sc][distribution] = {

                # Original signed estimates
                "readin": alpha_readin,
                "reservoir": alpha_reservoir,
                "interaction": alpha_interaction,

                # Visualization values
                "readin_mag": normalized_magnitude[0],
                "reservoir_mag": normalized_magnitude[1],
                "interaction_mag": normalized_magnitude[2]
            }


# ==========================================================
# FIGURE
# ==========================================================

fig, axes = plt.subplots(
    nrows=len(tasks),
    ncols=len(constraints),
    figsize=(11, 9),
    sharex=True,
    sharey=True
)


# ==========================================================
# PLOT NORMALIZED MAGNITUDES
# ==========================================================

for i, (task_key, task_label) in enumerate(tasks.items()):

    for j, sc in enumerate(constraints):

        ax = axes[i, j]

        x = np.arange(len(distributions))

        for k, distribution in enumerate(distributions):

            values = alpha_data[task_key][sc][distribution]

            # --------------------------------------------------
            # NORMALIZED MAGNITUDES
            # --------------------------------------------------

            alpha_readin = values["readin_mag"]
            alpha_reservoir = values["reservoir_mag"]
            alpha_interaction = values["interaction_mag"]

            # --------------------------------------------------
            # READ-IN
            # --------------------------------------------------

            bottom = 0.0

            ax.bar(
                x[k],
                alpha_readin,
                width=0.65,
                bottom=bottom,
                color=color_readin,
                edgecolor="none",
                linewidth=0,
                zorder=2
            )

            bottom += alpha_readin

            # --------------------------------------------------
            # RESERVOIR
            # --------------------------------------------------

            ax.bar(
                x[k],
                alpha_reservoir,
                width=0.65,
                bottom=bottom,
                color=color_reservoir,
                edgecolor="none",
                linewidth=0,
                zorder=3
            )

            bottom += alpha_reservoir

            # --------------------------------------------------
            # INTERACTION
            # --------------------------------------------------

            ax.bar(
                x[k],
                alpha_interaction,
                width=0.65,
                bottom=bottom,
                color=color_interaction,
                edgecolor=color_interaction_hatch,
                linewidth=0,
                hatch="///",
                zorder=2
            )

            # --------------------------------------------------
            # CHECK NORMALIZED SUM
            # --------------------------------------------------

            normalized_sum = (
                alpha_readin
                + alpha_reservoir
                + alpha_interaction
            )

            if not np.isclose(
                normalized_sum,
                1.0,
                atol=1e-10
            ):
                print(
                    f"WARNING: normalized values do not sum "
                    f"to 1 for {task_key}, {sc}, "
                    f"{distribution}: {normalized_sum:.9f}"
                )

        # ======================================================
        # AXIS FORMATTING
        # ======================================================

        ax.set_ylim(0, 1.05)

        ax.set_xticks(x)

        ax.set_xticklabels(
            [
                distribution_labels[d]
                for d in distributions
            ],
            fontsize=8
        )

        ax.tick_params(
            axis="y",
            labelsize=8
        )

        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3
        )

        if j == 0:
            ax.set_ylabel(
                task_label,
                fontsize=10
            )

        if i == 0:
            ax.set_title(
                sc.upper(),
                fontsize=12
            )


# ==========================================================
# Y-AXIS LABEL
# ==========================================================
'''
fig.supylabel(
    "Normalized magnitude of estimated contribution",
    fontsize=11,
    x=0.02
)
'''

# ==========================================================
# LEGEND
# ==========================================================

handles = [
    Patch(
        facecolor=color_readin,
        edgecolor="none",
        linewidth=0,
        label=r"$\tilde{\alpha}_{\mathrm{read\text{-}in}}$"
    ),
    Patch(
        facecolor=color_reservoir,
        edgecolor="none",
        linewidth=0,
        label=r"$\tilde{\alpha}_{\mathrm{reservoir}}$"
    ),
    Patch(
        facecolor=color_interaction,
        edgecolor=color_interaction_hatch,
        hatch="///",
        linewidth=0,
        label=r"$\tilde{\alpha}_{\mathrm{interaction}}$"
    )
]

fig.legend(
    handles=handles,
    loc="lower center",
    ncol=3,
    fontsize=11,
    frameon=False,
    bbox_to_anchor=(0.5, 0.02)
)


# ==========================================================
# DISTRIBUTION LEGEND
# ==========================================================

distribution_handles = [
    Patch(
        facecolor="none",
        edgecolor="none",
        label="U = Uniform"
    ),
    Patch(
        facecolor="none",
        edgecolor="none",
        label="G = Gaussian"
    ),
    Patch(
        facecolor="none",
        edgecolor="none",
        label="DG = Double Gaussian"
    ),
    Patch(
        facecolor="none",
        edgecolor="none",
        label="L = Laplace"
    ),
    Patch(
        facecolor="none",
        edgecolor="none",
        label="PL = Power Law"
    )
]

fig.legend(
    handles=distribution_handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.055),
    ncol=5,
    fontsize=10,
    frameon=False,
    handlelength=0,
    handletextpad=0.0,
    columnspacing=0.8
)


# ==========================================================
# LAYOUT
# ==========================================================

plt.subplots_adjust(
    top=0.90,
    bottom=0.14,
    hspace=0.35,
    wspace=0.15
)


# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    OUTPUT_PDF,
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    OUTPUT_PNG,
    dpi=300,
    bbox_inches="tight"
)

plt.show()