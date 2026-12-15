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
    "lor": "Lorenz",
    "narma": "NARMA-10"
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

color_readin = "steelblue" #'#4C9F9A'
color_reservoir = '#E57373'#"#4C9F9A" #"steelblue"
color_interaction = "#E1AD01"


# ==========================================================
# VISUAL GAP BETWEEN CONTRIBUTIONS
# ==========================================================

# This is purely a visual separation.
# The actual alpha values are NOT modified.
gap = 0.008


# ==========================================================
# READ ALPHA VALUES DIRECTLY FROM EXCEL FILES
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

            alpha_data[task_key][sc][distribution] = {
                "readin": row["alpha_readin"],
                "reservoir": row["alpha_reservoir"],
                "interaction": row["alpha_interaction"]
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
# PLOT STACKED BARS
# ==========================================================

for i, (task_key, task_label) in enumerate(tasks.items()):

    for j, sc in enumerate(constraints):

        ax = axes[i, j]

        x = np.arange(len(distributions))

        for k, distribution in enumerate(distributions):

            values = alpha_data[task_key][sc][distribution]

            alpha_readin = values["readin"]
            alpha_reservoir = values["reservoir"]
            alpha_interaction = values["interaction"]

            # ==================================================
            # READ-IN CONTRIBUTION
            # ==================================================

            bottom_readin = 0.0

            ax.bar(
                x[k],
                alpha_readin,
                width=0.65,
                bottom=bottom_readin,
                color=color_readin,

                # White border creates separation from the
                # contribution above.
                edgecolor="white",
                linewidth=3.0,

                zorder=2
            )


            # ==================================================
            # RESERVOIR CONTRIBUTION
            # ==================================================

            bottom_reservoir = alpha_readin

            ax.bar(
                x[k],
                alpha_reservoir,
                width=0.65,
                bottom=bottom_reservoir,
                color=color_reservoir,

                # Strong white outline separates the reservoir
                # contribution from both neighboring blocks.
                edgecolor="white",
                linewidth=3.0,

                zorder=4
            )

            # --------------------------------------------------
            # Additional dark boundary around the reservoir
            # contribution.
            #
            # This is especially useful when alpha_reservoir
            # is extremely small.
            # --------------------------------------------------

            if alpha_reservoir > 0:

                ax.plot(
                    [
                        x[k] - 0.65 / 2,
                        x[k] + 0.65 / 2
                    ],
                    [
                        bottom_reservoir,
                        bottom_reservoir
                    ],
                    color="black",
                    linewidth=0.8,
                    zorder=5
                )

                ax.plot(
                    [
                        x[k] - 0.65 / 2,
                        x[k] + 0.65 / 2
                    ],
                    [
                        bottom_reservoir + alpha_reservoir,
                        bottom_reservoir + alpha_reservoir
                    ],
                    color="black",
                    linewidth=0.8,
                    zorder=5
                )


            # ==================================================
            # INTERACTION CONTRIBUTION
            # ==================================================

            bottom_interaction = (
                alpha_readin
                + alpha_reservoir
            )

            ax.bar(
                x[k],
                alpha_interaction,
                width=0.65,
                bottom=bottom_interaction,
                color=color_interaction,

                # White border creates the visual gap between
                # reservoir and interaction.
                edgecolor="white",
                linewidth=3.0,

                hatch="///",

                zorder=2
            )


            # ==================================================
            # CHECK THAT THE DECOMPOSITION SUMS TO ONE
            # ==================================================

            alpha_sum = (
                alpha_readin
                + alpha_reservoir
                + alpha_interaction
            )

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
# LEGEND
# ==========================================================

handles = [
    Patch(
        facecolor=color_readin,
        edgecolor="black",
        label=r"$\alpha_{\mathrm{read\text{-}in}}$"
    ),
    Patch(
        facecolor=color_reservoir,
        edgecolor="black",
        label=r"$\alpha_{\mathrm{reservoir}}$"
    ),
    Patch(
        facecolor=color_interaction,
        edgecolor="white",
        hatch="///",
        linewidth=1.2,
        label=r"$\alpha_{\mathrm{interaction}}$"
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