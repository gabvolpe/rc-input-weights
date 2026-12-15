import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
SET_CONSTRAINT = "3"
TASK_NAME = "Mackey-Glass"

WASHOUT = 0

OUTER_ID_FI = 45
OUTER_ID_FR = 45

RESULTS_DIR_FI = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-readin"
)

RESULTS_DIR_FR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-reservoir"
)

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
# Global plot settings
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 16,
    "axes.titlesize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 0.9,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9
})

# ------------------------------------------------------------
# LOAD DATA AND R² COMPUTATION
# ------------------------------------------------------------
def load_r2_data(results_dir, outer_id):

    gt_path = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_ground_truth.npy"
    )

    gt = np.load(gt_path)[:, 0]

    preds = {
        d: np.load(
            os.path.join(
                results_dir,
                f"sc{SET_CONSTRAINT}_timeseries_{d}.npy"
            )
        )
        for d in DISTRIBUTIONS
    }

    print(f"\nLoaded: {results_dir}")
    print("GT:", gt.shape)

    for d in DISTRIBUTIONS:
        print(d, preds[d].shape)

    r2_data = {d: {} for d in DISTRIBUTIONS}

    for d in DISTRIBUTIONS:

        data = preds[d]

        rows = data[data[:, 0] == outer_id]

        if len(rows) == 0:
            raise ValueError(
                f"No data found for ID {outer_id}, "
                f"distribution {d}, directory {results_dir}"
            )

        scores = np.array([
            r2_score(gt, row[2:], washout=WASHOUT)
            for row in rows
        ])

        r2_data[d][outer_id] = scores

    return r2_data


# ------------------------------------------------------------
# FIXED READ-IN
# ------------------------------------------------------------
r2_data_FI = load_r2_data(
    RESULTS_DIR_FI,
    OUTER_ID_FI
)

# ------------------------------------------------------------------ #
# FIXED RESERVOIR
# ------------------------------------------------------------------ #
r2_data_FR = load_r2_data(
    RESULTS_DIR_FR,
    OUTER_ID_FR
)

# ------------------------------------------------------------------ #
# Determine common y-axis limits for FR and FI
# ------------------------------------------------------------------ #

all_r2_FI = np.concatenate([
    scores
    for dist in DISTRIBUTIONS
    for scores in r2_data_FI[dist].values()
])

all_r2_FR = np.concatenate([
    scores
    for dist in DISTRIBUTIONS
    for scores in r2_data_FR[dist].values()
])

# Combine the R² values from both experiments
all_r2 = np.concatenate([
    all_r2_FI,
    all_r2_FR
])

if not np.all(np.isfinite(all_r2)):
    raise ValueError("Non-finite R² values found.")

r2_min = all_r2.min()
r2_max = all_r2.max()

r2_range = r2_max - r2_min

# Small margin around the actual data range
padding = 0.03 * r2_range if r2_range > 0 else 0.01

y_bottom = r2_min - padding
y_top = r2_max + padding

# Determine identical y-axis tick positions
locator = MaxNLocator(nbins=5)

y_ticks = locator.tick_values(
    y_bottom,
    y_top
)

y_ticks = y_ticks[
    (y_ticks >= y_bottom) &
    (y_ticks <= y_top)
]

print(f"\nCommon y-axis limits: {y_bottom:.4f}, {y_top:.4f}")
print(f"Common y-axis ticks: {y_ticks}")


# ------------------------------------------------------------------ #
# Violin plot: one violin per distribution
# ------------------------------------------------------------------ #
def plot_single_violin(
    r2_data,
    outer_id,
    experiment,
    results_dir,
    show_title=False
):

    n_dists = len(DISTRIBUTIONS)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))

    for j, dist in enumerate(DISTRIBUTIONS):

        positions = [j]

        score_lists = [
            r2_data[dist][outer_id]
        ]

        vp = ax.violinplot(
            score_lists,
            positions=positions,
            widths=0.85,
            showmedians=True,
            showextrema=True
        )

        color = DIST_COLORS[dist]

        for pc in vp["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)

        for part in (
            "cmedians",
            "cmaxes",
            "cmins",
            "cbars"
        ):
            vp[part].set_color(color)
            vp[part].set_linewidth(1.5)

    # x-axis: tick at the centre of each group
    group_center = (n_dists - 1) / 2

    ax.set_xticks([group_center])

    if experiment == "FR":

        ax.set_xticklabels(
            [f"Reservoir {outer_id}"],
            fontsize=12
        )

    elif experiment == "FI":

        ax.set_xticklabels(
            [f"Read-in set {outer_id}"],
            fontsize=12
        )

    ax.set_ylabel(r"$\mathrm{R}^2$", fontsize=13)

    # Identical y-axis limits and ticks for FR and FI
    ax.set_yticks(y_ticks)

    ax.set_ylim(
        y_bottom,
        y_top
    )

    ax.set_xlim(-0.55, n_dists - 0.45)

    ax.tick_params(
        axis="y",
        labelsize=12
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=6
    )

    # Reference line at R² = 0
    if y_bottom <= 0 <= y_top:

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.4
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


    # ------------------------------------------------------------------ #
    # Distribution legend
    # ------------------------------------------------------------------ #

    '''legend_patches = [
        mpatches.Patch(
            facecolor=DIST_COLORS[d],
            alpha=0.6,
            label=DIST_LABELS[d]
        )
        for d in DISTRIBUTIONS
    ]

    ax.legend(
        handles=legend_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=13,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.3,
        handletextpad=0.5,
        labelspacing=0.4,
        borderaxespad=0.0
    )'''

    # Title
    '''if show_title:

        fig.suptitle(
            TASK_NAME,
            fontsize=17,
            y=0.99
        )'''

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    fig.tight_layout(
        pad=0.5,
        rect=[0, 0, 1, 0.93] if show_title
        else [0, 0, 1, 1]
    )

    # ------------------------------------------------------------------ #
    # Save
    # ------------------------------------------------------------------ #

    output_png = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_r2_single_{experiment}_violin.png"
    )

    output_pdf = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_r2_single_{experiment}_violin.pdf"
    )

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03
    )

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.show()

    print(f"Saved plot → {output_png}")
    print(f"Saved plot → {output_pdf}")


# ------------------------------------------------------------
# VIOLIN PLOT (outer = read-in, inner = reservoirs)
# ------------------------------------------------------------

plot_single_violin(
    r2_data=r2_data_FI,
    outer_id=OUTER_ID_FI,
    experiment="FI",
    results_dir=RESULTS_DIR_FI,
    show_title=False
)

# ------------------------------------------------------------------ #
# Violin plot: one group per reservoir, one violin per distribution
# ------------------------------------------------------------------ #

plot_single_violin(
    r2_data=r2_data_FR,
    outer_id=OUTER_ID_FR,
    experiment="FR",
    results_dir=RESULTS_DIR_FR,
    show_title=True
)

# FOR LATEX #

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.helpers import r2_score

# ------------------------------------------------------------
# SETTINGS
# ------------------------------------------------------------
SET_CONSTRAINT = "3"
TASK_NAME = "Mackey-Glass"

WASHOUT = 0

OUTER_ID_FI = 45
OUTER_ID_FR = 45

RESULTS_DIR_FI = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-readin"
)

RESULTS_DIR_FR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-reservoir"
)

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
# Global plot settings
# ------------------------------------------------------------
plt.rcParams.update({
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 16,
    "axes.titlesize": 17,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 0.9,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9
})

# ------------------------------------------------------------
# LOAD DATA AND R² COMPUTATION
# ------------------------------------------------------------
def load_r2_data(results_dir, outer_id):

    gt_path = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_ground_truth.npy"
    )

    gt = np.load(gt_path)[:, 0]

    preds = {
        d: np.load(
            os.path.join(
                results_dir,
                f"sc{SET_CONSTRAINT}_timeseries_{d}.npy"
            )
        )
        for d in DISTRIBUTIONS
    }

    print(f"\nLoaded: {results_dir}")
    print("GT:", gt.shape)

    for d in DISTRIBUTIONS:
        print(d, preds[d].shape)

    r2_data = {d: {} for d in DISTRIBUTIONS}

    for d in DISTRIBUTIONS:

        data = preds[d]

        rows = data[data[:, 0] == outer_id]

        if len(rows) == 0:
            raise ValueError(
                f"No data found for ID {outer_id}, "
                f"distribution {d}, directory {results_dir}"
            )

        scores = np.array([
            r2_score(gt, row[2:], washout=WASHOUT)
            for row in rows
        ])

        r2_data[d][outer_id] = scores

    return r2_data


# ------------------------------------------------------------
# FIXED READ-IN
# ------------------------------------------------------------
r2_data_FI = load_r2_data(
    RESULTS_DIR_FI,
    OUTER_ID_FI
)

# ------------------------------------------------------------------ #
# FIXED RESERVOIR
# ------------------------------------------------------------------ #
r2_data_FR = load_r2_data(
    RESULTS_DIR_FR,
    OUTER_ID_FR
)

# ------------------------------------------------------------------ #
# Determine common y-axis limits for FR and FI
# ------------------------------------------------------------------ #

all_r2_FI = np.concatenate([
    scores
    for dist in DISTRIBUTIONS
    for scores in r2_data_FI[dist].values()
])

all_r2_FR = np.concatenate([
    scores
    for dist in DISTRIBUTIONS
    for scores in r2_data_FR[dist].values()
])

# Combine the R² values from both experiments
all_r2 = np.concatenate([
    all_r2_FI,
    all_r2_FR
])

if not np.all(np.isfinite(all_r2)):
    raise ValueError("Non-finite R² values found.")

r2_min = all_r2.min()
r2_max = all_r2.max()

r2_range = r2_max - r2_min

# Small margin around the actual data range
'''
padding = 0.03 * r2_range if r2_range > 0 else 0.01

y_bottom = r2_min - padding
y_top = r2_max + padding
'''

# Fixed y-axis limits for Mackey-Glass and Lorenz
y_bottom = 0.995
y_top = 1.000

# Determine identical y-axis tick positions
'''
from matplotlib.ticker import MaxNLocator
locator = MaxNLocator(nbins=5)

y_ticks = locator.tick_values(
    y_bottom,
    y_top
)

y_ticks = y_ticks[
    (y_ticks >= y_bottom) &
    (y_ticks <= y_top)
]
'''

# Identical y-axis tick positions for all four subplots
y_ticks = [0.995, 0.996, 0.997, 0.998, 0.999, 1.000]

print(f"\nActual R² range: {r2_min:.6f}, {r2_max:.6f}")
print(f"Common y-axis limits: {y_bottom:.3f}, {y_top:.3f}")
print(f"Common y-axis ticks: {y_ticks}")

if r2_min < y_bottom or r2_max > y_top:
    print(
        "Warning: Some R² values lie outside the fixed "
        "y-axis limits and will be visually clipped."
    )


# ------------------------------------------------------------------ #
# Violin plot: one violin per distribution
# ------------------------------------------------------------------ #
def plot_single_violin(
    r2_data,
    outer_id,
    experiment,
    results_dir,
    show_title=False
):

    n_dists = len(DISTRIBUTIONS)

    fig, ax = plt.subplots(figsize=(6.5, 3.5))

    for j, dist in enumerate(DISTRIBUTIONS):

        positions = [j]

        score_lists = [
            r2_data[dist][outer_id]
        ]

        vp = ax.violinplot(
            score_lists,
            positions=positions,
            widths=0.85,
            showmedians=True,
            showextrema=True
        )

        color = DIST_COLORS[dist]

        for pc in vp["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.6)

        for part in (
            "cmedians",
            "cmaxes",
            "cmins",
            "cbars"
        ):
            vp[part].set_color(color)
            vp[part].set_linewidth(1.5)

    # x-axis: tick at the centre of each group
    group_center = (n_dists - 1) / 2

    ax.set_xticks([group_center])

    if experiment == "FR":

        ax.set_xticklabels(
            [f"Reservoir {outer_id}"],
            fontsize=13
        )

    elif experiment == "FI":

        ax.set_xticklabels(
            [f"Read-in set {outer_id}"],
            fontsize=13
        )

    ax.set_ylabel(r"$\mathrm{R}^2$", fontsize=14)

    # Identical y-axis limits and ticks for FR and FI
    ax.set_yticks(y_ticks)

    ax.set_ylim(
        y_bottom,
        y_top
    )

    ax.yaxis.set_major_formatter(
        FormatStrFormatter('%.3f')
    )

    ax.set_xlim(-0.55, n_dists - 0.45)

    ax.tick_params(
        axis="y",
        labelsize=13
    )

    ax.tick_params(
        axis="x",
        length=0,
        pad=6
    )

    # Reference line at R² = 0
    if y_bottom <= 0 <= y_top:

        ax.axhline(
            0,
            color="black",
            linestyle="--",
            linewidth=0.8,
            alpha=0.4
        )

    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)


    # ------------------------------------------------------------------ #
    # Distribution legend
    # ------------------------------------------------------------------ #

    '''legend_patches = [
        mpatches.Patch(
            facecolor=DIST_COLORS[d],
            alpha=0.6,
            label=DIST_LABELS[d]
        )
        for d in DISTRIBUTIONS
    ]

    ax.legend(
        handles=legend_patches,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        fontsize=13,
        frameon=False,
        columnspacing=0.9,
        handlelength=1.3,
        handletextpad=0.5,
        labelspacing=0.4,
        borderaxespad=0.0
    )'''

    # Title
    '''if show_title:

        fig.suptitle(
            TASK_NAME,
            fontsize=17,
            y=0.99
        )'''

    # ------------------------------------------------------------------ #
    # Layout
    # ------------------------------------------------------------------ #

    fig.tight_layout(
        pad=0.5,
        rect=[0, 0, 1, 1]
    )

    # ------------------------------------------------------------------ #
    # Save
    # ------------------------------------------------------------------ #

    output_png = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_r2_single_{experiment}_violin.png"
    )

    output_pdf = os.path.join(
        results_dir,
        f"sc{SET_CONSTRAINT}_r2_single_{experiment}_violin.pdf"
    )

    fig.savefig(
        output_png,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.03
    )

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.show()

    print(f"Saved plot → {output_png}")
    print(f"Saved plot → {output_pdf}")


# ------------------------------------------------------------
# VIOLIN PLOT (outer = read-in, inner = reservoirs)
# ------------------------------------------------------------

plot_single_violin(
    r2_data=r2_data_FI,
    outer_id=OUTER_ID_FI,
    experiment="FI",
    results_dir=RESULTS_DIR_FI,
    show_title=False
)

# ------------------------------------------------------------------ #
# Violin plot: one group per reservoir, one violin per distribution
# ------------------------------------------------------------------ #

plot_single_violin(
    r2_data=r2_data_FR,
    outer_id=OUTER_ID_FR,
    experiment="FR",
    results_dir=RESULTS_DIR_FR,
    show_title=True
)