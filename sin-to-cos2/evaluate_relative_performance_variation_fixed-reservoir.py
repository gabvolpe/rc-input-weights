'''
The script calculates the relative performance variation across independently generated read-in realizations for each fixed reservoir. 
For each reservoir, it determines the minimum, maximum, and median test-set $\mathrm{R}^2$ performance, calculates the absolute variation 
$\Delta \mathrm{R}^2 = \mathrm{R}^2_{\max} - \mathrm{R}^2_{\min}$, and normalizes this variation by the median performance. 
The script reports the minimum, maximum, and median relative variation across all 50 fixed reservoirs for each input-weight distribution and saves 
the results to a separate Excel file.
'''

import os
import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

SET_CONSTRAINT = "1"

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "outputs",
    "fixed-reservoir"
)

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    f"sc{SET_CONSTRAINT}_r2_fixed-reservoir.xlsx"
)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    f"sc{SET_CONSTRAINT}_r2_relative_perf_fixed-reservoir.xlsx"
)

DISTRIBUTIONS = [
    "Uniform",
    "Gaussian",
    "Double Gaussian",
    "Laplace",
    "Power-Law",
]

N_RESERVOIRS = 50


# ============================================================
# Relative performance variation
# ============================================================

def calculate_relative_variation(df, distribution):
    """
    Calculate the absolute and relative performance variation
    for each fixed reservoir.

    For each reservoir r:

        Delta R2_r = max(R2_r) - min(R2_r)

        median R2_r = median(R2_r)

        relative variation_r =
            Delta R2_r / median R2_r

    The variation is therefore solely calculated across the
    independently generated read-in realizations belonging
    to the same fixed reservoir.
    """

    results = []

    for reservoir_id in sorted(df["Fixed-Reservoir Nr."].dropna().unique()):

        values = (
            df.loc[
                df["Fixed-Reservoir Nr."] == reservoir_id,
                distribution
            ]
            .dropna()
            .to_numpy()
        )

        if len(values) == 0:
            continue

        r2_min = np.min(values)
        r2_max = np.max(values)
        r2_median = np.median(values)

        delta_r2 = r2_max - r2_min

        # Avoid division by zero in case of pathological input.
        if r2_median != 0:
            relative_variation = delta_r2 / r2_median
        else:
            relative_variation = np.nan

        results.append({
            "Fixed-Reservoir Nr.": int(reservoir_id),
            "N Read-in Realizations": len(values),
            "R2 Minimum": r2_min,
            "R2 Maximum": r2_max,
            "Delta R2": delta_r2,
            "Median R2": r2_median,
            "Relative Variation": relative_variation,
            "Relative Variation (%)": relative_variation * 100
                if not np.isnan(relative_variation)
                else np.nan,
        })

    return pd.DataFrame(results)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    # --------------------------------------------------------
    # Load the existing Excel file
    # --------------------------------------------------------

    df = pd.read_excel(INPUT_FILE)

    required_columns = [
        "Fixed-Reservoir Nr.",
        *DISTRIBUTIONS,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "The following required columns are missing from the "
            f"input file: {missing_columns}"
        )

    # --------------------------------------------------------
    # Calculate relative variation for each distribution
    # --------------------------------------------------------

    summary = []

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
        mode="w"
    ) as writer:

        for distribution in DISTRIBUTIONS:

            result = calculate_relative_variation(
                df,
                distribution
            )

            # Write one dedicated sheet per distribution
            sheet_name = (
                "RelVar_" +
                distribution.replace(" ", "_")
            )

            result.to_excel(
                writer,
                sheet_name=sheet_name,
                index=False
            )

            # ------------------------------------------------
            # Overall statistics across the 50 reservoirs
            # ------------------------------------------------

            relative_values = (
                result["Relative Variation"]
                .dropna()
                .to_numpy()
            )

            summary.append({
                "Distribution": distribution,
                "N Reservoirs": len(relative_values),
                "Minimum Relative Variation": np.min(
                    relative_values
                ),
                "Maximum Relative Variation": np.max(
                    relative_values
                ),
                "Median Relative Variation": np.median(
                    relative_values
                ),
                "Minimum Relative Variation (%)": np.min(
                    relative_values
                ) * 100,
                "Maximum Relative Variation (%)": np.max(
                    relative_values
                ) * 100,
                "Median Relative Variation (%)": np.median(
                    relative_values
                ) * 100,
            })

        # ----------------------------------------------------
        # Write overall summary
        # ----------------------------------------------------

        summary_df = pd.DataFrame(summary)

        summary_df.to_excel(
            writer,
            sheet_name="Relative_Variation_Summary",
            index=False
        )

    # ========================================================
    # Print results
    # ========================================================

    print("\n" + "=" * 70)
    print("RELATIVE PERFORMANCE VARIATION")
    print("=" * 70)

    for row in summary:

        print(f"\nDistribution: {row['Distribution']}")
        print(
            f"  Reservoirs: "
            f"{row['N Reservoirs']}"
        )
        print(
            f"  Minimum:    "
            f"{row['Minimum Relative Variation']:.9e} "
            f"({row['Minimum Relative Variation (%)']:.9e} %)"
        )
        print(
            f"  Maximum:    "
            f"{row['Maximum Relative Variation']:.9e} "
            f"({row['Maximum Relative Variation (%)']:.9e} %)"
        )
        print(
            f"  Median:     "
            f"{row['Median Relative Variation']:.9e} "
            f"({row['Median Relative Variation (%)']:.9e} %)"
        )

    print("\n" + "=" * 70)
    print(f"Results written to: {OUTPUT_FILE}")
    print("=" * 70)
