"""
Compute expected final infections using fixed-delay simulation data.

The fixed-delay data contain variant-specific cumulative infection counts.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from mutation_model import sir_model


def load_final_sizes(
    filename: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads a final-size matrix from a fixed-delay simulation CSV file.

    The first column contains cross-immunity values, and the header contains
    introduction times. The first header entry must be 'sigma'.

    Parameters
    ----------
    filename : str or Path
        Path to the CSV file.

    Returns
    -------
    cross_immunities : np.ndarray
        Cross-immunity values, one per row of final_sizes.
    delays : np.ndarray
        Strictly increasing introduction times, one per column of final_sizes.
    final_sizes : np.ndarray
        Final-size matrix with shape
        (len(cross_immunities), len(delays)).

    Raises
    ------
    ValueError
        If the header is invalid, numeric values cannot be parsed, the data
        dimensions do not match the header, fewer than two delays are given,
        the delays are not strictly increasing, or the data contain
        non-finite values.
    OSError
        If the file cannot be opened or read.
    """
    filename = Path(filename)

    with filename.open("r", encoding="utf-8") as csv_file:
        header = csv_file.readline().strip().split(",")

    if len(header) < 2 or header[0] != "sigma":
        raise ValueError(f"Invalid CSV header in {filename}.")

    delays = np.asarray(header[1:], dtype=float)
    data = np.loadtxt(filename, delimiter=",", skiprows=1, ndmin=2)

    if data.shape[1] != len(delays) + 1:
        raise ValueError(f"Data and header dimensions differ in {filename}.")

    if len(delays) < 2 or np.any(np.diff(delays) <= 0):
        raise ValueError(f"Delays must be strictly increasing in {filename}.")

    if not np.all(np.isfinite(data)):
        raise ValueError(f"Non-finite data in {filename}.")

    return data[:, 0], delays, data[:, 1:]


def compute_expected_final_infections(
    cross_immunities: np.ndarray,
    delays: np.ndarray,
    final_infections: np.ndarray,
    mutation_rates: np.ndarray,
    t_eval: np.ndarray,
    infectious: np.ndarray,
    recovered: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes unconditional and conditional expected final infection counts.

    The first mutation time is weighted by its probability density, computed
    from the infectious trajectory of variant 1. For the unconditional
    expectation, the outcome without mutation is also included.

    Fixed-delay final sizes are interpolated onto t_eval. Outside the delay
    grid, the nearest endpoint value is used. Integration is performed using
    the trapezoidal rule. The conditional expectation is undefined and set to
    NaN when the mutation probability is zero.

    Parameters
    ----------
    cross_immunities : np.ndarray
        Cross-immunity values, one per row of final_infections.
    delays : np.ndarray
        Increasing introduction times corresponding to the columns of
        final_infections.
    final_infections : np.ndarray
        Cumulative final infection counts for the fixed-delay simulations, with
        shape (len(cross_immunities), len(delays)).
    mutation_rates : np.ndarray
        Mutation rates to evaluate.
    t_eval : np.ndarray
        Time points at which the infectious and recovered trajectories are
        given and over which the expectation is integrated.
    infectious : np.ndarray
        Infectious fraction of variant 1 at each time in t_eval.
    recovered : np.ndarray
        Recovered fraction of variant 1 at each time in t_eval. The initial
        recovered fraction is assumed to be zero when computing the final
        size without mutation.
    gamma : float
        Recovery rate of variant 1, used to compute the cumulative mutation
        hazard from the recovered trajectory. Must be nonzero.

    Returns
    -------
    expected : np.ndarray
        Unconditional expected final infection counts, including the
        possibility of no mutation. Rows correspond to cross-immunity values
        and columns to mutation rates.
    expected_given_mutation : np.ndarray
        Expected final infection counts conditional on a mutation occurring by
        the end of t_eval. Has the same shape as expected; entries are NaN when
        the mutation probability is zero.
    """
    expected = np.zeros((len(cross_immunities), len(mutation_rates)))
    expected_given_mutation = np.full_like(expected, np.nan)

    no_mutation_final_size = recovered[-1]

    # The initial recovered fraction is zero for this experiment.
    cumulative_hazard_base = (recovered - recovered[0]) / gamma

    for j, mutation_rate in enumerate(mutation_rates):
        survival = np.exp(-mutation_rate * cumulative_hazard_base)
        probability_of_no_mutation = survival[-1]
        probability_of_mutation = -np.expm1(
            -mutation_rate * cumulative_hazard_base[-1]
        )

        # Unconditional density of the first mutation time.
        mutation_density = mutation_rate * infectious * survival

        for i in range(len(cross_immunities)):
            # Values outside the delay grid use its nearest endpoint.
            interpolated_values = np.interp(
                t_eval,
                delays,
                final_infections[i],
            )

            # Integration using the trapezoidal rule.
            weighted_final_size = trapezoid(
                mutation_density * interpolated_values,
                x=t_eval,
            )

            if probability_of_mutation > 0:
                expected_given_mutation[i, j] = (
                    weighted_final_size / probability_of_mutation
                )

            expected[i, j] = (
                weighted_final_size
                + no_mutation_final_size * probability_of_no_mutation
            )

        # Report how much mutation probability lies beyond the input data.
        if delays[-1] < t_eval[-1]:
            survival_at_last_delay = np.interp(delays[-1], t_eval, survival)
            tail_probability = survival_at_last_delay - survival[-1]
            print(
                f"m={mutation_rate:g}: probability of mutation after "
                f"t={delays[-1]:g} is {tail_probability:.6g}"
            )

    return expected, expected_given_mutation


def plot_results(
    mutation_rates,
    cross_immunities,
    values,
    r0_1,
    r0_2,
    conditional,
    plot_folder,
    fileformat,
    dpi,
):
    """
    Saves and displays heatmap and filled contour plots of expected final
    infection counts for one basic reproduction number of variant 2.

    For conditional expectations, mutation rates equal to zero are excluded
    from the plots.

    Parameters
    ----------
    mutation_rates : np.ndarray
        Mutation rates corresponding to the columns of values.
    cross_immunities : np.ndarray
        Cross-immunity values corresponding to the rows of values.
    values : np.ndarray
        Expected final infection counts with shape
        (len(cross_immunities), len(mutation_rates)).
    r0_1 : float
        Basic reproduction number of variant 1. Used in the filenames.
    r0_2 : float
        Basic reproduction number of variant 2. Used in the filenames.
    conditional : bool
        If True, plots expectations conditional on a mutation and excludes non-
        positive mutation rates. If False, plots unconditional expectations.
    plot_folder : str or Path
        Directory in which the plots are saved. Created if it does not exist.
    fileformat : str
        File format for the plots, for example 'pdf' or 'png'.
    dpi : int
        Resolution used when saving the plots.
    """
    plot_folder = Path(plot_folder)
    plot_folder.mkdir(parents=True, exist_ok=True)

    if conditional:
        # Conditioning on a mutation is undefined for m=0.
        positive_rates = mutation_rates > 0
        x = mutation_rates[positive_rates]
        z = values[:, positive_rates]
        name = "given_mutation"
    else:
        x = mutation_rates
        z = values
        name = "unconditional"

    for plot_type in ("pcolormesh", "contourf"):
        fig, ax = plt.subplots()

        if plot_type == "pcolormesh":
            plot = ax.pcolormesh(x, cross_immunities, z, shading="auto")
        else:
            plot = ax.contourf(x, cross_immunities, z)

        colorbar = fig.colorbar(plot, ax=ax)
        colorbar.set_label(
            "Expected final number\nof infections", fontsize=fontsize_text
        )
        colorbar.ax.tick_params(labelsize=fontsize_ticks)

        ax.set_xlabel(r"Mutation rate $\mu$", fontsize=fontsize_text)
        ax.set_ylabel(r"Cross-immunity $\sigma$", fontsize=fontsize_text)
        ax.tick_params(axis="both", labelsize=fontsize_ticks)

        fig.tight_layout()

        filename = plot_folder / (
            f"expected_final_infections_{name}_{plot_type}_"
            f"r01_{r0_1:.0f}_r02_{r0_2:.2f}_m_max_{mutation_rates[-1]}.{fileformat}"
        )
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        plt.show()
        plt.close(fig)


# Plot settings
data_folder = Path("../data")
plot_folder = Path("../plots")
plot_folder.mkdir(parents=True, exist_ok=True)

fileformat = "pdf"
dpi = 1200
fontsize_text = 16
fontsize_ticks = 14

#
t0 = 0
tf = 500
initial_infectious = 1e-4

beta_1 = 0.3
gamma_1 = 0.1
gamma_2 = 0.1
b = 0.0
mutation_rates_options = [np.linspace(0, 0.5, 51), np.linspace(0, 5, 51)]

r0_1 = beta_1 / (gamma_1 + b)
r0_2_values = [3.5, 5.0, 7.0, 9.0]

t_eval = np.linspace(t0, tf, tf + 1)
x0 = [1 - initial_infectious, initial_infectious, 0]

# The first-variant SIR trajectory is shared by all mutation rates and R0,2.
solution = solve_ivp(
    sir_model,
    (t0, tf),
    x0,
    t_eval=t_eval,
    args=(beta_1, gamma_1),
)

if not solution.success:
    raise RuntimeError(f"SIR simulation failed: {solution.message}")

infectious = solution.y[1]
recovered = solution.y[2]

for r0_2 in r0_2_values:
    file_1 = data_folder / (
        f"final_infections_1_delayed_mutation_"
        f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.csv"
    )
    file_2 = data_folder / (
        f"final_infections_2_delayed_mutation_"
        f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.csv"
    )

    cross_immunities, delays, final_size_1 = load_final_sizes(file_1)
    cross_immunities_2, delays_2, final_size_2 = load_final_sizes(file_2)

    if (
        cross_immunities.shape != cross_immunities_2.shape
        or delays.shape != delays_2.shape
        or not np.allclose(cross_immunities, cross_immunities_2)
        or not np.allclose(delays, delays_2)
    ):
        raise ValueError(f"Parameter grids differ in {file_1} and {file_2}.")

    if delays[0] > t0 or delays[-1] > tf:
        raise ValueError(
            "The delay grid must start at or before t0 and end by tf."
        )

    final_infections = final_size_1 + final_size_2

    for mutation_rates in mutation_rates_options:
        expected, expected_given_mutation = compute_expected_final_infections(
            cross_immunities=cross_immunities,
            delays=delays,
            final_infections=final_infections,
            mutation_rates=mutation_rates,
            t_eval=t_eval,
            infectious=infectious,
            recovered=recovered,
            gamma=gamma_1,
        )

        for conditional, values in (
            (True, expected_given_mutation),
            (False, expected),
        ):
            plot_results(
                mutation_rates=mutation_rates,
                cross_immunities=cross_immunities,
                values=values,
                r0_1=r0_1,
                r0_2=r0_2,
                conditional=conditional,
                plot_folder=plot_folder,
                fileformat=fileformat,
                dpi=dpi,
            )
