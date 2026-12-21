"""
Compute final infections with at most one stochastic mutation numerically.
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from cross_immunity_model import (
    construct_matrices,
    multi_variant_model_with_matrices,
)
from mutation_model import (
    mutation_probability_function,
    new_variant_transition_function_with_matrices,
)
from numerical_simulation_of_shsvd import solve_shsvd


def mutation_rate_until_first_mutation(
    t: float,
    x: np.ndarray,
    mutation_rate: float,
    variants: int,
) -> float:
    """
    Computes the mutation rate until the second variant is introduced.

    After the introduction of variant 2, the mutation rate is set to zero
    to prevent further stochastic mutations.

    Parameters
    ----------
    t : float
        Current simulation time.
    x : np.ndarray
        Current state, including variant-specific infection counters.
    mutation_rate : float
        Mutation-rate parameter.
    variants : int
        Current number of variants.

    Returns
    -------
    rate : float
        Current stochastic mutation rate, or zero if at least two variants
        are present.
    """
    if variants >= 2:
        return 0.0

    return mutation_probability_function(
        t,
        x,
        mutation_rate,
        variants,
        True,  # compute_dn_variant
        False,  # compute_dn
    )


def introduce_second_variant(
    t: float,
    x: np.ndarray,
    beta_new: float,
    gamma_new: float,
    sigma_new: ArrayLike,
    i_start: float,
    old_beta: ArrayLike,
    old_gamma: ArrayLike,
    old_sigma: ArrayLike,
    V: np.ndarray,
    G: np.ndarray,
    T: np.ndarray,
    S: np.ndarray,
    b: float,
    compute_dn_variant: bool,
    compute_dn: bool,
    mutation_rate: float,
    variants: int,
    jump_rate_bound: float,
) -> tuple[np.ndarray, tuple[Any, ...], tuple[float, int], float]:
    """
    Introduces a second variant and disables further stochastic mutations.

    The transition updates the state and flow arguments using the new variant
    parameters. The updated number of variants causes subsequent mutation
    rates to be zero.

    Parameters
    ----------
    t : float
        Time of the mutation.
    x : np.ndarray
        State immediately before the mutation.
    beta_new : float
        Transmission rate of the new variant.
    gamma_new : float
        Recovery rate of the new variant.
    sigma_new : array-like
        Cross-immunity factors associated with the new variant.
    i_start : float
        Infectious fraction introduced with the new variant.
    old_beta : array-like
        Transmission rates before the mutation.
    old_gamma : array-like
        Recovery rates before the mutation.
    old_sigma : array-like
        Cross-immunity matrix before the mutation.
    V : np.ndarray
        Variant-in-set matrix before the mutation.
    G : np.ndarray
        Gamma matrix before the mutation.
    T : np.ndarray
        Transition matrix before the mutation.
    S : np.ndarray
        Shift matrices before the mutation.
    b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        Whether variant-specific infection counters are included in the state.
    compute_dn : bool
        Whether a total infection counter is included in the state.
    mutation_rate : float
        Mutation-rate parameter passed to the jump-rate function.
    variants : int
        Number of variants before the mutation.
    jump_rate_bound : float
        Previous upper bound for the jump rate. Replaced by a small positive
        value after the transition.

    Returns
    -------
    x_new : np.ndarray
        State immediately after the mutation.
    flow_args : tuple
        Updated arguments for the flow function.
    jump_rate_args : tuple[float, int]
        Mutation-rate parameter and updated number of variants.
    jump_rate_bound : float
        Positive jump-rate bound used after the mutation.
    """
    x_new, flow_args, _ = new_variant_transition_function_with_matrices(
        t,
        x,
        beta_new,
        gamma_new,
        sigma_new,
        i_start,
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        b,
        compute_dn_variant,
        compute_dn,
    )

    jump_rate_args = (mutation_rate, variants + 1)

    # A positive bound avoids division by zero in the single-run solver.
    # The actual mutation rate is zero after this transition.
    jump_rate_bound = 1e-10

    return x_new, flow_args, jump_rate_args, jump_rate_bound


introduce_second_variant.returns_flow_args = True
introduce_second_variant.returns_jump_rate_args = True
introduce_second_variant.returns_jump_rate_bound = True


def total_infections(values: ArrayLike) -> list[float]:
    """
    Sums variant-specific cumulative infection counters for each state.

    The function accepts states with one or two variants.

    Parameters
    ----------
    values : iterable of array-like
        Sequence of states. Each state must have length 4 for one variant
        or length 11 for two variants, with infection counters at the end.

    Returns
    -------
    totals : list[float]
        Total cumulative infection count for each state.

    Raises
    ------
    ValueError
        If a state has an unexpected length.
    """
    totals = []

    for state in values:
        if len(state) == 4:
            variants = 1
        elif len(state) == 11:
            variants = 2
        else:
            raise ValueError(f"Unexpected state length: {len(state)}")

        totals.append(float(np.sum(state[-variants:])))

    return totals


def load_results(
    filename: Path,
    cross_immunities: ArrayLike,
    mutation_rates: ArrayLike,
    recompute: bool,
) -> pd.DataFrame:
    """
    Loads an existing result grid or initializes an empty grid.

    Existing results are reindexed to the requested parameter grid. Missing
    grid points are filled with NaN. If recompute is True or the file does
    not exist, all grid points are initialized with NaN.

    Parameters
    ----------
    filename : Path
        Path to the CSV file containing cached results.
    cross_immunities : array-like
        Cross-immunity values used as row indices.
    mutation_rates : array-like
        Mutation rates used as column labels.
    recompute : bool
        If True, ignores existing results and initializes an empty grid.

    Returns
    -------
    results : pd.DataFrame
        Result grid with cross-immunity values as rows and mutation rates
        as columns.

    Raises
    ------
    ValueError
        If the loaded grid contains duplicate row or column labels, or its
        labels cannot be converted to floating-point values.
    OSError
        If an existing file cannot be read.
    """
    if filename.exists() and not recompute:
        results = pd.read_csv(
            filename,
            index_col=0,
            float_precision="round_trip",
        )
        results.index = results.index.astype(float)
        results.columns = results.columns.astype(float)

        if results.index.has_duplicates or results.columns.has_duplicates:
            raise ValueError(f"Duplicate grid values in {filename}.")

        return results.reindex(
            index=cross_immunities,
            columns=mutation_rates,
        )

    return pd.DataFrame(
        np.nan,
        index=cross_immunities,
        columns=mutation_rates,
    )


def save_results(filename: Path, results: pd.DataFrame) -> None:
    """
    Saves the result grid in the original sigma-header CSV format.

    Creates the parent directory if it does not exist.

    Parameters
    ----------
    filename : Path
        Path to the CSV file.
    results : pd.DataFrame
        Result grid with cross-immunity values as rows and mutation rates
        as columns.
    """
    filename.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(filename, index_label="sigma")


def compute_final_infections(
    filename: Path,
    cross_immunities: np.ndarray,
    mutation_rates: np.ndarray,
    x0: np.ndarray,
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    beta: ArrayLike,
    gamma: ArrayLike,
    sigma: ArrayLike,
    beta_new: float,
    gamma_new: float,
    i_start: float,
    tol: float,
    seed: int,
    recompute: bool,
) -> pd.DataFrame:
    """
    Computes expected final infection counts over a parameter grid.

    Existing results are loaded unless recompute is True. Missing grid points
    are estimated using stochastic simulations with at most one mutation.
    Each computed value is saved immediately so that a later run can resume.

    Final infection counts sum the variant-specific counters and therefore
    count infection events rather than distinct individuals.

    Parameters
    ----------
    filename : Path
        Path to the CSV file used to load and save results.
    cross_immunities : np.ndarray
        Cross-immunity values for the new variant.
    mutation_rates : np.ndarray
        Mutation-rate parameters.
    x0 : np.ndarray
        Initial state, including the infection counter for variant 1.
    t_span : tuple[float, float]
        Start and end times of the simulation.
    t_eval : np.ndarray
        Times at which the simulation is evaluated.
    beta : array-like
        Transmission rates of the initial variants.
    gamma : array-like
        Recovery rates of the initial variants.
    sigma : array-like
        Initial cross-immunity matrix.
    beta_new : float
        Transmission rate of the new variant.
    gamma_new : float
        Recovery rate of the new variant.
    i_start : float
        Infectious fraction introduced with the new variant.
    tol : float
        Convergence tolerance passed to the stochastic solver.
    seed : int
        Seed used to generate a separate random number generator for each
        grid point.
    recompute : bool
        If True, discards cached values and recomputes the grid.

    Returns
    -------
    results : pd.DataFrame
        Expected final infection counts, with cross-immunity values as rows
        and mutation rates as columns.

    Raises
    ------
    ValueError
        If a computed result is non-finite or the cached grid is invalid.
    """
    results = load_results(
        filename,
        cross_immunities,
        mutation_rates,
        recompute,
    )
    V, G, T, S = construct_matrices(gamma, sigma)

    # If recomputing, replace the old cache before starting. This also
    # permits a subsequent run with recompute=False to resume.
    if recompute:
        save_results(filename, results)

    for i, cross_immunity in enumerate(cross_immunities):
        for j, mutation_rate in enumerate(mutation_rates):
            if pd.notna(results.iloc[i, j]):
                print(
                    f"Loaded sigma={cross_immunity:g}, " f"m={mutation_rate:g}"
                )
                continue

            rng = np.random.default_rng(np.random.SeedSequence([seed, i, j]))

            stats = solve_shsvd(
                multi_variant_model_with_matrices,
                mutation_rate_until_first_mutation,
                introduce_second_variant,
                x0,
                t_span,
                jump_rate_bound=mutation_rate,
                t_eval=t_eval,
                flow_args=(
                    beta,
                    gamma,
                    sigma,
                    V,
                    G,
                    T,
                    S,
                    0.0,  # b
                    True,  # compute_dn_variant
                    False,  # compute_dn
                ),
                transition_args=(
                    beta_new,
                    gamma_new,
                    [cross_immunity],
                    i_start,
                ),
                jump_rate_args=(mutation_rate, 1),
                tol=tol,
                min_iterations=50,
                convergence_estimate=("cef", 0),
                convergence_estimate_type=[("time", t_span[1])],
                custom_evaluation_functions=[total_infections],
                rng=rng,
            )

            value = float(stats.cef_means[0][-1])
            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite result for sigma={cross_immunity}, "
                    f"m={mutation_rate}."
                )

            results.iloc[i, j] = value
            save_results(filename, results)

            print(
                f"Computed sigma={cross_immunity:g}, "
                f"m={mutation_rate:g}: {value:.6g}"
            )

    return results


def plot_final_infections(
    mutation_rates: np.ndarray,
    cross_immunities: np.ndarray,
    final_infections: np.ndarray,
    r0_1: float,
    r0_2: float,
) -> None:
    """
    Saves and displays heatmap and filled contour plots of expected final
    infection counts.

    Plot settings and the output directory are taken from module-level
    variables.

    Parameters
    ----------
    mutation_rates : np.ndarray
        Mutation-rate values corresponding to the columns of
        final_infections.
    cross_immunities : np.ndarray
        Cross-immunity values corresponding to the rows of final_infections.
    final_infections : np.ndarray
        Expected final infection counts with shape
        (len(cross_immunities), len(mutation_rates)).
    r0_1 : float
        Basic reproduction number of variant 1, used in the filenames.
    r0_2 : float
        Basic reproduction number of variant 2, used in the filenames.
    """
    for plot_type in ("mesh", "contour"):
        fig, ax = plt.subplots()

        if plot_type == "mesh":
            plot = ax.pcolormesh(
                mutation_rates,
                cross_immunities,
                final_infections,
                shading="auto",
            )
        else:
            plot = ax.contourf(
                mutation_rates,
                cross_immunities,
                final_infections,
            )

        colorbar = fig.colorbar(plot, ax=ax)
        colorbar.set_label(
            "Expected final number\nof infections",
            fontsize=fontsize_text,
        )
        colorbar.ax.tick_params(labelsize=fontsize_ticks)

        ax.set_xlabel(r"Mutation rate $\mu$", fontsize=fontsize_text)
        ax.set_ylabel(r"Cross-immunity $\sigma$", fontsize=fontsize_text)
        ax.tick_params(axis="both", labelsize=fontsize_ticks)

        fig.tight_layout()

        filename = plot_folder / (
            f"final_infections_stochastic_mutation_{plot_type}_"
            f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.{fileformat}"
        )
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        plt.show()
        plt.close(fig)


# Plot and data settings
data_folder = Path("../data")
plot_folder = Path("../plots")
plot_folder.mkdir(parents=True, exist_ok=True)

fontsize_text = 16
fontsize_ticks = 14
dpi = 1200
fileformat = "pdf"

recompute = False
seed = 42

# Model parameters
t0 = 0
tf = 500
i_start = 1e-4
x0 = np.array([1 - i_start, 0, i_start, i_start])
t_eval = np.arange(t0, tf + 1)
tol = 1e-3

beta = [0.3]
gamma = [0.1]
sigma = [[1.0]]
beta_new = 0.35
gamma_new = 0.1

r0_1 = beta[0] / gamma[0]
r0_2 = beta_new / gamma_new

mutation_rates = np.linspace(0, 0.5, 11)
cross_immunities = np.linspace(0, 1, 21)

# The seed is included to distinguish caches generated with different seeds.
filename = data_folder / (
    f"final_infections_stochastic_mutation_"
    f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.csv"
)

results = compute_final_infections(
    filename=filename,
    cross_immunities=cross_immunities,
    mutation_rates=mutation_rates,
    x0=x0,
    t_span=(t0, tf),
    t_eval=t_eval,
    beta=beta,
    gamma=gamma,
    sigma=sigma,
    beta_new=beta_new,
    gamma_new=gamma_new,
    i_start=i_start,
    tol=tol,
    seed=seed,
    recompute=recompute,
)

plot_final_infections(
    mutation_rates=mutation_rates,
    cross_immunities=cross_immunities,
    final_infections=results.to_numpy(),
    r0_1=r0_1,
    r0_2=r0_2,
)
