"""
Computes expected cumulative infections with multiple stochastic mutations.

The model is simulated over a grid of mutation rates and cross-immunity
distributions.

Existing CSV results are loaded when recompute is False, and missing grid
points are computed and saved.
"""

from pathlib import Path
from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from cross_immunity_model import (
    construct_matrices,
    multi_variant_model_with_matrices,
)
from mutation_model import (
    extinction_function,
    extinction_transition_function,
    mutation_probability_function,
    new_variant_transition_function_fixed_beta_mean,
)
from numerical_simulation_of_shsvd import solve_shsvd


def total_infections(values: Iterable[ArrayLike]) -> list[float]:
    """
    Returns the cumulative infection counter for each state.

    Parameters
    ----------
    values : iterable of array-like
        Sequence of states containing a cumulative infection counter.

    Returns
    -------
    totals : list[float]
        Cumulative infection count for each state.
    """
    return [float(state[-1]) for state in values]


def load_results(
    filename: Path,
    mutation_rates: np.ndarray,
    sigma_alphas: np.ndarray,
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
    mutation_rates : np.ndarray
        Mutation rates used as row indices.
    sigma_alphas : np.ndarray
        Cross-immunity distribution parameters used as column labels.
    recompute : bool
        If True, ignores existing results and initializes an empty grid.

    Returns
    -------
    results : pd.DataFrame
        Result grid with mutation rates as rows and sigma alpha values as
        columns.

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

        return results.reindex(index=mutation_rates, columns=sigma_alphas)

    return pd.DataFrame(
        np.nan,
        index=mutation_rates,
        columns=sigma_alphas,
    )


def compute_expected_infections(
    filename: Path,
    mutation_rates: np.ndarray,
    sigma_alphas: np.ndarray,
    sigma_betas: np.ndarray,
    k: float,
    x0: np.ndarray,
    t_span: tuple[float, float],
    t_eval: np.ndarray,
    beta: ArrayLike,
    gamma: ArrayLike,
    sigma: ArrayLike,
    beta_0: float,
    initial_infectious: float,
    extinction_threshold: float,
    max_variants: int,
    seed: int,
    recompute: bool,
    tol: float,
    min_iterations: int,
    max_iterations: int,
) -> pd.DataFrame:
    """
    Computes expected cumulative infection counts over a parameter grid.

    Missing grid points are estimated using stochastic simulations with
    multiple mutations and extinction events. The solver uses convergence
    stopping subject to the specified iteration limits.

    Existing results are loaded unless recompute is True. Each computed grid
    point is saved immediately so that a later run can resume.

    Parameters
    ----------
    filename : Path
        Path to the CSV file used to load and save results.
    mutation_rates : np.ndarray
        Mutation-rate parameters used as row indices.
    sigma_alphas : np.ndarray
        Alpha parameters of the cross-immunity distributions, used as
        column labels.
    sigma_betas : np.ndarray
        Beta parameters of the cross-immunity distributions. Each entry is
        paired with the corresponding entry of sigma_alphas.
    k : float
        Parameter passed to the new-variant transition function.
    x0 : np.ndarray
        Initial state, including the cumulative total-infection counter.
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
    beta_0 : float
        Baseline transmission-rate parameter passed to the new-variant
        transition function.
    initial_infectious : float
        Infectious fraction introduced with a new variant.
    extinction_threshold : float
        Infectious-fraction threshold used to detect extinction.
    max_variants : int
        Maximum number of variants passed to the transition function and
        used to bound the stochastic jump rate.
    seed : int
        Seed used to create separate random streams for jump sampling and
        new-variant parameters at each grid point.
    recompute : bool
        If True, discards cached values and recomputes the grid.
    tol : float
        Convergence tolerance passed to the stochastic solver.
    min_iterations : int
        Minimum number of trajectories used by the solver.
    max_iterations : int
        Maximum number of trajectories used by the solver.

    Returns
    -------
    results : pd.DataFrame
        Expected cumulative infection counts at the end of t_span, with
        mutation rates as rows and sigma alpha values as columns.

    Raises
    ------
    ValueError
        If a computed result is non-finite or the cached grid is invalid.
    """
    transition_function = new_variant_transition_function_fixed_beta_mean
    results = load_results(filename, mutation_rates, sigma_alphas, recompute)

    filename.parent.mkdir(parents=True, exist_ok=True)

    if recompute:
        results.to_csv(filename, index_label="mutation_rate")

    V, G, T, S = construct_matrices(gamma, sigma)

    for i, mutation_rate in enumerate(mutation_rates):
        for j, alpha in enumerate(sigma_alphas):
            if pd.notna(results.iloc[i, j]):
                print(f"Loaded m={mutation_rate:g}, alpha={alpha:g}")
                continue

            sigma_beta = sigma_betas[j]

            # Separate streams for jump sampling and mutant parameters.
            seed_sequence = np.random.SeedSequence([seed, i, j])
            solver_seed, mutation_seed = seed_sequence.spawn(2)
            solver_rng = np.random.default_rng(solver_seed)
            mutation_rng = np.random.default_rng(mutation_seed)

            transition_args = (
                alpha,
                sigma_beta,
                k,
                beta_0,
                initial_infectious,
                mutation_rng,
                max_variants,
            )

            stats = solve_shsvd(
                multi_variant_model_with_matrices,
                mutation_probability_function,
                transition_function,
                x0,
                t_span,
                jump_rate_bound=max(
                    float(mutation_rate) * max_variants,
                    1e-10,
                ),
                t_eval=t_eval,
                jump_set_function=extinction_function,
                jump_set_transition_function=extinction_transition_function,
                flow_args=(
                    beta,
                    gamma,
                    sigma,
                    V,
                    G,
                    T,
                    S,
                    0.0,  # b
                    False,  # compute_dn_variant
                    True,  # compute_dn
                ),
                transition_args=transition_args,
                jump_rate_args=(
                    mutation_rate,
                    1,
                    False,  # rate_compute_dn_variant
                    True,  # rate_compute_dn
                ),
                jump_set_args=(
                    extinction_threshold,
                    1,
                    False,  # compute_dn_variant
                    True,  # compute_dn
                ),
                custom_evaluation_functions=[total_infections],
                convergence_estimate=("cef", 0),
                convergence_estimate_type=[("time", t_span[1])],
                tol=tol,
                min_iterations=min_iterations,
                max_iterations=max_iterations,
                rng=solver_rng,
            )

            value = float(stats.evaluate_cefs(t_span[1])[0])

            if not np.isfinite(value):
                raise ValueError(
                    f"Non-finite result for m={mutation_rate}, alpha={alpha}."
                )

            results.iloc[i, j] = value
            results.to_csv(filename, index_label="mutation_rate")

            print(
                f"Computed m={mutation_rate:g}, alpha={alpha:g}: "
                f"{value:.6g} "
                f"({stats.evaluated_functions} trajectories)"
            )

    return results


def plot_results(
    mutation_rates: np.ndarray,
    expected_cross_immunity: np.ndarray,
    expected_infections: np.ndarray,
    plot_folder: Path,
    dpi: int,
    suffix: str,
) -> None:
    """
    Saves and displays heatmap and filled contour plots of expected infections.

    The output file format and font sizes are taken from module-level
    variables.

    Parameters
    ----------
    mutation_rates : np.ndarray
        Mutation rates corresponding to the rows of expected_infections.
    expected_cross_immunity : np.ndarray
        Expected cross-immunity values corresponding to the columns of
        expected_infections.
    expected_infections : np.ndarray
        Expected cumulative infection counts with shape
        (len(mutation_rates), len(expected_cross_immunity)).
    plot_folder : Path
        Directory in which the plots are saved. It must already exist.
    dpi : int
        Resolution used when saving the plots.
    suffix : str
        Suffix included in the output filenames.
    """
    for plot_type in ("mesh", "contour"):
        fig, ax = plt.subplots()

        if plot_type == "mesh":
            plot = ax.pcolormesh(
                mutation_rates,
                expected_cross_immunity,
                expected_infections.T,
                shading="auto",
            )
        else:
            plot = ax.contourf(
                mutation_rates,
                expected_cross_immunity,
                expected_infections.T,
            )

        colorbar = fig.colorbar(plot, ax=ax)
        colorbar.set_label(
            "Expected final number\nof infections",
            fontsize=fontsize_text,
        )
        colorbar.ax.tick_params(labelsize=fontsize_ticks)

        ax.set_xlabel(r"Mutation rate $\mu$", fontsize=fontsize_text)
        ax.set_ylabel(
            "Expected cross-immunity 𝔼" + r"$[\sigma]$",
            fontsize=fontsize_text,
        )
        ax.tick_params(axis="both", labelsize=fontsize_ticks)

        fig.tight_layout()
        filename = (
            plot_folder
            / f"expected_infections_multi_mutation_{plot_type}_{suffix}."
            f"{fileformat}"
        )
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        plt.show()
        plt.close(fig)


# Plot settings
data_folder = Path("../data")
plot_folder = Path("../plots")
data_folder.mkdir(parents=True, exist_ok=True)
plot_folder.mkdir(parents=True, exist_ok=True)

fileformat = "pdf"
dpi = 1200
fontsize_text = 16
fontsize_ticks = 14

recompute = False

# Model parameters
beta_0 = 0.3
beta = [0.3]
gamma = [0.1]
sigma = [[1.0]]
initial_infectious = 1e-4
x0 = np.array(
    [1 - initial_infectious, 0, initial_infectious, initial_infectious]
)

sigma_alphas = np.linspace(1, 9, 17)
sigma_betas = 10 - sigma_alphas
beta_k = 0.05
mutation_rates = np.linspace(0, 0.1, 21)
extinction_threshold = initial_infectious / 2

expected_cross_immunity = sigma_alphas / (sigma_alphas + sigma_betas)

# Solver settings
t0 = 0
tf = 500
t_eval = np.arange(t0, tf + 1)
seed = 42
tol = 1e-3
min_iterations = 50
max_iterations = 500

max_variants = 7

suffix = f"beta0_{beta_0:.1g}"
filename = data_folder / f"expected_infections_multi_mutation_{suffix}.csv"

results = compute_expected_infections(
    filename=filename,
    mutation_rates=mutation_rates,
    sigma_alphas=sigma_alphas,
    sigma_betas=sigma_betas,
    k=beta_k,
    x0=x0,
    t_span=(t0, tf),
    t_eval=t_eval,
    beta=beta,
    gamma=gamma,
    sigma=sigma,
    beta_0=beta_0,
    initial_infectious=initial_infectious,
    extinction_threshold=extinction_threshold,
    max_variants=max_variants,
    seed=seed,
    recompute=recompute,
    tol=tol,
    min_iterations=min_iterations,
    max_iterations=max_iterations,
)

plot_results(
    mutation_rates=mutation_rates,
    expected_cross_immunity=expected_cross_immunity,
    expected_infections=results.to_numpy(),
    plot_folder=plot_folder,
    dpi=dpi,
    suffix=suffix,
)

mask = expected_cross_immunity >= 0.5

plot_results(
    mutation_rates=mutation_rates,
    expected_cross_immunity=expected_cross_immunity[mask],
    expected_infections=results.to_numpy()[:, mask],
    plot_folder=plot_folder,
    dpi=dpi,
    suffix=f"{suffix}_cross_immunity_ge_0.5",
)
