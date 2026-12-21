"""
Classify persistence in the cross-immunity mutation model.

For each sigma and R0, mutation rates are evaluated in ascending order.
After the first mean final infectious fraction above the upper threshold,
higher mutation rates are not evaluated and are assumed to be green.
"""

from pathlib import Path
from collections.abc import Iterable
from typing import Any

from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from cross_immunity_model import (
    construct_matrices,
    infectious_per_variant,
    map_x_to_I,
    multi_variant_model_with_matrices,
    susceptibles_per_variant,
)
from mutation_model import (
    extinction_function,
    extinction_transition_function,
    mutation_probability_function,
    new_flow_args_with_matrices,
    new_variant_transition_function_with_matrices,
    remove_variant,
)
from numerical_simulation_of_shsvd import solve_shsvd


def total_infectious(values: Iterable[ArrayLike]) -> list[float]:
    """
    Computes the fraction infectious with at least one variant for each state.

    Individuals infectious with multiple variants are counted only once.

    Parameters
    ----------
    values : iterable of array-like
        Sequence of model states in vector form, without infection counters.

    Returns
    -------
    totals : list[float]
        Infectious fraction for each state.
    """
    return [
        float(np.sum(map_x_to_I(np.asarray(state))[1:])) for state in values
    ]


def select_variant_to_remove(
    x: ArrayLike,
    beta: ArrayLike,
    gamma: ArrayLike,
) -> int:
    """
    Selects a variant for removal when the variant limit is exceeded.

    Among variants with a negative infectious derivative, the one with the
    smallest infectious fraction is selected. If none is decreasing, the
    variant with the smallest susceptible fraction is selected.

    The derivative is beta * infectious * susceptibles minus gamma * infectious.

    Parameters
    ----------
    x : array-like
        Current model state in vector form, without infection counters.
    beta : array-like
        Transmission rates in variant order.
    gamma : array-like
        Recovery rates in variant order.

    Returns
    -------
    index : int
        Index of the selected variant.
    """
    infectious = np.asarray(infectious_per_variant(x), dtype=float)
    susceptibles = np.asarray(susceptibles_per_variant(x), dtype=float)
    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)

    derivatives = beta * infectious * susceptibles - gamma * infectious
    decreasing = np.flatnonzero(derivatives < 0)

    if decreasing.size:
        return int(decreasing[np.argmin(infectious[decreasing])])

    return int(np.argmin(susceptibles))


def mutation_transition(
    t: float,
    x: ArrayLike,
    sigma: float,
    initial_infectious: float,
    rng: np.random.Generator,
    max_variants: int,
    old_beta: ArrayLike,
    old_gamma: ArrayLike,
    old_sigma: ArrayLike,
    V: np.ndarray,
    G: np.ndarray,
    T: np.ndarray,
    S: np.ndarray,
    old_b: float,
    compute_dn_variant: bool,
    compute_dn: bool,
    mutation_rate: float,
    rate_variants: int,
    rate_compute_dn_variant: bool,
    rate_compute_dn: bool,
    extinction_threshold: float,
    variants: int,
    extinction_compute_dn_variant: bool,
    extinction_compute_dn: bool,
) -> tuple[np.ndarray, tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """
    Introduces a mutant into the model and applies the transition.

    A parent is selected with probability proportional to its infectious
    fraction. The mutant inherits its parent's transmission and recovery
    rates. Its pairwise cross-immunity values are obtained by multiplying
    the parent's cross-immunity values by sigma.

    Parameters
    ----------
    t : float
        Time of the mutation.
    x : array-like
        State immediately before the mutation, without infection counters.
    sigma : float
        Factor used to construct cross-immunity values for the mutant.
    initial_infectious : float
        Infectious fraction introduced with the mutant.
    rng : np.random.Generator
        Random number generator used to select the parent.
    max_variants : int
        Maximum number of variants retained after the transition.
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
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        Whether variant-specific infection counters are present. Must be False.
    compute_dn : bool
        Whether a total infection counter is present. Must be False.
    mutation_rate : float
        Mutation-rate parameter passed to the jump-rate function.
    rate_variants : int
        Number of variants in the jump-rate arguments.
    rate_compute_dn_variant : bool
        Variant-specific counter flag in the jump-rate arguments.
    rate_compute_dn : bool
        Total-counter flag in the jump-rate arguments.
    extinction_threshold : float
        Threshold used by the extinction function.
    variants : int
        Number of variants in the extinction arguments.
    extinction_compute_dn_variant : bool
        Variant-specific counter flag in the extinction arguments.
    extinction_compute_dn : bool
        Total-counter flag in the extinction arguments.

    Returns
    -------
    x_new : np.ndarray
        State after the mutation and any required removal.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_rate_args : tuple
        Updated arguments for the mutation-rate function.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If infection counters are enabled, variant counts are inconsistent,
        or no parent can be selected because there are no infections.
    """
    if compute_dn_variant or compute_dn:
        raise ValueError("This experiment does not use infection counters.")

    if variants != len(old_beta) or rate_variants != variants:
        raise ValueError("Inconsistent variant counts in solver arguments.")

    infections = np.asarray(infectious_per_variant(x), dtype=float)
    total = infections.sum()

    if total <= 0:
        raise ValueError("Cannot select a parent without infections.")

    parent = int(rng.choice(variants, p=infections / total))

    old_sigma = np.asarray(old_sigma)
    sigma_new = sigma * old_sigma[parent]
    beta_new = old_beta[parent]
    gamma_new = old_gamma[parent]

    # Use the parent's sigma for the approximate state split.
    sigma_for_state = sigma_new.copy()
    sigma_for_state[0] = sigma

    x_new, _, _ = new_variant_transition_function_with_matrices(
        t,
        x,
        beta_new,
        gamma_new,
        sigma_for_state,
        initial_infectious,
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        old_b,
        compute_dn_variant,
        compute_dn,
        mutant_variant=parent,
    )

    # Use the actual pairwise cross-immunity values for the flow matrices.
    flow_args = new_flow_args_with_matrices(
        t,
        x,
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        old_b,
        compute_dn_variant,
        compute_dn,
        beta_new,
        gamma_new,
        sigma_new,
    )

    jump_set_args = (
        extinction_threshold,
        variants + 1,
        extinction_compute_dn_variant,
        extinction_compute_dn,
    )

    if variants + 1 > max_variants:
        index = select_variant_to_remove(
            x_new,
            beta=flow_args[0],
            gamma=flow_args[1],
        )
        x_new, flow_args, jump_set_args = remove_variant(
            index,
            t,
            x_new,
            *flow_args,
            *jump_set_args,
        )

    jump_rate_args = (
        mutation_rate,
        jump_set_args[1],
        rate_compute_dn_variant,
        rate_compute_dn,
    )

    return x_new, flow_args, jump_rate_args, jump_set_args


mutation_transition.returns_flow_args = True
mutation_transition.returns_jump_rate_args = True
mutation_transition.returns_jump_set_args = True


def extinction_transition(
    t: float,
    x: ArrayLike,
    old_beta: ArrayLike,
    old_gamma: ArrayLike,
    old_sigma: ArrayLike,
    V: np.ndarray,
    G: np.ndarray,
    T: np.ndarray,
    S: np.ndarray,
    old_b: float,
    compute_dn_variant: bool,
    compute_dn: bool,
    mutation_rate: float,
    rate_variants: int,
    rate_compute_dn_variant: bool,
    rate_compute_dn: bool,
    extinction_threshold: float,
    variants: int,
    extinction_compute_dn_variant: bool,
    extinction_compute_dn: bool,
) -> tuple[np.ndarray, tuple[Any, ...], tuple[Any, ...], tuple[Any, ...]]:
    """
    Applies an extinction transition and updates the solver arguments.

    The extinction transition function removes a variant. The number of
    variants in the jump-rate arguments is then updated to match the
    resulting extinction arguments.

    Parameters
    ----------
    t : float
        Time of the extinction event.
    x : array-like
        State immediately before the extinction event.
    old_beta : array-like
        Transmission rates before the event.
    old_gamma : array-like
        Recovery rates before the event.
    old_sigma : array-like
        Cross-immunity matrix before the event.
    V : np.ndarray
        Variant-in-set matrix before the event.
    G : np.ndarray
        Gamma matrix before the event.
    T : np.ndarray
        Transition matrix before the event.
    S : np.ndarray
        Shift matrices before the event.
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        Whether variant-specific infection counters are present.
    compute_dn : bool
        Whether a total infection counter is present.
    mutation_rate : float
        Mutation-rate parameter passed to the jump-rate function.
    rate_variants : int
        Number of variants in the jump-rate arguments.
    rate_compute_dn_variant : bool
        Variant-specific counter flag in the jump-rate arguments.
    rate_compute_dn : bool
        Total-counter flag in the jump-rate arguments.
    extinction_threshold : float
        Threshold used by the extinction function.
    variants : int
        Number of variants in the extinction arguments.
    extinction_compute_dn_variant : bool
        Variant-specific counter flag in the extinction arguments.
    extinction_compute_dn : bool
        Total-counter flag in the extinction arguments.

    Returns
    -------
    x_new : np.ndarray
        State after the extinction transition.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_rate_args : tuple
        Updated arguments for the mutation-rate function.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If the variant counts in the solver arguments are inconsistent.
    """
    if rate_variants != variants or variants != len(old_beta):
        raise ValueError("Inconsistent variant counts in solver arguments.")

    flow_args = (
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        old_b,
        compute_dn_variant,
        compute_dn,
    )
    jump_set_args = (
        extinction_threshold,
        variants,
        extinction_compute_dn_variant,
        extinction_compute_dn,
    )

    x_new, flow_args, jump_set_args = extinction_transition_function(
        t, x, *flow_args, *jump_set_args
    )

    jump_rate_args = (
        mutation_rate,
        jump_set_args[1],
        rate_compute_dn_variant,
        rate_compute_dn,
    )

    return x_new, flow_args, jump_rate_args, jump_set_args


extinction_transition.returns_flow_args = True
extinction_transition.returns_jump_rate_args = True
extinction_transition.returns_jump_set_args = True

extinction_function.direction = -1


def compute_final_infections(
    sigma: float,
    sigma_index: int,
    r0s: np.ndarray,
    mutation_rates: np.ndarray,
    initial_infectious: float,
    tf: float,
    gamma: float,
    tol: float,
    filename: Path,
    seed: int,
    max_variants: int,
    upper_threshold: float,
    recompute: bool,
) -> pd.DataFrame:
    """
    Computes mean final infectious fractions over a parameter grid.

    For each basic reproduction number, mutation rates are processed in
    ascending order. Once a result exceeds upper_threshold, higher rates
    are not evaluated and their stored values are cleared.

    Existing results are loaded unless recompute is True. Computed values
    are saved after each grid point.

    Parameters
    ----------
    sigma : float
        Cross-immunity factor used when introducing a mutant.
    sigma_index : int
        Index used to derive random seeds for this sigma value.
    r0s : np.ndarray
        Basic reproduction numbers used as row indices.
    mutation_rates : np.ndarray
        Strictly increasing mutation rates used as column labels.
    initial_infectious : float
        Initial infectious fraction and fraction introduced with a mutant.
    tf : float
        End time of the simulation.
    gamma : float
        Recovery rate of the initial variant.
    tol : float
        Convergence tolerance passed to the stochastic solver.
    filename : Path
        Path to the CSV file used to load and save results. Its parent
        directory must already exist.
    seed : int
        Seed used to create random streams for each grid point.
    max_variants : int
        Maximum number of variants retained after a mutation.
    upper_threshold : float
        Threshold above which higher mutation rates are skipped.
    recompute : bool
        If True, discards existing cached results and recomputes the grid.

    Returns
    -------
    results : pd.DataFrame
        Mean final fractions infectious with at least one variant. Rows
        correspond to r0s and columns to mutation_rates. Skipped or missing
        values are NaN.

    Raises
    ------
    ValueError
        If max_variants is less than one, mutation_rates are not strictly
        increasing, or a computed result is non-finite.
    """
    if max_variants < 1:
        raise ValueError("max_variants must be at least 1.")

    if np.any(np.diff(mutation_rates) <= 0):
        raise ValueError("mutation_rates must be strictly increasing.")

    if filename.exists() and not recompute:
        results = pd.read_csv(filename, index_col=0)
        results.index = results.index.astype(float)
        results.columns = results.columns.astype(float)
        results = results.reindex(index=r0s, columns=mutation_rates)
    else:
        results = pd.DataFrame(
            np.nan,
            index=r0s,
            columns=mutation_rates,
        )

        # Replace old results immediately when recomputation is requested.
        results.to_csv(filename)

    x0 = [1 - initial_infectious, 0, initial_infectious]
    extinction_threshold = initial_infectious / 2

    for i, r0 in enumerate(r0s):
        for j, mutation_rate in enumerate(mutation_rates):
            value = results.iloc[i, j]

            if pd.notna(value):
                print(
                    f"Loaded sigma={sigma}, r0={r0}, "
                    f"m={mutation_rate}: {value:.6g}"
                )
            else:
                seed_sequence = np.random.SeedSequence(
                    [seed, sigma_index, i, j]
                )
                solver_seed, parent_seed = seed_sequence.spawn(2)
                solver_rng = np.random.default_rng(solver_seed)
                parent_rng = np.random.default_rng(parent_seed)

                beta = [r0 * gamma]
                gamma_values = [gamma]
                sigma_matrix = [[1.0]]
                V, G, T, S = construct_matrices(gamma_values, sigma_matrix)

                stats = solve_shsvd(
                    multi_variant_model_with_matrices,
                    mutation_probability_function,
                    mutation_transition,
                    x0,
                    (0, tf),
                    jump_rate_bound=mutation_rate * 0.1,
                    check_jump_rate=True,
                    jump_set_function=extinction_function,
                    jump_set_transition_function=extinction_transition,
                    flow_args=(
                        beta,
                        gamma_values,
                        sigma_matrix,
                        V,
                        G,
                        T,
                        S,
                        0.0,  # demographic rate
                        False,  # compute_dn_variant
                        False,  # compute_dn
                    ),
                    jump_rate_args=(
                        mutation_rate,
                        1,
                        False,
                        False,
                    ),
                    transition_args=(
                        sigma,
                        initial_infectious,
                        parent_rng,
                        max_variants,
                    ),
                    jump_set_args=(
                        extinction_threshold,
                        1,
                        False,
                        False,
                    ),
                    norm_order=[1, 2],
                    collect_jump_times=True,
                    tol=tol,
                    min_iterations=50,
                    custom_evaluation_functions=[total_infectious],
                    convergence_estimate=("cef", 0),
                    convergence_estimate_type=[("time", tf)],
                    rng=solver_rng,
                )

                value = float(stats.cef_means[0][-1])
                if not np.isfinite(value):
                    raise ValueError(
                        f"Non-finite result for sigma={sigma}, "
                        f"r0={r0}, m={mutation_rate}."
                    )

                results.iloc[i, j] = value
                results.to_csv(filename)

                print(
                    f"Computed sigma={sigma}, r0={r0}, "
                    f"m={mutation_rate}: {value:.6g}"
                )

            if value > upper_threshold:
                # Higher rates are not computed or retained in the CSV.
                results.iloc[i, j + 1 :] = np.nan
                results.to_csv(filename)

                print(
                    f"Upper threshold reached for sigma={sigma}, "
                    f"r0={r0} at m={mutation_rate}; "
                    "skipping higher rates."
                )
                break

    return results


def classify_results(
    results: pd.DataFrame,
    lower_threshold: float,
    upper_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classifies mean final infectious fractions and marks inferred values.

    For each row, all cells after the first value above upper_threshold are
    assigned class 2 without evaluating their stored values. Non-finite
    values before that point remain unclassified.

    Parameters
    ----------
    results : pd.DataFrame
        Mean final infectious fractions, with mutation rates in ascending
        order across columns.
    lower_threshold : float
        Lower classification threshold.
    upper_threshold : float
        Upper classification threshold.

    Returns
    -------
    classes : np.ndarray
        Classification matrix with the same shape as results:

        - 0: value below lower_threshold.
        - 1: value between the thresholds, including both boundaries.
        - 2: value above upper_threshold or inferred after a crossing.
        - NaN: unclassified value.
    inferred : np.ndarray
        Boolean matrix identifying cells assigned class 2 after the first
        upper-threshold crossing in each row.
    """
    values = results.to_numpy(dtype=float)
    classes = np.full(values.shape, np.nan)
    inferred = np.zeros(values.shape, dtype=bool)

    for i, row in enumerate(values):
        for j, value in enumerate(row):
            if not np.isfinite(value):
                continue

            if value < lower_threshold:
                classes[i, j] = 0
            elif value <= upper_threshold:
                classes[i, j] = 1
            else:
                classes[i, j] = 2
                classes[i, j + 1 :] = 2
                inferred[i, j + 1 :] = True
                break

    return classes, inferred


def plot_results(
    sigma: float,
    r0s: np.ndarray,
    mutation_rates: np.ndarray,
    classes: np.ndarray,
    lower_threshold: float,
    upper_threshold: float,
    plot_folder: str | Path,
    fileformat: str,
    dpi: int,
    fontsize_text: int,
    fontsize_ticks: int,
    tf: float,
) -> None:
    """
    Saves and displays a filled contour plot of the persistence classification.

    Classes are shown in red, white and green. Missing classifications are
    masked. Inferred green values are not distinguished from computed ones.

    Parameters
    ----------
    sigma : float
        Cross-immunity factor, used in the output filename.
    r0s : np.ndarray
        Basic reproduction numbers corresponding to the rows of classes.
    mutation_rates : np.ndarray
        Mutation rates corresponding to the columns of classes.
    classes : np.ndarray
        Classification matrix with shape
        (len(r0s), len(mutation_rates)).
    lower_threshold : float
        Lower classification threshold, used in the legend.
    upper_threshold : float
        Upper classification threshold, used in the legend.
    plot_folder : str or Path
        Output directory. Created if it does not exist.
    fileformat : str
        Output file format, for example 'pdf' or 'png'.
    dpi : int
        Resolution used when saving the plot.
    fontsize_text : int
        Font size for axis labels.
    fontsize_ticks : int
        Font size for tick labels and the legend.
    tf : float
        Simulation end time, used in the legend.
    """
    plot_folder = Path(plot_folder)
    plot_folder.mkdir(parents=True, exist_ok=True)

    source_cmap = plt.colormaps["PiYG"]
    red = source_cmap(0.05)
    green = source_cmap(0.95)

    cmap = ListedColormap([red, "white", green])
    levels = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(levels, cmap.N)

    fig, ax = plt.subplots()

    ax.contourf(
        r0s,
        mutation_rates,
        np.ma.masked_invalid(classes.T),
        levels=levels,
        cmap=cmap,
        norm=norm,
    )

    handles = [
        Patch(
            facecolor=red,
            label=(
                rf"Mean $I_{{\mathrm{{any}}}}({tf:g})"
                rf" < {lower_threshold:g}$"
            ),
        ),
        Patch(
            facecolor="white",
            edgecolor="black",
            label=(
                rf"${lower_threshold:g} \leq$ "
                rf"Mean $I_{{\mathrm{{any}}}}({tf:g})"
                rf" \leq {upper_threshold:g}$"
            ),
        ),
        Patch(
            facecolor=green,
            label=(
                rf"Mean $I_{{\mathrm{{any}}}}({tf:g})"
                rf" > {upper_threshold:g}$"
            ),
        ),
    ]

    ax.set_xlabel(
        r"Basic reproduction number $R_0$",
        fontsize=fontsize_text,
    )
    ax.set_ylabel(r"Mutation rate $\mu$", fontsize=fontsize_text)
    ax.tick_params(axis="both", labelsize=fontsize_ticks)

    fig.legend(
        handles=handles,
        fontsize=fontsize_ticks,
        loc="upper center",
        bbox_to_anchor=(0.55, 0.05),
        ncol=1,
    )

    fig.tight_layout()
    filename = plot_folder / (
        f"persistence_thresholds_cross_immunity_sigma_{sigma:.2f}.{fileformat}"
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

# Model parameters
initial_infectious = 0.001
gamma = 0.1
betas = 0.01 * np.arange(11, 26)
r0s = np.round(betas / gamma, 1)
mutation_rates = np.array(
    [
        0.01,
        0.1,
        0.11,
        0.12,
        0.13,
        0.14,
        0.15,
        0.16,
        0.17,
        0.18,
        0.19,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.5,
        0.6,
    ]
)
sigma_values = [0.25, 0.5, 0.75]
lower_threshold = initial_infectious / 2
upper_threshold = 0.05

# Solver settings
recompute = False
tf = 1000
seed = 42
tol = 1e-2
max_variants = 7

for sigma_index, sigma in enumerate(sigma_values):
    filename = data_folder / (
        f"mean_final_i_cross_immunity_sigma_{sigma:.2f}.csv"
    )

    results = compute_final_infections(
        sigma=sigma,
        sigma_index=sigma_index,
        r0s=r0s,
        mutation_rates=mutation_rates,
        initial_infectious=initial_infectious,
        tf=tf,
        gamma=gamma,
        tol=tol,
        filename=filename,
        seed=seed,
        max_variants=max_variants,
        upper_threshold=upper_threshold,
        recompute=recompute,
    )

    classes, inferred = classify_results(
        results,
        lower_threshold=lower_threshold,
        upper_threshold=upper_threshold,
    )

    plot_results(
        sigma=sigma,
        r0s=r0s,
        mutation_rates=mutation_rates,
        classes=classes,
        lower_threshold=lower_threshold,
        upper_threshold=upper_threshold,
        plot_folder=plot_folder,
        fileformat=fileformat,
        dpi=dpi,
        fontsize_text=fontsize_text,
        fontsize_ticks=fontsize_ticks,
        tf=tf,
    )
