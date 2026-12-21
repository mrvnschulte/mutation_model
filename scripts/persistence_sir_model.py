"""
Computes mean final infectious fractions in an SIR mutation model.

Existing results can be loaded from a CSV file and missing grid points are
computed.
"""

from pathlib import Path

from matplotlib.colors import BoundaryNorm
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from mutation_model import (
    final_recovered,
    mutation_probability_sir,
    sir_model,
    total_infectious,
)
from numerical_simulation_of_shsvd import solve_shsvd


def transition_with_variant_limit(
    t: float,
    x: ArrayLike,
    max_variants: int,
    i_start: float = 0.001,
) -> list[float]:
    """
    Introduces a variant and enforces the maximum number of variants.

    A new susceptible-infectious-recovered block is appended to the state.
    If the variant limit is exceeded, the oldest block is removed.

    Parameters
    ----------
    t : float
        Time of the mutation. Not used.
    x : array-like
        Current state as consecutive SIR blocks.
    max_variants : int
        Maximum number of variants retained after the transition.
    i_start : float, optional
        Initial infectious fraction of the new variant. The default is 0.001.

    Returns
    -------
    x_new : list
        State after adding the new variant and any required removal.

    Raises
    ------
    ValueError
        If max_variants is less than one.
    """
    if max_variants < 1:
        raise ValueError("max_variants must be at least 1.")

    x_new = list(x)
    x_new.extend([1 - i_start, i_start, 0])

    if len(x_new) // 3 > max_variants:
        x_new = x_new[3:]

    return x_new


def compute_final_infections(
    r0s: ArrayLike,
    mutation_rates: ArrayLike,
    x0: ArrayLike,
    tf: float,
    gamma: float,
    tol: float,
    filename: Path,
    seed: int,
    max_variants: int,
    recompute: bool = False,
) -> pd.DataFrame:
    """
    Computes mean final infectious values over a parameter grid.

    Existing results are loaded unless recompute is True. Missing grid
    points are estimated using stochastic simulations and saved after each
    completed computation.

    Parameters
    ----------
    r0s : array-like
        Basic reproduction numbers used as row indices.
    mutation_rates : array-like
        Mutation rates used as column labels.
    x0 : array-like
        Initial state as consecutive SIR blocks.
    tf : float
        End time of the simulation.
    gamma : float
        Recovery rate. The transmission rate is computed as r0 * gamma.
    tol : float
        Convergence tolerance passed to the stochastic solver.
    filename : Path
        Path to the CSV file used to load and save results. Its parent
        directory must already exist.
    seed : int
        Seed used to create a random stream for each grid point.
    max_variants : int
        Maximum number of variants retained after a mutation.
    recompute : bool, optional
        If True, ignores cached results and recomputes the grid. The default
        is False.

    Returns
    -------
    results : pd.DataFrame
        Mean final infectious values. Rows correspond to r0s and columns to
        mutation_rates.

    Raises
    ------
    ValueError
        If max_variants is less than one, x0 does not consist of complete
        SIR blocks, or x0 contains more than max_variants blocks.
    """
    if max_variants < 1:
        raise ValueError("max_variants must be at least 1.")
    if len(x0) % 3 != 0 or len(x0) // 3 > max_variants:
        raise ValueError("x0 must contain at most max_variants SIR blocks.")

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

    for i, r0 in enumerate(r0s):
        for j, mutation_rate in enumerate(mutation_rates):
            if pd.notna(results.iloc[i, j]):
                print(f"Loaded r0={r0}, m={mutation_rate}")
                continue

            # Each grid point has its own reproducible random stream.
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, j]))

            stats = solve_shsvd(
                sir_model,
                mutation_probability_sir,
                transition_with_variant_limit,
                x0,
                (0, tf),
                jump_rate_bound=mutation_rate * 0.1,
                check_jump_rate=True,
                norm_order=[1, 2],
                collect_jump_times=True,
                flow_args=(r0 * gamma, gamma),
                jump_rate_args=(mutation_rate,),
                transition_args=(max_variants,),
                tol=tol,
                min_iterations=50,
                custom_evaluation_functions=[total_infectious],
                convergence_estimate=("cef", 0),
                convergence_estimate_type=[("time", tf)],
                rng=rng,
            )

            results.iloc[i, j] = stats.cef_means[0][-1]
            print(f"Computed r0={r0}, m={mutation_rate}")

            # Preserve completed grid points if computation is interrupted.
            results.to_csv(filename)

    return results


def plot_results(
    r0s: np.ndarray,
    mutation_rates: ArrayLike,
    final_i_values: np.ndarray,
    plot_folder: str | Path,
    fileformat: str,
    dpi: int,
    fontsize_text: int,
    fontsize_ticks: int,
    tf: float,
    gamma: float,
    initial_susceptible: float,
) -> None:
    """
    Saves and displays mesh and filled contour plots of mean final infectious
    values in both axis orientations.

    The reference curve is computed for the original model without a
    variant limit.

    Parameters
    ----------
    r0s : np.ndarray
        Basic reproduction numbers corresponding to the rows of
        final_i_values.
    mutation_rates : array-like
        Mutation rates corresponding to the columns of final_i_values.
    final_i_values : np.ndarray
        Mean final infectious values with shape
        (len(r0s), len(mutation_rates)).
    plot_folder : str or Path
        Output directory. Created if it does not exist.
    fileformat : str
        Requested output format. Currently overridden with 'pdf'.
    dpi : int
        Resolution used when saving the plots.
    fontsize_text : int
        Font size for axis and colorbar labels.
    fontsize_ticks : int
        Font size for tick labels and the legend.
    tf : float
        Simulation end time, used in the colorbar label.
    gamma : float
        Recovery rate used to compute the reference curve.
    initial_susceptible : float
        Initial susceptible fraction used to compute the reference curve.
    """
    plot_folder = Path(plot_folder)
    plot_folder.mkdir(parents=True, exist_ok=True)

    ticks = [0, 0.0005, 0.001, 0.05, 0.1, 1]
    cmap = plt.colormaps["PiYG"]

    boundaries = np.unique(
        np.concatenate(
            [
                np.linspace(0, 0.001, 22),
                np.linspace(0.001, 0.1, 16),
                np.linspace(0.1, 1, 6),
            ]
        )
    )
    levels = np.concatenate(
        [
            np.linspace(0, 0.001, 22),
            np.linspace(0.001 * 1.01, 0.1, 16),
            np.linspace(0.1 * 1.01, 1, 6),
        ]
    )
    norm = BoundaryNorm(boundaries, cmap.N, clip=True)

    # Reference threshold of the original, unlimited model.
    r0_smooth = np.linspace(r0s[0], r0s[-1], 501)
    critical_m_smooth = np.array(
        [gamma / final_recovered(r0, initial_susceptible) for r0 in r0_smooth]
    )

    for swapped in (False, True):
        for plot_type in ("mesh", "contour"):
            fig, ax = plt.subplots()

            if swapped:
                x_values = mutation_rates
                y_values = r0s
                z_values = final_i_values
            else:
                x_values = r0s
                y_values = mutation_rates
                z_values = final_i_values.T

            if plot_type == "mesh":
                plot = ax.pcolormesh(
                    x_values,
                    y_values,
                    z_values,
                    shading="auto",
                    cmap=cmap,
                    norm=norm,
                )
            else:
                plot = ax.contourf(
                    x_values,
                    y_values,
                    z_values,
                    levels=levels,
                    cmap=cmap,
                    norm=norm,
                )

            colorbar = fig.colorbar(
                plot,
                ax=ax,
                ticks=ticks,
                boundaries=boundaries,
                format="%.4f",
            )
            colorbar.set_label(
                rf"Mean $I_{{\mathrm{{any}}}}({tf:g})$",
                fontsize=fontsize_text,
            )
            colorbar.ax.tick_params(labelsize=fontsize_ticks)

            if swapped:
                ax.plot(
                    critical_m_smooth,
                    r0_smooth,
                    color="red",
                    label=r"$M_0=1$",
                )
                ax.set_xlabel(r"Mutation rate $\mu$", fontsize=fontsize_text)
                ax.set_ylabel(
                    r"Basic reproduction number $R_0$",
                    fontsize=fontsize_text,
                )
            else:
                ax.plot(
                    r0_smooth,
                    critical_m_smooth,
                    color="red",
                    label=r"$M_0=1$",
                )
                ax.set_xlabel(
                    r"Basic reproduction number $R_0$",
                    fontsize=fontsize_text,
                )
                ax.set_ylabel(r"Mutation rate $\mu$", fontsize=fontsize_text)

            ax.tick_params(axis="both", labelsize=fontsize_ticks)
            ax.legend(fontsize=fontsize_ticks)

            orientation = "swapped" if swapped else ""
            fig.tight_layout()
            fig.savefig(
                plot_folder
                / f"mean_final_i_sir_{plot_type}_{orientation}.{fileformat}",
                dpi=dpi,
                bbox_inches="tight",
            )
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
x0 = [0.999, 0.001, 0]
gamma = 0.1
betas = 0.01 * np.arange(11, 26)
r0s = np.round(betas / gamma, 1)
mutation_rates = [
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

# Solver settings
recompute = False
tf = 1000
seed = 42
tol = 1e-2
max_variants = 100

results = compute_final_infections(
    r0s=r0s,
    mutation_rates=mutation_rates,
    x0=x0,
    tf=tf,
    gamma=gamma,
    tol=tol,
    filename=(data_folder / "mean_final_i_sir.csv"),
    seed=seed,
    max_variants=max_variants,
    recompute=recompute,
)

plot_results(
    r0s=r0s,
    mutation_rates=mutation_rates,
    final_i_values=results.to_numpy(),
    plot_folder=plot_folder,
    fileformat=fileformat,
    dpi=dpi,
    fontsize_text=fontsize_text,
    fontsize_ticks=fontsize_ticks,
    tf=tf,
    gamma=gamma,
    initial_susceptible=x0[0],
)
