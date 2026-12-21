"""
Numerically investigates the final epidemic size when a second variant
appears after a fixed delay.

For multiple values of the basic reproduction number of variant 2, the model
is simulated over a grid of cross-immunity factors and introduction times.

The cumulative final size is the sum of the variant-specific infection
counters. It counts infection events, not distinct infected individuals.
An individual infected with both variants contributes to both counters.

Existing CSV files are loaded when recompute=False. The original CSV format
and filenames are retained.
"""

from pathlib import Path

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

import numpy as np
from scipy.integrate import solve_ivp

from cross_immunity_model import (
    construct_matrices,
    multi_variant_model_with_matrices,
)
from mutation_model import (
    new_variant_transition_function_with_matrices,
)
from numerical_simulation_of_shsvd import solve_hsvd


def compute_final_sizes(
    r0_2: float,
    cross_immunities: np.ndarray,
    delays: np.ndarray,
    beta_1: float,
    gamma_1: float,
    gamma_2: float,
    b: float,
    initial_infectious: float,
    t0: float,
    tf: float,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute variant-specific final infection counts over a parameter grid.

    Rows correspond to cross-immunity values and columns to introduction
    times of variant 2. The initial state and transition arguments follow the
    original delayed-mutation simulation.

    Parameters
    ----------
    r0_2 : float
        Basic reproduction number of variant 2.
    cross_immunities : np.ndarray
        Cross-immunity values.
    delays : np.ndarray
        Introduction times of variant 2.
    beta_1 : float
        Transmission rate of variant 1.
    gamma_1 : float
        Recovery rate of variant 1.
    gamma_2 : float
        Recovery rate of variant 2.
    b : float
        Natural birth and death rate.
    initial_infectious : float
        Initial infectious fraction and fraction introduced at the jump.
    t0 : float
        Start time of the simulation.
    tf : float
        End time of the simulation.
    verbose : bool, optional
        Print progress after each cross-immunity value.

    Returns
    -------
    final_size_1, final_size_2 : np.ndarray
        Final cumulative infections with variant 1.
    final_size_2 : np.ndarray
        Final cumulative infections with variant 2.
    """
    # Parameters and initial state as vectors and matrices
    beta = [beta_1]
    gamma = [gamma_1]
    sigma = [[1.0]]
    beta_2 = r0_2 * (gamma_2 + b)
    x0 = np.array(
        [1.0 - initial_infectious, 0.0, initial_infectious, initial_infectious]
    )
    V, G, T, S = construct_matrices(gamma, sigma)
    t_eval = np.arange(t0, tf + 1)

    # Evaluation grid
    shape = (len(cross_immunities), len(delays))
    final_size_1 = np.zeros(shape)
    final_size_2 = np.zeros(shape)

    # Solve system for each value and store infection count at simulation end
    for i, sigma_12 in enumerate(cross_immunities):
        for j, delay in enumerate(delays):
            solution = solve_hsvd(
                multi_variant_model_with_matrices,
                x0,
                (t0, tf),
                t_eval=t_eval,
                jump_times=[delay],
                jump_time_transition_function=(
                    new_variant_transition_function_with_matrices
                ),
                flow_args=(
                    beta,
                    gamma,
                    sigma,
                    V,
                    G,
                    T,
                    S,
                    b,
                    True,  # compute_dn_variant
                    False,  # compute_dn
                ),
                jump_time_transition_args=(
                    beta_2,
                    gamma_2,
                    [sigma_12],
                    initial_infectious,
                ),
            )

            final_state = solution(tf)
            final_size_1[i, j] = final_state[-2]
            final_size_2[i, j] = final_state[-1]

        if verbose:
            print(
                f"R_0,2={r0_2:.2f}: "
                f"cross-immunity {i + 1}/{len(cross_immunities)} "
                f"({sigma_12:.3f})"
            )

    return final_size_1, final_size_2


def save_final_sizes(
    filename: str | Path,
    cross_immunities: np.ndarray,
    delays: np.ndarray,
    final_sizes: np.ndarray,
) -> None:
    """
    Save a final-size matrix in the original CSV format.

    The first column contains cross-immunity values. The header contains the
    introduction times.

    Parameters
    ----------
    filename : str or Path
        Filename of the CSV file to be stored.
    cross_immunities : np.ndarray
        Cross-immunity values, one per row of `final_sizes`.
    delays : np.ndarray
        Introduction times, one per column of `final_sizes`.
    final_sizes : np.ndarray
        Final-size matrix with shape
        (len(cross_immunities), len(delays)).
    """
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)

    data = np.column_stack((cross_immunities, final_sizes))

    np.savetxt(
        filename,
        data,
        delimiter=",",
        header="sigma," + ",".join(map(str, delays)),
        comments="",
    )


def load_final_sizes(
    filename: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads a final-size matrix from the original CSV format.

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
        Introduction times, one per column of final_sizes.
    final_sizes : np.ndarray
        Final-size matrix with shape
        (len(cross_immunities), len(delays)).

    Raises
    ------
    ValueError
        If the header is invalid, numeric values cannot be parsed, or the
        number of data columns does not match the header.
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
        raise ValueError(
            f"Data and header dimensions do not match: {filename}"
        )

    cross_immunities = data[:, 0]
    final_sizes = data[:, 1:]

    return cross_immunities, delays, final_sizes


def plot_final_sizes(
    delays: np.ndarray,
    cross_immunities: np.ndarray,
    final_sizes: np.ndarray,
    colorbar_label: str,
    plot_type: str,
    filename: str | Path,
    mark_maximum: bool = False,
) -> None:
    """
    Plots a final-size matrix as a heatmap or filled contour plot.

    If mark_maximum is True, the maximum is marked for every second
    cross-immunity value. In case of ties, the first delay is selected.

    Parameters
    ----------
    delays : np.ndarray
        Introduction times of variant 2.
    cross_immunities : np.ndarray
        Cross-immunity values.
    final_sizes : np.ndarray
        Final-size matrix with one row per cross-immunity value and one
        column per introduction time.
    colorbar_label : str
        Label of the colorbar.
    plot_type : str
        Type of plot, either 'pcolormesh' or 'contourf'.
    filename : str or Path
        Path where the plot is saved.
    mark_maximum : bool, optional
        If True, marks the delay maximizing final size for every second
        cross-immunity value. The default is False.

    Raises
    ------
    ValueError
        If plot_type is not 'pcolormesh' or 'contourf'.
    """
    fig, ax = plt.subplots()

    if plot_type == "pcolormesh":
        plot = ax.pcolormesh(
            delays,
            cross_immunities,
            final_sizes,
            shading="auto",
        )
    elif plot_type == "contourf":
        plot = ax.contourf(delays, cross_immunities, final_sizes)
    else:
        raise ValueError("plot_type must be 'pcolormesh' or 'contourf'.")

    colorbar = fig.colorbar(plot, ax=ax)
    colorbar.set_label(colorbar_label, fontsize=fontsize_text)
    colorbar.ax.tick_params(labelsize=fontsize_ticks)

    if mark_maximum:
        max_indices = np.argmax(final_sizes, axis=1)
        ax.scatter(
            delays[max_indices[::2]],
            cross_immunities[::2],
            color="red",
            marker="x",
            label="Maximum",
            s=10,
        )
        ax.legend(fontsize=fontsize_ticks)

    ax.set_xlabel("Time of mutation", fontsize=fontsize_text)
    ax.set_ylabel(r"Cross-immunity $\sigma_{12}$", fontsize=fontsize_text)
    ax.tick_params(axis="both", labelsize=fontsize_ticks)

    fig.tight_layout()

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    plt.show()
    plt.close(fig)


def plot_final_sizes_over_delay(
    delays: np.ndarray,
    cross_immunities: np.ndarray,
    final_size_1: np.ndarray,
    final_size_2: np.ndarray,
    sigma_12: float,
    filename: str | Path | None = None,
) -> None:
    """
    Plots variant-specific and cumulative final sizes over introduction time.

    The requested cross-immunity value must be present in the grid.

    Parameters
    ----------
    delays : np.ndarray
        Introduction times of variant 2.
    cross_immunities : np.ndarray
        Cross-immunity values.
    final_size_1 : np.ndarray
        Final infections with variant 1, with one row per cross-immunity
        value and one column per introduction time.
    final_size_2 : np.ndarray
        Final infections with variant 2, with the same shape as final_size_1.
    sigma_12 : float
        Cross-immunity value to plot.
    filename : str, Path or None, optional
        Path where the plot is saved. If None, the plot is not saved. The
        default is None.

    Raises
    ------
    ValueError
        If sigma_12 is not present in the cross-immunity grid.
    """
    matching_indices = np.flatnonzero(
        np.isclose(cross_immunities, sigma_12, rtol=0.0, atol=1e-10)
    )

    if len(matching_indices) == 0:
        raise ValueError(
            f"Cross-immunity {sigma_12} is not present in the grid."
        )

    index = matching_indices[0]
    final_size_total = final_size_1[index] + final_size_2[index]

    fig, ax = plt.subplots()

    ax.plot(delays, final_size_1[index], label="Strain 1")
    ax.plot(delays, final_size_2[index], label="Strain 2")
    ax.plot(delays, final_size_total, label="Cumulative")

    ax.set_xlabel("Time of mutation", fontsize=fontsize_text)
    ax.set_ylabel("Final number\nof infections", fontsize=fontsize_text)
    ax.set_xlim(delays[0], delays[-1])
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="both", labelsize=fontsize_ticks)
    ax.grid(alpha=alpha_grid)

    fig.legend(
        fontsize=fontsize_ticks,
        loc="upper center",
        bbox_to_anchor=(0.57, 0.02),
        ncol=2,
    )

    plt.tight_layout()

    if filename is not None:
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filename, dpi=dpi, bbox_inches="tight")

    plt.show()
    plt.close(fig)


def plot_maximum_delays(
    results: dict[
        float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ],
    beta_1: float,
    gamma_1: float,
    b: float,
    initial_infectious: float,
    t0: float,
    filename: str | Path | None = None,
) -> None:
    """
    Plots introduction times maximizing cumulative final size.

    Marker shape identifies the basic reproduction number of variant 2.
    Marker color shows the range of cumulative final sizes over introduction
    times. All series share the same color scale. Every third cross-immunity
    value is plotted.

    The infectious fraction of variant 1 without variant 2 is shown on a
    second y-axis. In case of ties, the first delay is selected.

    Parameters
    ----------
    results : dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        Results keyed by the basic reproduction number of variant 2. Each
        value contains cross-immunity values, introduction times, final
        infections with variant 1 and final infections with variant 2.
        Each final-size matrix has one row per cross-immunity value and one
        column per introduction time.
    beta_1 : float
        Transmission rate of variant 1.
    gamma_1 : float
        Recovery rate of variant 1.
    b : float
        Natural birth and death rate.
    initial_infectious : float
        Initial infectious fraction of variant 1.
    t0 : float
        Start time of the one-variant simulation.
    filename : str, Path or None, optional
        Path where the plot is saved. If None, the plot is not saved.
        The default is None.

    Raises
    ------
    ValueError
        If results is empty, too many marker shapes are required, a final-size
        matrix does not match its parameter grid, or cumulative values are
        non-finite.
    RuntimeError
        If the one-variant simulation fails.
    """
    if not results:
        raise ValueError("No results were supplied.")

    markers = ["o", "s", "^", "D", "v", "P", "X"]
    if len(results) > len(markers):
        raise ValueError("Not enough marker shapes for all R_0,2 values.")

    # Determine one shared color scale across all R_0,2 values.
    ranges = []
    for (
        cross_immunities,
        delays,
        final_size_1,
        final_size_2,
    ) in results.values():
        expected_shape = (len(cross_immunities), len(delays))
        if (
            final_size_1.shape != expected_shape
            or final_size_2.shape != expected_shape
        ):
            raise ValueError(
                "Final-size matrices do not match the parameter grid."
            )

        final_size_total = final_size_1 + final_size_2
        if not np.all(np.isfinite(final_size_total)):
            raise ValueError("Final-size matrices contain non-finite values.")

        ranges.append(np.ptp(final_size_total, axis=1))

    norm = Normalize(
        vmin=0,
        vmax=max(np.max(values) for values in ranges),
    )

    fig, ax = plt.subplots()
    legend_handles = []

    for marker, (r0_2, data) in zip(markers, sorted(results.items())):
        cross_immunities, delays, final_size_1, final_size_2 = data
        final_size_total = final_size_1 + final_size_2

        max_indices = np.argmax(final_size_total, axis=1)
        max_delays = delays[max_indices]
        final_size_range = np.ptp(final_size_total, axis=1)

        scatter = ax.scatter(
            max_delays[::3],
            cross_immunities[::3],
            c=final_size_range[::3],
            cmap="viridis",
            norm=norm,
            marker=marker,
            s=10,
        )

        legend_handles.append(
            Line2D(
                [],
                [],
                color="black",
                marker=marker,
                linestyle="none",
                label=rf"$R_{{0,2}}={r0_2:g}$",
            )
        )

    colorbar = fig.colorbar(scatter, ax=ax, pad=0.18)
    colorbar.set_label(
        "Additional infections",
        fontsize=fontsize_text,
    )
    colorbar.ax.tick_params(labelsize=fontsize_ticks)

    # Simulate variant 1 without introducing variant 2.
    beta = [beta_1]
    gamma = [gamma_1]
    sigma = [[1.0]]
    V, G, T, S = construct_matrices(gamma, sigma)
    x0 = np.array([1.0 - initial_infectious, 0.0, initial_infectious])

    max_time = max(np.max(data[1]) for data in results.values())
    t_eval = np.linspace(t0, max_time, 1001)

    solution = solve_ivp(
        multi_variant_model_with_matrices,
        (t0, max_time),
        x0,
        t_eval=t_eval,
        args=(beta, gamma, sigma, V, G, T, S, b),
    )

    if not solution.success:
        raise RuntimeError(f"Simulation failed: {solution.message}")

    # The third state is the infectious fraction for one variant.
    ax_infectious = ax.twinx()
    (infectious_line,) = ax_infectious.plot(
        solution.t,
        solution.y[2],
        color="tab:red",
        linestyle="--",
    )
    ax_infectious.set_ylabel(
        r"Infectious fraction $I_1$",
        fontsize=fontsize_text,
        color="tab:red",
    )
    ax_infectious.tick_params(
        axis="y",
        labelsize=fontsize_ticks,
        labelcolor="tab:red",
    )
    ax_infectious.set_ylim(bottom=0)

    ax.set_xlabel("Time of mutation", fontsize=fontsize_text)
    ax.set_ylabel(r"Cross-immunity $\sigma_{12}$", fontsize=fontsize_text)
    ax.tick_params(axis="both", labelsize=fontsize_ticks)
    ax.grid(alpha=alpha_grid)
    ax.legend(
        handles=legend_handles,
        fontsize=fontsize_ticks,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
    )

    fig.tight_layout()

    if filename is not None:
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    plt.show()
    plt.close(fig)


# Plot and output settings
dpi = 1200
fontsize_text = 16
fontsize_ticks = 14
alpha_grid = 0.7
sigma_12_values = [0.2, 0.8]

data_folder = Path("../data")
plot_folder = Path("../plots")
fileformat = "pdf"

recompute = False
verbose = True

# Fixed model parameters
t0 = 0
tf = 500

beta_1 = 0.3
gamma_1 = 0.1
gamma_2 = 0.1
b = 0.0

initial_infectious = 1e-4

r0_1 = beta_1 / (gamma_1 + b)
r0_2_values = [3.5, 5.0, 7.0, 9.0]

# Parameter grid
resolution_delay = 101
resolution_sigma = 101

cross_immunity_grid = np.linspace(0.0, 1.0, resolution_sigma)
delay_grid = np.linspace(0.0, 100.0, resolution_delay)

selected_r0_2_values = [3.5, 5.0, 7.0, 9.0]
maximum_delay_results = {}

### STEP 1: Load or compute final sizes

for r0_2 in r0_2_values:
    file_1 = data_folder / (
        f"final_infections_1_delayed_mutation_"
        f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.csv"
    )
    file_2 = data_folder / (
        f"final_infections_2_delayed_mutation_"
        f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.csv"
    )

    if not recompute and file_1.exists() and file_2.exists():
        cross_immunities, delays, final_size_1 = load_final_sizes(file_1)
        cross_immunities_2, delays_2, final_size_2 = load_final_sizes(file_2)

        if (
            cross_immunities.shape != cross_immunities_2.shape
            or delays.shape != delays_2.shape
            or not np.allclose(cross_immunities, cross_immunities_2)
            or not np.allclose(delays, delays_2)
        ):
            raise ValueError(
                f"The parameter grids in {file_1} and {file_2} differ."
            )

        if verbose:
            print(f"Loaded final sizes for R_0,2={r0_2:.2f}.")

    else:
        cross_immunities = cross_immunity_grid
        delays = delay_grid

        final_size_1, final_size_2 = compute_final_sizes(
            r0_2=r0_2,
            cross_immunities=cross_immunities,
            delays=delays,
            beta_1=beta_1,
            gamma_1=gamma_1,
            gamma_2=gamma_2,
            b=b,
            initial_infectious=initial_infectious,
            t0=t0,
            tf=tf,
            verbose=verbose,
        )

        save_final_sizes(file_1, cross_immunities, delays, final_size_1)
        save_final_sizes(file_2, cross_immunities, delays, final_size_2)

        if verbose:
            print(f"Saved final sizes for R_0,2={r0_2:.2f}.")

    final_size_total = final_size_1 + final_size_2

    if any(np.isclose(r0_2, value) for value in selected_r0_2_values):
        maximum_delay_results[r0_2] = (
            cross_immunities,
            delays,
            final_size_1,
            final_size_2,
        )

    ### STEP 2: Plot variant-specific and cumulative final sizes

    plot_data = [
        ("variant_1", final_size_1, "Final infections with strain 1"),
        ("variant_2", final_size_2, "Final infections with strain 2"),
        ("total", final_size_total, "Final number of infections"),
    ]

    for plot_type in ("pcolormesh", "contourf"):
        for name, final_sizes, colorbar_label in plot_data:
            filename = plot_folder / (
                f"final_size_delayed_mutation_{name}_{plot_type}_"
                f"r01_{r0_1:.0f}_r02_{r0_2:.2f}.{fileformat}"
            )

            plot_final_sizes(
                delays=delays,
                cross_immunities=cross_immunities,
                final_sizes=final_sizes,
                colorbar_label=colorbar_label,
                plot_type=plot_type,
                filename=filename,
                mark_maximum=(name == "total" and plot_type == "contourf"),
            )

    ### STEP 3: Plot final sizes over introduction time

    for sigma_12 in sigma_12_values:
        plot_final_sizes_over_delay(
            delays=delays,
            cross_immunities=cross_immunities,
            final_size_1=final_size_1,
            final_size_2=final_size_2,
            sigma_12=sigma_12,
            filename=(
                plot_folder
                / (
                    f"final_size_delayed_mutation_over_time_"
                    f"r01_{r0_1:.0f}_r02_{r0_2:.2f}_"
                    f"sigma_{sigma_12:.2f}.{fileformat}"
                )
            ),
        )

plot_maximum_delays(
    maximum_delay_results,
    beta_1=beta_1,
    gamma_1=gamma_1,
    b=b,
    initial_infectious=initial_infectious,
    t0=t0,
    filename=plot_folder / f"maximum_delay_by_r02.{fileformat}",
)
