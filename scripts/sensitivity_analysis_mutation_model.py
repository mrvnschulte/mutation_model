"""
Perform sensitivity analyses for a multi-variant mutation model.

The state is extended by the maximum basic reproduction number among
currently active variants. Local wrappers manage this coordinate while
delegating epidemiological calculations to the existing model functions.

For the beta distribution of cross-immunity, beta_dist is chosen such that
alpha + beta_dist = 10 for every parameter value.

Random streams are derived from a global seed and parameter identifiers.
Each parameter value receives separate streams for the solver and mutation
transitions.

Results are stored as compressed NumPy files. Set recompute=False to load
matching results and plot them without rerunning the simulations.
"""

from collections.abc import Callable, Iterable, Sequence
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

from cross_immunity_model import (
    construct_matrices,
    map_x_to_I,
    multi_variant_model_with_matrices,
)
from mutation_model import (
    extinction_function,
    extinction_transition_function,
    mutation_probability_function,
    new_variant_transition_function_fixed_beta_mean,
)
from numerical_simulation_of_shsvd import solve_shsvd


def make_rng(
    global_seed: int,
    parameter_name: str,
    parameter_value: float,
    purpose: str,
) -> np.random.Generator:
    """
    Creates a reproducible random generator for a parameter value and purpose.

    Parameters
    ----------
    global_seed : int
        Global seed used to derive the generator seed.
    parameter_name : str
        Name of the varied parameter.
    parameter_value : float
        Value of the varied parameter.
    purpose : str
        Identifier distinguishing random streams, for example 'solver' or
        'transition'.

    Returns
    -------
    rng : np.random.Generator
        Generator initialized from the hashed identifiers.
    """
    identifier = (
        f"{global_seed}|{parameter_name}|"
        f"{float(parameter_value).hex()}|{purpose}"
    )
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()

    # Explicit byte order makes the seed derivation platform-independent.
    seed = int.from_bytes(digest, byteorder="big")
    return np.random.default_rng(seed)


def cross_immunity_beta(alpha: ArrayLike) -> np.ndarray:
    """
    Computes the beta-distribution parameter satisfying alpha + beta = 10.

    Parameters
    ----------
    alpha : array-like
        Alpha parameter or parameters. All values must be finite and lie
        strictly between 0 and 10.

    Returns
    -------
    beta_dist : np.ndarray
        Corresponding beta parameter or parameters. A scalar input produces
        a zero-dimensional result.

    Raises
    ------
    ValueError
        If alpha contains a non-finite value or a value outside (0, 10).
    """
    alpha = np.asarray(alpha, dtype=float)

    if np.any(~np.isfinite(alpha)) or np.any((alpha <= 0) | (alpha >= 10)):
        raise ValueError("alpha must be finite and satisfy 0 < alpha < 10.")

    return 10.0 - alpha


def max_basic_reproduction_number(
    beta: ArrayLike,
    gamma: ArrayLike,
    b: float,
) -> float:
    """
    Computes the maximum basic reproduction number of the active variants.

    Parameters
    ----------
    beta : array-like
        Transmission rates of the active variants.
    gamma : array-like
        Recovery rates of the active variants.
    b : float
        Natural birth and death rate.

    Returns
    -------
    r0_max : float
        Maximum of beta / (gamma + b) over the active variants.
    """
    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    return float(np.max(beta / (gamma + b)))


def flow_with_r0_max(
    t: float,
    x: ArrayLike,
    *flow_args: Any,
) -> np.ndarray:
    """
    Evaluates the model flow while keeping the additional R0 coordinate fixed.

    Parameters
    ----------
    t : float
        Current simulation time.
    x : array-like
        Extended state, with the maximum R0 as its last entry.
    *flow_args : tuple
        Arguments passed to the epidemiological model flow.

    Returns
    -------
    dx : np.ndarray
        Derivatives of the extended state, with zero for the last coordinate.
    """
    epidemiological_state = np.asarray(x)[:-1]

    dx = multi_variant_model_with_matrices(
        t,
        epidemiological_state,
        *flow_args,
    )

    return np.append(dx, 0.0)


def mutation_rate_with_r0_max(
    t: float,
    x: ArrayLike,
    *jump_rate_args: Any,
) -> float:
    """
    Evaluates the additive mutation rate without the additional R0 coordinate.

    Parameters
    ----------
    t : float
        Current simulation time.
    x : array-like
        Extended state, with the maximum R0 as its last entry.
    *jump_rate_args : tuple
        Arguments passed to the mutation-rate function.

    Returns
    -------
    rate : float
        Current mutation rate.
    """
    epidemiological_state = np.asarray(x)[:-1]

    return mutation_probability_function(
        t,
        epidemiological_state,
        *jump_rate_args,
    )


def extinction_with_r0_max(
    t: float,
    x: ArrayLike,
    *jump_set_args: Any,
) -> float:
    """
    Evaluates the extinction criterion without the additional R0 coordinate.

    Parameters
    ----------
    t : float
        Current simulation time.
    x : array-like
        Extended state, with the maximum R0 as its last entry.
    *jump_set_args : tuple
        Arguments passed to the extinction function.

    Returns
    -------
    value : float
        Value returned by the extinction criterion.
    """
    epidemiological_state = np.asarray(x)[:-1]

    return extinction_function(
        t,
        epidemiological_state,
        *jump_set_args,
    )


def append_r0_max(
    x: ArrayLike,
    flow_args: tuple[Any, ...],
) -> np.ndarray:
    """
    Appends the maximum R0 computed from the current flow arguments.

    Parameters
    ----------
    x : array-like
        Epidemiological state without the additional R0 coordinate.
    flow_args : tuple
        Model flow arguments containing beta, gamma and the demographic rate.

    Returns
    -------
    extended_state : np.ndarray
        State with the maximum R0 appended.
    """
    beta = flow_args[0]
    gamma = flow_args[1]
    b = flow_args[7]

    return np.append(x, max_basic_reproduction_number(beta, gamma, b))


def make_mutation_transition_with_r0_max() -> Callable[..., tuple[Any, ...]]:
    """
    Creates a mutation transition that updates the maximum R0 coordinate.

    The wrapper removes the additional coordinate before calling the
    fixed-beta-mean mutation transition and appends the updated maximum
    afterwards.

    Returns
    -------
    transition : callable
        Transition function returning the extended state and updated flow,
        jump-rate and jump-set arguments.
    """
    transition_function = new_variant_transition_function_fixed_beta_mean

    def transition(t, x, *args):
        epidemiological_state = np.asarray(x)[:-1]

        x_new, flow_args, jump_rate_args, jump_set_args = transition_function(
            t,
            epidemiological_state,
            *args,
        )

        x_new = append_r0_max(x_new, flow_args)

        return x_new, flow_args, jump_rate_args, jump_set_args

    transition.returns_flow_args = True
    transition.returns_jump_rate_args = True
    transition.returns_jump_set_args = True

    return transition


def extinction_transition_with_r0_max(
    t: float,
    x: ArrayLike,
    *args: Any,
) -> tuple[np.ndarray, tuple[Any, ...], tuple[Any, ...]]:
    """
    Applies an extinction transition and updates the maximum R0 coordinate.

    Parameters
    ----------
    t : float
        Time of the extinction event.
    x : array-like
        Extended state immediately before the event.
    *args : tuple
        Arguments passed to the extinction transition function.

    Returns
    -------
    x_new : np.ndarray
        Extended state after the extinction event.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_set_args : tuple
        Updated arguments for the extinction function.
    """
    epidemiological_state = np.asarray(x)[:-1]

    x_new, flow_args, jump_set_args = extinction_transition_function(
        t,
        epidemiological_state,
        *args,
    )

    x_new = append_r0_max(x_new, flow_args)

    return x_new, flow_args, jump_set_args


extinction_transition_with_r0_max.returns_flow_args = True
extinction_transition_with_r0_max.returns_jump_set_args = True


def total_infectious(states: Iterable[ArrayLike]) -> np.ndarray:
    """
    Computes the fraction infectious with at least one variant for each state.

    Individuals infectious with multiple variants are counted only once.

    Parameters
    ----------
    states : iterable of array-like
        Extended model states, each with the maximum R0 as its last entry.

    Returns
    -------
    infectious : np.ndarray
        Infectious fraction for each state.
    """
    return np.asarray(
        [np.sum(map_x_to_I(np.asarray(state)[:-1])[1:, :]) for state in states]
    )


def r0_max_over_time(states: Iterable[ArrayLike]) -> np.ndarray:
    """
    Returns the maximum R0 coordinate for each state.

    Parameters
    ----------
    states : iterable of array-like
        Extended model states, each with the maximum R0 as its last entry.

    Returns
    -------
    r0_max : np.ndarray
        Maximum basic reproduction number for each state.
    """
    return np.asarray([state[-1] for state in states])


def variant_count_over_time(states: Iterable[ArrayLike]) -> np.ndarray:
    """
    Computes the number of represented variants for each state.

    Parameters
    ----------
    states : iterable of array-like
        Extended model states, each with the maximum R0 as its last entry.

    Returns
    -------
    counts : np.ndarray
        Number of variants represented by each state.
    """
    counts = []

    for state in states:
        epidemiological_state = np.asarray(state)[:-1]
        matrix = map_x_to_I(epidemiological_state)
        counts.append(int(round(np.log2(matrix.shape[0]))))

    return np.asarray(counts)


def compute_sensitivity(
    parameter_name: str,
    parameter_values: ArrayLike,
    *,
    beta_1: float,
    gamma_1: float,
    b: float,
    alpha: float,
    k: float,
    mutation_rate: float,
    initial_infectious: float,
    i_start: float,
    max_variants: int,
    extinction_threshold: float,
    t0: float,
    tf: float,
    t_eval: np.ndarray,
    iterations: int,
    global_seed: int,
    beta_0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes evaluation-function means and sample variances for one
    varying parameter.

    The evaluation functions are ordered as infectious fraction, maximum
    R0 and variant count. Each parameter value receives separate random
    streams for the solver and mutation transitions. The cross-immunity
    distribution satisfies alpha + beta_dist = 10.

    Parameters
    ----------
    parameter_name : str
        Parameter to vary: 'beta_1', 'alpha', 'k' or 'mutation_rate'.
    parameter_values : array-like
        Values of the varied parameter.
    beta_1 : float
        Initial transmission rate, unless varied.
    gamma_1 : float
        Initial recovery rate.
    b : float
        Natural birth and death rate.
    alpha : float
        Alpha parameter of the cross-immunity beta distribution, unless varied.
    k : float
        Mutation transition parameter, unless varied.
    mutation_rate : float
        Mutation-rate parameter, unless varied.
    initial_infectious : float
        Initial infectious fraction of the first variant.
    i_start : float
        Infectious fraction passed to the mutation transition.
    max_variants : int
        Maximum number of variants passed to the mutation transition.
    extinction_threshold : float
        Threshold passed to the extinction function.
    t0 : float
        Simulation start time.
    tf : float
        Simulation end time.
    t_eval : np.ndarray
        Times at which the evaluation functions are recorded.
    iterations : int
        Number of stochastic trajectories.
    global_seed : int
        Seed used to derive the random streams.
    beta_0 : float
        Baseline transmission-rate parameter. Currently not used; the
        transition receives the current initial transmission rate instead.

    Returns
    -------
    means : np.ndarray
        Evaluation-function means with shape
        (number of parameter values, 3, number of evaluation times).
    variances : np.ndarray
        Sample variances with the same shape as means.

    Raises
    ------
    ValueError
        If parameter_name is unknown or the cross-immunity alpha is invalid.
    """
    means = []
    variances = []

    mutation_transition = make_mutation_transition_with_r0_max()

    for value in parameter_values:
        parameters = {
            "beta_1": beta_1,
            "alpha": alpha,
            "k": k,
            "mutation_rate": mutation_rate,
        }

        if parameter_name not in parameters:
            raise ValueError(f"Unknown parameter: {parameter_name}")

        parameters[parameter_name] = float(value)

        # Recalculate beta_dist after updating the varying parameter.
        beta_dist = float(cross_immunity_beta(parameters["alpha"]))

        solver_rng = make_rng(
            global_seed,
            parameter_name,
            value,
            purpose="solver",
        )
        transition_rng = make_rng(
            global_seed,
            parameter_name,
            value,
            purpose="transition",
        )

        beta = [parameters["beta_1"]]
        gamma = [gamma_1]
        sigma = [[1.0]]
        variants = 1

        # This script does not use cumulative infection counters.
        compute_dn_variant = False
        compute_dn = False

        V, G, T, S = construct_matrices(gamma, sigma)

        flow_args = (
            beta,
            gamma,
            sigma,
            V,
            G,
            T,
            S,
            b,
            compute_dn_variant,
            compute_dn,
        )

        # One-variant state: susceptible, recovered, infectious.
        x0 = np.array([1.0 - initial_infectious, 0.0, initial_infectious])
        x0 = append_r0_max(x0, flow_args)

        transition_args = (
            parameters["alpha"],
            beta_dist,
            parameters["k"],
            beta[0],
            i_start,
            transition_rng,
            max_variants,
        )

        stats = solve_shsvd(
            flow_with_r0_max,
            mutation_rate_with_r0_max,
            mutation_transition,
            x0,
            (t0, tf),
            jump_rate_bound=max(parameters["mutation_rate"] * 0.1, 1e-10),
            check_jump_rate=True,
            t_eval=t_eval,
            jump_set_function=extinction_with_r0_max,
            jump_set_transition_function=extinction_transition_with_r0_max,
            flow_args=flow_args,
            transition_args=transition_args,
            jump_rate_args=(
                parameters["mutation_rate"],
                variants,
                compute_dn_variant,
                compute_dn,
            ),
            jump_set_args=(
                extinction_threshold,
                variants,
                compute_dn_variant,
                compute_dn,
            ),
            custom_evaluation_functions=[
                total_infectious,
                r0_max_over_time,
                variant_count_over_time,
            ],
            iterations=iterations,
            rng=solver_rng,
        )

        means.append(stats.cef_means.copy())
        variances.append(stats.cef_variances.copy())

        print(f"Computation completed: {parameter_name}={value:g}")

    # Shape: (parameter values, CEFs, evaluation times).
    return np.asarray(means), np.asarray(variances)


def plot_sensitivity(
    times: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    labels: Sequence[Any],
    legend_title: str,
    ylabel: str,
    filename: str | Path,
    dpi: int,
    fontsize_text: int,
    fontsize_ticks: int,
    alpha_grid: float,
) -> None:
    """
    Plots evaluation-function means with one-standard-deviation bands.

    Negative variance values are clipped to zero before taking the square
    root. The plot is saved as a PDF regardless of the supplied extension.

    Parameters
    ----------
    times : np.ndarray
        Evaluation times.
    means : np.ndarray
        Mean curves, one row per parameter value.
    variances : np.ndarray
        Sample variances with the same shape as means.
    labels : sequence
        Legend labels, one per curve.
    legend_title : str
        Title of the legend.
    ylabel : str
        Label of the vertical axis.
    filename : str or Path
        Output path. Its suffix is replaced with '.pdf'.
    dpi : int
        Resolution used when saving the plot.
    fontsize_text : int
        Font size for axis labels and the legend title.
    fontsize_ticks : int
        Font size for tick labels and legend entries.
    alpha_grid : float
        Opacity of the grid.
    """
    fig, ax = plt.subplots()

    for mean, variance, label in zip(means, variances, labels):
        standard_deviation = np.sqrt(np.maximum(variance, 0.0))

        (line,) = ax.plot(times, mean, label=str(label))
        ax.fill_between(
            times,
            mean - standard_deviation,
            mean + standard_deviation,
            color=line.get_color(),
            alpha=0.3,
        )

    ax.set_xlabel(r"Time $t$", fontsize=fontsize_text)
    ax.set_ylabel(ylabel, fontsize=fontsize_text)
    ax.set_xlim(times[0], times[-1])
    ax.tick_params(axis="both", labelsize=fontsize_ticks)
    ax.grid(alpha=alpha_grid)

    legend_x_positions = {
        r"Infectious fraction $I_{\mathrm{any}}(t)$": 0.53,
        "Basic reproduction\nnumber $R_{0}(t)$": 0.55,
        "Number of strains": 0.5,
    }
    legend_x = legend_x_positions.get(ylabel, 0.5)

    fig.legend(
        handles=ax.get_legend_handles_labels()[0],
        labels=ax.get_legend_handles_labels()[1],
        title=legend_title,
        title_fontproperties={"weight": "bold", "size": fontsize_text},
        fontsize=fontsize_ticks,
        loc="upper center",
        bbox_to_anchor=(legend_x, 0.05),
        ncol=3,
    )

    fig.tight_layout()

    filename = Path(filename).with_suffix(".pdf")
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    plt.show()
    plt.close(fig)


def load_or_compute_sensitivity(
    parameter_name: str,
    parameter_values: ArrayLike,
    common_args: dict[str, Any],
    data_folder: str | Path,
    recompute: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Loads matching sensitivity results or computes and saves them.

    The cache filename is derived from serialized settings. On loading, the
    stored metadata are checked against the requested settings. The
    'mutation_mode' entry is retained in the metadata but excluded from the
    arguments passed to compute_sensitivity.

    Parameters
    ----------
    parameter_name : str
        Name of the parameter to vary.
    parameter_values : array-like
        Values of the varied parameter.
    common_args : dict[str, Any]
        Fixed simulation settings and cache metadata.
    data_folder : str or Path
        Directory containing the compressed result files.
    recompute : bool
        If True, computes and saves results. If False, loads matching results.

    Returns
    -------
    times : np.ndarray
        Evaluation times.
    means : np.ndarray
        Evaluation-function means for each parameter value.
    variances : np.ndarray
        Sample variances with the same shape as means.

    Raises
    ------
    FileNotFoundError
        If recompute is False and no matching file exists.
    ValueError
        If stored metadata do not match the requested settings.
    TypeError
        If a setting cannot be serialized to JSON.
    """
    parameter_values = np.asarray(parameter_values, dtype=float)

    settings = {
        key: value.tolist() if isinstance(value, np.ndarray) else value
        for key, value in common_args.items()
    }
    settings["parameter_name"] = parameter_name
    settings["parameter_values"] = parameter_values.tolist()
    settings["cross_immunity_beta_rule"] = "10 - alpha"

    def json_default(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Not JSON serializable: {type(value).__name__}")

    metadata = json.dumps(
        settings,
        sort_keys=True,
        separators=(",", ":"),
        default=json_default,
    )
    digest = hashlib.sha256(metadata.encode("utf-8")).hexdigest()[:20]

    data_folder = Path(data_folder)
    filename = data_folder / (f"sensitivity_{parameter_name}" f"_{digest}.npz")

    if not recompute:
        if not filename.exists():
            raise FileNotFoundError(
                f"No matching results found: {filename}. "
                "Set recompute=True to compute them."
            )

        with np.load(filename, allow_pickle=False) as data:
            if data["metadata"].item() != metadata:
                raise ValueError(f"Metadata do not match: {filename}")

            times = data["times"].copy()
            means = data["means"].copy()
            variances = data["variances"].copy()

        print(f"Results loaded: {filename}")
        return times, means, variances

    compute_args = {
        key: value
        for key, value in common_args.items()
        if key != "mutation_mode"
    }

    means, variances = compute_sensitivity(
        parameter_name,
        parameter_values,
        **compute_args,
    )

    times = np.asarray(common_args["t_eval"])
    data_folder.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        filename,
        times=times,
        parameter_values=parameter_values,
        means=means,
        variances=variances,
        metadata=metadata,
    )

    print(f"Results saved: {filename}")
    return times, means, variances


start = time.perf_counter()

# Plot settings
data_folder = Path("../data")
plot_folder = Path("../plots")
fileformat = "pdf"
dpi = 1200
fontsize_text = 16
fontsize_ticks = 14
alpha_grid = 0.7


# Model parameters
beta_0 = 0.3
gamma_1 = 0.1
b = 0.01
initial_infectious = 1e-4
i_start = initial_infectious
extinction_threshold = initial_infectious / 2

betas = np.array([0.25, 0.3, 0.35])
alphas = np.array([5, 7, 9])
ks = np.array([0, 0.05, 0.1])
mutation_rates = [0, 0.01, 0.1, 0.25, 0.5]
beta_dists = cross_immunity_beta(alphas)
expected_cross_immunity = np.round(
    alphas / (alphas + beta_dists),
    2,
)

# Solver settings
recompute = False
iterations = 500
global_seed = 42

t0 = 0
tf = 1000
t_eval = np.arange(t0, tf + 1)

max_variants = 5

common_args = {
    "beta_1": np.round(np.median(betas), 2),
    "gamma_1": gamma_1,
    "b": b,
    "alpha": np.round(np.median(alphas), 1),
    "k": np.mean(ks),
    "mutation_rate": np.round(np.median(mutation_rates), 2),
    "initial_infectious": initial_infectious,
    "i_start": i_start,
    "max_variants": max_variants,
    "extinction_threshold": extinction_threshold,
    "t0": t0,
    "tf": tf,
    "t_eval": t_eval,
    "iterations": iterations,
    "global_seed": global_seed,
    "mutation_mode": "fixed_beta_mean",
    "beta_0": beta_0,
}

analyses = [
    (
        "mutation_rate",
        mutation_rates,
        mutation_rates,
        r"Mutation rate $\mu$",
        "sensitivity_mutation_rate",
    ),
    (
        "alpha",
        alphas,
        expected_cross_immunity,
        r"Expected cross-immunity 𝔼$[\sigma]$",
        "sensitivity_cross_immunity",
    ),
    (
        "beta_1",
        betas,
        betas,
        r"Mean $\beta_0$",
        "sensitivity_initial_r0",
    ),
    (
        "k",
        ks,
        [rf"{value:g}" for value in ks],
        r"Variance scaling factor $\eta_{\beta}$",
        "sensitivity_variance_r0",
    ),
]

cef_plots = [
    (0, r"Infectious fraction $I_{\mathrm{any}}(t)$", ""),
    (1, "Basic reproduction\nnumber $R_{0}(t)$", "_r0_max"),
    (2, "Number of strains", "_variant_count"),
]

for parameter, values, labels, legend_title, filename_base in analyses:
    times, means, variances = load_or_compute_sensitivity(
        parameter_name=parameter,
        parameter_values=values,
        common_args=common_args,
        data_folder=data_folder,
        recompute=recompute,
    )

    for cef_index, ylabel, suffix in cef_plots:
        plot_sensitivity(
            times,
            means[:, cef_index, :],
            variances[:, cef_index, :],
            labels,
            legend_title,
            ylabel,
            plot_folder / f"{filename_base}{suffix}.jpg",
            dpi,
            fontsize_text,
            fontsize_ticks,
            alpha_grid,
        )

elapsed = time.perf_counter() - start
print(f"Total runtime: {elapsed:.6f} seconds")
