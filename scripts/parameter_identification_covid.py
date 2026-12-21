"""
Fits a mutation model to variant-specific case data from COVID-19 in Germany.

Transmission rates, recovery rates and infectious fractions are estimated
sequentially. The first two variants are fitted together; subsequent
variants are introduced at fixed dates and fitted one at a time.

Input case counts are seven-day averages of daily absolute cases. Model
infections are averaged over seven days and expressed per 100,000
inhabitants. The simulation starts six days before the first data date so
that the first observation has a complete model averaging window.

Fitted parameters are saved to CSV files and can be loaded instead of
repeating the optimization.
"""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from scipy.optimize import minimize, OptimizeResult

from cross_immunity_model import (
    construct_matrices,
    create_protection_state_from_seroprevalence,
    infectious_per_variant,
    map_I_to_x,
    multi_variant_model_with_matrices,
)
from mutation_model import (
    new_variant_transition_function_with_matrices,
)
from numerical_simulation_of_shsvd import solve_hsvd


def read_data(
    filename: str | Path,
    csv_columns: Sequence[str],
    variants: Sequence[str],
) -> pd.DataFrame:
    """
    Loads and validates variant-specific daily case data.

    The CSV must contain a Date column and the requested case-count columns.
    Dates must form a complete daily grid, and case counts must be finite
    and non-negative.

    Parameters
    ----------
    filename : str or Path
        Path to the input CSV file.
    csv_columns : sequence of str
        Case-count columns to read, in variant order.
    variants : sequence of str
        Names assigned to the loaded columns, in the same order.

    Returns
    -------
    data : pd.DataFrame
        Case counts indexed by date, with one column per variant.

    Raises
    ------
    ValueError
        If required columns are missing, dates are duplicated or not daily,
        case counts are invalid, or the number of variant names does not
        match the number of case-count columns.
    OSError
        If the file cannot be opened or read.
    """
    df = pd.read_csv(filename, parse_dates=["Date"])

    required = ["Date", *csv_columns]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    df = df[required].sort_values("Date").set_index("Date")

    if not df.index.is_unique:
        raise ValueError("The CSV file contains duplicate dates.")

    expected = pd.date_range(df.index[0], df.index[-1], freq="D")
    if not df.index.equals(expected):
        raise ValueError("The CSV file must contain a complete daily grid.")

    values = df.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Case counts must be finite and non-negative.")

    df.columns = variants
    return df


def validate_configuration(
    dates: pd.DatetimeIndex,
    variants: Sequence[str],
    sigma: np.ndarray,
    fraction_antibodies: float,
    antibody_effectiveness: np.ndarray,
    population: int,
    introduction_dates: dict[str, str],
) -> None:
    """
    Validates fixed model parameters and variant introduction dates.

    Introduction dates for all variants after the first two must be strictly
    increasing and lie within the simulation period. The simulation starts
    six days before the first data date and ends one day after the last.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Daily observation dates.
    variants : sequence of str
        Variant names in model order.
    sigma : np.ndarray
        Symmetric cross-immunity matrix in variant order.
    fraction_antibodies : float
        Initial fraction of the population with antibodies.
    antibody_effectiveness : np.ndarray
        Protection probabilities against the first two variants for
        individuals with antibodies.
    population : int
        Total population size.
    introduction_dates : dict[str, str]
        Introduction dates keyed by variant name.

    Raises
    ------
    ValueError
        If the checked parameters or introduction dates are invalid.
    KeyError
        If an introduction date is missing for a variant after the first two.
    """
    n = len(variants)

    if population <= 0:
        raise ValueError("population must be positive.")

    if sigma.shape != (n, n):
        raise ValueError("sigma must be a 6x6 matrix.")

    if (
        not np.all(np.isfinite(sigma))
        or np.any((sigma < 0) | (sigma > 1))
        or not np.allclose(sigma, sigma.T)
        or not np.allclose(np.diag(sigma), 1.0)
    ):
        raise ValueError(
            "sigma must be symmetric, contain values in [0, 1], "
            "and have ones on the diagonal."
        )

    if not 0 <= fraction_antibodies <= 1:
        raise ValueError("fraction_antibodies must be in [0, 1].")

    if antibody_effectiveness.shape != (2,) or np.any(
        (antibody_effectiveness < 0) | (antibody_effectiveness > 1)
    ):
        raise ValueError(
            "antibody_effectiveness must contain two values in [0, 1]."
        )

    if len(dates) < 2:
        raise ValueError("At least two days of data are required.")

    introduction_dates = pd.DatetimeIndex(
        [introduction_dates[name] for name in variants[2:]]
    )

    if not introduction_dates.is_unique or not (
        introduction_dates.is_monotonic_increasing
    ):
        raise ValueError("Introduction dates must be strictly increasing.")

    # The model integrates until the day after the last data point.
    simulation_start = dates[0] - pd.Timedelta(days=6)
    simulation_end = dates[-1] + pd.Timedelta(days=1)

    if (
        introduction_dates[0] <= simulation_start
        or introduction_dates[-1] >= simulation_end
    ):
        raise ValueError(
            "All introduction dates must lie within the simulation period."
        )

    for name, date in zip(variants[2:], introduction_dates):
        if date > dates[0]:
            print(f"{name}: introduced on {date.date()}")


def create_initial_state(
    infectious_initial: ArrayLike,
    fraction_antibodies: float,
    antibody_effectiveness: ArrayLike,
    variants: Sequence[str],
) -> np.ndarray:
    """
    Creates the initial state for the first two variants.

    Protection states are constructed from seroprevalence. Infectious
    individuals are then moved from non-infectious states. No initial
    coinfections are created.

    Parameters
    ----------
    infectious_initial : array-like
        Initial infectious fractions for the first two variants.
    fraction_antibodies : float
        Initial fraction of the population with antibodies.
    antibody_effectiveness : array-like
        Protection probabilities against the first two variants for
        individuals with antibodies.
    variants : sequence of str
        Variant names used in error messages.

    Returns
    -------
    x0 : np.ndarray
        Initial model state in vector form, without infection counters.

    Raises
    ------
    ValueError
        If the infectious fractions are invalid or insufficient eligible
        individuals are available.
    RuntimeError
        If the constructed state does not conserve the population.
    """
    infectious_initial = np.asarray(infectious_initial, dtype=float)

    if infectious_initial.shape != (2,):
        raise ValueError("Two initial infectious fractions are required.")

    if np.any(infectious_initial <= 0):
        raise ValueError("Initial infectious fractions must be positive.")

    I = create_protection_state_from_seroprevalence(
        fraction_antibodies,
        antibody_effectiveness,
        matrix_form=True,
    )

    for k, amount in enumerate(infectious_initial):
        bit = 1 << k

        # Non-infectious and not protected against variant k.
        eligible_columns = np.array(
            [j for j in range(I.shape[1]) if not (j & bit)],
            dtype=int,
        )
        available = float(I[0, eligible_columns].sum())

        if available < amount or available <= 0:
            raise ValueError(
                f"Not enough eligible individuals for {variants[k]}."
            )

        moved = I[0, eligible_columns] * (amount / available)
        I[0, eligible_columns] -= moved

        # Infected individuals are also protected against k in the model.
        for column, value in zip(eligible_columns, moved):
            I[bit, column | bit] += value

    if not np.isclose(I.sum(), 1.0):
        raise RuntimeError(
            "The initial state does not conserve the population."
        )

    return map_I_to_x(I)


def make_mutation_transition(
    introduction_times: ArrayLike,
    beta: ArrayLike,
    gamma: ArrayLike,
    sigma: ArrayLike,
    infectious_at_introduction: ArrayLike,
    variants: Sequence[str],
) -> Callable[..., tuple[np.ndarray, tuple[Any, ...]]]:
    """
    Creates a transition function for fixed variant introduction times.

    The preceding variant is used as the preferred parent. If its infectious
    fraction is not positive, the currently most infectious variant is used.
    The introduction seed is taken from the parent and counted as a
    cumulative infection of the new variant.

    For Omicron BA.2, initial immunity state is computed based on Delta cross-
    immunity.

    Parameters
    ----------
    introduction_times : array-like
        Introduction times for variants after the first two, relative to
        the simulation start.
    beta : array-like
        Transmission rates in variant order.
    gamma : array-like
        Recovery rates in variant order.
    sigma : array-like
        Cross-immunity matrix in variant order.
    infectious_at_introduction : array-like
        Infectious fractions used to introduce variants.
    variants : sequence of str
        Variant names in model order.

    Returns
    -------
    transition : callable
        Transition function returning the updated state and flow arguments.

    Notes
    -----
    The returned transition raises ValueError if the jump time, active
    variant count, counter settings or introduction seed are invalid.
    """
    introduction_times = np.asarray(introduction_times, dtype=float)
    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    infectious_at_introduction = np.asarray(
        infectious_at_introduction, dtype=float
    )

    n_total = len(beta)

    def transition(t, x, *flow_args):
        n_current = len(flow_args[0])
        new_index = n_current

        if not 2 <= new_index < n_total:
            raise ValueError("Unexpected number of active variants.")

        expected = introduction_times[new_index - 2]
        if not np.isclose(t, expected, rtol=0.0, atol=1e-8):
            raise ValueError(f"Jump at {t}, expected {expected}.")

        if not flow_args[8] or flow_args[9]:
            raise ValueError(
                "Expected compute_dn_variant=True and compute_dn=False."
            )

        x = np.asarray(x, dtype=float)
        state = x[:-n_current]
        infectious = infectious_per_variant(state)

        parent_index = new_index - 1

        # Without an extinction transition, the variant remains in the model.
        # If its infectious fraction is not positive, choose an alternative parent.
        if infectious[parent_index] <= 0:
            parent_index = int(np.argmax(infectious))

        seed = float(infectious_at_introduction[new_index])
        available = float(infectious[parent_index])

        if not np.isfinite(seed) or seed <= 0:
            raise ValueError("The introduction fraction must be positive.")

        # The existing mutation function would otherwise clip the seed.
        # Such a parameter estimate is rejected instead.
        if not np.isfinite(available) or available < seed:
            raise ValueError(
                f"For {variants[new_index]}, the seed {seed:.3e} "
                f"exceeds the available parent fraction {available:.3e}."
            )

        sigma_new = sigma[:n_current, new_index].copy()

        # Only when introducing BA.2: use 0.571 for the state transformation
        # with respect to the parent variant actually selected.
        sigma_for_transition = sigma_new.copy()
        if variants[new_index] == "Omicron BA.2":
            sigma_for_transition[parent_index] = 0.571

        x_new, new_flow_args, _ = (
            new_variant_transition_function_with_matrices(
                t,
                x,
                beta[new_index],
                gamma[new_index],
                sigma_for_transition,
                seed,
                *flow_args,
                mutant_variant=parent_index,
            )
        )

        # The mutation function constructs model operators from the supplied vector.
        # Rebuild them using sigma for the subsequent flow.
        if variants[new_index] == "Omicron BA.2":
            beta_flow = new_flow_args[0]
            gamma_flow = new_flow_args[1]
            sigma_flow = sigma[: new_index + 1, : new_index + 1].copy()

            V, G, T, S = construct_matrices(gamma_flow, sigma_flow)

            new_flow_args = (
                beta_flow,
                gamma_flow,
                sigma_flow,
                V,
                G,
                T,
                S,
                *new_flow_args[7:],
            )

        return x_new, new_flow_args

    transition.returns_flow_args = True
    return transition


def simulate_incidence(
    dates: pd.DatetimeIndex,
    beta: ArrayLike,
    gamma: ArrayLike,
    sigma: ArrayLike,
    b: float,
    infectious: ArrayLike,
    fraction_antibodies: float,
    antibody_effectiveness: ArrayLike,
    variants: Sequence[str],
    introduction_dates: dict[str, str],
    rtol: float,
    atol: float,
) -> np.ndarray:
    """
    Simulates variant-specific incidence over the observation period.

    The simulation starts six days before the first observation. Daily
    infections for date d are counted over [d, d+1), then averaged over
    the seven days ending at d. Introduction seeds are excluded from daily
    infection counts.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Daily observation dates.
    beta : array-like
        Transmission rates of the simulated variants.
    gamma : array-like
        Recovery rates of the simulated variants.
    sigma : array-like
        Cross-immunity matrix of the simulated variants.
    b : float
        Natural birth and death rate.
    infectious : array-like
        Initial infectious fractions for the first two variants and
        introduction fractions for subsequent variants.
    fraction_antibodies : float
        Initial fraction of the population with antibodies.
    antibody_effectiveness : array-like
        Protection probabilities against the first two variants for
        individuals with antibodies.
    variants : sequence of str
        Variant names in model order.
    introduction_dates : dict[str, str]
        Introduction dates keyed by variant name.
    rtol : float
        Relative integration tolerance.
    atol : float
        Absolute integration tolerance.

    Returns
    -------
    incidence : np.ndarray
        Seven-day average daily infections per 100,000 inhabitants, with
        shape (len(dates), len(beta)).

    Raises
    ------
    ValueError
        If model parameters or a mutation transition are invalid.
    RuntimeError
        If integration fails to reach the end, cumulative counts are
        invalid or the moving-average dimensions are incorrect.
    """
    dates = pd.DatetimeIndex(dates)
    n = len(beta)

    beta = np.asarray(beta, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    infectious = np.asarray(infectious, dtype=float)

    if not (
        beta.shape == gamma.shape == infectious.shape == (n,)
        and sigma.shape == (n, n)
        and 2 <= n <= len(variants)
    ):
        raise ValueError("Inconsistent model parameters.")

    simulation_start = dates[0] - pd.Timedelta(days=6)

    # Daily interval boundaries, from the lead-in period to the day after
    # the last data point.
    n_intervals = len(dates) + 6
    t_eval = np.arange(n_intervals + 1, dtype=float)
    simulation_end = float(t_eval[-1])

    x0 = create_initial_state(
        infectious[:2], fraction_antibodies, antibody_effectiveness, variants
    )
    y0 = np.concatenate([x0, np.zeros(2)])

    beta_initial = beta[:2].copy()
    gamma_initial = gamma[:2].copy()
    sigma_initial = sigma[:2, :2].copy()

    V, G, T, S = construct_matrices(gamma_initial, sigma_initial)

    flow_args = (
        beta_initial,
        gamma_initial,
        sigma_initial,
        V,
        G,
        T,
        S,
        b,
        True,  # compute_dn_variant
        False,  # compute_dn
    )

    if n > 2:
        transition_dates = pd.DatetimeIndex(
            [introduction_dates[name] for name in variants[2:n]]
        )
        introduction_times = np.asarray(
            (transition_dates - simulation_start) / pd.Timedelta(days=1),
            dtype=float,
        )

        transition = make_mutation_transition(
            introduction_times, beta, gamma, sigma, infectious, variants
        )
        jump_times = introduction_times
    else:
        introduction_times = np.array([], dtype=float)
        transition = None

        # solve_hsvd does not accept an empty list for jump_times.
        jump_times = None

    solution = solve_hsvd(
        flow_function=multi_variant_model_with_matrices,
        initial_value=y0,
        t_span=(0.0, simulation_end),
        jump_times=jump_times,
        jump_time_transition_function=transition,
        flow_args=flow_args,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )

    if len(solution.times) == 0 or not np.isclose(
        solution.times[-1], simulation_end
    ):
        raise RuntimeError("Integration did not reach the end date.")

    cumulative = np.zeros((len(t_eval), n), dtype=float)

    for row, t in enumerate(t_eval):
        value = np.asarray(solution(float(t)), dtype=float)

        # On the introduction day, solution(t) returns the state after the jump.
        n_active = 2 + np.searchsorted(introduction_times, t, side="right")
        cumulative[row, :n_active] = value[-n_active:]

    if not np.all(np.isfinite(cumulative)):
        raise RuntimeError("Non-finite cumulative infection counts.")

    # The introduction seed is treated as an initial count, not as a new daily
    # infection. Without this correction, right-sided evaluation at the jump
    # would assign it to the previous day.
    for index, introduction_time in enumerate(introduction_times, start=2):
        cumulative[t_eval >= introduction_time, index] -= infectious[index]

    daily = np.diff(cumulative, axis=0)

    # Small negative differences can arise from numerical tolerances.
    if np.min(daily) < -1e-8:
        raise RuntimeError("Cumulative infections are not monotonic.")

    daily = np.maximum(daily, 0.0)

    # Use exactly seven daily intervals for each data point.
    rolling = (
        np.cumsum(np.vstack([np.zeros((1, n)), daily]), axis=0)[7:]
        - np.cumsum(np.vstack([np.zeros((1, n)), daily]), axis=0)[:-7]
    ) / 7.0

    if rolling.shape != (len(dates), n):
        raise RuntimeError("Incorrect time alignment of the moving average.")

    # Relative daily cases -> daily cases per 100,000 inhabitants.
    return rolling * 100_000.0


def unpack_stage_parameters(
    params: np.ndarray,
    indices: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    infectious: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Updates model parameters for the selected variants.

    The parameter vector contains beta, gamma and log10(infectious), in
    that order. Any subsequent detection-rate entry is not used here.

    Parameters
    ----------
    params : np.ndarray
        Parameter vector for the current fitting stage.
    indices : np.ndarray
        Indices of variants whose parameters are updated.
    beta : np.ndarray
        Current transmission rates.
    gamma : np.ndarray
        Current recovery rates.
    infectious : np.ndarray
        Current initial or introduction infectious fractions.

    Returns
    -------
    beta_new : np.ndarray
        Transmission rates with selected entries updated.
    gamma_new : np.ndarray
        Recovery rates with selected entries updated.
    infectious_new : np.ndarray
        Infectious fractions with selected entries updated.
    """
    m = len(indices)

    beta_new = beta.copy()
    gamma_new = gamma.copy()
    infectious_new = infectious.copy()

    beta_new[indices] = params[:m]
    gamma_new[indices] = params[m : 2 * m]
    infectious_new[indices] = 10.0 ** params[2 * m : 3 * m]

    return beta_new, gamma_new, infectious_new


def fit_stage(
    dates: pd.DatetimeIndex,
    observed_incidence: np.ndarray,
    indices: ArrayLike,
    n_simulated: int,
    beta: np.ndarray,
    gamma: np.ndarray,
    sigma: np.ndarray,
    b: float,
    infectious: np.ndarray,
    fraction_antibodies: float,
    antibody_effectiveness: ArrayLike,
    introduction_dates: dict[str, str],
    rtol: float,
    atol: float,
    detection: float,
    beta_bounds: tuple[float, float],
    gamma_bounds: tuple[float, float],
    log10_infectious_bounds: tuple[float, float],
    detection_bounds: tuple[float, float],
    fit_detection: bool,
    failure_penalty: float,
    maxiter: int,
    stage_name: str,
    variants: Sequence[str],
    fit_start: str | pd.Timestamp | None = None,
    fit_end: str | pd.Timestamp | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, OptimizeResult]:
    """
    Fits parameters for selected variants in one optimization stage.

    Earlier variant parameters remain fixed. The objective is the sum of
    squared differences between observed and detected model incidence for
    selected variants and dates. Dates before a variant's introduction are
    included if they lie within the fitting period.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Daily observation dates.
    observed_incidence : np.ndarray
        Observed incidence with dates as rows and variants as columns.
    indices : array-like
        Indices of variants whose parameters are fitted.
    n_simulated : int
        Number of variants included in the simulation.
    beta : np.ndarray
        Current transmission rates.
    gamma : np.ndarray
        Current recovery rates.
    sigma : np.ndarray
        Cross-immunity matrix in variant order.
    b : float
        Natural birth and death rate.
    infectious : np.ndarray
        Current initial or introduction infectious fractions.
    fraction_antibodies : float
        Initial fraction of the population with antibodies.
    antibody_effectiveness : array-like
        Protection probabilities against the first two variants for
        individuals with antibodies.
    introduction_dates : dict[str, str]
        Introduction dates keyed by variant name.
    rtol : float
        Relative integration tolerance.
    atol : float
        Absolute integration tolerance.
    detection : float
        Initial detection rate, or fixed rate if fit_detection is False.
    beta_bounds : tuple[float, float]
        Bounds for each fitted transmission rate.
    gamma_bounds : tuple[float, float]
        Bounds for each fitted recovery rate.
    log10_infectious_bounds : tuple[float, float]
        Bounds for the base-10 logarithm of each fitted infectious fraction.
    detection_bounds : tuple[float, float]
        Bounds for the detection rate.
    fit_detection : bool
        Whether to optimize the detection rate in this stage.
    failure_penalty : float
        Objective value assigned to invalid or failed simulations.
    maxiter : int
        Maximum number of optimizer iterations.
    stage_name : str
        Name printed for the fitting stage.
    variants : sequence of str
        Variant names in model order.
    fit_start : str, pd.Timestamp or None, optional
        First included date. If None, starts at the first observation.
        The default is None.
    fit_end : str, pd.Timestamp or None, optional
        Last included date. If None, ends at the last observation.
        The default is None.

    Returns
    -------
    beta_new : np.ndarray
        Transmission rates with fitted entries updated.
    gamma_new : np.ndarray
        Recovery rates with fitted entries updated.
    infectious_new : np.ndarray
        Infectious fractions with fitted entries updated.
    detection_new : float
        Fitted or unchanged detection rate.
    result : scipy.optimize.OptimizeResult
        Result returned by the optimizer.

    Raises
    ------
    ValueError
        If the selected fitting period contains no data.
    RuntimeError
        If the initial simulation is invalid or optimization fails to find
        a valid solution.
    """
    indices = np.asarray(indices, dtype=int)
    m = len(indices)

    fit_mask = np.ones(len(dates), dtype=bool)

    if fit_start is not None:
        fit_mask &= dates >= pd.Timestamp(fit_start)

    if fit_end is not None:
        fit_mask &= dates <= pd.Timestamp(fit_end)

    if not fit_mask.any():
        raise ValueError("The selected fitting period contains no data.")

    p0 = np.concatenate(
        [
            beta[indices],
            gamma[indices],
            np.log10(infectious[indices]),
        ]
    )

    bounds = (
        [beta_bounds] * m + [gamma_bounds] * m + [log10_infectious_bounds] * m
    )

    if fit_detection:
        p0 = np.append(p0, detection)
        bounds.append(detection_bounds)

    def objective(params):
        beta_model, gamma_model, infectious_model = unpack_stage_parameters(
            params, indices, beta, gamma, infectious
        )
        detection_model = float(params[-1]) if fit_detection else detection

        try:
            incidence = simulate_incidence(
                dates=dates,
                beta=beta_model[:n_simulated],
                gamma=gamma_model[:n_simulated],
                sigma=sigma[:n_simulated, :n_simulated],
                b=b,
                infectious=infectious_model[:n_simulated],
                fraction_antibodies=fraction_antibodies,
                antibody_effectiveness=antibody_effectiveness,
                variants=variants,
                introduction_dates=introduction_dates,
                rtol=rtol,
                atol=atol,
            )
        except (ValueError, RuntimeError, FloatingPointError, OverflowError):
            return failure_penalty

        predicted = detection_model * incidence[fit_mask][:, indices]
        observed = observed_incidence[fit_mask][:, indices]

        if not np.all(np.isfinite(predicted)):
            return failure_penalty

        residual = predicted - observed
        return float(np.sum(residual**2))

    print(f"\n{'=' * 70}\n{stage_name}\n{'=' * 70}", flush=True)

    initial_objective = objective(p0)
    if initial_objective >= failure_penalty:
        raise RuntimeError(
            f"Invalid initial values for {stage_name}. "
            "In particular, check the seed and the available parent fraction."
        )

    result = minimize(
        objective,
        p0,
        method="Nelder-Mead",
        bounds=bounds,
        options={"maxiter": maxiter, "disp": True},
    )

    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(
            f"Optimization for {stage_name} failed: {result.message}"
        )

    if result.fun >= failure_penalty:
        raise RuntimeError(f"No valid solution found for {stage_name}.")

    beta_new, gamma_new, infectious_new = unpack_stage_parameters(
        result.x, indices, beta, gamma, infectious
    )

    detection_new = float(result.x[-1]) if fit_detection else detection

    print(f"SSE: {result.fun:.6g}")
    print(f"Detection rate: {detection_new:.6g}")

    for index in indices:
        print(
            f"{variants[index]}: "
            f"beta={beta_new[index]:.6g}, "
            f"gamma={gamma_new[index]:.6g}, "
            f"infectious fraction={infectious_new[index]:.6g}"
        )

    return beta_new, gamma_new, infectious_new, detection_new, result


def plot_final_model(
    dates: pd.DatetimeIndex,
    observed: ArrayLike,
    predicted: ArrayLike,
    variants: Sequence[str],
    introduction_dates: dict[str, str],
    filename: str | Path,
    plot_labels: Sequence[str],
    colors: Sequence[str] | None = None,
    figsize: tuple[float, float] = (16, 6),
    fontsize_text: int = 16,
    fontsize_ticks: int = 12,
    alpha_grid: float = 0.7,
    dpi: int = 300,
    show: bool = True,
) -> None:
    """
    Plots observed and fitted incidence for all selected variants.

    Observations are plotted at every second date. Model curves are shown
    from the respective introduction date, if one is provided.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Dates shared by observations and predictions.
    observed : array-like
        Observed incidence, with dates as rows and variants as columns.
    predicted : array-like
        Model incidence including detection rates, with the same shape as
        observed.
    variants : sequence of str
        Variant names in column order.
    introduction_dates : dict[str, str]
        Introduction dates keyed by variant name. Variants without an entry
        are plotted from the beginning.
    filename : str or Path
        Path where the plot is saved.
    plot_labels : sequence of str
        Labels used for the variants in the legend.
    colors : sequence of str or None, optional
        Colors in variant order. If None, the default colors are used.
        The default is None.
    figsize : tuple[float, float], optional
        Figure width and height in inches. The default is (16, 6).
    fontsize_text : int, optional
        Font size for axis labels. The default is 16.
    fontsize_ticks : int, optional
        Font size for tick labels and the legend. The default is 12.
    alpha_grid : float, optional
        Opacity of the grid. The default is 0.7.
    dpi : int, optional
        Resolution used when saving the plot. The default is 300.
    show : bool, optional
        If True, displays the plot after saving it. The default is True.

    Raises
    ------
    ValueError
        If the data shapes do not match the dates and variants, or too few
        colors are provided.
    """
    dates = pd.DatetimeIndex(dates)
    observed = np.asarray(observed)
    predicted = np.asarray(predicted)

    expected_shape = (len(dates), len(variants))
    if observed.shape != expected_shape or predicted.shape != expected_shape:
        raise ValueError(
            f"observed and predicted must have shape {expected_shape}."
        )

    if colors is None:
        colors = [
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red",
            "tab:purple",
            "tab:brown",
        ]

    if len(colors) < len(variants):
        raise ValueError("A color is required for each variant.")

    fig, ax = plt.subplots(figsize=figsize)

    for i, variant in enumerate(variants):
        ax.plot(
            dates[::2],
            observed[::2, i],
            label=f"{plot_labels[i]} (Data)",
            color=colors[i],
            marker="o",
            markersize=2,
            linestyle="none",
        )

        model_mask = np.ones(len(dates), dtype=bool)
        if variant in introduction_dates:
            model_mask &= dates >= pd.Timestamp(introduction_dates[variant])

        ax.plot(
            dates[model_mask],
            predicted[model_mask, i],
            label=f"{plot_labels[i]} (Model)",
            color=colors[i],
            linestyle="-",
            linewidth=2,
        )

    ax.set_xlabel("Date", fontsize=fontsize_text)
    ax.set_ylabel(
        "Cases per 100,000\n(7-day moving average)",
        fontsize=fontsize_text,
    )
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", labelsize=fontsize_ticks, rotation=90)
    ax.tick_params(axis="y", labelsize=fontsize_ticks)
    ax.grid(alpha=alpha_grid)

    # Legende wie im Beispiel außerhalb unterhalb der Achse.
    ax.legend(
        fontsize=fontsize_ticks,
        ncol=1,
        loc="center left",
        bbox_to_anchor=(1.02, 0.34),
    )

    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")

    if show:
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
fontsize_ticks = 12
alpha_grid = 0.7

# Data settings
data_file = Path(
    "D:/Projects/Dissertation/Assignment of Cases to Variants/"
    "data/moving_average_per_variant.csv"
)
csv_columns = [
    "Other variants",
    "Alpha",
    "Delta",
    "Omicron BA.1",
    "Omicron BA.2",
    "Omicron BA.5",
]
variants = [
    "Wildtyp",
    "Alpha",
    "Delta",
    "Omicron BA.1",
    "Omicron BA.2",
    "Omicron BA.5",
]
plot_labels = [
    "Wild type",
    "Alpha",
    "Delta",
    "Omicron BA.1",
    "Omicron BA.2",
    "Omicron BA.5",
]

# Model parameters
sigma = np.array(
    [
        [1.00, 0.90, 0.82, 0.453, 0.453, 0.277],
        [0.90, 1.00, 0.82, 0.453, 0.453, 0.277],
        [0.82, 0.82, 1.00, 0.571, 0.571, 0.277],
        [0.453, 0.453, 0.571, 1.00, 0.85, 0.78],
        [0.453, 0.453, 0.571, 0.85, 1.00, 0.78],
        [0.277, 0.277, 0.277, 0.78, 0.78, 1.00],
    ],
    dtype=float,
)

fraction_antibodies = 0.20
antibody_effectiveness = np.array([1.0, 0.9])

population = 83_497_147
b = 3.3e-5

introduction_dates = {
    "Delta": "2021-07-01",
    "Omicron BA.1": "2021-11-15",
    "Omicron BA.2": "2021-12-13",
    "Omicron BA.5": "2022-04-25",
}
switch_date = pd.Timestamp("2021-07-02")

# Initial values
beta_initial = np.array([0.35, 0.45, 0.50, 0.60, 0.65, 0.70])
gamma_initial = np.array([0.15, 0.15, 0.15, 0.15, 0.15, 0.15])
infectious_initial = np.array([1e-3, 1e-5, 1e-7, 1e-7, 1e-7, 1e-7])
detection_initial = 0.5

# Optimization bounds
beta_bounds = (0.1, 5.0)
gamma_bounds = (0.05, 0.5)
log10_infectious_bounds = (-12.0, -1.0)
detection_bounds = (0.01, 0.99)

# Solver settings
maxiter = 30_000
rtol = 1e-6
atol = 1e-10
failure_penalty = 1e15
reoptimize = False
n_final = len(variants)

# Read data
df = read_data(data_file, csv_columns, variants)
dates = df.index
validate_configuration(
    dates,
    variants,
    sigma,
    fraction_antibodies,
    antibody_effectiveness,
    population,
    introduction_dates,
)

if not dates[0] < switch_date <= dates[-1]:
    raise ValueError("The switch date must lie within the data period.")

observed = df.to_numpy(dtype=float) * 100_000.0 / population

if not 3 <= n_final <= len(variants):
    raise ValueError(f"n_final must be between 3 and {len(variants)}.")


if reoptimize:
    beta = beta_initial.copy()
    gamma = gamma_initial.copy()
    infectious = infectious_initial.copy()
    stage_results = []

    # Fit wild type and Alpha together.
    beta, gamma, infectious, detection_before, result = fit_stage(
        dates=dates,
        observed_incidence=observed,
        indices=[0, 1],
        n_simulated=2,
        beta=beta,
        gamma=gamma,
        sigma=sigma,
        b=b,
        infectious=infectious,
        fraction_antibodies=fraction_antibodies,
        antibody_effectiveness=antibody_effectiveness,
        introduction_dates=introduction_dates,
        rtol=rtol,
        atol=atol,
        detection=detection_initial,
        beta_bounds=beta_bounds,
        gamma_bounds=gamma_bounds,
        log10_infectious_bounds=log10_infectious_bounds,
        detection_bounds=detection_bounds,
        fit_detection=True,
        failure_penalty=failure_penalty,
        maxiter=maxiter,
        stage_name="Wildtyp und Alpha",
        variants=variants,
        fit_end=switch_date - pd.Timedelta(days=1),
    )

    stage_results.append(
        {
            "stage": "Wildtyp und Alpha",
            "sse": result.fun,
            "success": result.success,
            "message": str(result.message),
        }
    )

    pd.DataFrame(
        {
            "variant": variants[:2],
            "beta": beta[:2],
            "gamma": gamma[:2],
            "infectious_initial": infectious[:2],
            "detection_rate": detection_before,
        }
    ).to_csv(
        data_folder / "covid_wildtype_alpha_parameters.csv",
        index=False,
    )

    # Fit Delta and then the selected Omicron variants.
    detection_after = detection_before

    for index in range(2, n_final):
        beta, gamma, infectious, detection_after, result = fit_stage(
            dates=dates,
            observed_incidence=observed,
            indices=[index],
            n_simulated=index + 1,
            beta=beta,
            gamma=gamma,
            sigma=sigma,
            b=b,
            infectious=infectious,
            fraction_antibodies=fraction_antibodies,
            antibody_effectiveness=antibody_effectiveness,
            introduction_dates=introduction_dates,
            rtol=rtol,
            atol=atol,
            detection=detection_after,
            beta_bounds=beta_bounds,
            gamma_bounds=gamma_bounds,
            log10_infectious_bounds=log10_infectious_bounds,
            detection_bounds=detection_bounds,
            fit_detection=(index == 2),
            failure_penalty=failure_penalty,
            maxiter=maxiter,
            stage_name=f"Fit: {variants[index]}",
            variants=variants,
            fit_start=switch_date,
            fit_end=dates[-1],
        )

        stage_results.append(
            {
                "stage": variants[index],
                "sse": result.fun,
                "success": result.success,
                "message": str(result.message),
            }
        )

        # Save a checkpoint after each successful stage.
        n_fitted = index + 1
        pd.DataFrame(
            {
                "variant": variants[:n_fitted],
                "beta": beta[:n_fitted],
                "gamma": gamma[:n_fitted],
                "infectious_initial_or_introduction": infectious[:n_fitted],
            }
        ).to_csv(
            data_folder / "covid_parameters_checkpoint.csv",
            index=False,
        )

        pd.DataFrame(stage_results).to_csv(
            data_folder / "covid_stage_results.csv",
            index=False,
        )

else:
    parameter_file = data_folder / "covid_parameters.csv"
    detection_file = data_folder / "covid_detection_rates.csv"

    if not parameter_file.exists() or not detection_file.exists():
        raise FileNotFoundError(
            "Saved parameters or detection rates are missing. "
            "First run the script with reoptimize=True."
        )

    saved = pd.read_csv(parameter_file).set_index("variant")
    required = variants[:n_final]

    if not saved.index.is_unique:
        raise ValueError("covid_parameters.csv contains duplicate variants.")

    missing = [name for name in required if name not in saved.index]
    if missing:
        raise ValueError(
            f"Variants missing from covid_parameters.csv: {missing}"
        )

    saved = saved.loc[required]

    beta = beta_initial.copy()
    gamma = gamma_initial.copy()
    infectious = infectious_initial.copy()

    beta[:n_final] = saved["beta"].to_numpy(dtype=float)
    gamma[:n_final] = saved["gamma"].to_numpy(dtype=float)
    infectious[:n_final] = saved[
        "infectious_initial_or_introduction"
    ].to_numpy(dtype=float)

    rates = pd.read_csv(detection_file).set_index("variant_group")
    detection_before = float(rates.loc["Wildtyp und Alpha", "detection_rate"])
    detection_after = float(rates.loc["Delta und Omicron", "detection_rate"])

    if not (
        np.all(np.isfinite(beta[:n_final]))
        and np.all(np.isfinite(gamma[:n_final]))
        and np.all(np.isfinite(infectious[:n_final]))
        and np.all(infectious[:n_final] > 0)
        and 0 <= detection_before <= 1
        and 0 <= detection_after <= 1
    ):
        raise ValueError("The saved parameters are invalid.")

    print(f"Parameters loaded from: {parameter_file}")
    print(f"Detection rates loaded from: {detection_file}")

model = simulate_incidence(
    dates=dates,
    beta=beta[:n_final],
    gamma=gamma[:n_final],
    sigma=sigma[:n_final, :n_final],
    b=b,
    infectious=infectious[:n_final],
    fraction_antibodies=fraction_antibodies,
    antibody_effectiveness=antibody_effectiveness,
    variants=variants,
    introduction_dates=introduction_dates,
    rtol=rtol,
    atol=atol,
)

detection_by_variant = np.full(n_final, detection_after, dtype=float)
detection_by_variant[:2] = detection_before

predicted = model * detection_by_variant[None, :]

parameters = pd.DataFrame(
    {
        "variant": variants[:n_final],
        "beta": beta[:n_final],
        "gamma": gamma[:n_final],
        "infectious_initial_or_introduction": infectious[:n_final],
        "detection_rate": detection_by_variant,
        "introduction_date": [
            None,
            None,
            *[introduction_dates[name] for name in variants[2:n_final]],
        ],
    }
)
parameters.to_csv(data_folder / "covid_parameters.csv", index=False)

pd.DataFrame(
    {
        "variant_group": ["Wildtyp und Alpha", "Delta und Omicron"],
        "detection_rate": [detection_before, detection_after],
    }
).to_csv(data_folder / "covid_detection_rates.csv", index=False)

pd.DataFrame(sigma, index=variants, columns=variants).to_csv(
    data_folder / "covid_sigma.csv"
)

output = pd.DataFrame(index=dates)
output.index.name = "Date"

for i, name in enumerate(variants[:n_final]):
    output[f"{name} data"] = observed[:, i]
    output[f"{name} model"] = predicted[:, i]

output.to_csv(data_folder / "covid_incidence_fit.csv")

plot_final_model(
    dates=dates,
    observed=observed[:, :n_final],
    predicted=predicted,
    variants=variants[:n_final],
    introduction_dates=introduction_dates,
    filename=plot_folder / "covid_fit.pdf",
    plot_labels=plot_labels,
    figsize=(10, 3),
    fontsize_text=fontsize_text,
    fontsize_ticks=fontsize_ticks,
    alpha_grid=alpha_grid,
    dpi=dpi,
)

print(f"\nDetection rate for wild type and Alpha: {detection_before:.8g}")
print(f"Detection rate for Delta and Omicron: {detection_after:.8g}")
print(f"Results saved in: {data_folder.resolve()}")
