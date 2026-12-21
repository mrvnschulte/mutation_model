"""
Numerically investigates vaccine allocation that minimizes expected severe
cases caused by two variants.

The expected contribution of variant 2 is weighted by the probability that
a mutation occurs. All population fractions refer to the total population.
The initial infectious fraction is fixed for both variants and independent
of the vaccine allocation.
"""

from pathlib import Path

from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


def validate(
    v: float,
    initial_infectious: float,
    beta1: float,
    gamma1: float,
    beta2: float,
    gamma2: float,
    mu: float,
    zeta1: float,
    zeta2: float,
    grid_size: int,
) -> None:
    """
    Checks the parameter ranges and admissible interval of the model.

    Parameters
    ----------
    v : float
        Total fraction of the population willing to be vaccinated.
    initial_infectious : float
        Initial infectious fraction for each variant.
    beta1 : float
        Transmission rate of variant 1.
    gamma1 : float
        Recovery rate of variant 1.
    beta2 : float
        Transmission rate of variant 2.
    gamma2 : float
        Recovery rate of variant 2.
    mu : float
        Mutation rate.
    zeta1 : float
        Fraction of infections with variant 1 resulting in severe cases.
    zeta2 : float
        Fraction of infections with variant 2 resulting in severe cases.
    grid_size : int
        Number of grid points used in the numerical search.

    Raises
    ------
    ValueError
        If a parameter is outside its permitted range or the admissible
        interval is empty.
    """
    if not 0.0 <= v <= 1.0:
        raise ValueError("v must be in [0, 1].")
    if not 0.0 < initial_infectious < 1.0:
        raise ValueError("initial_infectious must be in (0, 1).")
    if beta1 < 0.0 or beta2 < 0.0:
        raise ValueError("Transmission rates must be non-negative.")
    if gamma1 <= 0.0 or gamma2 <= 0.0:
        raise ValueError("Recovery rates must be positive.")
    if mu < 0.0:
        raise ValueError("Mutation rate must be non-negative.")
    if not 0.0 < zeta1 <= 1.0 or not 0.0 < zeta2 <= 1.0:
        raise ValueError("Severity rates must be in (0, 1].")
    if grid_size < 3:
        raise ValueError("grid_size must be at least 3.")

    lower, upper = admissible_interval(v, initial_infectious)
    if lower > upper:
        raise ValueError("The admissible interval V is empty.")


def admissible_interval(
    v: float,
    initial_infectious: float,
) -> tuple[float, float]:
    """
    Computes the admissible interval for allocation to variant 1.

    The allocation to variant 2 is v minus the allocation to variant 1.
    The bounds ensure that neither allocation is negative or exceeds the
    population fraction available for vaccination.

    Parameters
    ----------
    v : float
        Total fraction of the population willing to be vaccinated.
    initial_infectious : float
        Initial infectious fraction for each variant.

    Returns
    -------
    lower : float
        Lower bound for the fraction vaccinated against variant 1.
    upper : float
        Upper bound for the fraction vaccinated against variant 1.
    """
    lower = max(0.0, v - 1.0 + initial_infectious)
    upper = min(v, 1.0 - initial_infectious)
    return lower, upper


def final_size(N: float, r0: float, initial_infectious: float) -> float:
    """
    Computes the final cumulative infection count for one variant.

    For N greater than initial_infectious, the fraction z of initially
    susceptible individuals who become infected is obtained by solving

        z = 1 - exp(-r0 * (initial_infectious
                           + (N - initial_infectious) * z))

    on [0, 1]. The initial infectious fraction is included in the result.

    Parameters
    ----------
    N : float
        Population fraction considered in the final-size equation.
    r0 : float
        Basic reproduction number.
    initial_infectious : float
        Initial infectious fraction.

    Returns
    -------
    final_size : float
        Final cumulative infection count as a fraction of the total
        population.

    Raises
    ------
    ValueError
        If N is outside [initial_infectious, 1] or r0 is negative.
    """
    if not initial_infectious <= N <= 1.0:
        raise ValueError("N must be in [initial_infectious, 1].")
    if r0 < 0.0:
        raise ValueError("R0 must be non-negative.")

    if N == initial_infectious or r0 == 0.0:
        return initial_infectious

    susceptible_initially = N - initial_infectious

    def equation(z: float) -> float:
        cases = initial_infectious + susceptible_initially * z
        return z + np.expm1(-r0 * cases)

    z = brentq(equation, 0.0, 1.0, xtol=1e-14)
    return initial_infectious + susceptible_initially * z


def final_size_derivative(
    N: float, r0: float, initial_infectious: float
) -> float:
    """
    Computes the derivative of the final infection count with respect to N.

    At N equal to initial_infectious or 1, the right-sided or left-sided
    derivative is used, respectively.

    Parameters
    ----------
    N : float
        Population fraction considered in the final-size equation.
    r0 : float
        Basic reproduction number.
    initial_infectious : float
        Initial infectious fraction.

    Returns
    -------
    derivative : float
        Derivative of the final infection count with respect to N.

    Raises
    ------
    ValueError
        If N is outside [initial_infectious, 1], apart from a small numerical
        tolerance, or r0 is negative.
    """
    tolerance = 1e-12

    if N < initial_infectious - tolerance or N > 1.0 + tolerance:
        raise ValueError("N must be in [initial_infectious, 1].")
    if r0 < 0.0:
        raise ValueError("R0 must be non-negative.")

    N = min(max(N, initial_infectious), 1.0)

    if N == initial_infectious:
        return -np.expm1(-r0 * initial_infectious)

    cases = final_size(N, r0, initial_infectious)
    return (cases - initial_infectious) / (
        (N - initial_infectious) * (1.0 - r0 * (N - cases))
    )


def objective(
    x: float,
    v: float,
    initial_infectious: float,
    beta1: float,
    gamma1: float,
    beta2: float,
    gamma2: float,
    mu: float,
    zeta1: float,
    zeta2: float,
) -> float:
    """
    Computes the expected severe-case count for a vaccine allocation.

    The final infection count of each variant is multiplied by its severity
    fraction. The contribution of variant 2 is additionally weighted by
    the mutation probability computed from the final count of variant 1.

    Parameters
    ----------
    x : float
        Fraction of the population vaccinated against variant 1.
    v : float
        Total fraction of the population willing to be vaccinated.
    initial_infectious : float
        Initial infectious fraction for each variant.
    beta1 : float
        Transmission rate of variant 1.
    gamma1 : float
        Recovery rate of variant 1.
    beta2 : float
        Transmission rate of variant 2.
    gamma2 : float
        Recovery rate of variant 2.
    mu : float
        Mutation rate.
    zeta1 : float
        Fraction of infections with variant 1 resulting in severe cases.
    zeta2 : float
        Fraction of infections with variant 2 resulting in severe cases.

    Returns
    -------
    expected_severe_cases : float
        Expected severe-case count as a fraction of the total population.
    """
    r01 = beta1 / gamma1
    r02 = beta2 / gamma2

    c1 = final_size(1.0 - x, r01, initial_infectious)
    c2 = final_size(1.0 - v + x, r02, initial_infectious)

    mutation_probability = -np.expm1(-(mu / gamma1) * c1)

    return zeta1 * c1 + zeta2 * c2 * mutation_probability


def objective_derivative(
    x: float,
    v: float,
    initial_infectious: float,
    beta1: float,
    gamma1: float,
    beta2: float,
    gamma2: float,
    mu: float,
    zeta1: float,
    zeta2: float,
) -> float:
    """
    Computes the derivative of the expected severe-case count with respect
    to the vaccine allocation to variant 1.

    The derivative accounts for the effects of the allocation on both
    final infection counts and on the mutation probability.

    Parameters
    ----------
    x : float
        Fraction of the population vaccinated against variant 1.
    v : float
        Total fraction of the population willing to be vaccinated.
    initial_infectious : float
        Initial infectious fraction for each variant.
    beta1 : float
        Transmission rate of variant 1.
    gamma1 : float
        Recovery rate of variant 1.
    beta2 : float
        Transmission rate of variant 2.
    gamma2 : float
        Recovery rate of variant 2.
    mu : float
        Mutation rate.
    zeta1 : float
        Fraction of infections with variant 1 resulting in severe cases.
    zeta2 : float
        Fraction of infections with variant 2 resulting in severe cases.

    Returns
    -------
    derivative : float
        Derivative of the expected severe-case count with respect to x.
    """
    r01 = beta1 / gamma1
    r02 = beta2 / gamma2

    n1 = 1.0 - x
    n2 = 1.0 - v + x

    c1 = final_size(n1, r01, initial_infectious)
    c2 = final_size(n2, r02, initial_infectious)
    dc1 = final_size_derivative(n1, r01, initial_infectious)
    dc2 = final_size_derivative(n2, r02, initial_infectious)

    a = mu / gamma1
    no_mutation_probability = np.exp(-a * c1)
    mutation_probability = -np.expm1(-a * c1)

    return (
        -zeta1 * dc1
        + zeta2 * dc2 * mutation_probability
        - zeta2 * c2 * a * no_mutation_probability * dc1
    )


def find_optimal_allocation(
    v: float,
    initial_infectious: float,
    beta1: float,
    gamma1: float,
    beta2: float,
    gamma2: float,
    mu: float,
    zeta1: float,
    zeta2: float,
    grid_size: int,
) -> dict:
    """
    Numerically searches for an allocation minimizing expected severe cases.

    The search compares the endpoints of the admissible interval, stationary
    points found using derivative sign changes, and the best grid point.
    A finite grid does not guarantee that all stationary points or the global
    minimum are found.

    Parameters
    ----------
    v : float
        Total fraction of the population willing to be vaccinated.
    initial_infectious : float
        Initial infectious fraction for each variant.
    beta1 : float
        Transmission rate of variant 1.
    gamma1 : float
        Recovery rate of variant 1.
    beta2 : float
        Transmission rate of variant 2.
    gamma2 : float
        Recovery rate of variant 2.
    mu : float
        Mutation rate.
    zeta1 : float
        Fraction of infections with variant 1 resulting in severe cases.
    zeta2 : float
        Fraction of infections with variant 2 resulting in severe cases.
    grid_size : int
        Number of grid points used to search the admissible interval.

    Returns
    -------
    result : dict
        Dictionary containing:

        - 'v1': selected fraction vaccinated against variant 1.
        - 'v2': selected fraction vaccinated against variant 2.
        - 'expected_severe_cases': objective value at the selected allocation.
        - 'stationary_points': sorted list of numerically found candidates
          for stationary points.

    Raises
    ------
    ValueError
        If a parameter is outside its permitted range or the admissible
        interval is empty.
    """
    validate(
        v,
        initial_infectious,
        beta1,
        gamma1,
        beta2,
        gamma2,
        mu,
        zeta1,
        zeta2,
        grid_size,
    )
    lower, upper = admissible_interval(v, initial_infectious)

    if lower == upper:
        return {
            "v1": lower,
            "v2": v - lower,
            "expected_severe_cases": objective(
                lower,
                v,
                initial_infectious,
                beta1,
                gamma1,
                beta2,
                gamma2,
                mu,
                zeta1,
                zeta2,
            ),
            "stationary_points": [],
        }

    grid = np.linspace(lower, upper, grid_size)
    values = np.array(
        [
            objective(
                x,
                v,
                initial_infectious,
                beta1,
                gamma1,
                beta2,
                gamma2,
                mu,
                zeta1,
                zeta2,
            )
            for x in grid
        ]
    )

    # Best grid point as fallback.
    best_grid_index = int(np.argmin(values))
    best_grid_x = float(grid[best_grid_index])

    # Evaluate the derivative at inner points
    inner_grid = grid[1:-1]
    derivatives = np.array(
        [
            objective_derivative(
                x,
                v,
                initial_infectious,
                beta1,
                gamma1,
                beta2,
                gamma2,
                mu,
                zeta1,
                zeta2,
            )
            for x in grid
        ]
    )

    stationary_points = []

    for i in range(len(grid) - 1):
        left = grid[i]
        right = grid[i + 1]
        d_left = derivatives[i]
        d_right = derivatives[i + 1]

        if d_left == 0.0 and lower < left < upper:
            stationary_points.append(float(left))

        if np.signbit(d_left) != np.signbit(d_right):
            root = brentq(
                lambda x: objective_derivative(
                    x,
                    v,
                    initial_infectious,
                    beta1,
                    gamma1,
                    beta2,
                    gamma2,
                    mu,
                    zeta1,
                    zeta2,
                ),
                left,
                right,
                xtol=1e-13,
            )
            if lower < root < upper:
                stationary_points.append(float(root))

    if len(inner_grid) and derivatives[-2] == 0.0:
        stationary_points.append(float(inner_grid[-1]))

    candidates = [
        float(lower),
        float(upper),
        best_grid_x,
        *stationary_points,
    ]

    best_x = min(
        candidates,
        key=lambda x: objective(
            x,
            v,
            initial_infectious,
            beta1,
            gamma1,
            beta2,
            gamma2,
            mu,
            zeta1,
            zeta2,
        ),
    )

    return {
        "v1": best_x,
        "v2": v - best_x,
        "expected_severe_cases": objective(
            best_x,
            v,
            initial_infectious,
            beta1,
            gamma1,
            beta2,
            gamma2,
            mu,
            zeta1,
            zeta2,
        ),
        "stationary_points": sorted(set(stationary_points)),
    }


# Plot and data settings
data_folder = Path("../data")
plot_folder = Path("../plots")
plot_folder.mkdir(parents=True, exist_ok=True)

dpi = 1200
fileformat = "pdf"
fontsize_text = 16
fontsize_ticks = 14

result_file = data_folder / "optimal_vaccination_mu_v.csv"
header = (
    "R0_2,zeta2_over_zeta1,mu_over_gamma1,v,"
    "beta2,mu,zeta1,zeta2,optimal_v1,optimal_v2,"
    "expected_severe_cases"
)
recompute = False

# Model parameters
initial_infectious = 1e-4
beta1 = 0.3
gamma1 = 0.1
gamma2 = 0.1
zeta1 = 0.01

mu_ratio_values = np.linspace(1.0, 10.0, 1001)
v_values = np.linspace(0.1, 0.9, 1001)
r02_values = [3.0, 6.0]
severity_ratios = [2.0, 5.0, 1.0]

# Resolution of the numerical search for stationary points
grid_size = 51

if recompute:
    rows = []

    for severity_ratio in severity_ratios:
        for r02 in r02_values:
            print(
                f"Compute R_0,2 = {r02:g}, "
                f"zeta_2/zeta_1 = {severity_ratio:g}"
            )

            for v in v_values:
                for mu_ratio in mu_ratio_values:
                    beta2 = r02 * gamma2
                    mu = float(mu_ratio) * gamma1
                    zeta2 = severity_ratio * zeta1

                    result = find_optimal_allocation(
                        v,
                        initial_infectious,
                        beta1,
                        gamma1,
                        beta2,
                        gamma2,
                        mu,
                        zeta1,
                        zeta2,
                        grid_size,
                    )

                    rows.append(
                        (
                            r02,
                            severity_ratio,
                            mu_ratio,
                            v,
                            beta2,
                            mu,
                            zeta1,
                            zeta2,
                            result["v1"],
                            result["v2"],
                            result["expected_severe_cases"],
                        )
                    )

    np.savetxt(
        result_file,
        np.asarray(rows),
        delimiter=",",
        header=header,
        comments="",
    )
    print(f"Results saved: {result_file}")

elif not result_file.exists():
    raise FileNotFoundError(
        f"No result file found: {result_file}. "
        "Set recompute = True, to generate it."
    )

# Read the results from the csv file.
data = np.atleast_1d(np.genfromtxt(result_file, delimiter=",", names=True))
print(f"Results read: {result_file}")

for r02 in r02_values:
    for severity_ratio in severity_ratios:
        mask = np.isclose(data["R0_2"], r02) & np.isclose(
            data["zeta2_over_zeta1"], severity_ratio
        )
        selected = data[mask]

        if selected.size == 0:
            raise ValueError(
                f"No data found for R0_2={r02:g} and "
                f"zeta2/zeta1={severity_ratio:g}."
            )

        mu_grid = np.unique(selected["mu_over_gamma1"])
        v_grid = np.unique(selected["v"])

        if len(mu_grid) < 2 or len(v_grid) < 2:
            raise ValueError("For contourf at least 2×2 values are needed.")

        if selected.size != len(mu_grid) * len(v_grid):
            raise ValueError(
                "The saved data do not form a complete two-dimensional grid."
            )

        # Sort: first by v, for equal v by mu/gamma_1.
        order = np.lexsort((selected["mu_over_gamma1"], selected["v"]))
        selected = selected[order]

        pairs = np.column_stack((selected["v"], selected["mu_over_gamma1"]))
        if np.unique(pairs, axis=0).shape[0] != selected.size:
            raise ValueError("The CSV file contains duplicate grid points.")

        relative_v1 = (selected["optimal_v1"] / selected["v"]).reshape(
            len(v_grid), len(mu_grid)
        )

        # Divide into two regions for plotting.
        # First, check whether all values are close to either 0 or 1.
        tolerance = 1e-3
        interior = (relative_v1 > tolerance) & (relative_v1 < 1.0 - tolerance)

        if np.any(interior):
            print(
                f"Warning: {np.count_nonzero(interior)} grid points have "
                "a non-trivial vaccine distribution."
            )

        binary_values = (relative_v1 >= 0.5).astype(float)

        fig, ax = plt.subplots()

        color_strain_1 = "#fde725"
        color_strain_2 = "#440154"

        ax.contourf(
            mu_grid,
            v_grid,
            binary_values,
            levels=[-0.5, 0.5, 1.5],
            colors=[color_strain_2, color_strain_1],
        )

        # Interpolated boundary between the two regions.
        if np.min(binary_values) < np.max(binary_values):
            ax.contour(
                mu_grid,
                v_grid,
                binary_values,
                levels=[0.5],
                colors="black",
                linewidths=1.5,
            )

        legend_handles = [
            Patch(
                facecolor=color_strain_1,
                label="Vaccinate against strain 1",
            ),
            Patch(
                facecolor=color_strain_2,
                label="Vaccinate against strain 2",
            ),
        ]

        ax.set_xlabel(
            r"Mutation rate $\mu/\gamma_1$",
            fontsize=fontsize_text,
        )
        ax.set_ylabel(
            "Fraction willing to get\nvaccinated $v$",
            fontsize=fontsize_text,
        )
        ax.tick_params(axis="both", labelsize=fontsize_ticks)
        ax.set_xlim(mu_grid[0], mu_grid[-1])
        ax.set_ylim(v_grid[0], v_grid[-1])

        plot_file = plot_folder / (
            f"optimal_vaccine_selection_r02_{r02:g}_severity_ratio_{severity_ratio:g}."
            f"{fileformat}"
        )
        fig.savefig(plot_file, dpi=dpi, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        print(f"Plot saved: {plot_file}")

# Separate legende for all heatmaps.
legend_handles = [
    Patch(facecolor="#fde725", label="Vaccinate against strain 1"),
    Patch(facecolor="#440154", label="Vaccinate against strain 2"),
]

legend_fig, legend_ax = plt.subplots()
legend_ax.axis("off")

legend_ax.legend(
    handles=legend_handles,
    loc="center",
    ncol=1,
    fontsize=fontsize_ticks,
    frameon=True,
    title="Optimal vaccine selection",
    title_fontproperties={"weight": "bold", "size": fontsize_text},
)

legend_file = plot_folder / f"optimal_vaccine_selection_legend.{fileformat}"
legend_fig.savefig(legend_file, dpi=dpi, bbox_inches="tight")
plt.show()
plt.close(legend_fig)

print(f"Legend saved: {legend_file}")
