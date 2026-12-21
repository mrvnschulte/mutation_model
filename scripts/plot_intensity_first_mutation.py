"""
Plot the unconditional density of the first mutation time for several
mutation rates in an SIR model.

The density integrates to the probability that a mutation occurs, not
necessarily to one. The remaining probability corresponds to no mutation.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


def sir_model(
    t: float,
    x: np.ndarray,
    beta: float,
    gamma: float,
) -> list[float]:
    """
    Computes the derivatives of the SIR model.

    Parameters
    ----------
    t : float
        Current time. Not used.
    x : np.ndarray
        Current state in the order susceptible, infectious, recovered.
    beta : float
        Transmission rate.
    gamma : float
        Recovery rate.

    Returns
    -------
    derivatives : list[float]
        Derivatives in the same order as the state.
    """
    susceptible, infectious, recovered = x

    return [
        -beta * susceptible * infectious,
        beta * susceptible * infectious - gamma * infectious,
        gamma * infectious,
    ]


def unconditional_mutation_time_pdf(
    infectious: np.ndarray,
    recovered: np.ndarray,
    mu: float,
    gamma: float,
) -> np.ndarray:
    """
    Computes the unconditional density of the first mutation time.

    The mutation hazard is mu times the infectious fraction. The cumulative
    hazard is computed from the change in the recovered fraction. The
    density integrates to the probability of a mutation, not necessarily
    to one.

    Parameters
    ----------
    infectious : np.ndarray
        Infectious fractions at the evaluation times.
    recovered : np.ndarray
        Recovered fractions at the same evaluation times.
    mu : float
        Mutation-rate parameter.
    gamma : float
        Recovery rate. Must be nonzero.

    Returns
    -------
    density : np.ndarray
        Unconditional first-mutation-time density at each evaluation time.
    """
    cumulative_hazard = mu * (recovered - recovered[0]) / gamma
    return mu * infectious * np.exp(-cumulative_hazard)


# Plot settings
plot_folder = Path("../plots")
fileformat = "pdf"
dpi = 1200
fontsize_text = 16
fontsize_ticks = 14
alpha_grid = 0.7

# Model parameters
gamma_1 = 0.1
r0_1 = 3.0
beta_1 = r0_1 * gamma_1
initial_infectious = 1e-4
mutation_rates = [0.02, 0.1, 0.2, 0.5, 5]

t0 = 0.0
tf = 100.0
t_eval = np.linspace(t0, tf, 5001)
x0 = [1.0 - initial_infectious, initial_infectious, 0.0]

solution = solve_ivp(
    sir_model,
    (t0, tf),
    x0,
    t_eval=t_eval,
    args=(beta_1, gamma_1),
    rtol=1e-8,
    atol=1e-10,
)

if not solution.success:
    raise RuntimeError(f"SIR simulation failed: {solution.message}")

infectious = solution.y[1]
recovered = solution.y[2]

fig, ax = plt.subplots()

for mu in mutation_rates:
    pdf = unconditional_mutation_time_pdf(infectious, recovered, mu, gamma_1)
    ax.plot(t_eval, pdf, label=rf"$\mu={mu:g}$")

    probability_no_mutation = np.exp(
        -mu * (recovered[-1] - recovered[0]) / gamma_1
    )
    print(
        f"mu={mu:g}: probability of no mutation by t={tf:g}: "
        f"{probability_no_mutation:.6f}"
    )

ax.set_xlabel(r"Time $t$", fontsize=fontsize_text)
ax.set_ylabel(
    "Probability density of\nfirst mutation $f_T(t)$",
    fontsize=fontsize_text,
)
ax.set_xlim(t0, tf)
ax.set_ylim(bottom=0)
ax.tick_params(axis="both", labelsize=fontsize_ticks)
ax.grid(alpha=alpha_grid)
ax.legend(fontsize=fontsize_ticks)

fig.tight_layout()
plot_folder.mkdir(parents=True, exist_ok=True)
filename = plot_folder / f"first_mutation_time_pdf.{fileformat}"
fig.savefig(filename, dpi=dpi, bbox_inches="tight")
print(f"Plot saved to: {filename}")

plt.show()
plt.close(fig)
