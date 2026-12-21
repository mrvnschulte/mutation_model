"""
Solves an example deterministic transmission-mutation model and plots it
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numerical_simulation_of_shsvd import solve_hsvd

from cross_immunity_model import (
    construct_matrices,
    multi_variant_model_with_matrices,
)
from mutation_model import new_variant_transition_function_with_matrices

# Plot settings
fontsize_text = 16
fontsize_ticks = 14
plot_folder = Path("../plots")
fileformat = "pdf"
dpi = 1200
alpha_grid = 0.7

# Parameters
t0 = 0
tf = 200
I_start = 1e-4
x0 = np.array([1 - I_start, 0, I_start, I_start])
beta = [0.3]
gamma = [0.1]
sigma = [[1]]
b = 0.0
beta_new = 0.35
gamma_new = 0.1
t_eval = np.arange(tf + 1)
sigma_new = [0.5]

V, G, T, S = construct_matrices(gamma, sigma)

# Solve HSVD
func = solve_hsvd(
    multi_variant_model_with_matrices,
    x0,
    (t0, tf),
    t_eval=t_eval,
    jump_times=[50],
    jump_time_transition_function=new_variant_transition_function_with_matrices,
    flow_args=(beta, gamma, sigma, V, G, T, S, b, False, True),
    jump_time_transition_args=(beta_new, gamma_new, sigma_new, I_start),
)

# Plot it
fig = func.plot_coordinates(
    labels_by_dimension={
        4: [
            r"$I_{\emptyset,\emptyset}$",
            r"$I_{\emptyset,1}$",
            r"$I_{1,1}$",
            r"$C_{\mathrm{sum}}$",
        ],
        10: [
            r"$I_{\emptyset,\emptyset}$",
            r"$I_{\emptyset,1}$",
            r"$I_{1,1}$",
            r"$I_{\emptyset,2}$",
            r"$I_{2,2}$",
            r"$I_{\emptyset,12}$",
            r"$I_{1,12}$",
            r"$I_{2,12}$",
            r"$I_{12,12}$",
            r"$C_{\mathrm{sum}}$",
        ],
    },
    colors_by_dimension={
        4: ["C0", "C1", "C2", "black"],
        10: [
            "C0",
            "C1",
            "C2",
            "C3",
            "C4",
            "C5",
            "C6",
            "C7",
            "C8",
            "black",
        ],
    },
    title=None,
    ylabel="Fraction of the population",
    show_jump_times=True,
)
plt.figure(fig)
plt.xlabel("Time", fontsize=fontsize_text)
plt.xticks(fontsize=fontsize_ticks)
plt.ylabel("Fraction of the population", fontsize=fontsize_text)
plt.yticks(fontsize=fontsize_ticks)

# New legend
ax = fig.axes[0]
old_legend = ax.get_legend()
handles = old_legend.legend_handles
labels = [text.get_text() for text in old_legend.get_texts()]
old_legend.remove()
ax.legend(
    handles,
    labels,
    fontsize=fontsize_ticks,
    loc="upper center",
    bbox_to_anchor=(0.44, -0.2),
    ncol=4,
)

plt.xlim(t0, tf)
plt.ylim(bottom=0)
plt.grid(alpha=alpha_grid)
plt.savefig(
    plot_folder / f"example_deterministic_mutation_model.{fileformat}",
    dpi=dpi,
    bbox_inches="tight",
)
