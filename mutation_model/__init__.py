"""
Provides mutation and extinction functions for multi-variant models.

The package contains functions for mutation rates and transitions, variant
removal, and matrix updates. It also provides independent SIR models and
functions for single-wave final-size calculations.
"""

from .extinction import (
    extinction_function,
    extinction_transition_function,
    extinction_transition_function_least_transmissible,
    remove_variant,
)
from .matrices import (
    construct_new_transition_matrix,
    new_flow_args_with_matrices,
)
from .mutation_transition import (
    new_variant_transition_function_fixed_beta_mean,
    new_variant_transition_function_with_matrices,
)
from .mutation_rate import (
    mutation_probability_function,
)
from .single_wave import (
    final_recovered,
    final_recovered_equation,
)
from .sir import (
    mutation_probability_sir,
    sir_model,
    total_infectious,
    total_infectious_added,
)


__all__ = [
    "construct_new_transition_matrix",
    "extinction_function",
    "extinction_transition_function",
    "extinction_transition_function_least_transmissible",
    "final_recovered",
    "final_recovered_equation",
    "mutation_probability_function",
    "new_flow_args_with_matrices",
    "new_variant_transition_function_fixed_beta_mean",
    "new_variant_transition_function_with_matrices",
    "mutation_probability_sir",
    "remove_variant",
    "sir_model",
    "total_infectious",
    "total_infectious_added",
]
