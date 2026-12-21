"""
Defines mutation-rate functions for the mutation model.
"""

import numpy as np
from numpy.typing import ArrayLike

from cross_immunity_model import infectious_per_variant


def mutation_probability_function(
    t: float,
    x: ArrayLike,
    mutation_rate: float,
    variants: int,
    compute_dn_variant: bool,
    compute_dn: bool,
) -> float:
    """
    Computes the mutation rate from the infectious fractions per variant.

    The mutation rate is multiplied by the sum of the variant-specific
    infectious fractions. Individuals infectious with multiple variants
    therefore contribute to the sum for each variant.

    Parameters
    ----------
    t : float
        Current time (not used).
    x : array-like
        Current state, optionally followed by cumulative infection counters.
    mutation_rate : float
        Mutation-rate parameter.
    variants : int
        Current number of variants.
    compute_dn_variant : bool
        If True, x contains variant-specific infection counters.
    compute_dn : bool
        If True, x contains a total infection counter. Only considered if
        compute_dn_variant is False.

    Returns
    -------
    rate : float
        Mutation rate computed from the infectious fractions.
    """
    x_state = np.asarray(x)

    if compute_dn_variant:
        x_state = x_state[:-variants].copy()
    elif compute_dn:
        x_state = x_state[:-1].copy()

    I_variant = infectious_per_variant(x_state)
    infectious = np.sum(I_variant)

    return float(mutation_rate * infectious)
