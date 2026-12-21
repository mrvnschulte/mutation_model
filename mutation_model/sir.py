"""
Defines independent SIR models and functions for infectious fractions and
mutation rates.
"""

import numpy as np
from numpy.typing import ArrayLike


def sir_model(
    t: float,
    x: ArrayLike,
    beta: float = 0.15,
    gamma: float = 0.1,
) -> list[float]:
    """
    Computes derivatives for independent SIR models.

    The same transmission and recovery rates are used for all variants.

    Parameters
    ----------
    t : float
        Current time (not used).
    x : array-like
        State as consecutive susceptible, infectious and recovered blocks.
    beta : float, optional
        Transmission rate. The default is 0.15.
    gamma : float, optional
        Recovery rate. The default is 0.1.

    Returns
    -------
    dx : list[float]
        Derivatives in the same order as the state.
    """
    dx = []
    for s, i, r in np.asarray(x).reshape(-1, 3):
        infection = beta * s * i
        recovery = gamma * i
        dx.extend((-infection, infection - recovery, recovery))
    return dx


def total_infectious(x):
    """
    Computes the infectious fraction without counting coinfections twice.

    The variant-specific infectious fractions are combined as
    1 - product(1 - I_k), corresponding to independent infectious statuses.

    Parameters
    ----------
    x : array-like
        One state as consecutive SIR blocks, or a sequence of states.

    Returns
    -------
    infectious : float or list
        Combined infectious fraction for one state, or a list of fractions
        for a sequence of states. An empty input returns an empty list.
    """
    if len(x) == 0:
        return []

    if isinstance(x[0], (list, np.ndarray)):
        return [total_infectious(state) for state in x]

    infectious = 0.0
    for i in x[1::3]:
        infectious += (1 - infectious) * i

    return float(infectious)


def total_infectious_added(x):
    """
    Computes the sum of the variant-specific infectious fractions.

    Individuals infectious with multiple variants contribute once for each
    variant and may therefore be counted more than once.

    Parameters
    ----------
    x : array-like
        One state as consecutive SIR blocks, or a sequence of states.

    Returns
    -------
    infectious : float or list
        Sum of infectious fractions for one state, or a list of sums for a
        sequence of states. An empty input returns an empty list.
    """
    if len(x) == 0:
        return []

    if isinstance(x[0], (list, np.ndarray)):
        return [total_infectious_added(state) for state in x]

    return float(sum(x[1::3]))


def mutation_probability_sir(t: float, x: ArrayLike, m: float = 0.5) -> float:
    """
    Computes the mutation rate from the sum of infectious fractions.

    Coinfections contribute to the sum for each variant.

    Parameters
    ----------
    t : float
        Current time (not used).
    x : array-like
        Current state as consecutive SIR blocks.
    m : float, optional
        Mutation-rate parameter. The default is 0.5.

    Returns
    -------
    rate : float
        Mutation rate computed from the variant-specific infectious fractions.
    """
    return m * total_infectious_added(x)
