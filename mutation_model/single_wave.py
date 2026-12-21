"""
Defines functions to solve the single-wave SIR final-size equation.
"""

import numpy as np
from scipy.optimize import brentq


def final_recovered_equation(x: float, r0: float, s0: float) -> float:
    """
    Computes the residual of the SIR final-size equation.

    Parameters
    ----------
    x : float
        Candidate final recovered fraction.
    r0 : float
        Basic reproduction number.
    s0 : float
        Initial susceptible fraction.

    Returns
    -------
    residual : float
        Value of log(s0 / (1 - x)) - r0 * x.
    """
    return np.log(s0 / (1 - x)) - r0 * x


def final_recovered(r0: float, s0: float) -> float:
    """
    Solves the SIR final-size equation on the interval [0, 0.99].

    Parameters
    ----------
    r0 : float
        Basic reproduction number.
    s0 : float
        Initial susceptible fraction.

    Returns
    -------
    final_recovered : float
        Root of the final-size equation in [0, 0.99].

    Raises
    ------
    ValueError
        If the residual does not have opposite signs at the interval
        endpoints or an endpoint residual is NaN.
    """
    return brentq(final_recovered_equation, 0, 0.99, args=(r0, s0))
