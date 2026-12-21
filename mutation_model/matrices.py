"""
Defines functions to construct transition matrices and update model flow
arguments when a new variant is introduced.
"""

import numpy as np
from numpy.typing import ArrayLike, DTypeLike, NDArray

from cross_immunity_model import is_subset, shift_matrix, variant_in_set


def construct_new_transition_matrix(
    sigma: ArrayLike,
    dtype: DTypeLike | None = None,
) -> NDArray:
    """
    Constructs the infection transition matrix for the last variant.

    Parameters
    ----------
    sigma : array-like
        Cross-immunity matrix including the new variant as its last entry.
    dtype : data-type or None, optional
        Desired data type of the transition matrix. The default is None.

    Returns
    -------
    transition : np.ndarray
        Infection transition matrix for the new variant.
    """
    sigma = np.asarray(sigma)
    n = len(sigma)
    size = 2**n
    transition = np.zeros((size, size), dtype=dtype)

    for i in range(size):
        if not variant_in_set(n, i):
            for j in range(size):
                if is_subset(i, j):
                    transition[i, j] = 1

                    for m in range(n):
                        if variant_in_set(m + 1, j - i):
                            transition[i, j] *= sigma[n - 1, m]
                        if not variant_in_set(m + 1, j):
                            transition[i, j] *= 1 - sigma[n - 1, m]

    return transition


def new_flow_args_with_matrices(
    t: float,
    x: ArrayLike,
    old_beta: ArrayLike,
    old_gamma: ArrayLike,
    old_sigma: ArrayLike,
    V: NDArray,
    G: NDArray,
    T: NDArray,
    S: NDArray,
    old_b: float,
    compute_dn_variant: bool,
    compute_dn: bool,
    beta: float,
    gamma: float,
    sigma: ArrayLike,
) -> tuple:
    """
    Constructs updated flow arguments after introducing a new variant.

    The new cross-immunity values are used symmetrically for the new row and
    column of the cross-immunity matrix. The model matrices are extended or
    reconstructed for the increased number of variants.

    Parameters
    ----------
    t : float
        Current time. Retained for transition compatibility; not used.
    x : array-like
        Current state. Retained for transition compatibility; not used.
    old_beta : array-like
        Transmission rates before the introduction.
    old_gamma : array-like
        Recovery rates before the introduction.
    old_sigma : array-like
        Cross-immunity matrix before the introduction.
    V : np.ndarray
        Variant-in-set matrix before the introduction.
    G : np.ndarray
        Gamma matrix before the introduction.
    T : np.ndarray
        Transition matrices before the introduction.
    S : np.ndarray
        Shift matrices before the introduction. Retained for transition
        compatibility; not used.
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        Whether variant-specific infection counters are computed.
    compute_dn : bool
        Whether a total infection counter is computed.
    beta : float
        Transmission rate of the new variant.
    gamma : float
        Recovery rate of the new variant.
    sigma : array-like
        Cross-immunity factors between the new and existing variants, in
        the order of the existing variants.

    Returns
    -------
    flow_args : tuple
        Updated flow arguments in the order beta, gamma, sigma, V, G, T, S,
        birth and death rate, variant-specific counter flag and total-counter
        flag.
    """
    beta_new = np.append(old_beta, beta)
    gamma_new = np.append(old_gamma, gamma)

    sigma = np.asarray(sigma).reshape(-1, 1)
    old_sigma = np.asarray(old_sigma)
    sigma_new = np.block([[old_sigma, sigma], [sigma.T, np.array([[1]])]])

    V_new = np.block(
        [
            [V, V],
            [np.zeros((1, V.shape[1])), np.ones((1, V.shape[1]))],
        ]
    )
    G_new = np.block([[G, gamma * np.eye(len(G))], [np.zeros_like(G), G]])

    T_new = [
        np.block(
            [
                [(1 - sigma[i]) * T[i], sigma[i] * T[i]],
                [np.zeros_like(T[i]), T[i]],
            ]
        )
        for i in range(len(T))
    ]
    T_new.append(construct_new_transition_matrix(sigma_new))
    T_new = np.asarray(T_new)

    n = len(beta_new)
    S_new = np.asarray([shift_matrix(2**n, 2**m) for m in range(n)])

    return (
        beta_new,
        gamma_new,
        sigma_new,
        V_new,
        G_new,
        T_new,
        S_new,
        old_b,
        compute_dn_variant,
        compute_dn,
    )
