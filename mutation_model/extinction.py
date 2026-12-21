"""
Defines extinction criteria and transitions for the mutation model.

Variants can be selected for removal by their infectious fraction or their
beta/gamma ratio. Removal updates the state and model matrices for the
remaining variants.
"""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cross_immunity_model import (
    infectious_per_variant,
    map_I_to_x,
    map_x_to_I,
    shift_matrix,
)


def extinction_function(
    t: float,
    x: ArrayLike,
    extinction_threshold: float,
    variants: int,
    compute_dn_variant: bool,
    compute_dn: bool,
) -> float:
    """
    Computes the extinction criterion for the least prevalent variant.

    The criterion is the smallest infectious fraction minus the extinction
    threshold. If at most one variant remains, it returns 1.0 so that the
    final variant is not removed by this event.

    Parameters
    ----------
    t : float
        Current time (not used).
    x : array-like
        Current state, optionally followed by cumulative infection counters.
    extinction_threshold : float
        Infectious-fraction threshold for extinction.
    variants : int
        Current number of variants.
    compute_dn_variant : bool
        If True, variant-specific infection counters are included in x.
    compute_dn : bool
        If True, a total infection counter is included in x.

    Returns
    -------
    criterion : float
        Minimum infectious fraction minus the threshold, or 1.0 if at
        most one variant remains.
    """
    if variants <= 1:
        return 1.0

    x_state = np.asarray(x)

    if compute_dn_variant:
        x_state = x_state[:-variants]
    if compute_dn:
        x_state = x_state[:-1]

    infections = infectious_per_variant(x_state)
    return float(np.min(infections) - extinction_threshold)


def extinction_transition_function(
    t: float,
    x: ArrayLike,
    *args: Any,
) -> tuple[NDArray, tuple, tuple]:
    """
    Removes the variant with the smallest infectious fraction.

    Ties are resolved by selecting the first matching variant. The state
    and solver arguments are updated by remove_variant.

    Parameters
    ----------
    t : float
        Time of the extinction event.
    x : array-like
        Current state, optionally followed by cumulative infection counters.
    *args : tuple
        Current flow arguments followed by current jump-set arguments, in
        the order expected by remove_variant.

    Returns
    -------
    x_new : np.ndarray
        State after removing the selected variant.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If the selected variant cannot be removed or the arguments fail
        the validation in remove_variant.
    """
    old_beta = args[0]
    compute_dn_variant = args[8]
    compute_dn = args[9]
    variants = len(old_beta)

    x_state = np.asarray(x)

    if compute_dn_variant:
        x_state = x_state[:-variants]
    elif compute_dn:
        x_state = x_state[:-1]

    extinct_variant = int(np.argmin(infectious_per_variant(x_state)))
    return remove_variant(extinct_variant, t, x, *args)


extinction_transition_function.returns_flow_args = True
extinction_transition_function.returns_jump_set_args = True


def extinction_transition_function_least_transmissible(
    t: float,
    x: ArrayLike,
    *args: Any,
) -> tuple[NDArray, tuple, tuple]:
    """
    Removes the variant with the smallest beta/gamma ratio.

    Ties are resolved by selecting the first matching variant. The state
    and solver arguments are updated by remove_variant.

    Parameters
    ----------
    t : float
        Time of the extinction event.
    x : array-like
        Current state, optionally followed by cumulative infection counters.
    *args : tuple
        Current flow arguments followed by current jump-set arguments, in
        the order expected by remove_variant.

    Returns
    -------
    x_new : np.ndarray
        State after removing the selected variant.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If a recovery rate is not positive or the arguments fail the
        validation in remove_variant.
    """
    old_beta = np.asarray(args[0])
    old_gamma = np.asarray(args[1])

    if np.any(old_gamma <= 0):
        raise ValueError("All gamma values must be positive.")

    extinct_variant = int(np.argmin(old_beta / old_gamma))
    return remove_variant(extinct_variant, t, x, *args)


extinction_transition_function_least_transmissible.returns_flow_args = True
extinction_transition_function_least_transmissible.returns_jump_set_args = True


def remove_variant(
    extinct_variant: int,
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
    extinction_threshold: float,
    variants: int,
    compute_dn_variant_2: bool,
    compute_dn_2: bool,
    jump_rate_bound: float = 0.1,
) -> tuple[NDArray, tuple, tuple]:
    """
    Removes a variant and updates the state and solver arguments.

    Compartments that differ only by the removed variant are combined. The
    corresponding transmission rate, recovery rate and cross-immunity
    entries are removed, and the model matrices are reduced.

    If variant-specific infection counters are present, the counter for the
    removed variant is discarded. A total infection counter is preserved.

    Parameters
    ----------
    extinct_variant : int
        Zero-based index of the variant to remove.
    t : float
        Time of the removal event (not used).
    x : array-like
        Current state, optionally followed by cumulative infection counters.
    old_beta : array-like
        Transmission rates before removal.
    old_gamma : array-like
        Recovery rates before removal.
    old_sigma : array-like
        Cross-immunity matrix before removal.
    V : np.ndarray
        Variant-in-set matrix before removal.
    G : np.ndarray
        Gamma matrix before removal.
    T : np.ndarray
        Transition matrix before removal.
    S : np.ndarray
        Shift matrices before removal. New shift matrices are constructed
        rather than using this argument.
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        If True, x contains variant-specific infection counters.
    compute_dn : bool
        If True, x contains a total infection counter.
    extinction_threshold : float
        Threshold passed to the updated extinction function.
    variants : int
        Number of variants before removal.
    compute_dn_variant_2 : bool
        Variant-specific counter flag supplied with the jump-set arguments.
        Retained for solver compatibility; not used.
    compute_dn_2 : bool
        Total-counter flag supplied with the jump-set arguments. Retained for
        solver compatibility; not used.
    jump_rate_bound : float, optional
        Retained in the signature but not used. The default is 0.1.

    Returns
    -------
    x_new : np.ndarray
        State after removing the selected variant.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If fewer than two variants are present, the variant count does not
        match old_beta, the selected index is invalid, or both infection
        counter flags are True.
    """
    if variants < 2:
        raise ValueError("At least two variants are required.")

    if len(old_beta) != variants:
        raise ValueError(
            "The variant count must match the length of old_beta."
        )

    if not 0 <= extinct_variant < variants:
        raise ValueError("The selected variant index is out of range.")

    if compute_dn_variant and compute_dn:
        raise ValueError(
            "Simultaneous compute_dn_variant and compute_dn are not "
            "supported by this transition."
        )

    x = np.asarray(x).copy()

    if compute_dn_variant:
        n = x[-variants:].copy()
        x = x[:-variants]
    elif compute_dn:
        n = x[-1].copy()
        x = x[:-1]

    beta_new = np.delete(old_beta, extinct_variant)
    gamma_new = np.delete(old_gamma, extinct_variant)
    sigma_new = np.delete(
        np.delete(old_sigma, extinct_variant, axis=0),
        extinct_variant,
        axis=1,
    )

    V_new = V[:-1, : V.shape[1] // 2]
    sets_without_variant = V[extinct_variant] == 0

    G_new = G[np.ix_(sets_without_variant, sets_without_variant)]

    T_reduced = np.delete(T, extinct_variant, axis=0)
    T_new = np.asarray(
        [
            np.asarray(T_i)[np.ix_(sets_without_variant, sets_without_variant)]
            + np.asarray(T_i)[
                np.ix_(sets_without_variant, ~sets_without_variant)
            ]
            for T_i in T_reduced
        ]
    )

    S_new = np.asarray(
        [shift_matrix(2 ** (variants - 1), 2**m) for m in range(variants - 1)]
    )

    flow_args = (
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

    I = map_x_to_I(x)
    I_new = I[sets_without_variant] + I[~sets_without_variant]
    I_new = I_new[:, sets_without_variant] + I_new[:, ~sets_without_variant]

    x_new = map_I_to_x(I_new)

    if compute_dn_variant:
        n = np.delete(n, extinct_variant)

    if compute_dn_variant or compute_dn:
        x_new = np.append(x_new, n)

    jump_set_args = (
        extinction_threshold,
        variants - 1,
        compute_dn_variant,
        compute_dn,
    )

    return x_new, flow_args, jump_set_args
