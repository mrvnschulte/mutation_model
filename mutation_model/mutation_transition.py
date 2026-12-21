"""
Defines mutation transitions for the multi-variant model.

The transitions introduce a new variant, update the model state and flow
arguments, and optionally enforce a maximum number of variants.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cross_immunity_model import infectious_per_variant, map_I_to_x, map_x_to_I

from .extinction import extinction_transition_function_least_transmissible
from .matrices import new_flow_args_with_matrices


def new_variant_transition_function_with_matrices(
    t: float,
    x: ArrayLike,
    beta_new: float,
    gamma_new: float,
    sigma_new: ArrayLike,
    I_start: float,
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
    jump_rate_bound: float = 0.1,
    mutant_variant: int = -1,
    extinction_threshold: float = 0,
) -> tuple[NDArray, tuple, tuple]:
    """
    Introduces a new variant and updates the state and flow arguments.

    New infections are taken proportionally from compartments containing
    individuals infectious with the selected parent variant. The introduced
    fraction is limited to the infectious fraction available from that parent.

    If variant-specific infection counters are enabled, the introduced
    fraction is added as the new variant's initial counter. If a total
    infection counter is enabled, it is preserved unchanged.

    Parameters
    ----------
    t : float
        Time of the mutation.
    x : array-like
        State before the mutation, optionally followed by infection counters.
    beta_new : float
        Transmission rate of the new variant.
    gamma_new : float
        Recovery rate of the new variant.
    sigma_new : array-like
        Cross-immunity factors between the new and existing variants, in
        the order of the existing variants.
    I_start : float
        Requested infectious fraction of the new variant.
    old_beta : array-like
        Transmission rates before the mutation.
    old_gamma : array-like
        Recovery rates before the mutation.
    old_sigma : array-like
        Cross-immunity matrix before the mutation.
    V : np.ndarray
        Variant-in-set matrix before the mutation.
    G : np.ndarray
        Gamma matrix before the mutation.
    T : np.ndarray
        Transition matrices before the mutation.
    S : np.ndarray
        Shift matrices before the mutation.
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        If True, x contains variant-specific infection counters.
    compute_dn : bool
        If True, x contains a total infection counter.
    jump_rate_bound : float, optional
        Retained for compatibility; not used. The default is 0.1.
    mutant_variant : int, optional
        Index of the parent variant. Negative indices refer to variants from
        the end of the current variant list. The default is -1.
    extinction_threshold : float, optional
        Retained for compatibility; not used. The default is 0.

    Returns
    -------
    x_new : np.ndarray
        State after introducing the new variant.
    flow_args : tuple
        Updated arguments for the model flow.
    transition_args : tuple
        Arguments for a subsequent transition: beta_new, gamma_new,
        sigma_new with its last value appended, and I_start.

    Raises
    ------
    ValueError
        If both infection-counter flags are True or mutant_variant is not
        a valid parent index.
    """
    n_variants = len(old_beta)
    x = np.asarray(x).copy()

    if compute_dn_variant and compute_dn:
        raise ValueError(
            "Simultaneous compute_dn_variant and compute_dn are not "
            "supported by this transition."
        )

    if compute_dn_variant:
        n = x[-n_variants:].copy()
        x = x[:-n_variants]
    elif compute_dn:
        n = x[-1].copy()
        x = x[:-1]

    flow_args = new_flow_args_with_matrices(
        t,
        x,
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        old_b,
        compute_dn_variant,
        compute_dn,
        beta_new,
        gamma_new,
        sigma_new,
    )

    variant = mutant_variant
    if variant < 0:
        variant += n_variants

    if not 0 <= variant < n_variants:
        raise ValueError("Invalid index for mutant_variant.")

    I = map_x_to_I(x)
    selected_rows = V[variant].astype(bool)
    available = I[selected_rows, :].sum()

    amount = min(I_start, max(available, 0))
    C = np.zeros_like(I)

    if available > 0:
        C[selected_rows, :] = I[selected_rows, :] * (amount / available)

    x = map_I_to_x(I - C)

    sigma = np.asarray(sigma_new)[variant]
    protected = sigma * x
    not_protected = (1 - sigma) * x

    protected[0] = 0
    not_protected[0] = x[0]

    A = map_x_to_I(not_protected)
    B = map_x_to_I(protected)

    new_I = np.block([[A, B], [np.zeros_like(A), C]])
    x_new = map_I_to_x(new_I)

    if compute_dn_variant:
        x_new = np.append(x_new, np.append(n, C.sum()))
    elif compute_dn:
        x_new = np.append(x_new, n)

    sigma_next = np.append(sigma_new, np.asarray(sigma_new)[-1])
    transition_args = (beta_new, gamma_new, sigma_next, I_start)

    return x_new, flow_args, transition_args


new_variant_transition_function_with_matrices.returns_flow_args = True
new_variant_transition_function_with_matrices.returns_jump_time_transition_args = (
    True
)


def new_variant_transition_function_fixed_beta_mean(
    t: float,
    x: ArrayLike,
    sigma_alpha: float,
    sigma_beta: float,
    beta_k: float,
    beta_0: float,
    i_start: float,
    rng: np.random.Generator | None,
    max_variants: int,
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
    mutation_rate: float = 0.1,
    rate_variants: int = 1,
    rate_compute_dn_variant: bool = False,
    rate_compute_dn: bool = False,
    extinction_threshold: float = 1e-4 / 2,
    variants: int = 1,
    compute_dn_variant_2: bool = False,
    compute_dn_2: bool = False,
    jump_rate_bound: float = 0.1,
) -> tuple[NDArray, tuple, tuple, tuple]:
    """
    Introduces a stochastic mutant with transmission rate centered at beta_0.

    The parent is selected with probability proportional to its infectious
    fraction. A cross-immunity factor is sampled from a beta distribution
    and multiplied by the parent's cross-immunity values. The mutant's
    transmission rate is sampled from a normal distribution and clipped
    below at zero. Its recovery rate is taken from the first existing
    variant.

    Parameters
    ----------
    t : float
        Time of the mutation.
    x : array-like
        State before the mutation, optionally followed by infection counters.
    sigma_alpha : float
        Alpha parameter of the cross-immunity beta distribution.
    sigma_beta : float
        Beta parameter of the cross-immunity beta distribution.
    beta_k : float
        Scaling factor for the standard deviation of the mutant's
        transmission rate.
    beta_0 : float
        Mean of the normal distribution for the mutant's transmission rate.
    i_start : float
        Requested infectious fraction of the new variant.
    rng : np.random.Generator or None
        Random number generator. If None, a generator is created.
    max_variants : int
        Maximum number of variants retained after the transition.
    old_beta : array-like
        Transmission rates before the mutation.
    old_gamma : array-like
        Recovery rates before the mutation.
    old_sigma : array-like
        Cross-immunity matrix before the mutation.
    V : np.ndarray
        Variant-in-set matrix before the mutation.
    G : np.ndarray
        Gamma matrix before the mutation.
    T : np.ndarray
        Transition matrices before the mutation.
    S : np.ndarray
        Shift matrices before the mutation.
    old_b : float
        Natural birth and death rate.
    compute_dn_variant : bool
        If True, x contains variant-specific infection counters.
    compute_dn : bool
        If True, x contains a total infection counter.
    mutation_rate : float, optional
        Mutation-rate parameter passed to the updated jump-rate arguments.
        The default is 0.1.
    rate_variants : int, optional
        Variant count supplied with the jump-rate arguments. Currently not
        used. The default is 1.
    rate_compute_dn_variant : bool, optional
        Variant-specific counter flag passed to the updated jump-rate
        arguments. The default is False.
    rate_compute_dn : bool, optional
        Total-counter flag passed to the updated jump-rate arguments. The
        default is False.
    extinction_threshold : float, optional
        Threshold passed to the updated extinction arguments. The default
        is 1e-4 / 2.
    variants : int, optional
        Number of variants supplied with the extinction arguments. The
        default is 1.
    compute_dn_variant_2 : bool, optional
        Variant-specific counter flag supplied with the extinction arguments.
        Currently not used. The default is False.
    compute_dn_2 : bool, optional
        Total-counter flag supplied with the extinction arguments. Currently
        not used. The default is False.
    jump_rate_bound : float, optional
        Bound passed to the deterministic transition, where it is currently
        not used. The default is 0.1.

    Returns
    -------
    x_new : np.ndarray
        State after introducing the mutant and any required removal.
    flow_args : tuple
        Updated arguments for the model flow.
    jump_rate_args : tuple
        Updated arguments for the mutation-rate function.
    jump_set_args : tuple
        Updated arguments for the extinction function.

    Raises
    ------
    ValueError
        If both infection-counter flags are True, no parent can be selected
        because there are no infections, or a subsequent transition fails
        validation.
    """
    n_variants = len(old_beta)
    x = np.asarray(x)

    if compute_dn_variant and compute_dn:
        raise ValueError(
            "Simultaneous compute_dn_variant and compute_dn are not supported."
        )

    if compute_dn_variant:
        x_state = x[:-n_variants]
    elif compute_dn:
        x_state = x[:-1]
    else:
        x_state = x

    if rng is None:
        rng = np.random.default_rng()

    infectious = infectious_per_variant(x_state)
    total_infectious = np.sum(infectious)

    if total_infectious <= 0:
        raise ValueError("Cannot select a mutant parent without infections.")

    parent = int(rng.choice(n_variants, p=infectious / total_infectious))

    old_sigma = np.asarray(old_sigma)
    sigma_variant = rng.beta(sigma_alpha, sigma_beta)
    sigma_new = sigma_variant * old_sigma[parent]
    gamma_new = old_gamma[0]

    beta_new = max(
        rng.normal(beta_0, beta_k * (1 - sigma_variant)),
        0.0,
    )

    x_new, flow_args, _ = new_variant_transition_function_with_matrices(
        t,
        x,
        beta_new,
        gamma_new,
        sigma_new,
        i_start,
        old_beta,
        old_gamma,
        old_sigma,
        V,
        G,
        T,
        S,
        old_b,
        compute_dn_variant,
        compute_dn,
        jump_rate_bound,
        parent,
        extinction_threshold,
    )

    jump_set_args = (
        extinction_threshold,
        variants + 1,
        compute_dn_variant,
        compute_dn,
    )

    if variants + 1 > max_variants:
        x_new, flow_args, jump_set_args = (
            extinction_transition_function_least_transmissible(
                t, x_new, *flow_args, *jump_set_args
            )
        )

    jump_rate_args = (
        mutation_rate,
        jump_set_args[1],
        rate_compute_dn_variant,
        rate_compute_dn,
    )

    return x_new, flow_args, jump_rate_args, jump_set_args


new_variant_transition_function_fixed_beta_mean.returns_flow_args = True
new_variant_transition_function_fixed_beta_mean.returns_jump_rate_args = True
new_variant_transition_function_fixed_beta_mean.returns_jump_set_args = True
