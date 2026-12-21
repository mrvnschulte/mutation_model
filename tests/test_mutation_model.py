"""
Tests for the public mutation_model functions.
"""

import numpy as np
import numpy.testing as npt
import pytest

from cross_immunity_model import (
    construct_matrices,
    infectious_per_variant,
    map_I_to_x,
    map_x_to_I,
)
from mutation_model import (
    construct_new_transition_matrix,
    extinction_function,
    extinction_transition_function,
    extinction_transition_function_least_transmissible,
    final_recovered,
    final_recovered_equation,
    mutation_probability_function,
    mutation_probability_sir,
    new_flow_args_with_matrices,
    new_variant_transition_function_fixed_beta_mean,
    new_variant_transition_function_with_matrices,
    remove_variant,
    sir_model,
    total_infectious,
    total_infectious_added,
)


# ──────────────────────────────────────────
# Fixtures and helpers
# ──────────────────────────────────────────


@pytest.fixture
def one_variant():
    beta = np.array([0.3])
    gamma = np.array([0.1])
    sigma = np.array([[1.0]])
    matrices = construct_matrices(gamma, sigma)
    x = np.array([0.7, 0.2, 0.1])
    return x, beta, gamma, sigma, matrices


@pytest.fixture
def two_variants():
    beta = np.array([0.3, 0.4])
    gamma = np.array([0.1, 0.2])
    sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
    matrices = construct_matrices(gamma, sigma)

    # I_1 = 0.10, I_2 = 0.05
    x = np.zeros(9)
    x[0] = 0.85
    x[2] = 0.10
    x[4] = 0.05

    return x, beta, gamma, sigma, matrices


def flow_args(beta, gamma, sigma, matrices, per_variant=False, total=False):
    return (
        beta,
        gamma,
        sigma,
        *matrices,
        0.0,
        per_variant,
        total,
    )


def jump_set_args(variants, per_variant=False, total=False):
    return (0.01, variants, per_variant, total)


# ──────────────────────────────────────────
# matrices.py
# ──────────────────────────────────────────


class TestConstructNewTransitionMatrix:

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_matches_last_matrix_from_full_construction(self, n):
        sigma = np.full((n, n), 0.4)
        np.fill_diagonal(sigma, 1.0)

        _, _, transitions, _ = construct_matrices(np.full(n, 0.1), sigma)

        actual = construct_new_transition_matrix(sigma)
        npt.assert_allclose(actual, transitions[-1])

    def test_dtype_is_respected(self):
        actual = construct_new_transition_matrix(
            [[1.0, 0.5], [0.5, 1.0]],
            dtype=np.float32,
        )
        assert actual.dtype == np.float32

    def test_rows_with_new_variant_are_zero(self):
        sigma = np.array([[1.0, 0.5], [0.5, 1.0]])
        actual = construct_new_transition_matrix(sigma)

        # The new variant is represented by bit 1.
        npt.assert_array_equal(actual[2:, :], 0.0)


class TestNewFlowArgsWithMatrices:

    def test_matches_full_matrix_construction(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant

        result = new_flow_args_with_matrices(
            0.0,
            x,
            beta,
            gamma,
            sigma,
            *matrices,
            0.01,
            False,
            False,
            0.4,
            0.2,
            [0.5],
        )

        beta_new, gamma_new, sigma_new, *remaining = result
        new_matrices = remaining[:4]

        npt.assert_allclose(beta_new, [0.3, 0.4])
        npt.assert_allclose(gamma_new, [0.1, 0.2])
        npt.assert_allclose(sigma_new, [[1.0, 0.5], [0.5, 1.0]])

        expected = construct_matrices(gamma_new, sigma_new)
        for actual, reference in zip(new_matrices, expected):
            npt.assert_allclose(actual, reference)

        assert result[-3:] == (0.01, False, False)


# ──────────────────────────────────────────
# mutation_rate.py
# ──────────────────────────────────────────


class TestMutationProbabilityFunction:

    @pytest.mark.parametrize(
        "counters, per_variant, total",
        [
            ([], False, False),
            ([0.4, 0.5], True, False),
            ([0.9], False, True),
        ],
    )
    def test_counter_handling(
        self, two_variants, counters, per_variant, total
    ):
        x, *_ = two_variants
        extended = np.append(x, counters)

        rate = mutation_probability_function(
            0.0, extended, 2.0, 2, per_variant, total
        )

        assert rate == pytest.approx(2.0 * 0.15)

    def test_coinfection_contributes_to_both_variants(self):
        x = np.zeros(9)
        x[0] = 0.9
        x[8] = 0.1

        rate = mutation_probability_function(0.0, x, 1.0, 2, False, False)
        assert rate == pytest.approx(0.2)

    def test_zero_mutation_rate(self, one_variant):
        x, *_ = one_variant
        assert mutation_probability_function(0, x, 0, 1, False, False) == 0


# ──────────────────────────────────────────
# extinction.py
# ──────────────────────────────────────────


class TestExtinctionFunction:

    def test_single_variant_is_not_removed(self, one_variant):
        x, *_ = one_variant
        assert extinction_function(0, x, 0.2, 1, False, False) == 1.0

    @pytest.mark.parametrize(
        "counters, per_variant, total",
        [
            ([], False, False),
            ([0.4, 0.5], True, False),
            ([0.9], False, True),
        ],
    )
    def test_least_prevalent_variant(
        self, two_variants, counters, per_variant, total
    ):
        x, *_ = two_variants
        actual = extinction_function(
            0, np.append(x, counters), 0.01, 2, per_variant, total
        )
        assert actual == pytest.approx(0.04)


class TestRemoveVariant:

    @pytest.mark.parametrize("index", [0, 1])
    def test_removal_conserves_population_and_updates_matrices(
        self, two_variants, index
    ):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices)

        x_new, new_flow, new_jump = remove_variant(
            index, 0.0, x, *args, *jump_set_args(2)
        )

        assert len(x_new) == 3
        assert x_new.sum() == pytest.approx(x.sum())
        assert np.all(x_new >= 0)
        npt.assert_allclose(new_flow[0], np.delete(beta, index))
        npt.assert_allclose(new_flow[1], np.delete(gamma, index))
        assert new_jump == (0.01, 1, False, False)

        reference = construct_matrices(new_flow[1], new_flow[2])
        for actual, expected in zip(new_flow[3:7], reference):
            npt.assert_allclose(actual, expected)

    @pytest.mark.parametrize(
        "per_variant, total, counters, expected",
        [
            (True, False, [0.4, 0.5], [0.5]),
            (False, True, [0.9], [0.9]),
        ],
    )
    def test_counter_handling(
        self, two_variants, per_variant, total, counters, expected
    ):
        x, beta, gamma, sigma, matrices = two_variants
        extended = np.append(x, counters)
        args = flow_args(beta, gamma, sigma, matrices, per_variant, total)

        x_new, _, _ = remove_variant(
            0,
            0.0,
            extended,
            *args,
            *jump_set_args(2, per_variant, total),
        )

        npt.assert_allclose(x_new[-len(expected) :], expected)
        assert x_new[:3].sum() == pytest.approx(1.0)

    def test_invalid_index(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="index"):
            remove_variant(2, 0, x, *args, *jump_set_args(2))

    def test_cannot_remove_last_variant(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="At least two"):
            remove_variant(0, 0, x, *args, *jump_set_args(1))

    def test_mismatched_variant_count(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="variant count"):
            remove_variant(0, 0, x, *args, *jump_set_args(3))

    def test_both_counter_flags_rejected(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices, True, True)

        with pytest.raises(ValueError, match="Simultaneous"):
            remove_variant(0, 0, x, *args, *jump_set_args(2, True, True))


class TestExtinctionTransitions:

    def test_removes_least_prevalent(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices)

        _, new_flow, new_jump = extinction_transition_function(
            0, x, *args, *jump_set_args(2)
        )

        # Variant 2 has fewer infectious individuals.
        npt.assert_allclose(new_flow[0], [0.3])
        assert new_jump[1] == 1

    def test_removes_smallest_beta_over_gamma(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        args = flow_args(beta, gamma, sigma, matrices)

        _, new_flow, _ = extinction_transition_function_least_transmissible(
            0, x, *args, *jump_set_args(2)
        )

        # Ratios are 3 and 2, so variant 2 is removed.
        npt.assert_allclose(new_flow[0], [0.3])

    def test_nonpositive_gamma_rejected(self, two_variants):
        x, beta, _, sigma, _ = two_variants
        gamma = np.array([0.1, 0.0])
        matrices = construct_matrices(gamma, sigma)
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="gamma"):
            extinction_transition_function_least_transmissible(
                0, x, *args, *jump_set_args(2)
            )

    def test_removes_least_prevalent_with_variant_counters(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        extended = np.append(x, [0.4, 0.5])
        args = flow_args(beta, gamma, sigma, matrices, per_variant=True)

        x_new, new_flow, new_jump = extinction_transition_function(
            0, extended, *args, *jump_set_args(2, per_variant=True)
        )

        # Variant 2 is removed; its infection counter is discarded.
        npt.assert_allclose(new_flow[0], [0.3])
        assert x_new[-1] == pytest.approx(0.4)
        assert x_new[:-1].sum() == pytest.approx(1.0)
        assert new_jump == (0.01, 1, True, False)

    def test_removes_least_prevalent_with_total_counter(self, two_variants):
        x, beta, gamma, sigma, matrices = two_variants
        extended = np.append(x, 0.9)
        args = flow_args(beta, gamma, sigma, matrices, total=True)

        x_new, new_flow, new_jump = extinction_transition_function(
            0, extended, *args, *jump_set_args(2, total=True)
        )

        # Variant 2 is removed; the total infection counter is preserved.
        npt.assert_allclose(new_flow[0], [0.3])
        assert x_new[-1] == pytest.approx(0.9)
        assert x_new[:-1].sum() == pytest.approx(1.0)
        assert new_jump == (0.01, 1, False, True)


# ──────────────────────────────────────────
# mutation_transition.py
# ──────────────────────────────────────────


class TestNewVariantTransition:

    def test_introduction_conserves_population(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        x_new, new_flow, transition_args = (
            new_variant_transition_function_with_matrices(
                0, x, 0.4, 0.2, [0.5], 0.03, *args
            )
        )

        assert len(x_new) == 9
        assert x_new.sum() == pytest.approx(x.sum())
        assert np.all(x_new >= 0)
        assert infectious_per_variant(x_new)[1] == pytest.approx(0.03)
        npt.assert_allclose(new_flow[0], [0.3, 0.4])
        npt.assert_allclose(transition_args[2], [0.5, 0.5])

    def test_seed_is_limited_to_available_parent(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        x_new, _, _ = new_variant_transition_function_with_matrices(
            0, x, 0.4, 0.2, [0.5], 0.5, *args
        )

        assert infectious_per_variant(x_new)[1] == pytest.approx(0.1)

    @pytest.mark.parametrize(
        "per_variant, total", [(True, False), (False, True)]
    )
    def test_counters(self, one_variant, per_variant, total):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices, per_variant, total)

        x_new, _, _ = new_variant_transition_function_with_matrices(
            0, np.append(x, 0.4), 0.4, 0.2, [0.5], 0.03, *args
        )

        if per_variant:
            npt.assert_allclose(x_new[-2:], [0.4, 0.03])
        else:
            assert x_new[-1] == pytest.approx(0.4)

    def test_invalid_parent_rejected(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="mutant_variant"):
            new_variant_transition_function_with_matrices(
                0,
                x,
                0.4,
                0.2,
                [0.5],
                0.03,
                *args,
                mutant_variant=1,
            )

    def test_both_counter_flags_rejected(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices, True, True)

        with pytest.raises(ValueError, match="Simultaneous"):
            new_variant_transition_function_with_matrices(
                0, x, 0.4, 0.2, [0.5], 0.03, *args
            )


class TestFixedBetaMeanTransition:

    def call_transition(self, one_variant, seed, max_variants=2):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        return new_variant_transition_function_fixed_beta_mean(
            0,
            x,
            2.0,
            3.0,
            0.0,
            0.4,
            0.03,
            np.random.default_rng(seed),
            max_variants,
            *args,
        )

    def test_reproducible_with_same_seed(self, one_variant):
        first = self.call_transition(one_variant, 42)
        second = self.call_transition(one_variant, 42)

        npt.assert_allclose(first[0], second[0])
        npt.assert_allclose(first[1][2], second[1][2])

    def test_zero_beta_variance(self, one_variant):
        x_new, new_flow, rate_args, jump_args = self.call_transition(
            one_variant, 42
        )

        assert x_new.sum() == pytest.approx(1.0)
        assert new_flow[0][-1] == pytest.approx(0.4)
        assert rate_args[1] == 2
        assert jump_args[1] == 2

    def test_variant_limit(self, one_variant):
        x_new, new_flow, rate_args, jump_args = self.call_transition(
            one_variant, 42, max_variants=1
        )

        assert len(x_new) == 3
        assert x_new.sum() == pytest.approx(1.0)
        assert len(new_flow[0]) == 1
        assert rate_args[1] == 1
        assert jump_args[1] == 1

    def test_no_parent_infections_rejected(self, one_variant):
        _, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        with pytest.raises(ValueError, match="without infections"):
            new_variant_transition_function_fixed_beta_mean(
                0,
                [1.0, 0.0, 0.0],
                2.0,
                3.0,
                0.0,
                0.4,
                0.03,
                np.random.default_rng(42),
                2,
                *args,
            )

    def test_rng_none(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(beta, gamma, sigma, matrices)

        x_new, new_flow, rate_args, jump_args = (
            new_variant_transition_function_fixed_beta_mean(
                0, x, 2.0, 3.0, 0.0, 0.4, 0.03, None, 2, *args
            )
        )

        assert x_new.sum() == pytest.approx(1.0)
        assert new_flow[0][-1] == pytest.approx(0.4)
        assert rate_args[1] == 2
        assert jump_args[1] == 2

    def test_with_total_counter(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        extended = np.append(x, 0.4)
        args = flow_args(beta, gamma, sigma, matrices, total=True)

        x_new, _, _, jump_args = (
            new_variant_transition_function_fixed_beta_mean(
                0,
                extended,
                2.0,
                3.0,
                0.0,
                0.4,
                0.03,
                np.random.default_rng(42),
                2,
                *args,
            )
        )

        assert len(x_new) == 10
        assert x_new[-1] == pytest.approx(0.4)
        assert x_new[:-1].sum() == pytest.approx(1.0)
        assert jump_args[2:] == (False, True)

    def test_with_variant_counters(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        extended = np.append(x, 0.4)
        args = flow_args(beta, gamma, sigma, matrices, per_variant=True)

        x_new, _, _, jump_args = (
            new_variant_transition_function_fixed_beta_mean(
                0,
                extended,
                2.0,
                3.0,
                0.0,
                0.4,
                0.03,
                np.random.default_rng(42),
                2,
                *args,
            )
        )

        assert len(x_new) == 11
        npt.assert_allclose(x_new[-2:], [0.4, 0.03])
        assert x_new[:-2].sum() == pytest.approx(1.0)
        assert jump_args[2:] == (True, False)

    def test_both_counter_flags_rejected(self, one_variant):
        x, beta, gamma, sigma, matrices = one_variant
        args = flow_args(
            beta, gamma, sigma, matrices, per_variant=True, total=True
        )

        with pytest.raises(ValueError, match="Simultaneous"):
            new_variant_transition_function_fixed_beta_mean(
                0,
                x,
                2.0,
                3.0,
                0.0,
                0.4,
                0.03,
                np.random.default_rng(42),
                2,
                *args,
            )


# ──────────────────────────────────────────
# single_wave.py
# ──────────────────────────────────────────


class TestFinalRecovered:

    def test_known_residual(self):
        actual = final_recovered_equation(0.5, 2.0, 0.9)
        assert actual == pytest.approx(np.log(0.9 / 0.5) - 1.0)

    def test_root_satisfies_equation(self):
        root = final_recovered(2.0, 0.99)
        assert 0.0 <= root <= 0.99
        assert final_recovered_equation(root, 2.0, 0.99) == pytest.approx(
            0.0, abs=1e-10
        )

    def test_missing_bracket_raises(self):
        with pytest.raises(ValueError):
            final_recovered(0.0, 0.001)


# ──────────────────────────────────────────
# sir.py
# ──────────────────────────────────────────


class TestSirModel:

    def test_known_values(self):
        actual = sir_model(0, [0.8, 0.1, 0.1], beta=0.3, gamma=0.1)
        npt.assert_allclose(actual, [-0.024, 0.014, 0.01])

    def test_multiple_blocks_conserve_mass(self):
        x = [0.8, 0.1, 0.1, 0.6, 0.2, 0.2]
        dx = np.asarray(sir_model(0, x))
        npt.assert_allclose(dx.reshape(-1, 3).sum(axis=1), 0, atol=1e-14)

    def test_invalid_block_length(self):
        with pytest.raises(ValueError):
            sir_model(0, [0.5, 0.5])


class TestTotalInfectious:

    def test_independent_statuses(self):
        x = [0.8, 0.1, 0.1, 0.6, 0.2, 0.2]
        assert total_infectious(x) == pytest.approx(0.28)
        assert total_infectious_added(x) == pytest.approx(0.3)

    def test_sequence_of_states(self):
        states = [[0.8, 0.1, 0.1], [0.6, 0.2, 0.2]]
        npt.assert_allclose(total_infectious(states), [0.1, 0.2])
        npt.assert_allclose(total_infectious_added(states), [0.1, 0.2])

    def test_empty_input(self):
        assert total_infectious([]) == []
        assert total_infectious_added([]) == []

    def test_mutation_probability(self):
        x = [0.8, 0.1, 0.1, 0.6, 0.2, 0.2]
        assert mutation_probability_sir(0, x, 0.5) == pytest.approx(0.15)
