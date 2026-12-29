import jax
import jax.numpy as jnp
import numpy as np
import pytest


@pytest.mark.parametrize(
    "k, expected_sum, expected_grad",
    [
        (1, 5, [0, 1, 0, 0, 0]),
        (2, 9, [0, 1, 0, 1, 0]),
        (3, 12, [1, 1, 0, 1, 0]),
        (4, 14, [1, 1, 0, 1, 1]),
        (5, 15, [1, 1, 1, 1, 1]),
    ],
)
def test_top_k_sum_only_differentiates_selected_values(
    k, expected_sum, expected_grad
):
    scores = jnp.array([3.0, 5.0, 1.0, 4.0, 2.0])

    def top_k_sum(x):
        values, _ = jax.lax.top_k(x, k)
        return values.sum()

    value, grad = jax.value_and_grad(top_k_sum)(scores)
    assert value == expected_sum
    np.testing.assert_array_equal(grad, expected_grad)


def test_jitted_top_k_routes_gradients_by_rank_per_row():
    scores = jnp.array([[2.0, 5.0, 3.0], [4.0, 1.0, 6.0]])

    def weighted_sum(x):
        values, _ = jax.lax.top_k(x, 2)
        return (values * jnp.array([1.0, 0.5])).sum()

    value, grad = jax.jit(jax.value_and_grad(weighted_sum))(scores)
    assert value == 14.5
    np.testing.assert_array_equal(grad, [[0, 1, 0.5], [0.5, 0, 1]])


def test_top_k_sum_has_zero_hessian_away_from_ties():
    scores = jnp.array([3.0, 1.0, 4.0, 2.0])
    hessian = jax.hessian(lambda x: jax.lax.top_k(x, 2)[0].sum())(scores)
    np.testing.assert_array_equal(hessian, np.zeros((4, 4)))


def test_straight_through_sum_preserves_top_k_value_but_changes_gradient():
    scores = jnp.array([3.0, 1.0, 4.0, 2.0])

    def straight_through_sum(x):
        # Use the top-k sum in the forward pass and the full sum for gradients.
        selected = jax.lax.top_k(x, 2)[0].sum()
        return x.sum() + jax.lax.stop_gradient(selected - x.sum())

    value, grad = jax.value_and_grad(straight_through_sum)(scores)
    assert value == 7
    np.testing.assert_array_equal(grad, [1, 1, 1, 1])
