import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx


class TinyClassifier(nnx.Module):
    def __init__(self):
        rngs = nnx.Rngs(0)
        self.hidden = nnx.Linear(
            3, 4, bias_init=nnx.initializers.ones, rngs=rngs
        )
        self.output = nnx.Linear(4, 2, use_bias=False, rngs=rngs)
        self.state = nnx.Variable(jnp.ones((2, 2)))

    def __call__(self, x):
        return self.output(self.hidden(x))


def make_optimizer(model, learning_rate, weight_decay):
    # Match the Tiny MoE trainers' rank-based mask on trainable parameters.
    params = nnx.state(model, nnx.Param)
    mask = jax.tree.map(
        lambda p: p.value.ndim > 1,
        params,
        is_leaf=lambda node: isinstance(node, nnx.Param),
    )
    tx = optax.adamw(learning_rate, weight_decay=weight_decay, mask=mask)
    return nnx.Optimizer(model, tx, wrt=nnx.Param)


def test_zero_gradients_isolate_weight_decay_on_both_kernels():
    model = TinyClassifier()
    lr, decay = 0.1, 0.2
    optimizer = make_optimizer(model, lr, decay)
    hidden = model.hidden.kernel.value
    output = model.output.kernel.value
    bias = model.hidden.bias.value
    state = model.state.value

    grads = jax.tree.map(jnp.zeros_like, nnx.state(model, nnx.Param))
    optimizer.update(model, grads)

    factor = 1 - lr * decay
    np.testing.assert_allclose(
        model.hidden.kernel.value, factor * hidden, rtol=1e-6
    )
    np.testing.assert_allclose(
        model.output.kernel.value, factor * output, rtol=1e-6
    )
    np.testing.assert_array_equal(model.hidden.bias.value, bias)
    np.testing.assert_array_equal(model.state.value, state)


def test_bias_still_learns_when_excluded_from_weight_decay():
    model = TinyClassifier()
    optimizer = make_optimizer(model, learning_rate=0.01, weight_decay=0.1)
    inputs = jnp.array([[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]])
    labels = jnp.array([0, 1])

    def loss_fn(m):
        return optax.softmax_cross_entropy_with_integer_labels(
            m(inputs), labels
        ).mean()

    bias = model.hidden.bias.value
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)

    assert jnp.isfinite(loss)
    assert jnp.any(model.hidden.bias.value != bias)
    assert loss_fn(model) < loss
