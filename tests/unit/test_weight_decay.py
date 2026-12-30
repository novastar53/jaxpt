import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from jaxpt.models import Tiny_MoE_2_Config
from jaxpt.modules.moe import Experts
from jaxpt.utils import make_weight_decay_mask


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
    mask = make_weight_decay_mask(nnx.state(model, nnx.Param))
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


def make_experts():
    config = Tiny_MoE_2_Config(
        n_experts=2, n_embed=3, n_mlp_hidden=4, moe_bias=True, dtype=jnp.float32
    )
    experts = Experts(config, nnx.Rngs(0))
    # Zero-initialized parameters would hide accidental decay.
    for param in nnx.state(experts, nnx.Param).values():
        param.value = jnp.ones_like(param.value)
    return experts


def test_adamw_decays_expert_kernels_but_preserves_expert_biases():
    experts = make_experts()
    lr, decay = 0.1, 0.2
    optimizer = make_optimizer(experts, lr, decay)
    grads = jax.tree.map(jnp.zeros_like, nnx.state(experts, nnx.Param))
    optimizer.update(experts, grads)

    for kernel in (experts.w_c_fc, experts.w_gate, experts.w_c_proj):
        np.testing.assert_allclose(kernel.value, 1 - lr * decay, rtol=1e-6)
    for bias in (experts.b_c_fc, experts.b_gate, experts.b_c_proj):
        np.testing.assert_array_equal(bias.value, 1.0)


def test_expert_biases_still_learn_from_gradients():
    with jax.sharding.Mesh(jax.devices()[:1], ("devices",)):
        experts = make_experts()
        optimizer = make_optimizer(experts, learning_rate=0.01, weight_decay=0.1)
        inputs = jnp.ones((2, 1, 3))

        def loss_fn(model):
            return jnp.mean(model(inputs) ** 2)

        loss, grads = nnx.value_and_grad(loss_fn)(experts)
        optimizer.update(experts, grads)

        for bias in (experts.b_c_fc, experts.b_gate, experts.b_c_proj):
            np.testing.assert_allclose(bias.value, 0.99, rtol=1e-6)
        assert loss_fn(experts) < loss
