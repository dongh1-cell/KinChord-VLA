import jax
import jax.numpy as jnp
import numpy as np
import pytest

from route_a.fusion86 import flags, fused, gated
from route_a.motion85 import init_projection, prefix


class JointStub:
    def tokens(self, history, masked):
        return jnp.ones((2,6,8)), jnp.broadcast_to(history & ~masked, (2,6))


def test_independent_slot_masks():
    p = init_projection(1,8)
    x = jnp.array([[0.,0.,0.,0.],[1.,0.,1.,1.]])
    h = jnp.array([[True],[False]])
    tokens, mask, layout = fused(JointStub(),p,h,x,True)
    original, valid, _ = prefix(p,x)
    assert layout == "reserved" and tokens.shape == (2,7,8)
    np.testing.assert_array_equal(tokens[:,0],original[:,0])
    np.testing.assert_array_equal(mask,[[False]+[True]*6,[True]+[False]*6])
    np.testing.assert_array_equal(fused(JointStub(),p,h,x,False)[1],valid)


def test_matching_gradient_gates():
    def loss(x, arm):
        joint, att = flags(arm)
        return gated(x[0],joint)+gated(x[1],att)+x[2]
    for arm, expected in [("F1",[1,1,1]), ("P1",[1,0,1]), ("M1",[0,1,1])]:
        np.testing.assert_array_equal(jax.grad(loss)(jnp.ones(3),arm),expected)
    assert flags("F1-off") == flags("M1")
    assert flags("F1-zero") == flags("F1")
    with pytest.raises(ValueError):
        flags("unknown")
