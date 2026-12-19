"""The identities derived in the primer, checked numerically."""

import math

import numpy as np
import pytest
from scipy.integrate import quad


@pytest.mark.parametrize("L", [1, 2, 5, 9, 20])
def test_beta_identity(L):
    """Prop. 'Masked diffusion = AO-ARM': C(L,k) * B(k, L-k+1) = 1/k."""
    for k in range(1, L + 1):
        beta, _ = quad(lambda t: t ** (k - 1) * (1 - t) ** (L - k), 0, 1)
        assert math.comb(L, k) * beta == pytest.approx(1 / k, rel=1e-10)


def absorbing_Q(beta, K):
    """Absorbing kernel (1-beta) I + beta 1 e_m^T, with the mask as the last state."""
    e_m = np.zeros(K)
    e_m[-1] = 1.0
    return (1 - beta) * np.eye(K) + beta * np.outer(np.ones(K), e_m)


def test_absorbing_closed_form():
    """Prop. 'Absorbing kernel in closed form': Qbar_t = abar_t I + (1 - abar_t) 1 e_m^T."""
    K, T = 6, 10
    rng = np.random.default_rng(0)
    betas = rng.uniform(0.05, 0.4, T)
    Qbar = np.eye(K)
    for t in range(T):
        Qbar = Qbar @ absorbing_Q(betas[t], K)
        abar = np.prod(1 - betas[: t + 1])
        np.testing.assert_allclose(Qbar, absorbing_Q(1 - abar, K), atol=1e-12)


def test_posterior_by_hand():
    """The worked example of Section 7: T = 10, beta_t = 1/(T-t+1), x_5 = mask -> (0.2, 0.8)."""
    K, T = 6, 10
    Qs = [absorbing_Q(1 / (T - t + 1), K) for t in range(1, T + 1)]
    x0 = np.eye(K)[0]
    xt = np.eye(K)[-1]  # masked
    Qbar4 = np.linalg.multi_dot(Qs[:4])
    Qbar5 = Qbar4 @ Qs[4]
    post = (xt @ Qs[4].T) * (x0 @ Qbar4) / (x0 @ Qbar5 @ xt)
    np.testing.assert_allclose(post, [0.2, 0, 0, 0, 0, 0.8], atol=1e-12)


def test_weight_cancels_number_of_masks():
    """E[(1/t) * #masked] = L for every t."""
    rng = np.random.default_rng(0)
    L = 64
    for t in (0.05, 0.3, 0.9):
        masked = rng.random((200_000, L)) < t
        assert (masked.sum(1) / t).mean() == pytest.approx(L, rel=5e-3)


def test_cosine_weight_limit():
    """w_cos(t) = (pi/2) sin(pi t/2) / (1 - cos(pi t/2)) behaves like 2/t near 0."""
    for t in (1e-2, 1e-3, 1e-4):
        w = (math.pi / 2) * math.sin(math.pi * t / 2) / (1 - math.cos(math.pi * t / 2))
        assert w * t == pytest.approx(2, rel=1e-3)
