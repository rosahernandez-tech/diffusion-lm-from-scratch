"""Smoke tests for the tiny masked diffusion and autoregressive models of E3/E4."""

import torch

import e3_tiny_mdm_vs_ar as e3


def test_encoding_and_validity():
    s = e3.fmt(7, 45)
    assert s == "07+45=052"
    assert e3.decode(e3.encode(s)) == s
    assert e3.is_valid(s)
    assert not e3.is_valid("07+45=053")


def test_parameter_count_matches_primer():
    """Table 'Exact parameter count': 12 d^2 + 13 d per block, 798 094 in total."""
    assert e3.n_params(e3.TinyTransformer()) == 798_094


def test_forward_shapes_and_losses():
    torch.manual_seed(0)
    x0 = torch.tensor([e3.encode(e3.fmt(a, b)) for a, b in [(1, 2), (34, 56), (99, 99)]])
    for causal, loss_fn in [(False, e3.loss_mdm), (True, e3.loss_ar)]:
        model = e3.TinyTransformer(d=32, layers=1, heads=2, causal=causal)
        assert model(x0).shape == (3, e3.L, e3.VOCAB)
        loss = loss_fn(model, x0)
        assert torch.isfinite(loss)
        loss.backward()


def test_sampler_fills_every_mask():
    torch.manual_seed(0)
    model = e3.TinyTransformer(d=32, layers=1, heads=2).to(e3.DEVICE).eval()
    x = torch.full((4, e3.L), e3.MASK)
    out = e3.mdm_sample(model, x, steps=3)
    assert (out != e3.MASK).all()
    assert (out != e3.BOS).all()
