import pytest
import torch
import murenn


@pytest.mark.parametrize("J", [8, 10])
def test_waspaa2023_shapes(J):
    T = 2 ** 12
    x = torch.randn(2, 1, T)
    yl, yh = murenn.DTCWTForward(J=J, alternate_gh=True, include_scale=False)(x)
    assert len(yh) == J
    assert not yh[0].is_complex()
    assert yh[0].shape == (2, 1, T)
    # Level 2 is not decimated; each further level halves (plus filter growth).
    expected = [T, T + 2]
    for j in range(2, J):
        expected.append(expected[-1] // 2 + 2)
    assert [y.shape[-1] for y in yh] == expected
    assert all(y.is_complex() for y in yh[1:])
    assert yl.is_complex()


def test_waspaa2023_grad():
    x = torch.randn(1, 1, 2 ** 10, requires_grad=True)
    _, yh = murenn.DTCWTForward(J=4)(x)
    loss = sum((y.abs() ** 2).sum() for y in yh)
    loss.backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("Q", [[13, 12, 12, 12, 12, 12, 12, 10], [4] + [3] * 9])
def test_waspaa2023_murenn_shapes(Q):
    from murenn.dtcwt.waspaa2023 import MuReNN
    model = MuReNN(Q=Q, stride=256)
    y = model(torch.randn(2, 2 ** 12))
    assert y.shape == (2, sum(Q), 17)
    assert sorted(n for n, _ in model.named_parameters()) == sorted(
        f"psis.{j}.weight" for j in range(len(Q)))
