"""Tests for eigsep_cal.vna_corrections, on synthetic curves."""

import numpy as np
import pytest

from eigsep_cal import vna_corrections as vc

#: The R60's 1-250 MHz, 1000-point grid, and its 1-125 MHz half.
FREQS = np.linspace(1.0, 250.0, 1000)
STEP_FREQS = FREQS[FREQS <= 125.3]
H = (STEP_FREQS > vc.STEP_EDGE_MHZ).astype(float)


def _noise(rng, n, sigma):
    return sigma * (rng.normal(size=n) + 1j * rng.normal(size=n))


def _beta(f):
    return -6e-5 + 1.5e-5j + (7e-5 + 7e-5j) * (f - 147.5) / 100


def _cable(rng, sigma=1e-6):
    """A long cable: a 41 ns round trip, a second bounce, noise."""
    y = 0.02 + 0.8 * np.exp(-2j * np.pi * FREQS * 0.041)
    y = y + 0.02 * np.exp(-2j * np.pi * FREQS * 0.082)
    return y + _noise(rng, FREQS.size, sigma)


def _smooth(rng, sigma=1e-5):
    """A causal curve (0.1 us) plus white noise."""
    y = 0.3 * np.exp(-2j * np.pi * STEP_FREQS * 0.1)
    return y + _noise(rng, STEP_FREQS.size, sigma)


def test_conjugate_round_trip():
    rng = np.random.default_rng(0)
    y = _noise(rng, 50, 0.5)
    beta = _noise(rng, 50, 1e-3)
    z = vc.apply_conjugate(y, beta)

    assert np.max(np.abs(z - y)) > 1e-4
    np.testing.assert_allclose(vc.remove_conjugate(z, beta), y, atol=1e-15)


def test_estimate_beta_recovers_an_injected_beta():
    rng = np.random.default_rng(1)
    beta = _beta(FREQS)
    z = [vc.apply_conjugate(_cable(rng), beta) for _ in range(4)]
    got = vc.estimate_beta(z, FREQS)
    band = (FREQS >= 50) & (FREQS <= 245)

    err = np.abs(got - beta)[band] / np.abs(beta[band])
    assert err.max() < 0.02
    assert got.shape == FREQS.shape


def test_fit_step_recovers_an_injected_step():
    rng = np.random.default_rng(2)
    a = 3e-3 - 1e-3j
    step, err = vc.fit_step(STEP_FREQS, _smooth(rng) + a * H, 0.4, 100)

    assert 0 < err < 1e-4
    assert abs(step - a) < 5 * err


def test_fit_step_finds_none_in_a_flat_curve():
    rng = np.random.default_rng(3)
    step, err = vc.fit_step(STEP_FREQS, _smooth(rng), 0.4, 100)
    assert abs(step) < 5 * err


def test_fit_step_uses_only_the_band():
    rng = np.random.default_rng(4)
    y = np.concatenate([_smooth(rng), np.full(FREQS.size - H.size, 9.0)])
    full = vc.fit_step(STEP_FREQS, y[: H.size], 0.4, 100)
    assert vc.fit_step(FREQS, y, 0.4, 100, band_mhz=(0, 125.3)) == full


@pytest.mark.parametrize("side, kept", [("low", H == 0), ("high", H == 1)])
def test_remove_step_keeps_one_side(side, kept):
    rng = np.random.default_rng(5)
    y = _smooth(rng)
    a = 2e-3j
    out = vc.remove_step(STEP_FREQS, y + a * H, a, side=side)

    np.testing.assert_array_equal(out[kept], (y + a * H)[kept])
    np.testing.assert_allclose(np.diff(out - y), 0, atol=1e-15)
