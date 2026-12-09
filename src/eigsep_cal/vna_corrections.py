"""Two errors of the Copper Mountain R60 VNA that its internal OSL
calibration cannot remove, and functions to correct them. Nothing here
is applied by default: pass a correction to
:meth:`eigsep_cal.s11.S11.calibrate` through its ``correct`` hook.

**The conjugate (IQ-image) term.** The R60 reads
``z = y + beta(nu) conj(y)``. :func:`remove_conjugate` is the exact
inverse; :func:`estimate_beta` measures ``beta`` from a long open or
shorted cable, whose round trip at ``+tau0`` has its image at ``-tau0``.

**The 46.875 MHz step.** Readings jump by a complex constant ``a``
across 46.875 MHz. :func:`fit_step` fits one curve with a causal DPSS
basis on the delays ``[-0.2 us, reach]`` plus a column ``H(nu > edge)``,
weighted by the curve's own per-frequency noise floor (its delay power
at -2.0 to -0.4 us, where a passive one-port has only noise),
re-measured with the step removed until ``a`` settles. ``a``'s error is
the larger of the formal one and an empirical null (steps fitted at
fake edges every 2.5 MHz). :func:`remove_step` subtracts ``a (H - c)``,
keeping one side unchanged (the low side by default, a convention).

Frequencies in MHz, delays in us; a reflection ``exp(-2 pi i nu tau)``
sits at ``+tau``.
"""

from functools import lru_cache

import numpy as np
from scipy.signal import windows

STEP_EDGE_MHZ = 46.875
#: The side kept unchanged -> ``c`` in ``y - a (H - c)``.
SIDES = {"low": 0.0, "high": 1.0}
CAUSAL_DELTA_US = 0.2
FLOOR_BAND_US = (-2.0, -0.4)
FLOOR_WIDTH, FLOOR_STEP = 124, 31  # sub-bands of the floor [points]
NULL_SPACING_MHZ, NULL_EXCLUSION_MHZ = 2.5, 5.0
MAX_ITER, RTOL = 5, 0.01


def apply_conjugate(y, beta):
    """The forward model: the reading ``z = y + beta conj(y)``."""
    y = np.asarray(y, complex)
    return y + beta * np.conj(y)


def remove_conjugate(z, beta):
    """The exact inverse of :func:`apply_conjugate`."""
    z = np.asarray(z, complex)
    beta = np.asarray(beta, complex)
    return (z - beta * np.conj(z)) / (1.0 - np.abs(beta) ** 2)


def estimate_beta(readings, freq_mhz, band_mhz=(50.0, 245.0)):
    """``beta(nu)``, a line in frequency, from long-cable raw readings.

    Each reading (``(..., nf)``, all sharing ``beta``) is transformed
    to delay over ``band_mhz`` (Blackman-Harris). ``tau0`` is the
    strongest positive delay, the cable's round trip; the coefficients
    at ``|tau + tau0| <= tau0 / 2`` are fitted by least squares with
    those of ``(b0 + b1 nu) conj(z)``. Keep the band clear of the
    step. Returns ``beta`` on ``freq_mhz``.
    """
    f = np.asarray(freq_mhz, float)
    m = (f >= band_mhz[0]) & (f <= band_mhz[1])
    z = np.asarray(readings, complex).reshape(-1, f.size)[:, m]
    x = (f - f[m].mean()) / np.ptp(f[m])
    w = windows.blackmanharris(m.sum())
    tau = np.fft.fftfreq(4 * m.sum(), f[1] - f[0])

    def dly(y):
        return np.fft.ifft(w * y, tau.size)

    cz = dly(z)
    t0 = tau[np.argmax(np.where(tau > 0, np.abs(cz).sum(0), 0))]
    sel = np.abs(tau + t0) <= t0 / 2
    cols = [dly(np.conj(z) * x[m] ** j)[:, sel].ravel() for j in (0, 1)]
    coef = np.linalg.lstsq(np.stack(cols, -1), cz[:, sel].ravel())[0]
    return coef[0] + coef[1] * x


def remove_step(freq_mhz, y, step, edge_mhz=STEP_EDGE_MHZ, side="low"):
    """``y - step (H - c)``; points where ``H = c`` are left as read."""
    h = _column(freq_mhz, edge_mhz) - SIDES[side]
    return np.asarray(y, complex) - complex(step) * h


def fit_step(
    freq_mhz, y, reach_us, nterms, edge_mhz=STEP_EDGE_MHZ, band_mhz=None
):
    """The step ``a`` of one curve and its error.

    ``reach_us`` and ``nterms`` set the causal window; pin them per
    class of reading for one frequency grid. Only frequencies in
    ``band_mhz`` (inclusive; all by default) enter the fit; the grid
    must be uniform. Returns ``(a, err)``.
    """
    f = np.asarray(freq_mhz, float)
    y = np.asarray(y, complex)
    if band_mhz is not None:
        m = (f >= band_mhz[0]) & (f <= band_mhz[1])
        f, y = f[m], y[m]
    basis = _design(f.size, f[0], f[1] - f[0], float(reach_us), int(nterms))
    edges = _null_edges(f, edge_mhz)
    h = _column(f, edge_mhz)
    a, err = _fit_once(f, y, _floor(f, y), basis, edge_mhz, edges)
    for _ in range(MAX_ITER - 1):
        s2n = _floor(f, y - a * h)
        new, err = _fit_once(f, y, s2n, basis, edge_mhz, edges)
        done = abs(new - a) <= RTOL * max(abs(new), err)
        a = new
        if done:
            break
    return a, err


def _column(freq_mhz, edge_mhz):
    return (np.asarray(freq_mhz, float) > edge_mhz).astype(float)


def _floor(f, y):
    """Per-frequency noise floor: the mean delay power in FLOOR_BAND_US
    of sliding sub-bands, interpolated between their centres."""
    starts = range(0, f.size - FLOOR_WIDTH + 1, FLOOR_STEP)
    cen, val = [], []
    for s in starts:
        fs, ys = f[s : s + FLOOR_WIDTH], y[s : s + FLOOR_WIDTH]
        n = fs.size
        w = windows.blackmanharris(n)
        ys = ys - ys.mean(axis=-1, keepdims=True)
        c = np.fft.fftshift(np.fft.ifft(w * ys, axis=-1) * n, axes=-1)
        tau = np.fft.fftshift(np.fft.fftfreq(n, d=fs[1] - fs[0]))
        p = np.abs(c) ** 2 / np.sum(w**2)
        lo, hi = FLOOR_BAND_US
        cen.append(fs.mean())
        val.append(float(p[(tau >= lo - 1e-12) & (tau <= hi + 1e-12)].mean()))
    return np.interp(f, cen, val)


def _null_edges(f, edge_mhz):
    lo, hi = f[0] + NULL_EXCLUSION_MHZ, f[-1] - NULL_EXCLUSION_MHZ
    k = np.arange(
        np.ceil((lo - edge_mhz) / NULL_SPACING_MHZ),
        np.floor((hi - edge_mhz) / NULL_SPACING_MHZ) + 1,
    )
    e = edge_mhz + k * NULL_SPACING_MHZ
    return e[np.abs(e - edge_mhz) >= NULL_EXCLUSION_MHZ]


@lru_cache(maxsize=64)
def _design(n, f0, df, reach_us, nterms):
    """DPSS columns spanning delays [-CAUSAL_DELTA_US, reach_us]."""
    fhw = (reach_us + CAUSAL_DELTA_US) / 2
    tc = (reach_us - CAUSAL_DELTA_US) / 2
    v = windows.dpss(n, n * df * fhw, Kmax=nterms)
    nu = f0 + df * np.arange(n)
    return v.T * np.exp(-2j * np.pi * (nu - nu.mean()) * tc)[:, None]


def _fit_once(f, y, s2n, basis, edge_mhz, edges):
    sig = np.sqrt(s2n)
    q, _ = np.linalg.qr(basis / sig[:, None])

    def out(v):
        return v - q @ (q.conj().T @ v)

    yt = out(y / sig)
    ht = out((_column(f, edge_mhz) / sig).astype(complex))
    hh = float(np.real(np.vdot(ht, ht)))
    a = complex(np.vdot(ht, yt) / hh)
    chi2nu = np.sum(np.abs(yt - a * ht) ** 2) / (f.size - basis.shape[1] - 1)
    zs = []
    for e in edges:
        m = np.column_stack([ht, out((_column(f, e) / sig).astype(complex))])
        g = m.conj().T @ m
        coef = np.linalg.solve(g, m.conj().T @ yt)
        zs.append(abs(coef[1]) / np.sqrt(np.linalg.inv(g)[1, 1].real))
    null = float(np.sqrt(np.mean(np.square(zs)))) if zs else 0.0
    return a, max(float(np.sqrt(max(1.0, chi2nu) / hh)), null / np.sqrt(hh))
