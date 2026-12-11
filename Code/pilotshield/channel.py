"""Radio channel: Rayleigh multipath applied to the time-domain waveform."""
import numpy as np


def cn(rng, shape):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)


def taps(c, rng, n_ant, doppler=0.0):
    """Path gains [symbol, rx, tx, tap], exponential power profile of unit energy.

    doppler = maximum Doppler shift times the OFDM symbol duration; 0 is static.
    """
    pdp = np.exp(-np.arange(c.channel_taps) / 3.0)
    pdp /= pdp.sum()
    shape = (c.n_rx, n_ant, c.channel_taps)
    if doppler == 0:
        h = np.broadcast_to(cn(rng, shape), (c.n_sym,) + shape)
    else:       # sum of sinusoids (Jakes spectrum)
        n = 32
        f = doppler * np.cos(rng.uniform(0, 2 * np.pi, shape + (n,)))
        a = np.exp(1j * rng.uniform(0, 2 * np.pi, shape + (n,)))
        t = np.arange(c.n_sym)
        h = np.stack([(a * np.exp(2j * np.pi * f * m)).sum(-1) for m in t]) / np.sqrt(n)
    return h * np.sqrt(pdp)


def apply(c, h, x):
    """Convolve x [tx, n] with the (possibly time-varying) taps."""
    n = x.shape[1]
    sym = np.arange(n) // (c.n_fft + c.n_cp)
    y = np.zeros((c.n_rx, n), complex)
    for l in range(h.shape[-1]):
        d = np.pad(x, ((0, 0), (l, 0)))[:, :n]
        y += np.einsum("nrt,tn->rn", h[sym, :, :, l], d)
    return y


def noise(c, rng, n, n0=None):
    return np.sqrt(c.n0 if n0 is None else n0) * cn(rng, (c.n_rx, n))


def freq(c, h):
    """Taps -> true response [symbol, tone, rx, tx]."""
    return np.moveaxis(np.fft.fft(h, c.n_fft, axis=-1), -1, 1)
