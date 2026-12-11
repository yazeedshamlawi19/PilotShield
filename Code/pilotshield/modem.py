"""Resource grid and OFDM waveform. Grids are indexed [symbol, tone, antenna]."""
import numpy as np


def data_mask(c, tone):
    m = np.ones((c.n_sym, c.n_fft), bool)
    m[np.arange(c.n_sym)[:, None], tone] = False
    return m


def build_grid(c, bits, tone, values):
    X = np.empty((c.n_sym, c.n_fft, c.n_tx), complex)
    b = 1.0 - 2.0 * bits.reshape(-1, c.n_tx, 2)
    X[data_mask(c, tone)] = (b[..., 0] + 1j * b[..., 1]) / np.sqrt(2)
    X[np.arange(c.n_sym)[:, None], tone] = values
    return X


def modulate(c, X):
    """Grid -> time samples [antenna, n] with cyclic prefix."""
    t = np.fft.ifft(X, axis=1) * np.sqrt(c.n_fft)
    t = np.concatenate([t[:, -c.n_cp:], t], 1)
    return t.reshape(-1, X.shape[2]).T


def demodulate(c, y):
    t = y.T.reshape(c.n_sym, c.n_fft + c.n_cp, -1)[:, c.n_cp:]
    return np.fft.fft(t, axis=1) / np.sqrt(c.n_fft)
