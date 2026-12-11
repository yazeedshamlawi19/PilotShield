"""Receivers to compare against.

`ls` and `mmse` follow the estimator of the base project
(github.com/just1nGH/MIMO-OFDM-Channel-Estimation, after Barhumi et al. 2003),
re-implemented here. The original hard-codes two channel taps when it builds the
training matrix (`2*(j-1)+(1:2)`); this version works for any length.
"""
import numpy as np


def dft(c):
    return np.exp(-2j * np.pi * np.outer(np.arange(c.n_fft), np.arange(c.est_taps)) / c.n_fft)


def training(c, tone, val):
    """Training matrix, one row per pilot, n_tx*est_taps columns."""
    F = dft(c)[tone.ravel()]
    v = val.reshape(-1, c.n_tx)
    return (v[:, :, None] * F[:, None, :]).reshape(len(F), -1)


def to_freq(c, h):
    """Stacked taps [n_tx*est_taps, rx] -> response [tone, rx, tx]."""
    return np.einsum("kl,tlr->krt", dft(c), h.reshape(c.n_tx, c.est_taps, -1))


def estimate(c, A, Yp, lam):
    G = A.conj().T @ A + lam * np.eye(A.shape[1])
    return np.linalg.solve(G, A.conj().T @ Yp)


def ls(c, A, Yp):
    return estimate(c, A, Yp, 0.0)


def mmse(c, A, Yp):
    return estimate(c, A, Yp, c.n0)


def excise(c, A, Yp, limit):
    """Drop pilots whose residual is too large, re-fit, repeat (Han et al. style)."""
    keep = np.ones(len(A), bool)
    for _ in range(10):
        h = mmse(c, A[keep], Yp[keep])
        e = (abs(Yp - A @ h) ** 2).sum(1) / c.n0
        med = np.median(e) / (c.n_rx - 1 / 3)           # robust scale
        new = e < limit * max(med, 1.0)
        if new.sum() < 2 * A.shape[1] or (new == keep).all():
            break
        keep = new
    return h


def equalize(Y, H, R=None, n0=None):
    """MMSE equaliser. Returns unbiased symbols and their SINR.

    Y [n, rx], H [n, rx, tx]; R [n, rx, rx] is the interference-plus-noise
    covariance, or pass n0 for white noise.
    """
    Hh = H.conj().swapaxes(1, 2)
    HR = Hh / n0 if R is None else Hh @ np.linalg.inv(R)
    W = np.linalg.solve(HR @ H + np.eye(H.shape[2]), HR)
    d = np.einsum("nij,nji->ni", W, H).real.clip(1e-9, 1 - 1e-9)
    return np.einsum("nij,nj->ni", W, Y) / d, d / (1 - d)


def llr(x, sinr):
    """QPSK soft bits, positive means 0."""
    return (2 * np.sqrt(2) * sinr[..., None] * np.stack([x.real, x.imag], -1)).ravel()
