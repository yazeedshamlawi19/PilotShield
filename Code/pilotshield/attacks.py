"""Attacker waveforms. All have the same average power, set by the JSR.

These generate numbers for the simulated channel only; nothing here drives a radio.
"""
import numpy as np
from .channel import cn
from . import pilots

# what the live attacker (Eve) can do with public knowledge only
PUBLIC = ("pilot_jam", "pilot_spoof", "hopping", "barrage")
# stress cases that give the attacker more than it would normally have
STRONG = ("pilot_null", "key_leak")
ALL = PUBLIC + STRONG


def grid(c, kind, jsr_db, rng, secret_tone=None):
    """Attacker grid [symbol, tone, antenna], or None for pilot_null (see null_grid)."""
    na = c.n_ant
    J = np.zeros((c.n_sym, c.n_fft, na), complex)
    if kind == "none":
        return J
    tone, val = pilots.public(c)
    s = np.arange(c.n_sym)[:, None]
    if kind == "pilot_jam":
        J[s, tone] = cn(rng, tone.shape + (na,))
    elif kind == "pilot_spoof":
        J[s, tone] = val[..., np.arange(na) % c.n_tx]
    elif kind == "hopping":
        n = int(c.tone_fraction * c.n_fft)
        t = np.stack([rng.choice(c.n_fft, n, False) for _ in range(c.n_sym)])
        J[s, t] = cn(rng, t.shape + (na,))
    elif kind == "barrage":
        J[:] = cn(rng, J.shape)
    elif kind == "key_leak":
        J[s, secret_tone] = cn(rng, secret_tone.shape + (na,))
    else:
        raise ValueError(kind)
    total = c.n_tx * 10 ** (jsr_db / 10) * c.n_sym * c.n_fft
    return J * np.sqrt(total / (abs(J) ** 2).sum())


def null_grid(c, jsr_db):
    """Pilot nulling: the negative of the public pilots, sent through the victim's
    own channel. Needs full channel knowledge, so it is a worst case.
    Nothing is gained beyond exact cancellation, so the amplitude is capped at 1.
    """
    tone, val = pilots.public(c)
    J = np.zeros((c.n_sym, c.n_fft, c.n_tx), complex)
    amp = min(1.0, np.sqrt(10 ** (jsr_db / 10) * c.pilot_spacing))
    J[np.arange(c.n_sym)[:, None], tone] = -amp * val
    return J
