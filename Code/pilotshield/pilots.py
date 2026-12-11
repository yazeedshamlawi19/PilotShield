"""Pilot patterns: the public comb used by the base project, and the keyed one."""
import hashlib
import hmac
import numpy as np

QPSK = np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j]) / np.sqrt(2)


def _stream(key: bytes, label: bytes, n: int) -> np.ndarray:
    """n pseudo-random bytes: HMAC-SHA256 in counter mode."""
    out = b"".join(
        hmac.new(key, label + i.to_bytes(4, "big"), hashlib.sha256).digest()
        for i in range(-(-n // 32)))
    return np.frombuffer(out[:n], np.uint8)


def _values(raw, c):
    return QPSK[raw & 3].reshape(c.n_sym, c.n_blk, c.n_tx)


def public(c):
    """Fixed comb with published values: what a standard receiver relies on."""
    tone = np.tile(np.arange(c.n_blk) * c.pilot_spacing, (c.n_sym, 1))
    raw = _stream(b"public-standard", b"pilots", c.n_sym * c.n_blk * c.n_tx)
    return tone, _values(raw, c)


def keyed(c, key: bytes, frame: int):
    """Secret position inside every block and secret values, fresh for each frame.

    One pilot per block keeps the pilots spread over the band, so the estimate
    stays well conditioned whatever the key is.
    """
    if len(key) < 16:
        raise ValueError("use a key of at least 128 bits")
    n = c.n_sym * c.n_blk
    raw = _stream(key, b"PilotShield-v1|" + int(frame).to_bytes(8, "big") + b"|", n * (1 + c.n_tx))
    offset = (raw[:n] & (c.pilot_spacing - 1)).astype(int).reshape(c.n_sym, c.n_blk)
    return offset + np.arange(c.n_blk) * c.pilot_spacing, _values(raw[n:], c)
