from pathlib import Path
from types import SimpleNamespace
import yaml

DEFAULT = Path(__file__).resolve().parent.parent / "config.yaml"


def load(path=DEFAULT, **over):
    """Read config.yaml into one flat namespace; keyword arguments override it."""
    flat = {}
    for section in yaml.safe_load(Path(path).read_text()).values():
        flat.update(section)
    unknown = set(over) - set(flat)
    if unknown:
        raise KeyError(f"unknown parameters: {sorted(unknown)}")
    flat.update(over)
    c = SimpleNamespace(**flat)
    if c.n_fft % c.pilot_spacing or c.pilot_spacing & (c.pilot_spacing - 1) or c.pilot_spacing > 256:
        raise ValueError("pilot_spacing must be a power of two that divides n_fft")
    if c.n_rx <= c.n_tx:
        raise ValueError("the null-space probe needs more receive than transmit antennas")
    c.n0 = c.n_tx * 10 ** (-c.snr_db / 10)      # noise per receive antenna and tone
    c.n_blk = c.n_fft // c.pilot_spacing        # pilots per OFDM symbol
    return c
