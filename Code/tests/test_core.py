import numpy as np
import pytest
from pilotshield import attacks, baseline as bl, channel as ch, coding, config, modem, pilots
from pilotshield.link import KEY, Link
from pilotshield.receiver import Receiver


@pytest.fixture(scope="module")
def c():
    return config.load()


def rng(s=0):
    return np.random.default_rng(s)


def run(c, kind, jsr, n, seed=1, **kw):
    L, r = Link(c), rng(seed)
    return [L.frame(kind, jsr, r, i, **kw) for i in range(n)]


# ---- pilots -----------------------------------------------------------------
def test_keyed_pilots_are_repeatable_and_fresh(c):
    a, b = pilots.keyed(c, KEY, 5), pilots.keyed(c, KEY, 5)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()
    for other in (pilots.keyed(c, KEY, 6), pilots.keyed(c, b"x" * 16, 5)):
        assert (a[0] == other[0]).mean() < 0.25         # 1/8 expected by chance
        assert (a[1] == other[1]).mean() < 0.35         # 1/4 expected by chance


def test_keyed_pilots_one_per_block_and_uniform(c):
    t = np.stack([pilots.keyed(c, KEY, i)[0] for i in range(100)])
    assert (t // c.pilot_spacing == np.arange(c.n_blk)).all()
    share = np.bincount((t % c.pilot_spacing).ravel()) / t.size
    assert abs(share - 1 / c.pilot_spacing).max() < 0.01


def test_short_key_rejected(c):
    with pytest.raises(ValueError):
        pilots.keyed(c, b"short", 0)


# ---- modem, code, channel -----------------------------------------------------
def test_ofdm_turns_multipath_into_one_gain_per_tone(c):
    X = ch.cn(rng(), (c.n_sym, c.n_fft, c.n_tx))
    h = ch.taps(c, rng(1), c.n_tx)
    Y = modem.demodulate(c, ch.apply(c, h, modem.modulate(c, X)))
    assert np.allclose(Y, np.einsum("mkrt,mkt->mkr", ch.freq(c, h), X))


def test_viterbi_corrects_scattered_errors():
    b = rng(2).integers(0, 2, (4, 300)).astype(np.uint8)
    L = 1.0 - 2.0 * coding.encode(b)
    L[:, ::25] *= -1
    assert (coding.viterbi(L) == b).all()


def test_code_matches_80211_impulse_response():
    out = coding.encode(np.array([[1]], np.uint8)).reshape(-1, 2)
    assert "".join(map(str, out[:, 0])) == "1011011" and "".join(map(str, out[:, 1])) == "1111001"


def test_packets_round_trip_and_crc_catches_damage(c):
    words, size, _ = coding.plan(c)
    r = rng(3)
    P = [r.bytes(size) for _ in range(words)]
    L = 1.0 - 2.0 * coding.pack(P, c)
    good = coding.unpack([L], c)[0]
    assert all(ok and p == q for (ok, p), q in zip(good, P))
    bad = coding.unpack([r.normal(size=L.size)], c)[0]
    assert not any(ok for ok, _ in bad)


def test_attack_power_equals_jsr(c):
    for kind in ("pilot_jam", "pilot_spoof", "hopping", "barrage"):
        J = attacks.grid(c, kind, -3, rng())
        assert np.isclose((abs(J) ** 2).sum() / (c.n_sym * c.n_fft), c.n_tx * 10 ** -0.3)


# ---- base project ---------------------------------------------------------------
def test_base_estimators_exact_without_noise(c):
    h = ch.taps(c, rng(4), c.n_tx)
    tone, val = pilots.public(c)
    X = np.zeros((c.n_sym, c.n_fft, c.n_tx), complex)
    X[np.arange(c.n_sym)[:, None], tone] = val
    Y = modem.demodulate(c, ch.apply(c, h, modem.modulate(c, X)))
    Yp = Y[np.arange(c.n_sym)[:, None], tone].reshape(-1, c.n_rx)
    H = bl.to_freq(c, bl.ls(c, bl.training(c, tone, val), Yp))      # 8 taps, not just 2
    assert np.allclose(H, ch.freq(c, h)[0])


# ---- detector: must NOT fire -------------------------------------------------------
@pytest.mark.parametrize("margin,error_db,expected", [(0, 0, 0.01), (1, 1, 0.01), (1, 0.5, 0), (1, 0, 0)])
def test_false_alarm_rate_matches_design(margin, error_db, expected):
    """The Gamma threshold is exact: pfa_frame at the edge of the margin, none inside it."""
    c = config.load(noise_margin_db=margin)
    R, r, n, hits = Receiver(c), rng(5), 2000, 0
    n0 = c.n0 * 10 ** (error_db / 10)
    tone, val = pilots.keyed(c, KEY, 0)
    A = bl.training(c, tone, val)
    h = ch.cn(r, (A.shape[1], c.n_rx)) / 4
    for _ in range(n):
        hits += R.statistic(A, A @ h + np.sqrt(n0) * ch.cn(r, (len(A), c.n_rx))) > 1
    assert abs(hits / n - expected) <= 4 * np.sqrt(expected / n)


def test_clean_link_is_not_harmed(c):
    o = run(c, "none", 0, 30)
    assert np.mean([x["PilotShield"]["per"] for x in o]) == 0
    assert np.mean([x["PilotShield"]["nmse"] for x in o]) < 1.2 * np.mean([x["Base MMSE"]["nmse"] for x in o])


# ---- detector: must fire, name the attack and recover ---------------------------------
@pytest.mark.parametrize("kind", attacks.ALL)
def test_attack_is_named_and_survived(c, kind):
    o = run(c, kind, 0, 12)
    rep = [x["PilotShield"]["report"] for x in o]
    assert all(r.alarm for r in rep)
    assert np.mean([r.kind == kind for r in rep]) >= 0.9, [r.kind for r in rep]
    assert np.mean([x["PilotShield"]["per"] for x in o]) <= 0.02


def test_spoofing_is_invisible_without_the_key(c):
    """Same detector, public pilots: the fake channel fits perfectly, no alarm."""
    o = run(c, "pilot_spoof", 0, 30, methods=("Public + recovery", "PilotShield"))
    assert np.mean([x["Public + recovery"]["report"].alarm for x in o]) < 0.15
    assert all(x["PilotShield"]["report"].alarm for x in o)


def test_crude_noise_jammer_is_also_survived(c):
    o = run(c, "barrage", 0, 10, methods=("PilotShield",), raw_noise=True)
    assert np.mean([x["PilotShield"]["per"] for x in o]) <= 0.02


def test_explanation_is_readable(c):
    r = run(c, "pilot_spoof", 0, 1)[0]["PilotShield"]["report"]
    assert 0.9 < r.evidence["replay"] <= 1
    assert "PILOT SPOOFING" in r.explain() and "Action" in r.explain()
