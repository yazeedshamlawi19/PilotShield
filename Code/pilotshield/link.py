"""One frame end to end, scored for every receiver under the same channel,
noise and attacker. Used by the experiments and by the tests."""
import numpy as np
from . import attacks, baseline as bl, channel as ch, coding, modem, pilots
from .receiver import Receiver

KEY = bytes.fromhex("7f3a9c5512e84bd0a6c1f09e2d774b18")     # lab key, not a secret
METHODS = ("Base LS", "Base MMSE", "Secret pilots", "Secret + excision",
           "Public + recovery", "PilotShield", "Genie")


class Link:
    def __init__(self, c, key=KEY):
        self.c, self.key, self.rx = c, key, Receiver(c)
        self.words, self.size, self.coded = coding.plan(c)
        from scipy.stats import gamma
        self.limit = gamma.ppf(1 - c.pfa_re, c.n_rx)

    def frame(self, kind, jsr_db, rng, no, methods=METHODS, doppler=0.0, decode=True, n0_error_db=0.0, raw_noise=False):
        c = self.c
        payload = [rng.bytes(self.size) for _ in range(self.words)]
        bits = coding.pack(payload, c)
        h = ch.taps(c, rng, c.n_tx, doppler)
        g = ch.taps(c, rng, c.n_ant, doppler)
        n = c.n_sym * (c.n_fft + c.n_cp)
        w = ch.noise(c, rng, n, c.n0 * 10 ** (n0_error_db / 10))
        Ht = ch.freq(c, h)
        patterns = {"public": pilots.public(c), "secret": pilots.keyed(c, self.key, no)}
        state = rng.bit_generator.state
        Y = {}
        G = None
        for name, (tone, val) in patterns.items():
            rng.bit_generator.state = state             # same attacker signal for both
            x = modem.modulate(c, modem.build_grid(c, bits, tone, val))
            y = ch.apply(c, h, x) + w
            if kind == "pilot_null":
                y = y + ch.apply(c, h, modem.modulate(c, attacks.null_grid(c, jsr_db)))
            elif kind != "none":
                # an attacker that knows the pattern in use always hits it
                J = attacks.grid(c, kind, jsr_db, rng, tone)
                xj = modem.modulate(c, J)
                if raw_noise:       # a crude jammer: plain noise, no OFDM structure or prefix
                    xj = ch.cn(rng, xj.shape) * np.sqrt((abs(xj) ** 2).mean())
                y = y + ch.apply(c, g, xj)
                if name == "secret":
                    G = J
            Y[name] = modem.demodulate(c, y)
        out, soft, info = {}, {}, {}
        A = {k: bl.training(c, *p) for k, p in patterns.items()}
        sym = np.arange(c.n_sym)[:, None]
        Yp = {k: Y[k][sym, patterns[k][0]].reshape(-1, c.n_rx) for k in Y}
        mask = {k: modem.data_mask(c, p[0]) for k, p in patterns.items()}
        Hm = Ht.mean(0)
        nm = lambda H: float((abs(H - Hm) ** 2).sum() / (abs(Hm) ** 2).sum())
        for m in methods:
            which = "public" if m in ("Base LS", "Base MMSE", "Public + recovery") else "secret"
            tone, val = patterns[which]
            rep = None
            if m in ("PilotShield", "Public + recovery"):
                H, R, hit, rep = self.rx.process(Y[which], tone, val)
                L, _ = self.rx.soft_bits(Y[which], H, R, hit, mask[which])
            elif m == "Genie":
                H, L = Hm, self._genie(kind, jsr_db, Y[which], Ht, g, G, mask[which])
            else:
                if m == "Base LS":
                    hh = bl.ls(c, A[which], Yp[which])
                elif m == "Secret + excision":
                    hh = bl.excise(c, A[which], Yp[which], self.limit)
                else:
                    hh = bl.mmse(c, A[which], Yp[which])
                H = bl.to_freq(c, hh)
                x, s = bl.equalize(Y[which][mask[which]], H[self.rx.tone_grid[mask[which]]], n0=c.n0)
                L = bl.llr(x, s)
            soft[m], info[m] = L, dict(nmse=nm(H), report=rep)
        if decode:
            dec = coding.unpack(list(soft.values()), c)
        for i, m in enumerate(methods):
            r = info[m]
            r["ber"] = float(((soft[m] < 0) != bits).mean())
            if decode:
                good = [ok and p == q for (ok, p), q in zip(dec[i], payload)]
                r["per"] = 1 - float(np.mean(good))
            out[m] = r
        return out

    def _genie(self, kind, jsr_db, Y, Ht, g, J, mask):
        """Upper bound: true channel and true interference covariance everywhere."""
        c = self.c
        s, k = np.nonzero(mask)
        R = np.broadcast_to(c.n0 * np.eye(c.n_rx, dtype=complex), (len(s), c.n_rx, c.n_rx)).copy()
        Yd = Y[s, k]
        if kind == "pilot_null":
            # the cancelling signal is known to a genie, so it is removed
            Yd = Yd - np.einsum("nrt,nt->nr", Ht[s, k], attacks.null_grid(c, jsr_db)[s, k])
        elif J is not None:
            P = (abs(J) ** 2).sum(-1)
            P = np.where(P > 0, P[P > 0].mean(), 0)[s, k] / c.n_ant
            Gd = ch.freq(c, g)[s, k]
            R += P[:, None, None] * Gd @ Gd.conj().swapaxes(1, 2)
        x, q = bl.equalize(Yd, Ht[s, k], R)
        return bl.llr(x, q)
