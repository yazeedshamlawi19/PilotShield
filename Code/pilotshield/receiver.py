"""The PilotShield receiver: detect, diagnose, recover.

1. Detect.   Fit the channel on the keyed pilots. With no attack the residual is
             pure noise, so its energy follows a known Gamma law.
2. Diagnose. Flag individual resource elements. Pilots are checked by residual;
             data elements by the *null-space probe*: projecting the received
             vector on the space orthogonal to the channel removes the user's
             signal whatever the data is, so any energy left is interference.
             The pattern of flags names the attack.
3. Recover.  Learn the spatial covariance of the interference from flagged
             pilots, re-fit the channel with whitening (hit pilots lose weight,
             clean ones keep it), then equalise and scale the soft bits with the
             same covariance.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.stats import gamma
from . import baseline as bl
from . import pilots as pl

LABEL = {
    "none": "No attack",
    "pilot_jam": "Pilot jamming",
    "pilot_spoof": "Pilot spoofing",
    "pilot_null": "Pilot nulling",
    "hopping": "Partial-band jamming",
    "barrage": "Wideband jamming",
    "key_leak": "Secret pilots targeted",
}
ACTION = {
    "none": "nothing to do",
    "pilot_jam": "down-weight the public pilot tones and re-estimate the channel",
    "pilot_spoof": "ignore the replayed public pilots and re-estimate the channel",
    "pilot_null": "treat the public pilot tones as erasures and re-estimate the channel",
    "hopping": "down-weight only the hit tones",
    "barrage": "learn the attacker's direction and null it with the antenna array",
    "key_leak": "drop the attacker's direction; CHANGE THE PILOT KEY, it may be known",
}


@dataclass
class Report:
    alarm: bool
    kind: str
    statistic: float            # residual energy over its alarm limit
    evidence: dict = field(default_factory=dict)

    def explain(self):
        if not self.alarm:
            return f"OK: pilot residual at {100 * self.statistic:.0f}% of the alarm limit"
        e = self.evidence
        return (f"{LABEL[self.kind].upper()}: pilot residual is {self.statistic:.1f}x the alarm limit; "
                f"flagged {100 * e['public_tones']:.0f}% of elements on public pilot tones, "
                f"{100 * e['other_data']:.0f}% of other data, {100 * e['secret_pilots']:.0f}% of secret pilots; "
                f"match with public pilots {e['replay']:.2f}; power on secret pilots {e['excess']:.1f}x normal. "
                f"Action: {ACTION[self.kind]}.")


def _quad(E, Ri):
    return np.einsum("nr,nrs,ns->n", E.conj(), Ri, E).real


class Receiver:
    def __init__(self, c):
        self.c = c
        self.sym = np.arange(c.n_sym)[:, None]
        self.tone_grid = np.broadcast_to(np.arange(c.n_fft), (c.n_sym, c.n_fft))
        self.pub_tone, self.pub_val = pl.public(c)
        self.comb = np.zeros((c.n_sym, c.n_fft), bool)
        self.comb[self.sym, self.pub_tone] = True
        np_ = c.n_sym * c.n_blk
        self.frame_limit = gamma.ppf(1 - c.pfa_frame, c.n_rx * (np_ - c.n_tx * c.est_taps)) * c.n0
        self.frame_limit *= 10 ** (c.noise_margin_db / 10)
        self.null_dim = c.n_rx - c.n_tx
        self.pilot_limit = gamma.ppf(1 - c.pfa_re, c.n_rx)
        self.probe_limit = gamma.ppf(1 - c.pfa_re, self.null_dim)
        self.probe_q25 = gamma.ppf(0.25, self.null_dim)
        d = np.arange(c.n_fft)
        d = np.minimum(d, c.n_fft - d)
        self.kernel = np.exp(-0.5 * (d / c.window_tones) ** 2)

    # -- step 1 ---------------------------------------------------------------
    def statistic(self, A, Yp):
        """Residual energy of the plain least-squares fit, relative to the limit."""
        e = Yp - A @ bl.ls(self.c, A, Yp)
        return float((abs(e) ** 2).sum() / self.frame_limit)

    # -- estimation helpers -----------------------------------------------------
    def _robust(self, A, Yp):
        """Iteratively re-weighted fit: pilots with large residuals fade out."""
        c, w = self.c, np.ones(len(A))
        for _ in range(6):
            Aw = A * w[:, None]
            h = np.linalg.solve(Aw.conj().T @ A + c.n0 * c.est_taps * np.eye(A.shape[1]), Aw.conj().T @ Yp)
            e = (abs(Yp - A @ h) ** 2).mean(1)
            w = c.n0 / np.maximum(e, c.n0)
        return h

    def _whitened(self, A, Yp, Ri):
        """Generalised least squares with a full rx-by-rx weight Ri per pilot."""
        c, p = self.c, A.shape[1]
        N = np.einsum("nrs,ni,nj->risj", Ri, A.conj(), A, optimize=True).reshape(c.n_rx * p, -1)
        b = np.einsum("nrs,ni,ns->ri", Ri, A.conj(), Yp, optimize=True).ravel()
        N[np.diag_indices_from(N)] += c.est_taps        # unit-energy channel prior
        return np.linalg.solve(N, b).reshape(c.n_rx, p).T

    def _covariance(self, E, tone):
        """Covariance per tone, smoothed over neighbouring tones."""
        c = self.c
        eye = np.eye(c.n_rx)
        if len(E) == 0:
            return np.broadcast_to(c.n0 * eye, (c.n_fft, c.n_rx, c.n_rx)).astype(complex)
        power = max((abs(E) ** 2).mean(), c.n0)
        S = np.zeros((c.n_fft, c.n_rx, c.n_rx), complex)
        np.add.at(S, tone, E[:, :, None] * E[:, None, :].conj())
        cnt = np.bincount(tone, minlength=c.n_fft)
        K = self.kernel[(np.arange(c.n_fft)[:, None] - np.arange(c.n_fft)) % c.n_fft]
        S = np.einsum("kj,jrs->krs", K, S)
        n = (K @ cnt)[:, None, None]
        return (S + c.shrink * power * eye) / (n + c.shrink) + 0.05 * c.n0 * eye

    # -- step 2 ---------------------------------------------------------------
    def _diagnose(self, Y, H, E, tone):
        """Name the attack and return the mask of elements believed to be hit."""
        c = self.c
        Q = np.linalg.qr(H, mode="complete")[0][:, :, c.n_tx:]       # null space of the channel
        U = np.einsum("krz,mkr->mkz", Q.conj(), Y)
        energy = (abs(U) ** 2).sum(-1) / c.n0
        flag = energy > self.probe_limit
        pflag = (abs(E) ** 2).sum(1).reshape(tone.shape) / c.n0 > self.pilot_limit
        is_pilot = np.zeros_like(flag)
        is_pilot[self.sym, tone] = True
        flag[self.sym, tone] = pflag
        on = self.comb[self.sym, tone]                  # secret pilots that fall on public tones
        rate = lambda a: float(a.mean()) if a.size else 0.0
        comb = max(rate(flag[self.comb & ~is_pilot]), rate(pflag[on]))
        other = rate(flag[~self.comb & ~is_pilot])
        secret = rate(pflag[~on])
        # Secret pilots look like any other element, so they must carry the same
        # average power. More power on them means the attacker knows where they are.
        P = (abs(Y) ** 2).sum(-1)
        sp = is_pilot & ~self.comb
        excess = float(P[sp].mean() / P[~is_pilot & ~self.comb].mean()) if sp.any() else 1.0

        # does the interference on the public tones repeat the public pilots?
        u = U[self.sym, self.pub_tone]
        use = ~is_pilot[self.sym, self.pub_tone]
        # share of the interference energy that a fit on the public pilots explains (0..1)
        V = np.moveaxis(self.pub_val * use[..., None], 1, 0)            # [tone, symbol, tx]
        Z = np.moveaxis(u * use[..., None], 1, 0)
        fit = V @ (np.linalg.pinv(V) @ Z)
        replay = float((abs(fit) ** 2).sum() / max((abs(Z) ** 2).sum(), 1e-12))

        # ... or cancel them? compare residuals with minus the expected public pilot
        pub = np.zeros((c.n_sym, c.n_fft, c.n_tx), complex)
        pub[self.sym, self.pub_tone] = self.pub_val
        null = 0.0
        if on.any():
            s, b = np.nonzero(on)
            want = np.einsum("nrt,nt->nr", H[tone[s, b]], pub[s, tone[s, b]])
            got = E.reshape(tone.shape + (-1,))[s, b]
            null = float(-np.vdot(want, got).real / np.sqrt((abs(want) ** 2).sum() * (abs(got) ** 2).sum() + 1e-12))

        quarter = np.quantile(energy[~is_pilot & ~self.comb], 0.25) / self.probe_q25
        if excess > c.pilot_excess and secret > 0.5:
            # every pilot is hit: the channel cannot be seen in the attacker's
            # direction, so that direction is dropped for the data as well
            kind, hit = "key_leak", np.ones_like(flag)
        elif quarter > c.wideband_ratio:
            kind, hit = "barrage", np.ones_like(flag)
        elif comb - other > c.contrast:
            hit = flag | self.comb
            kind = "pilot_null" if null > 0.5 else "pilot_spoof" if replay > c.coherence else "pilot_jam"
        else:
            kind, hit = "hopping", flag
        ev = dict(public_tones=float(comb), other_data=float(other), secret_pilots=float(secret),
                  replay=replay, nulling=null, floor=float(quarter), excess=excess)
        return kind, hit, ev

    # -- full chain -------------------------------------------------------------
    def process(self, Y, tone, val):
        """Y [symbol, tone, rx] -> (H, R per element, Report)."""
        c = self.c
        A = bl.training(c, tone, val)
        Yp = Y[self.sym, tone].reshape(-1, c.n_rx)
        stat = self.statistic(A, Yp)
        white = np.broadcast_to(c.n0 * np.eye(c.n_rx, dtype=complex), (c.n_fft, c.n_rx, c.n_rx))
        hit = np.zeros((c.n_sym, c.n_fft), bool)
        if stat <= 1:
            h = bl.estimate(c, A, Yp, c.n0 * c.est_taps)
            return bl.to_freq(c, h), white, hit, Report(False, "none", stat)
        h = self._robust(A, Yp)
        ft = tone.ravel()
        for _ in range(c.passes):
            H = bl.to_freq(c, h)
            E = Yp - A @ h
            kind, hit, ev = self._diagnose(Y, H, E, tone)
            ph = hit[self.sym, tone].ravel()
            R = self._covariance(E[ph], ft[ph])
            Ri = np.where(ph[:, None, None], np.linalg.inv(R)[ft], np.eye(c.n_rx) / c.n0)
            h = self._whitened(A, Yp, Ri)
        E = Yp - A @ h
        R = self._covariance(E[ph], ft[ph])
        return bl.to_freq(c, h), R, hit, Report(True, kind, stat, ev)

    def soft_bits(self, Y, H, R, hit, mask):
        """Equalise the data elements; hit ones use the learned covariance."""
        c = self.c
        k = self.tone_grid[mask]
        Rk = np.where(hit[mask][:, None, None], R[k], c.n0 * np.eye(c.n_rx))
        x, s = bl.equalize(Y[mask], H[k], Rk)
        return bl.llr(x, s), x
