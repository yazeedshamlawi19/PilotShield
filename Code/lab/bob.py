"""Nurse station: decodes every frame with the standard receiver and with PilotShield.

Bob is never told what was sent or whether an attack is on. Packets count as
delivered only when their CRC and their frame number are right.
"""
import base64
import time
import numpy as np
import zmq
import wire
from pilotshield import baseline as bl, coding, config, modem, pilots
from pilotshield.receiver import LABEL, Receiver

c, key = config.load(), wire.key()
rx = Receiver(c)
words = coding.plan(c)[0]
sym = np.arange(c.n_sym)[:, None]
inbox = wire.server(zmq.PULL, wire.PORT["bob"])
status = wire.ctx.socket(zmq.PUB)
status.connect(f"tcp://{wire.HOST['console']}:{wire.PORT['status']}")
pub = pilots.public(c)
A_pub, M_pub = bl.training(c, *pub), modem.data_mask(c, pub[0])
last, pick = -1, np.random.default_rng(0)
print("bob: ready, pilot key loaded")


def dots(x):
    x = x.ravel()
    x = x[pick.choice(x.size, 350, False)]
    return np.round(np.clip(np.stack([x.real, x.imag], 1), -2, 2), 2).tolist()


def packets(dec, n):
    return [base64.b64encode(p[3:]).decode() if ok and p[:2] == (n % 65536).to_bytes(2, "big") and p[2] == i else None
            for i, (ok, p) in enumerate(dec)]


while True:
    head, y = wire.unpack(inbox.recv_multipart())
    n = head["frame"]
    if n <= last:
        print(f"bob: frame {n} refused, counter already used")
        continue
    last = n
    Yp, Ys = (modem.demodulate(c, v) for v in y)
    # standard receiver, as in the base project
    H = bl.to_freq(c, bl.mmse(c, A_pub, Yp[sym, pub[0]].reshape(-1, c.n_rx)))
    xb, s = bl.equalize(Yp[M_pub], H[rx.tone_grid[M_pub]], n0=c.n0)
    # PilotShield
    t = time.perf_counter()
    tone, val = pilots.keyed(c, key, n)
    H, R, hit, rep = rx.process(Ys, tone, val)
    Ls, xs = rx.soft_bits(Ys, H, R, hit, modem.data_mask(c, tone))
    ms = 1e3 * (time.perf_counter() - t)
    db, ds = (packets(d, n) for d in coding.unpack([bl.llr(xb, s), Ls], c))
    got = [sum(p is not None for p in d) for d in (db, ds)]
    print(f"frame {n} | standard {got[0]}/{words} | PilotShield {got[1]}/{words} | {ms:4.0f} ms | {rep.explain()}", flush=True)
    status.send_json(dict(
        frame=n, words=words, alarm=rep.alarm, label=LABEL[rep.kind], text=rep.explain(), ms=round(ms, 1),
        standard=dict(packets=db, dots=dots(xb)), shield=dict(packets=ds, dots=dots(xs))))
