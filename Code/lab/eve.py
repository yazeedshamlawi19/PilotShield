"""Attacker. Knows the public standard and the frame timing, but not the key.

    python lab/eve.py                      serve
    python lab/eve.py set pilot_spoof 5    change the attack (kind, JSR in dB)
"""
import sys
import numpy as np
import zmq
import wire
from pilotshield import attacks, config, modem

if len(sys.argv) > 1:
    wire.HOST["eve"] = "localhost"
    q = wire.client(zmq.REQ, "eve", wire.PORT["eve_ctl"])
    q.send_json(dict(kind=sys.argv[2], jsr=float(sys.argv[3]) if len(sys.argv) > 3 else 0.0))
    print(q.recv_json())
    sys.exit()

c, rng = config.load(), np.random.default_rng()
radio = wire.server(zmq.REP, wire.PORT["eve"])
ctl = wire.server(zmq.REP, wire.PORT["eve_ctl"])
poll = zmq.Poller()
poll.register(radio, zmq.POLLIN)
poll.register(ctl, zmq.POLLIN)
state = dict(kind="none", jsr=0.0)
print("eve: ready, no key")
while True:
    ready = dict(poll.poll())
    if ctl in ready:
        try:
            m = ctl.recv_json()
            kind, jsr = m["kind"], float(m.get("jsr", 0))
            if kind not in ("none",) + attacks.PUBLIC or not -40 <= jsr <= 20:
                raise ValueError(f"use one of none, {', '.join(attacks.PUBLIC)} and -40..20 dB")
            state = dict(kind=kind, jsr=jsr)
            print("eve:", state)
            ctl.send_json(dict(ok=True, **state))
        except (ValueError, KeyError, TypeError) as e:
            ctl.send_json(dict(ok=False, error=str(e)))
    if radio in ready:
        n = radio.recv_json()["frame"]
        # two transmissions per frame, attacked independently
        x = [modem.modulate(c, attacks.grid(c, state["kind"], state["jsr"], rng)) for _ in range(2)]
        radio.send_multipart(wire.pack({"frame": n}, *x))
