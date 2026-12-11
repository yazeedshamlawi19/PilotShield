"""The air: adds Alice and Eve after independent multipath fading, plus noise.

It also keeps time. If Eve does not answer, the frame goes out without her.
"""
import os
import time
import numpy as np
import zmq
import wire
from pilotshield import channel as ch, config

c, rng = config.load(), np.random.default_rng()
alice = wire.client(zmq.REQ, "alice", wire.PORT["alice"])
eve = wire.client(zmq.REQ, "eve", wire.PORT["eve"], 2000)
bob = wire.ctx.socket(zmq.PUSH)
bob.setsockopt(zmq.SNDHWM, 3)
bob.connect(f"tcp://{wire.HOST['bob']}:{wire.PORT['bob']}")
period = float(os.environ.get("FRAME_PERIOD", "1.0"))
n = int(time.time())        # frame counter; never repeats, even after a restart
print("air: on")
while True:
    t = time.time()
    n += 1
    try:
        alice.send_json({"frame": n})
        _, xa = wire.unpack(alice.recv_multipart())
    except zmq.Again:
        print("air: waiting for alice")
        continue
    try:
        eve.send_json({"frame": n})
        _, xe = wire.unpack(eve.recv_multipart())
    except zmq.Again:
        xe = None
    h, g = ch.taps(c, rng, c.n_tx), ch.taps(c, rng, c.n_ant)
    y = []
    for i in range(2):
        r = ch.apply(c, h, xa[i]) + ch.noise(c, rng, xa[i].shape[1])
        y.append(r + ch.apply(c, g, xe[i]) if xe is not None else r)
    try:
        bob.send_multipart(wire.pack({"frame": n}, *y), zmq.NOBLOCK)
    except zmq.Again:
        print("air: bob is behind, frame dropped")
    time.sleep(max(0, period - (time.time() - t)))
