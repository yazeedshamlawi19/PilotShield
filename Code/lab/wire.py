"""Messages between the containers: a JSON header plus raw complex64 samples."""
import json
import os
from pathlib import Path
import numpy as np
import zmq

ctx = zmq.Context.instance()
HOST = {n: os.environ.get(f"{n.upper()}_HOST", n) for n in ("alice", "bob", "eve", "air", "console")}
PORT = dict(alice=5551, eve=5552, bob=5553, eve_ctl=5554, status=5555)


def pack(head, *arrays):
    parts = [json.dumps({**head, "shapes": [a.shape for a in arrays]}).encode()]
    return parts + [np.ascontiguousarray(a, np.complex64).tobytes() for a in arrays]


def unpack(parts):
    head = json.loads(parts[0])
    return head, [np.frombuffer(p, np.complex64).reshape(s).astype(complex)
                  for p, s in zip(parts[1:], head["shapes"])]


def server(kind, port):
    s = ctx.socket(kind)
    s.bind(f"tcp://*:{port}")
    return s


def client(kind, host, port, timeout=5000):
    s = ctx.socket(kind)
    s.setsockopt(zmq.LINGER, 0)
    s.setsockopt(zmq.RCVTIMEO, timeout)
    if kind == zmq.REQ:
        s.setsockopt(zmq.REQ_RELAXED, 1)
        s.setsockopt(zmq.REQ_CORRELATE, 1)
    s.connect(f"tcp://{HOST[host]}:{port}")
    return s


def key():
    """The pilot key. Only Alice and Bob are given this file."""
    return bytes.fromhex(Path(os.environ.get("PILOT_KEY_FILE", "/run/secrets/pilot_key")).read_text().strip())
