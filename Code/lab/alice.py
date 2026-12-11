"""Patient monitor: turns a synthetic ECG into OFDM frames.

Each frame is sent twice with the same data, once with the public pilots of a
standard link and once with the keyed pilots, so both receivers can be compared.
"""
import numpy as np
import zmq
import wire
from pilotshield import coding, config, modem, pilots

HEAD = 3        # frame number (2 bytes) + packet number


def ecg(t, bpm=72):
    """Sum-of-Gaussians ECG shape (P, Q, R, S, T waves), 0..255."""
    p = (t * bpm / 60) % 1
    v = sum(a * np.exp(-0.5 * ((p - m) / s) ** 2) for a, m, s in
            ((0.12, 0.20, 0.025), (-0.12, 0.365, 0.009), (1.0, 0.39, 0.011), (-0.22, 0.415, 0.010), (0.28, 0.62, 0.045)))
    return np.clip(64 + 170 * v, 0, 255).astype(np.uint8)


def payloads(c, n):
    words, size, _ = coding.plan(c)
    per = size - HEAD
    t = n + np.arange(words * per) / (words * per)      # one second of signal per frame
    wave = ecg(t)
    return [(n % 65536).to_bytes(2, "big") + bytes([i]) + wave[i * per:(i + 1) * per].tobytes() for i in range(words)]


if __name__ == "__main__":
    c, key = config.load(), wire.key()
    s = wire.server(zmq.REP, wire.PORT["alice"])
    print("alice: ready, pilot key loaded")
    while True:
        n = s.recv_json()["frame"]
        bits = coding.pack(payloads(c, n), c)
        x = [modem.modulate(c, modem.build_grid(c, bits, *p)) for p in (pilots.public(c), pilots.keyed(c, key, n))]
        s.send_multipart(wire.pack({"frame": n}, *x))
