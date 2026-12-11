"""Packets: CRC-16 and the rate-1/2, K=7 convolutional code (133,171) of IEEE 802.11."""
import binascii
import numpy as np

G = (0o133, 0o171)
S = 64
_st = np.arange(S)
# register = new bit (MSB) followed by the six previous bits
_par = lambda v: np.array([bin(x).count("1") & 1 for x in v])
OUT = np.stack([np.stack([_par(((b << 6) | _st) & g) for g in G], -1) for b in (0, 1)])  # [bit,state,2]
NEXT = np.stack([((b << 6) | _st) >> 1 for b in (0, 1)])
# the two predecessors of each state, and the input bit that leads to it
PREV = np.array([[((s << 1) & 63) | e for e in (0, 1)] for s in range(S)])
BIT = _st >> 5
SGN = 1.0 - 2.0 * OUT[BIT[:, None], PREV]       # [state, pred, 2]


def encode(bits):
    """bits [n_words, n]; six zero tail bits are appended."""
    b = np.pad(np.asarray(bits, np.uint8), ((0, 0), (6, 6)))
    out = []
    for g in G:
        acc = np.zeros((b.shape[0], b.shape[1] - 6), np.uint8)
        for d in range(7):
            if (g >> (6 - d)) & 1:
                acc ^= b[:, 6 - d: b.shape[1] - d]
        out.append(acc)
    return np.stack(out, -1).reshape(b.shape[0], -1)


def viterbi(llr):
    """Soft decision decoding. llr [n_words, 2*(n+6)], positive means bit 0."""
    w = llr.shape[0]
    L = llr.reshape(w, -1, 2)
    n = L.shape[1]
    m = np.full((w, S), -1e9)
    m[:, 0] = 0
    back = np.empty((n, w, S), np.uint8)
    for t in range(n):
        cand = m[:, PREV] + L[:, t, 0, None, None] * SGN[..., 0] + L[:, t, 1, None, None] * SGN[..., 1]
        back[t] = cand[..., 1] > cand[..., 0]
        m = cand.max(-1)
    state = np.zeros(w, int)
    bits = np.empty((w, n), np.uint8)
    rows = np.arange(w)
    for t in range(n - 1, -1, -1):
        bits[:, t] = BIT[state]
        state = PREV[state, back[t, rows, state]]
    return bits[:, :-6]


def plan(c):
    """How many packets a frame holds, and their payload in bytes."""
    coded = (c.n_fft * c.n_sym - c.n_blk * c.n_sym) * c.n_tx * 2
    words = 8
    payload = ((coded // words) // 2 - 6 - 16) // 8
    return words, payload, coded


def _perm(n):
    return np.random.default_rng(2026).permutation(n)       # public interleaver


def pack(payloads, c):
    """List of equal-size byte strings -> interleaved coded bits of one frame."""
    words, size, coded = plan(c)
    assert len(payloads) == words and all(len(p) == size for p in payloads)
    raw = [p + binascii.crc_hqx(p, 0xFFFF).to_bytes(2, "big") for p in payloads]
    cw = encode(np.stack([np.unpackbits(np.frombuffer(r, np.uint8)) for r in raw])).ravel()
    return np.pad(cw, (0, coded - cw.size))[_perm(coded)]


def unpack(llrs, c):
    """Decode several received versions of a frame at once.

    llrs [versions, coded] -> list of versions, each a list of (crc_ok, payload).
    """
    words, size, coded = plan(c)
    llrs = np.asarray(llrs)
    d = np.empty_like(llrs)
    d[:, _perm(coded)] = llrs
    used = 2 * (size * 8 + 16 + 6)
    bits = viterbi(d[:, :words * used].reshape(-1, used))
    res = []
    for row in np.packbits(bits, axis=1):
        b = row.tobytes()
        res.append((binascii.crc_hqx(b[:-2], 0xFFFF) == int.from_bytes(b[-2:], "big"), b[:-2]))
    return [res[i:i + words] for i in range(0, len(res), words)]
