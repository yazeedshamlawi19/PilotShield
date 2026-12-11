"""Run every experiment and write Results/results.json.

    python experiments/run.py            full run (about 40 minutes on 2 cores)
    python experiments/run.py --quick    smoke run (about 2 minutes)
"""
import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pilotshield import attacks, config, link      # noqa: E402

OUT = Path(os.environ.get("RESULTS_DIR", ROOT.parent / "Results"))
SEEDS = (101, 202, 303)
KINDS = attacks.ALL


def job(a):
    """One scenario, one seed. Every method sees the same channel, noise and attacker."""
    name, kind, jsr, seed, n, over, kw = a
    L = link.Link(config.load(**over))
    r = np.random.default_rng([seed, KINDS.index(kind) if kind in KINDS else 99, int(jsr * 10) + 1000])
    o = [L.frame(kind, jsr, r, seed * 100000 + i, **kw) for i in range(n)]
    res = {}
    for m in o[0]:
        d = dict(ber=np.mean([x[m]["ber"] for x in o]), nmse=np.mean([x[m]["nmse"] for x in o]))
        if "per" in o[0][m]:
            d["per"] = np.mean([x[m]["per"] for x in o])
        rep = [x[m]["report"] for x in o]
        if rep[0] is not None:
            d["alarm"] = np.mean([p.alarm for p in rep])
            d["kinds"] = {k: sum(p.kind == k for p in rep) for k in ("none",) + KINDS}
        res[m] = {k: v if isinstance(v, dict) else float(v) for k, v in d.items()}
    return dict(exp=name, kind=kind, jsr=jsr, seed=seed, frames=n, over=over,
                opt={k: v for k, v in kw.items() if k in ("doppler", "n0_error_db")}, res=res)


def plan(q):
    J = []
    det = ("Public + recovery", "PilotShield")
    two = ("Base MMSE", "PilotShield", "Genie")
    for s in SEEDS:
        J.append(("sweep", "none", 0, s, 5 if q else 50, {}, {}))
        for k in KINDS:
            for j in ((0,) if q else (-15, -10, -5, 0, 5, 10, 15)):
                J.append(("sweep", k, j, s, 5 if q else 50, {}, {}))
            for j in ((-20,) if q else (-35, -30, -25, -20, -15, -10)):
                J.append(("detect", k, j, s, 10 if q else 100, {}, dict(methods=det, decode=False)))
        J.append(("detect", "none", 0, s, 50 if q else 2000, {}, dict(methods=det, decode=False)))
        for a in (1, 2, 3, 4):
            for k in ("barrage", "pilot_spoof"):
                J.append(("antennas", k, 0, s, 5 if q else 50, dict(n_ant=a), dict(methods=two)))
        for d in (0.0, 0.002, 0.005, 0.01, 0.02):
            for k in ("none", "pilot_spoof"):
                J.append(("doppler", k, 0, s, 5 if q else 50, {}, dict(methods=two, doppler=d)))
        for j in ((0,) if q else (-5, 0, 5, 10)):
            J.append(("raw_noise", "barrage", j, s, 5 if q else 50, {}, dict(methods=two[:2], raw_noise=True)))
        for e in (-1.0, 0.0, 0.5, 1.0, 1.5):
            J.append(("noise_error", "none", 0, s, 20 if q else 200, {},
                      dict(methods=("PilotShield",), n0_error_db=e)))
    return J


def cost():
    """Receiver run time per frame, without channel simulation or decoding."""
    from pilotshield import baseline as bl, channel as ch, coding, modem, pilots
    c = config.load()
    L = link.Link(c)
    r = np.random.default_rng(1)
    sym = np.arange(c.n_sym)[:, None]
    res = {}
    for kind in ("none", "pilot_spoof"):
        tb, tp = [], []
        for i in range(30):
            tone, val = pilots.keyed(c, link.KEY, i)
            X = modem.build_grid(c, r.integers(0, 2, L.coded), tone, val)
            y = ch.apply(c, ch.taps(c, r, c.n_tx), modem.modulate(c, X))
            y = y + ch.noise(c, r, y.shape[1])
            if kind != "none":
                y = y + ch.apply(c, ch.taps(c, r, c.n_ant), modem.modulate(c, attacks.grid(c, kind, 0, r)))
            Y, mask = modem.demodulate(c, y), modem.data_mask(c, tone)
            t = time.perf_counter()
            H = bl.to_freq(c, bl.mmse(c, bl.training(c, tone, val), Y[sym, tone].reshape(-1, c.n_rx)))
            bl.llr(*bl.equalize(Y[mask], H[L.rx.tone_grid[mask]], n0=c.n0))
            tb.append(time.perf_counter() - t)
            t = time.perf_counter()
            H, R, hit, _ = L.rx.process(Y, *pilots.keyed(c, link.KEY, i))
            L.rx.soft_bits(Y, H, R, hit, mask)
            tp.append(time.perf_counter() - t)
        res[kind] = dict(base_ms=1e3 * float(np.median(tb)), shield_ms=1e3 * float(np.median(tp)))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only", help="run one experiment and update it inside the existing results")
    q = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    name = "results_quick.json" if q.quick else "results.json"
    jobs, rows, old = plan(q.quick), [], None
    if q.only:
        old = json.loads((OUT / name).read_text())
        jobs = [j for j in jobs if j[0] == q.only]
    timing = old["cost"] if old else cost()         # measured alone, before the pool starts
    with ProcessPoolExecutor(q.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} scenarios, {time.time() - t0:.0f}s", flush=True)
    meta = dict(config=vars(config.load()), seeds=SEEDS, quick=q.quick, python=platform.python_version(),
                numpy=np.__version__, seconds=time.time() - t0)
    if old:
        rows = [r for r in old["rows"] if r["exp"] != q.only] + rows
        meta["seconds"] += old["meta"]["seconds"]
    (OUT / name).write_text(json.dumps(dict(meta=meta, cost=timing, rows=rows), indent=1, default=float))
    print("saved", OUT / name)
