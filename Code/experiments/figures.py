"""Draw every result figure from Results/results.json (PDF for the paper, PNG to view)
and print the summary tables used in the text."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Results" / "results.json"
OUT = Path(os.environ.get("FIGURES_DIR", ROOT / "Figures"))
OUT.mkdir(exist_ok=True)
D = json.loads(SRC.read_text())
NAME = dict(pilot_jam="Pilot jamming", pilot_spoof="Pilot spoofing", pilot_null="Pilot nulling",
            hopping="Partial-band", barrage="Wideband", key_leak="Leaked key", none="No attack")
KINDS = list(NAME)[:6]
#            colour     marker dash      label
STYLE = {"Base MMSE": ("#b4531a", "s", "-", "Standard (base project, MMSE)"),
         "Secret pilots": ("#1f5fa8", "^", "--", "Secret pilots only"),
         "Secret + excision": ("#d66fa6", "D", ":", "Secret pilots + excision"),
         "Public + recovery": ("#c99a1e", "v", "-.", "Public pilots + our recovery"),
         "PilotShield": ("#0b8571", "o", "-", "PilotShield"),
         "Genie": ("#8b9692", None, "-", "Genie bound")}
INK, MUTE, GRID = "#14231f", "#5b6b66", "#dfe6e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
                     "axes.axisbelow": True, "axes.titlesize": 8.5, "axes.titleweight": "bold", "pdf.fonttype": 42,
                     "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4})


def get(exp, kind, m, key, jsr=None, over=None, opt=None):
    """Mean and standard deviation over the seeds of one scenario."""
    v = [r["res"][m][key] for r in D["rows"] if r["exp"] == exp and r["kind"] == kind
         and (jsr is None or r["jsr"] == jsr) and (over is None or r["over"] == over)
         and (opt is None or r["opt"] == opt)]
    return (np.mean(v), np.std(v, ddof=1)) if v else (np.nan, np.nan)


def jsrs(exp):
    return sorted({r["jsr"] for r in D["rows"] if r["exp"] == exp and r["kind"] != "none"})


def save(f, n):
    for e in ("pdf", "png"):
        f.savefig(OUT / f"{n}.{e}", dpi=220, bbox_inches="tight")
    plt.close(f)


def line(ax, x, y, m, err=None):
    col, mk, ds, lab = STYLE[m]
    ax.errorbar(x, y, err, color=col, marker=mk, ls=ds, label=lab, capsize=2, elinewidth=.8,
                zorder=5 if m == "PilotShield" else 3, lw=2.2 if m == "PilotShield" else 1.4)


def per_vs_jsr():
    f, ax = plt.subplots(2, 3, figsize=(7.2, 4.1), sharex=True, sharey=True)
    x = jsrs("sweep")
    for a, k in zip(ax.flat, KINDS):
        for m in STYLE:
            v = np.array([get("sweep", k, m, "per", j) for j in x]) * 100
            line(a, x, v[:, 0], m, v[:, 1])
        a.set_title(NAME[k])
        a.set_ylim(-4, 104)
        a.set_xticks(x)
    for a in ax[1]:
        a.set_xlabel("Attacker power vs. signal, JSR (dB)")
    for a in ax[:, 0]:
        a.set_ylabel("Packets lost (%)")
    h, l = ax[0, 0].get_legend_handles_labels()
    f.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.06))
    f.tight_layout(rect=(0, 0, 1, .97))
    save(f, "per_vs_jsr")


def headline():
    f, a = plt.subplots(figsize=(7.2, 2.5))
    ks, ms = ["none"] + KINDS, ("Base MMSE", "Secret + excision", "PilotShield")
    for i, m in enumerate(ms):
        v = np.array([get("sweep", k, m, "per", 0) for k in ks])
        y = 100 * (1 - v[:, 0])
        x = np.arange(len(ks)) + (i - 1) * .28
        a.bar(x, y, .26, color=STYLE[m][0], label=STYLE[m][3], zorder=3)
        for p, q in zip(x, y):
            a.text(p, q + 1.5, f"{q:.0f}" if q in (0, 100) or round(q) not in (0, 100) else f"{q:.1f}", ha="center", fontsize=6.5)
    a.set_xticks(range(len(ks)), [NAME[k].replace(" ", "\n") for k in ks])
    a.set_ylim(0, 112)
    a.set_yticks(range(0, 101, 25))
    a.set_ylabel("Packets delivered (%)")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.2))
    save(f, "delivery_at_0dB")


def detection():
    x = jsrs("detect")
    f, ax = plt.subplots(2, 3, figsize=(7.2, 3.5), sharex=True, sharey=True)
    for a, k in zip(ax.flat, KINDS):
        for m in ("Public + recovery", "PilotShield"):
            v = np.array([get("detect", k, m, "alarm", j) for j in x]) * 100
            line(a, x, v[:, 0], m, v[:, 1])
        a.set_title(NAME[k])
        a.set_ylim(-4, 106)
        a.set_xticks(x)
    for a in ax[1]:
        a.set_xlabel("JSR (dB)")
    for a in ax[:, 0]:
        a.set_ylabel("Attacks detected (%)")
    h, _ = ax[0, 0].get_legend_handles_labels()
    f.legend(h, ["Same detector, public pilots", "PilotShield, secret pilots"], loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.05))
    f.tight_layout(rect=(0, 0, 1, .98))
    save(f, "detection")


def confusion():
    ks = ["none"] + KINDS
    M = np.zeros((7, 7))
    for r in D["rows"]:
        if r["exp"] == "sweep":
            for k, n in r["res"]["PilotShield"]["kinds"].items():
                M[ks.index(r["kind"]), ks.index(k)] += n
    P = 100 * M / M.sum(1, keepdims=True)
    f, a = plt.subplots(figsize=(3.6, 3.1))
    cm = matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#f4f8f6", "#0b6e5f"])
    a.imshow(P, cmap=cm, vmin=0, vmax=100)
    for i in range(7):
        for j in range(7):
            if M[i, j]:
                a.text(j, i, f"{P[i, j]:.0f}" if P[i, j] >= 99.95 or P[i, j] < .05 else f"{P[i, j]:.1f}", ha="center", va="center",
                       fontsize=7, color="white" if P[i, j] > 55 else INK)
    n = [NAME[k] for k in ks]
    a.set_xticks(range(7), n, rotation=40, ha="right")
    a.set_yticks(range(7), n)
    a.set_xlabel("PilotShield diagnosis (% of frames)")
    a.set_ylabel("True attack")
    a.grid(False)
    save(f, "confusion")
    return M


def limits():
    f, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    na = (1, 2, 3, 4)
    for k, ds, mk in (("barrage", "-", "o"), ("pilot_spoof", "--", "s")):
        v = np.array([get("antennas", k, "PilotShield", "per", over=dict(n_ant=n)) for n in na]) * 100
        ax[0].errorbar(na, v[:, 0], v[:, 1], color=STYLE["PilotShield"][0], ls=ds, marker=mk, mfc=STYLE["PilotShield"][0] if ds == "-" else "white", markersize=5, capsize=2, label=NAME[k])
    ax[0].set_xticks(na)
    ax[0].set_xlabel("Attacker antennas (receiver has 4, two are spare)")
    ax[0].set_ylabel("Packets lost (%)")
    ax[0].set_title("More attacker antennas, JSR 0 dB")
    d = (0.0, .002, .005, .01, .02)
    for k, m, ds, mk in (("pilot_spoof", "Base MMSE", "-", "s"), ("pilot_spoof", "PilotShield", "-", "o"), ("none", "PilotShield", "--", "o")):
        v = np.array([get("doppler", k, m, "per", opt=dict(doppler=x)) for x in d]) * 100
        ax[1].errorbar(range(len(d)), v[:, 0], v[:, 1], color=STYLE[m][0], ls=ds, marker=mk, mfc=STYLE[m][0] if ds == "-" else "white", markersize=5, capsize=2,
                       label=("Standard" if m == "Base MMSE" else m) + (", spoofing" if k != "none" else ", no attack"))
    ax[1].set_xticks(range(len(d)), [str(x) for x in d])
    ax[1].set_xlabel("Doppler shift × symbol time (0 = static)")
    ax[1].set_title("Moving terminals")
    for a in ax:
        a.set_ylim(-4, 104)
        a.legend(fontsize=7, handlelength=3.5)
    f.tight_layout()
    save(f, "limits")


def tables():
    out = []
    p = lambda *a: out.append(" ".join(map(str, a)))
    for key, sc in (("per", 100), ("ber", 100)):
        p(f"\n{key.upper()} in %, mean ± std over seeds")
        for k in ["none"] + KINDS:
            for j in (jsrs("sweep") if k != "none" else [0]):
                p(f"{k:12s}{j:5d}", " | ".join(f"{m} {sc * get('sweep', k, m, key, j)[0]:6.2f}±{sc * get('sweep', k, m, key, j)[1]:.2f}"
                                               for m in ["Base LS"] + list(STYLE)))
    p("\nchannel error NMSE in dB")
    for k in ["none"] + KINDS:
        for j in (jsrs("sweep") if k != "none" else [0]):
            p(f"{k:12s}{j:5d}", " | ".join(f"{m} {10 * np.log10(get('sweep', k, m, 'nmse', j)[0]):6.1f}" for m in list(STYLE)[:-1]))
    p("\ndetection rate in % (public-pilot detector / PilotShield)")
    for k in KINDS:
        p(f"{k:12s}", "  ".join(f"{j}:{100 * get('detect', k, 'Public + recovery', 'alarm', j)[0]:.0f}/{100 * get('detect', k, 'PilotShield', 'alarm', j)[0]:.0f}" for j in jsrs("detect")))
    p("false alarms %:", *[f"{m}: {100 * get('detect', 'none', m, 'alarm')[0]:.2f}" for m in ("Public + recovery", "PilotShield")])
    p("\nnoise power error (dB) -> false alarms %, packets lost %")
    for e in (-1.0, 0.0, .5, 1.0, 1.5):
        p(e, *[f"{100 * get('noise_error', 'none', 'PilotShield', q, opt=dict(n0_error_db=e))[0]:.2f}" for q in ("alarm", "per")])
    p("\nattacker antennas, packets lost %")
    for k in ("barrage", "pilot_spoof"):
        for n in (1, 2, 3, 4):
            p(k, n, *[f"{m} {100 * get('antennas', k, m, 'per', over=dict(n_ant=n))[0]:.1f}" for m in ("Base MMSE", "PilotShield", "Genie")])
    p("\nDoppler, packets lost %")
    for k in ("none", "pilot_spoof"):
        for x in (0.0, .002, .005, .01, .02):
            p(k, x, *[f"{m} {100 * get('doppler', k, m, 'per', opt=dict(doppler=x))[0]:.1f}" for m in ("Base MMSE", "PilotShield")],
              f"alarm {100 * get('doppler', k, 'PilotShield', 'alarm', opt=dict(doppler=x))[0]:.0f}")
    p("\nwideband plain noise without OFDM structure, packets lost %")
    for j in (-5, 0, 5, 10):
        p(j, *[f"{m} {100 * get('raw_noise', 'barrage', m, 'per', j)[0]:.1f}" for m in ("Base MMSE", "PilotShield")])
    M = confusion()
    p("\nconfusion counts (rows true: none,", ", ".join(KINDS) + ")\n", M.astype(int))
    p("correct name over attacked frames: %.2f%%" % (100 * np.trace(M[1:, 1:]) / M[1:].sum()))
    p("\nreceiver time per frame (ms):", D["cost"])
    (OUT.parent / "Results" / "summary.txt").write_text("\n".join(out)) if len(sys.argv) < 2 else None
    print("\n".join(out))


if __name__ == "__main__":
    per_vs_jsr(); headline(); detection(); limits(); tables()
