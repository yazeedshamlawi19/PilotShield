# PilotShield

**Keyed pilots, attack diagnosis and spatial recovery for secure channel estimation in MIMO-OFDM systems.**

![Graphical abstract](Figures/graphical_abstract.png)

Wi-Fi, 4G and 5G receivers estimate the radio channel from *pilots*: reference
symbols whose positions and values are published in the standard. An attacker
can jam them, null them, or replay them so the receiver adopts a fake channel
without raising any alarm. PilotShield hides the pilots with a shared key,
detects the attack, names it (6 types) and recovers the data with the spare
receive antennas.

It is built on top of
[just1nGH/MIMO-OFDM-Channel-Estimation](https://github.com/just1nGH/MIMO-OFDM-Channel-Estimation)
(LS and MMSE channel estimation for MIMO-OFDM, MATLAB). That project trusts every
pilot. Its estimators are re-implemented here in Python as the baseline, for any
channel length (the original builds its training matrix for two taps only).
No code was copied.

> Course project — Wireless Communication Systems and Security, An-Najah National University.
> Yazeed Shamlawi (12429535). Course Instructor: Dr. Jehad Hamamreh.
> Paper: [`Final/Yazeed_Moayed_Shamlawi.pdf`](Final/Yazeed_Moayed_Shamlawi.pdf) · Slides: [`Final/PilotShield_Presentation.pptx`](Final/PilotShield_Presentation.pptx)

## Results at a glance

Packets delivered with the attacker as strong as the signal (JSR 0 dB, SNR 15 dB,
2×4 MIMO, 3 seeds × 50 frames × 8 packets, mean ± std):

| Attack | Standard receiver (base) | Secret pilots only | Secret pilots + excision | **PilotShield** |
|---|---|---|---|---|
| None | 100% | 100% | 100% | **100%** |
| Pilot jamming | 72.4 ± 5.4% | 1.7 ± 1.4% | 4.3 ± 1.4% | **100%** |
| Pilot spoofing | 0.8 ± 0.7% | 1.4 ± 1.4% | 5.5 ± 0.4% | **100%** |
| Pilot nulling | 0% | 100% | 100% | **100%** |
| Partial-band jamming | 1.4 ± 0.3% | 1.3 ± 0.5% | 4.4 ± 1.8% | **99.6 ± 0.5%** |
| Wideband jamming | 8.4 ± 4.2% | 7.1 ± 2.6% | 5.3 ± 2.2% | **100%** |
| Leaked pilot key | 74.4 ± 1.8% | 74.0 ± 3.0% | 42.3 ± 5.1% | **100%** |

- **0** false alarms in 6,000 clean frames.
- Every attack detected in 100% of frames from JSR −15 dB; the attack is named correctly in **97.4%** of attacked frames.
- With public pilots the same detector catches **0%** of spoofing at any power.
- Full tables: [`Results/summary.txt`](Results/summary.txt). Raw data: [`Results/results.json`](Results/results.json).

![Packets lost vs attacker power](Figures/per_vs_jsr.png)

## Live lab

![Dashboard during pilot spoofing](Screenshots/S4.png)

Five containers exchange real time-domain OFDM samples over an isolated Docker network:

```
 Alice (patient monitor) --IQ--+                  +--> standard receiver --+
   ECG, coding, 2-ant. OFDM    |                  |                        +--> dashboard :8080
                               +--> Air --IQ--> Bob (4 antennas)           |
 Eve (attacker, no key) --IQ---+   fading,        +--> PilotShield --------+
                                   noise
```

Only Alice and Bob receive the pilot key (a Docker secret). Each frame is sent
with public and with keyed pilots and decoded by both receivers, so the
comparison is always on the same air.

## Quick start

Requirements: Linux with Docker Engine and the Docker Compose plugin
(on Ubuntu 24.04: `sudo apt install docker.io docker-compose-v2`).

```bash
cd Code
bash start.sh                        # creates a fresh key, builds, starts the 5 containers
# open http://localhost:8080 and press an attack button
bash attack.sh pilot_spoof 0         # same from the terminal: kind, JSR in dB
docker compose logs -f bob           # one explained line per frame
docker compose run --rm tests        # 23 unit tests
docker compose down
```

Attacks available to Eve: `none`, `pilot_jam`, `pilot_spoof`, `hopping`, `barrage`.

## Reproduce the experiments

```bash
cd Code
docker compose run --rm experiments                                            # full run, 40–60 minutes
docker compose run --rm experiments python experiments/run.py --quick          # a few minutes
docker compose run --rm -e FIGURES_DIR=/results/figures experiments \
        python experiments/figures.py /results/results.json                    # figures and tables
```

Seeds are fixed and every receiver sees the same channel, noise and attacker,
so the numbers above are regenerated exactly.

## How it works

1. **Hide.** HMAC-SHA256(key, frame number) picks one secret subcarrier in every block of 8 and secret QPSK pilot values.
2. **Detect.** Without an attack, the residual of the least-squares pilot fit follows an exact Gamma law; the alarm is its 1% quantile plus a 1 dB margin for noise-level error.
3. **Diagnose.** With 4 receive antennas and 2 streams, projecting each received vector on the 2 spare dimensions removes the user's signal whatever the data is; what remains is interference. Where it sits names the attack: public pilot tones (jamming / spoofing / nulling), scattered tones (partial-band), everywhere (wideband), or the secret pilots (leaked key).
4. **Recover.** Learn the interference covariance from the hit pilots, re-estimate the channel by generalized least squares, equalize with an interference-aware MMSE filter that nulls the attacker, and weight the soft bits by the resulting SINR.

## Project structure

| Path | Content |
|---|---|
| `Code/pilotshield/` | the method: pilots, OFDM modem, channel, coding, attacks, baselines, receiver (pure logic, no network) |
| `Code/lab/` | the live lab: alice, bob, eve, air, console and the dashboard |
| `Code/experiments/` | experiment harness, figures and diagrams |
| `Code/tests/` | 23 unit tests, including the "must not fire" cases |
| `Code/config.yaml` | every parameter |
| `Results/` | raw results and summary tables |
| `Figures/` | all figures (PDF and PNG) |
| `Screenshots/` | proof-of-execution screenshots S1–S7 |
| `LaTeX/` | paper source (IEEE template) |
| `Final/` | paper PDF and presentation |

## Limitations

- The radio channel is simulated (Rayleigh multipath) and synchronization is assumed perfect; no SDR hardware was used.
- The channel is assumed constant within a frame: at a Doppler-symbol product of 0.02 (~86 km/h at 3.5 GHz), 32% of packets are lost under spoofing.
- If the key leaks and the attacker is 15 dB stronger than the signal, 19% of packets are lost (the attack is still named, so the key can be changed).
- The Python receiver needs 4.7 ms per clean frame and about 124 ms under attack; it is a research prototype, not a real-time modem.
- Key agreement is not covered, and a pilot key protects the channel estimate only; data still need normal encryption.

## Related work

Pilot jamming and nulling: Clancy (ICC 2011). Jammed-pilot excision: Han et al. (IEEE TVT 2008).
MIMO jammer cancellation: Yan et al. (IEEE TIFS 2016). Pilot spoofing: Zhou et al. (IEEE TWC 2012), Tugnait (ICASSP 2017).
Full list in [`References/references.bib`](References/references.bib).

## License

MIT
