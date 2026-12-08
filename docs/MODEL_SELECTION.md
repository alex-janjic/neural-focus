# Model selection

**Selected: DPDFNet-2 48 kHz HR** (Ceva-IP, Apache-2.0), executed natively by the Neural Focus
allocation-free graph executor.

All numbers in this document were measured on this machine with the scripts in
`benchmarks/scripts/`. Raw per-item results: `benchmarks/results/metrics_<system>.csv`.
Aggregates: `benchmarks/results/summary.json`. Readable report: `benchmarks/results/report.html`.

## Candidates

| Candidate | Source / version | Licence (code / weights) | Streaming form |
|---|---|---|---|
| DeepFilterNet3 | v0.5.6, official `deep-filter` binary (tract pulsed streaming) | MIT or Apache-2.0 / same | 3 ONNX graphs without exposed state; streaming needs tract or a re-export |
| DPDFNet-2 48 kHz HR | HF `Ceva-IP/DPDFNet` @ `dd6818d0`, `onnx/dpdfnet2_48khz_hr.onnx` | Apache-2.0 / Apache-2.0 | single stateful one-frame ONNX graph |
| DPDFNet-8 48 kHz HR | same revision, `onnx/dpdfnet8_48khz_hr.onnx` | Apache-2.0 / Apache-2.0 | single stateful one-frame ONNX graph |

No model was trained. DPDFNet was run through its official streaming algorithm
(`benchmarks/scripts/reference.py`, a line-for-line port of `real_time_demo.py` on ONNX
Runtime), and DeepFilterNet3 through its official Rust binary with delay compensation (`-D`)
and default (always-on) thresholds.

## Evaluation set

`benchmarks/scripts/make_dataset.py` (seeded, reproducible, 248 items at 48 kHz):

- Clean speech: 16 utterances (8 male p232, 8 female p257) from the Valentini/VCTK clean test
  set (CC BY 4.0). Two speakers is a limitation: the accent/pitch range is narrower than
  real-world use.
- Noise at −5, 0, 5, 10 and 20 dB SNR, four items per condition:
  - mechanical keyboard and mouse clicks (ESC-50)
  - office, traffic, kitchen, living room and cafeteria babble (DEMAND)
  - white and pink noise
  - computer fan (synthetic blade-pass tones + air noise)
  - 50 Hz mains hum with harmonics
- 8 reverberant items (T60 0.4 / 0.8 s, half with office noise), 4 abrupt noise-onset items,
  16 clean items at −40 / −26 / −14 dBFS (quiet, normal and loud speech).

Metrics: SI-SDR, STOI, PESQ-WB (ITU P.862.2 via `pesq`), DNSMOS P.835 (SIG/BAK/OVRL),
noise reduction in speech-free frames, and >6 kHz energy in speech frames relative to clean
(high-frequency preservation).

## Results: all noisy items (n = 228)

| System | SI-SDR dB | STOI | PESQ | DNSMOS SIG | BAK | OVRL | Noise reduction dB | >6 kHz dB |
|---|---|---|---|---|---|---|---|---|
| Unprocessed | 5.83 | 0.859 | 1.51 | 3.06 | 2.67 | 2.37 | 0.0 | +7.42 |
| DeepFilterNet3 | 15.79 | 0.920 | 2.72 | **3.40** | 4.06 | **3.13** | 23.4 | −2.65 |
| **DPDFNet-2** | 16.67 | **0.926** | **2.80** | 3.35 | **4.10** | 3.11 | 39.6 | −2.56 |
| DPDFNet-8 | **16.88** | **0.926** | 2.79 | 3.34 | **4.10** | 3.11 | **41.2** | −2.57 |

## Results: already-clean speech (n = 16): does enhancement harm it?

| System | SI-SDR dB | PESQ | DNSMOS OVRL | >6 kHz dB |
|---|---|---|---|---|
| Unprocessed | ∞ (identity) | 4.64 | 3.22 | 0.00 |
| DeepFilterNet3 | **33.49** | 3.95 | 3.18 | −0.27 |
| **DPDFNet-2** | 22.52 | **4.02** | **3.29** | **−0.10** |
| DPDFNet-8 | 22.56 | 3.93 | 3.24 | −0.06 |

All three modify clean speech slightly. DPDFNet keeps more high-frequency energy and scores
higher on PESQ/DNSMOS. DeepFilterNet3 has a higher SI-SDR, i.e. it changes the waveform less.
Neural Focus's default 75 % strength raises clean-speech PESQ to 4.10 (25 %: 4.47).

## Results per condition: SI-SDR dB / PESQ

| Condition | DeepFilterNet3 | DPDFNet-2 | DPDFNet-8 |
|---|---|---|---|
| keyboard | 16.6 / 2.66 | 17.7 / 2.85 | 17.9 / 2.88 |
| mouse clicks | 18.8 / 2.96 | 18.5 / 3.15 | 19.0 / 3.23 |
| mains hum | 12.3 / 2.65 | 15.3 / 3.11 | 15.6 / 3.21 |
| fan | 14.6 / 2.71 | 15.4 / 2.68 | 15.5 / 2.57 |
| office | 20.4 / 3.36 | 21.4 / 3.47 | 21.4 / 3.40 |
| traffic | 16.2 / 2.72 | 16.2 / 2.72 | 16.3 / 2.69 |
| cafeteria (babble) | 13.4 / 2.25 | 14.2 / 2.31 | 14.6 / 2.26 |
| kitchen | 19.3 / 3.16 | 19.6 / 3.22 | 19.6 / 3.20 |
| living room | 15.8 / 2.69 | 16.5 / 2.75 | 17.0 / 2.76 |
| pink | 12.1 / 2.38 | 15.3 / 2.33 | 15.3 / 2.27 |
| white | 17.6 / 2.54 | 17.4 / 2.49 | 17.5 / 2.45 |
| reverb (input 5.0 / 1.51) | 6.4 / 2.02 | 5.6 / 1.70 | 5.7 / 1.70 |
| reverb + office (input 2.5 / 1.42) | 5.1 / 1.96 | 4.7 / 1.83 | 4.8 / 1.84 |
| abrupt onset | 18.3 / 3.37 | 19.7 / 3.43 | 19.9 / 3.52 |
| SNR −5 dB | 9.3 / 1.90 | 12.4 / 2.09 | 12.9 / 2.12 |
| SNR 0 dB | 13.2 / 2.25 | 15.0 / 2.45 | 15.2 / 2.43 |
| SNR 5 dB | 16.3 / 2.75 | 17.3 / 2.83 | 17.5 / 2.83 |
| SNR 10 dB | 18.6 / 3.14 | 19.0 / 3.19 | 19.2 / 3.20 |
| SNR 20 dB | 23.1 / 3.63 | 21.4 / 3.57 | 21.4 / 3.47 |

**Reverberation:** neither model removes much reverberation; DeepFilterNet3 is slightly better.
Neural Focus therefore makes **no dereverberation claim**. **Competing speakers:** cafeteria
babble is attenuated but not separated, so no speaker-separation claim is made either.

## Latency, compute, integration

| | DeepFilterNet3 | DPDFNet-2 | DPDFNet-8 |
|---|---|---|---|
| Hop-synchronous latency | 30 ms | 50 ms | 50 ms |
| Latency with arbitrary host blocks (+ 479 samples hop buffering) | 40 ms | **60 ms** | 60 ms |
| Native inference per 10 ms hop (M5 Max, one core, measured) | not integrated | **0.95 ms** | ≈ 3.1 ms (before optimisation) |
| Published MACs/s | 0.35 G | 2.42 G | 7.17 G |
| Streaming integration | needs re-export of state or tract | ready-made stateful graph | ready-made stateful graph |

## Decision

DPDFNet-2 was selected because it gives the best overall balance:

1. **Quality on the target noises.** It beats DeepFilterNet3 on the noises named in the brief:
   - mechanical keyboard: +1.1 dB SI-SDR, +0.19 PESQ
   - mains hum: +3.0 dB, +0.46
   - office noise
   - very noisy input (−5 dB SNR: +3.1 dB, +0.19 PESQ)

   It also removes far more residual noise in pauses (39.6 vs 23.4 dB), which is what a
   "voice focus" user hears first. Clean speech keeps more high-frequency detail.
2. **DPDFNet-8 buys almost nothing.** It gains +0.2 dB SI-SDR and −0.01 PESQ for ~3× the
   compute, so the smaller model is the right real-time choice.
3. **Real-time engineering.** The published graph is already stateful and single-frame. That
   made a bit-exact native port possible (validated at 126 dB SNR against the reference), and
   the port runs with zero heap allocations on the audio thread.
4. **Licensing.** Code and weights are both Apache-2.0, with no non-commercial clause.

**Cost: 20 ms more latency than DeepFilterNet3.** Neural Focus has a total latency of 60.0 ms at
48 kHz (61.4 ms at 44.1 kHz, 61.6 ms at 96 kHz). That misses the brief's 50 ms target maximum.
The extra time is inherent to the pretrained network: 40 ms of in-graph lookahead/delay, plus the
10 ms analysis hop, plus up to 10 ms of hop buffering that any STFT model needs when host blocks
are arbitrary. It cannot be reduced without changing or retraining the model. DeepFilterNet3
would reach 40 ms with somewhat lower quality on this set. This trade-off is recorded as a
known limitation in the README. If latency matters more than suppression quality for a use case
(e.g. live self-monitoring), DeepFilterNet3 is the documented alternative.
