# neural focus.

**Real-time AI speech enhancement for your microphone. One knob, fully local.**

Neural Focus is a macOS Audio Unit that removes background noise from speech with a pretrained
neural network: mechanical keyboards, mouse clicks, fans, air conditioning, mains hum, traffic,
office and household noise. It is built for Elgato Wave Link and works in any AU host.

![Neural Focus UI](benchmarks/results/ui_snapshot.png)

- **Real neural enhancement.** DPDFNet-2 (48 kHz, full-band) runs natively on the audio thread.
  It is not a noise gate or spectral subtraction.
- **Your voice stays yours.** No pitch shifting and no generated speech. Voice Focus blends the
  enhanced signal with your latency-aligned original.
- **Private by construction.** 100 % on-device: no network access, accounts, telemetry or
  analytics. The model ships inside the plug-in.

## Quick start (Wave Link)

```bash
./scripts/install.sh --build
```

This bootstraps the pinned dependencies, builds, tests, installs to
`~/Library/Audio/Plug-Ins/Components` and validates. No admin rights are needed.

Then:
1. **Quit Elgato Wave Link completely** and reopen it.
2. On your microphone channel (for example *HyperX QuadCast 2*), click **Effects**.
3. Click **Add effect → Neural Focus → Neural Focus**.
4. The plug-in window opens. Leave **Voice Focus at 75 %** to start, talk, and adjust.
5. Recommended:
   - Turn **off** *Elgato Noise Removal* in the same chain, so two noise removers aren't stacked.
   - If your Wave Link version allows reordering, put Neural Focus first in the chain.

**Recommended settings:** 75 % for calls and streams. 50–60 % if you want more room tone and a
more natural sound. 100 % in very loud environments.

## What the controls do

| Control | Meaning |
|---|---|
| **Voice Focus** (knob and slider) | 0 % = original microphone; 25 % light (noise ≈ −9 dB); 50 % moderate (≈ −19 dB); **75 % strong (≈ −30 dB, default)**; 100 % maximum (model output only). Measured noise reduction: 9 / 18 / 28 / 40 dB. |
| **Power** | Bypass. It crossfades in 20 ms and keeps the same latency, so there is no timing jump. |
| **Input / Output meters** | Measured levels (peak with hold). |
| **"… dB noise removed"** | Measured: energy of the latency-aligned input vs the output over the last 300 ms. |
| **Footer** | Local-processing indicator, model, measured latency, version. Click the version for diagnostics: host block size, inference time, faults. |

## System requirements

- macOS 13 or later on Apple Silicon (arm64). Developed and tested on macOS 27.2 / M5 Max.
- An Audio Unit host: Elgato Wave Link 3.x (verified with 3.5.0), Logic Pro, GarageBand,
  Reaper and others.
- Sample rates 44.1, 48 and 96 kHz; mono or stereo; any block size. A host buffer of ≥128
  samples is recommended.
- About 10 % of one CPU core, about 25 MB of RAM per instance.

## Building from source

Prerequisites: Xcode Command Line Tools (`xcode-select --install`), CMake ≥ 3.22, Ninja, and,
for the one-time model conversion, Python 3.10–3.13 or `uv` (`brew install cmake ninja uv`).

```bash
./scripts/bootstrap.sh     # checks the toolchain; fetches pinned JUCE, GoogleTest, ONNX Runtime (tests only) and the model
./scripts/build.sh         # Release build (./scripts/build.sh debug for Debug)
./scripts/test.sh          # 59 unit/integration tests (add --sanitizers for ASan/UBSan/TSan/leaks)
./scripts/install.sh       # install for the current user
./scripts/validate.sh      # auval -strict + native AU host harness on the installed component
./scripts/benchmark.sh     # performance benchmark + HTML report (--quality, --soak 60, --stress-soak 15)
./scripts/package.sh       # dist/Neural-Focus-1.0.0-macOS-arm64.zip and .pkg
./scripts/uninstall.sh     # remove Neural Focus only
```

All downloads are pinned and SHA-256 verified (`scripts/bootstrap.sh`, `models/manifest.json`).
After installation nothing needs the internet.

## Uninstall

```bash
./scripts/uninstall.sh
```

## How it works

```
mic → (resample to 48 kHz) → 10 ms hops → STFT → DPDFNet-2 neural network → iSTFT
    → (resample back) → latency-aligned blend with the original (Voice Focus) → output
```

The network runs on a small, purpose-built inference engine. It does no memory allocation, takes
no locks and makes no system calls on the audio thread. The engine is validated against ONNX
Runtime and against the model authors' reference algorithm (126 dB SNR match). Details:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Why this model

DeepFilterNet3, DPDFNet-2 and DPDFNet-8 were evaluated on 248 reproducible mixtures: VCTK speech
with DEMAND/ESC-50/synthetic noise at −5…20 dB SNR, reverberation and clean speech.

| Noisy speech (n = 228) | SI-SDR dB | STOI | PESQ | DNSMOS OVRL | Noise removed in pauses |
|---|---|---|---|---|---|
| Unprocessed | 5.83 | 0.859 | 1.51 | 2.37 | – |
| DeepFilterNet3 | 15.79 | 0.920 | 2.72 | 3.13 | 23.4 dB |
| **DPDFNet-2 (selected)** | **16.67** | **0.926** | **2.80** | 3.11 | **39.6 dB** |
| DPDFNet-8 | 16.88 | 0.926 | 2.79 | 3.11 | 41.2 dB |

DPDFNet-2 wins clearly on the noises that matter most for streaming:
- keyboard: +1.1 dB SI-SDR vs DeepFilterNet3
- mains hum: +3.0 dB
- very noisy rooms (−5 dB SNR): +3.1 dB

DPDFNet-8 is not worth its 3× compute. The selected model costs about 20 ms more latency than
DeepFilterNet3. Full analysis: [docs/MODEL_SELECTION.md](docs/MODEL_SELECTION.md).
Listen for yourself: `benchmarks/results/samples/` and `benchmarks/results/report.html`.

## Measured performance (Apple M5 Max)

| | |
|---|---|
| Neural inference per 10 ms hop | mean 0.95 ms, p99 1.31 ms, max 3.5 ms (normal thread) |
| CPU | ≈ 9.4 % of one core (stereo, 48 kHz) |
| Heap allocations on the audio thread | 0 |
| Latency reported to the host (= measured) | 2879 samples = 60.0 ms @ 48 kHz; 2709 = 61.4 ms @ 44.1 kHz; 5918 = 61.6 ms @ 96 kHz |
| Memory | ≈ 25 MB per instance |
| Long-run stability | see [docs/PERFORMANCE.md](docs/PERFORMANCE.md) (60-minute soak, stress soak) |

## Known limitations

- **Latency is 60 ms, above the 50 ms target.** The selected pretrained model has 50 ms of
  intrinsic delay, and hop buffering for arbitrary host block sizes adds up to 10 ms. It is
  reported exactly to the host and is constant across all settings. DeepFilterNet3 would give
  40 ms at somewhat lower quality (see MODEL_SELECTION.md).
- Reverberation is reduced only slightly. Competing talkers (babble) are attenuated, not
  separated. No dereverberation or speaker-separation claims are made.
- Clean speech passes with small changes: PESQ 4.02 at 100 %, 4.10 at 75 %, out of 4.64 for
  the untouched signal. Lower Voice Focus if your room is already quiet.
- Very small host buffers (< 128 samples) can glitch, because the ~1 ms inference runs inside
  one callback every 10 ms.
- Supported rates are 44.1, 48 and 96 kHz. Other rates pass audio through unprocessed.
- Evaluation speech covers two VCTK speakers (one male, one female). Accent and pitch coverage
  is therefore limited.
- The build is ad-hoc signed. `scripts/package.sh` supports Developer ID signing and
  notarization, but no credentials were available, so the artefacts are **not notarized**.

## Privacy

Neural Focus contains no networking code, collects nothing and stores only its two parameter
values in the host session. Model inference is entirely local.

## Licences

Neural Focus is licensed under the **GNU AGPL v3** because it uses JUCE under JUCE's AGPLv3
option. A closed-source distribution would require a commercial JUCE licence. The DPDFNet model
and code are Apache-2.0 (Ceva Inc.). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for all
components, datasets and attributions.

## Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md). The most common fix: quit Wave Link
completely and reopen it after installing.
