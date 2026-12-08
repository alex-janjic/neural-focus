#!/usr/bin/env python3
"""Build the reproducible Neural Focus evaluation set.

Clean speech : Valentini-Botinhao clean test set (VCTK speakers p232 male, p257 female),
               48 kHz, CC BY 4.0. https://doi.org/10.7488/ds/2117
Noise        : DEMAND (CC BY-SA 3.0, 48 kHz) office / traffic / kitchen / living room / cafeteria,
               ESC-50 (CC BY-NC 3.0, evaluation only) keyboard typing + mouse clicks,
               plus deterministic synthetic white / pink / fan / mains hum and synthetic room reverb.

Everything is seeded; re-running produces bit-identical WAVs. Mixtures are written to
benchmarks/datasets/work/{clean,noisy}/ with a manifest.json describing every item.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "benchmarks/datasets/raw"
WORK = ROOT / "benchmarks/datasets/work"
SR = 48000
SEED = 20261207

SNRS = [-5, 0, 5, 10, 20]
UTTS_PER_CONDITION = 4
N_CLEAN_UTTS = 16


def read_zip_wav(zf: zipfile.ZipFile, name: str) -> tuple[np.ndarray, int]:
    with zf.open(name) as f:
        data, sr = sf.read(io.BytesIO(f.read()), dtype="float64", always_2d=True)
    return data[:, 0], sr


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    g = np.gcd(sr_in, sr_out)
    return signal.resample_poly(x, sr_out // g, sr_in // g)


def active_rms(x: np.ndarray) -> float:
    """RMS over the active (top-energy) 20 ms frames, a simple ITU-P.56-like active level."""
    frame = SR // 50
    n = len(x) // frame
    if n == 0:
        return float(np.sqrt(np.mean(x**2) + 1e-20))
    e = np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1)
    thr = np.max(e) * 10 ** (-40 / 10)
    act = e[e > thr]
    return float(np.sqrt(np.mean(act) + 1e-20))


def load_clean(rng: np.random.Generator) -> list[tuple[str, np.ndarray]]:
    zf = zipfile.ZipFile(RAW / "clean_testset_wav.zip")
    names = sorted(n for n in zf.namelist() if n.endswith(".wav") and "__MACOSX" not in n)
    out = []
    for spk in ("p232", "p257"):
        cand = [n for n in names if Path(n).name.startswith(spk)]
        # prefer utterances of 2.5-6 s for meaningful STOI/PESQ
        picked = []
        for n in rng.permutation(cand):
            x, sr = read_zip_wav(zf, n)
            assert sr == SR, (n, sr)
            if 2.5 * SR <= len(x) <= 6.0 * SR:
                picked.append((Path(n).stem, x))
            if len(picked) == N_CLEAN_UTTS // 2:
                break
        out += picked
    return out


def load_demand(env: str) -> np.ndarray:
    zf = zipfile.ZipFile(RAW / f"{env}_48k.zip")
    ch = sorted(n for n in zf.namelist() if n.endswith("ch01.wav"))[0]
    x, sr = read_zip_wav(zf, ch)
    assert sr == SR
    return x


def load_esc50(category: str) -> np.ndarray:
    zf = zipfile.ZipFile(RAW / "esc50.zip")
    meta_name = [n for n in zf.namelist() if n.endswith("meta/esc50.csv")][0]
    rows = list(csv.DictReader(io.TextIOWrapper(zf.open(meta_name))))
    files = sorted(r["filename"] for r in rows if r["category"] == category)
    audio_prefix = meta_name.replace("meta/esc50.csv", "audio/")
    parts = []
    for fn in files:
        x, sr = read_zip_wav(zf, audio_prefix + fn)
        x = resample(x, sr, SR)
        if np.max(np.abs(x)) > 1e-4:
            parts.append(x / (active_rms(x) + 1e-9))
    return np.concatenate(parts)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    f = np.fft.rfft(w)
    k = np.arange(len(f))
    k[0] = 1
    return np.fft.irfft(f / np.sqrt(k), n)


def fan(n: int, rng: np.random.Generator) -> np.ndarray:
    """Computer fan: low-passed broadband airflow + blade-pass tone at ~220 Hz with harmonics,
    slow speed wobble. Deterministic synthesis."""
    t = np.arange(n) / SR
    air = signal.lfilter(*signal.butter(2, 1800 / (SR / 2)), pink(n, rng))
    f0 = 220 * (1 + 0.01 * np.sin(2 * np.pi * 0.3 * t))
    ph = 2 * np.pi * np.cumsum(f0) / SR
    tone = sum((0.5 / k) * np.sin(k * ph) for k in range(1, 6))
    air /= np.std(air)
    tone /= np.std(tone)
    return air + 0.35 * tone


def hum(n: int, rng: np.random.Generator) -> np.ndarray:
    """Mains hum / ground-loop buzz: 50 Hz with odd-dominant harmonics up to 1 kHz."""
    t = np.arange(n) / SR
    x = np.zeros(n)
    for k in range(1, 21):
        amp = (1.0 if k % 2 else 0.35) / k**0.7
        x += amp * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 2 * np.pi))
    return x + 0.02 * rng.standard_normal(n)


def rir(rng: np.random.Generator, t60: float = 0.6) -> np.ndarray:
    """Synthetic room impulse response: direct path + exponentially decaying diffuse tail."""
    n = int(t60 * SR * 1.2)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / t60)
    tail = signal.lfilter(*signal.butter(1, 6000 / (SR / 2)), tail)
    h = 0.35 * tail / np.sqrt(np.sum(tail**2))
    pre = int(0.004 * SR)
    h[:pre] = 0
    h[0] = 1.0
    return h


def segment(noise: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / len(noise))) + 1)
    s = int(rng.integers(0, len(noise) - n))
    return noise[s : s + n].copy()


def main() -> int:
    rng = np.random.default_rng(SEED)
    for d in ("clean", "noisy"):
        (WORK / d).mkdir(parents=True, exist_ok=True)

    clean = load_clean(rng)
    print(f"loaded {len(clean)} clean utterances")
    long_n = 60 * SR
    noises: dict[str, np.ndarray] = {
        "office": load_demand("OOFFICE"),
        "traffic": load_demand("STRAFFIC"),
        "kitchen": load_demand("DKITCHEN"),
        "livingroom": load_demand("DLIVING"),
        "cafeteria": load_demand("PCAFETER"),
        "keyboard": load_esc50("keyboard_typing"),
        "mouseclick": load_esc50("mouse_click"),
        "white": rng.standard_normal(long_n),
        "pink": pink(long_n, rng),
        "fan": fan(long_n, rng),
        "hum": hum(long_n, rng),
    }

    manifest = []
    target_level_db = -26.0

    def write(item_id, clean_x, noisy_x, meta):
        peak = max(np.max(np.abs(noisy_x)), np.max(np.abs(clean_x)))
        g = 1.0 if peak < 0.99 else 0.99 / peak
        sf.write(WORK / "clean" / f"{item_id}.wav", (clean_x * g).astype(np.float32), SR, subtype="FLOAT")
        sf.write(WORK / "noisy" / f"{item_id}.wav", (noisy_x * g).astype(np.float32), SR, subtype="FLOAT")
        manifest.append({"id": item_id, **meta})

    def norm(x, db):
        return x * (10 ** (db / 20) / active_rms(x))

    # 1) clean speech untouched (does the model harm already-clean audio?), at three levels
    for i, (name, x) in enumerate(clean):
        lvl = [-26.0, -40.0, -14.0][i % 3]
        xc = norm(x, lvl)
        write(f"clean_{name}_lvl{int(-lvl)}", xc, xc, {"noise": "none", "snr": None, "level_db": lvl, "utt": name})

    # 2) additive noise at multiple SNRs
    for noise_name, nz in noises.items():
        for snr in SNRS:
            for k in range(UTTS_PER_CONDITION):
                name, x = clean[int(rng.integers(0, len(clean)))]
                xc = norm(x, target_level_db)
                n = segment(nz, len(xc), rng)
                n = n * (active_rms(xc) / (np.sqrt(np.mean(n**2)) + 1e-12)) * 10 ** (-snr / 20)
                write(f"{noise_name}_snr{snr:+d}_{k}_{name}", xc, xc + n,
                      {"noise": noise_name, "snr": snr, "level_db": target_level_db, "utt": name})

    # 3) reverberation (target = dry speech) with and without background noise
    for k in range(8):
        name, x = clean[int(rng.integers(0, len(clean)))]
        xc = norm(x, target_level_db)
        h = rir(rng, t60=[0.4, 0.8][k % 2])
        rev = signal.fftconvolve(xc, h)[: len(xc)]
        noisy = rev.copy()
        snr = None
        if k >= 4:
            snr = 10
            n = segment(noises["office"], len(xc), rng)
            noisy = rev + n * (active_rms(rev) / (np.sqrt(np.mean(n**2)) + 1e-12)) * 10 ** (-snr / 20)
        write(f"reverb_t60{[0.4, 0.8][k % 2]}_{k}_{name}", xc, noisy,
              {"noise": "reverb" if snr is None else "reverb+office", "snr": snr, "level_db": target_level_db, "utt": name})

    # 4) abrupt noise onset (noise starts mid-utterance)
    for k in range(4):
        name, x = clean[int(rng.integers(0, len(clean)))]
        xc = norm(x, target_level_db)
        n = segment(noises["keyboard" if k % 2 else "fan"], len(xc), rng)
        n = n * (active_rms(xc) / (np.sqrt(np.mean(n**2)) + 1e-12)) * 10 ** (-5 / 20)
        n[: len(n) // 2] = 0
        write(f"onset_{k}_{name}", xc, xc + n, {"noise": "onset", "snr": 5, "level_db": target_level_db, "utt": name})

    (WORK / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {len(manifest)} items to {WORK}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
