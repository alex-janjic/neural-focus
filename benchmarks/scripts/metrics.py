"""Objective speech-quality metrics used by the Neural Focus evaluation.

All metrics compare an (already latency-aligned) estimate against the clean reference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy import signal

ROOT = Path(__file__).resolve().parents[2]
SR = 48000


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    ref = ref - ref.mean()
    est = est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    t = a * ref
    e = est - t
    return float(10 * np.log10((np.dot(t, t) + 1e-12) / (np.dot(e, e) + 1e-12)))


def stoi(ref: np.ndarray, est: np.ndarray) -> float:
    from pystoi import stoi as _stoi
    return float(_stoi(ref, est, SR, extended=False))


def pesq_wb(ref: np.ndarray, est: np.ndarray) -> float:
    from pesq import pesq as _pesq
    r = signal.resample_poly(ref, 1, 3)
    e = signal.resample_poly(est, 1, 3)
    try:
        return float(_pesq(16000, r, e, "wb"))
    except Exception:
        return float("nan")


def frame_energies(x: np.ndarray, frame: int = 960) -> np.ndarray:
    n = len(x) // frame
    return np.mean(x[: n * frame].reshape(n, frame) ** 2, axis=1) + 1e-20


def noise_reduction_db(clean: np.ndarray, noisy: np.ndarray, est: np.ndarray) -> float:
    """Energy reduction of the output relative to the input, measured only in frames where
    the clean reference is (near) silent (>35 dB below its loudest frame). NaN if <3 such frames."""
    ec = frame_energies(clean)
    sil = ec < ec.max() * 10 ** (-35 / 10)
    if sil.sum() < 3:
        return float("nan")
    en = frame_energies(noisy)[sil].sum()
    ee = frame_energies(est)[sil].sum()
    return float(10 * np.log10(en / ee))


def hf_ratio_db(clean: np.ndarray, est: np.ndarray) -> float:
    """Energy above 6 kHz of estimate vs clean, in speech-active frames (0 dB = preserved)."""
    sos = signal.butter(8, 6000, "highpass", fs=SR, output="sos")
    ec = frame_energies(clean)
    act = ec > ec.max() * 10 ** (-25 / 10)
    hc = frame_energies(signal.sosfilt(sos, clean))[act].sum()
    he = frame_energies(signal.sosfilt(sos, est))[act].sum()
    return float(10 * np.log10(he / hc))


class Dnsmos:
    """Microsoft DNSMOS P.835 (non-personalized), as in DNS-Challenge/DNSMOS/dnsmos_local.py."""
    INPUT_LENGTH = 9.01
    FS = 16000

    def __init__(self):
        d = ROOT / "benchmarks/cache/dnsmos"
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / "sig_bak_ovr.onnx"), so, providers=["CPUExecutionProvider"])

    @staticmethod
    def _poly(sig, bak, ovr):
        p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
        return p_sig(sig), p_bak(bak), p_ovr(ovr)

    def __call__(self, x48: np.ndarray) -> tuple[float, float, float]:
        audio = signal.resample_poly(x48, 1, 3).astype(np.float32)
        n = int(self.INPUT_LENGTH * self.FS)
        while len(audio) < n:
            audio = np.append(audio, audio)
        hops = max(1, int(np.floor(len(audio) / self.FS) - self.INPUT_LENGTH) + 1)
        res = []
        for i in range(hops):
            seg = audio[i * self.FS : i * self.FS + n]
            if len(seg) < n:
                continue
            o = self.sess.run(None, {"input_1": seg[None, :]})[0][0]
            res.append(self._poly(o[0], o[1], o[2]))
        r = np.mean(np.array(res), axis=0)
        return float(r[0]), float(r[1]), float(r[2])
