#!/usr/bin/env python3
"""Reference (offline, Python) streaming inference for candidate models.

dpdfnet*: exact causal streaming loop of the official real_time_demo.py (Ceva-IP/DPDFNet),
          driven through ONNX Runtime one 480-sample hop at a time. Output is delayed by
          2400 samples (50 ms) relative to the input; `align=True` removes that delay.
df3     : official DeepFilterNet 0.5.6 `deep-filter` Rust binary (tract streaming), with delay
          compensation (-D).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
SR = 48000
HOP = 480
NFFT = 960
DPDFNET_LATENCY = 2400  # measured & derived: 1 hop framing + 4 hops in-graph


def vorbis_window(n: int = NFFT) -> np.ndarray:
    i = np.arange(n)
    return np.sin(0.5 * np.pi * np.sin(np.pi * (i + 0.5) / n) ** 2).astype(np.float32)


def dpdfnet_initial_state(sess: ort.InferenceSession) -> np.ndarray:
    meta = sess.get_modelmeta().custom_metadata_map
    size = sess.get_inputs()[1].shape[0]
    st = np.zeros(size, dtype=np.float32)
    erb = np.array([float(v) for v in meta["erb_norm_init"].split(",")], dtype=np.float32)
    spec = np.array([float(v) for v in meta["spec_norm_init"].split(",")], dtype=np.float32)
    st[: len(erb)] = erb
    st[len(erb) : len(erb) + len(spec)] = spec
    return st


class DpdfnetStream:
    def __init__(self, onnx_path: Path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.win = vorbis_window()
        self.reset()

    def reset(self):
        self.state = dpdfnet_initial_state(self.sess)
        self.in_buf = np.zeros(NFFT, dtype=np.float32)
        self.ola = np.zeros(NFFT, dtype=np.float32)

    def process_hop(self, hop: np.ndarray) -> np.ndarray:
        self.in_buf[:-HOP] = self.in_buf[HOP:]
        self.in_buf[-HOP:] = hop
        spec = np.fft.rfft(self.in_buf * self.win)
        x = np.stack([spec.real, spec.imag], -1).astype(np.float32)[None, None]
        y, self.state = self.sess.run(None, {"spec": x, "state_in": self.state})
        ys = y[0, 0, :, 0] + 1j * y[0, 0, :, 1]
        frame = np.fft.irfft(ys, NFFT).astype(np.float32) * self.win
        self.ola[:-HOP] = self.ola[HOP:]
        self.ola[-HOP:] = 0
        self.ola += frame
        return self.ola[:HOP].copy()

    def process(self, x: np.ndarray, align: bool = True) -> np.ndarray:
        self.reset()
        n = len(x)
        pad = DPDFNET_LATENCY if align else 0
        xp = np.concatenate([x.astype(np.float32), np.zeros(pad + HOP, dtype=np.float32)])
        nh = int(np.ceil((n + pad) / HOP))
        out = np.concatenate([self.process_hop(xp[i * HOP : (i + 1) * HOP]) for i in range(nh)])
        return out[pad : pad + n] if align else out[:n]


def df3_enhance(x: np.ndarray, atten_lim_db: float | None = None) -> np.ndarray:
    exe = ROOT / "third_party/reference/deep-filter"
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.wav"
        sf.write(inp, x.astype(np.float32), SR, subtype="FLOAT")
        cmd = [str(exe), "-D", "-o", str(Path(td) / "out"), str(inp)]
        if atten_lim_db is not None:
            cmd += ["-a", str(atten_lim_db)]
        subprocess.run(cmd, check=True, capture_output=True)
        y, sr = sf.read(Path(td) / "out" / "in.wav", dtype="float32")
    assert sr == SR
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def df3_enhance_batch(files: list[Path], out_dir: Path) -> None:
    """Run the deep-filter binary once over many files (much faster than per-file)."""
    exe = ROOT / "third_party/reference/deep-filter"
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(files), 64):
        subprocess.run([str(exe), "-D", "-o", str(out_dir), *map(str, files[i : i + 64])],
                       check=True, capture_output=True)
