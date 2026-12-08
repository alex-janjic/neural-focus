#!/usr/bin/env python3
"""Run candidate enhancers over the evaluation set and compute objective metrics.

usage: evaluate.py [--systems noisy,df3,dpdfnet2,dpdfnet8,native] [--jobs N]

Enhanced audio is cached in benchmarks/cache/enhanced/<system>/; per-item metrics go to
benchmarks/results/metrics_<system>.csv and an aggregate to benchmarks/results/summary.json.
The `native[NN]` systems are the Neural Focus C++ engine (build/release/nf_render) at NN % strength (default 100).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import metrics as M  # noqa: E402
import reference as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "benchmarks/datasets/work"
CACHE = ROOT / "benchmarks/cache/enhanced"
RESULTS = ROOT / "benchmarks/results"
MODELS = ROOT / "benchmarks/cache/models"


def enhance_system(system: str, items: list[dict]) -> None:
    out = CACHE / system
    out.mkdir(parents=True, exist_ok=True)
    todo = [it for it in items if not (out / f"{it['id']}.wav").exists()]
    if not todo:
        return
    print(f"[{system}] enhancing {len(todo)} files", flush=True)
    if system == "noisy":
        for it in todo:
            x, _ = sf.read(WORK / "noisy" / f"{it['id']}.wav", dtype="float32")
            sf.write(out / f"{it['id']}.wav", x, M.SR, subtype="FLOAT")
    elif system == "df3":
        R.df3_enhance_batch([WORK / "noisy" / f"{it['id']}.wav" for it in todo], out)
    elif system.startswith("dpdfnet"):
        with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
            list(ex.map(_dpdfnet_one, [(system, it["id"]) for it in todo], chunksize=4))
    elif system.startswith("native"):
        # native / native75 / native50 ...: the production C++ engine at the given strength
        strength = int(system[6:] or 100) / 100.0
        exe = ROOT / "build/release/nf_render"
        files = [str(WORK / "noisy" / f"{it['id']}.wav") for it in todo]
        for i in range(0, len(files), 64):
            subprocess.run([str(exe), "--out-dir", str(out), "--strength", str(strength), *files[i:i + 64]],
                           check=True, capture_output=True)
    else:
        raise SystemExit(f"unknown system {system}")


def _dpdfnet_one(args):
    system, item_id = args
    model = MODELS / f"{system}_48khz_hr.onnx"
    eng = R.DpdfnetStream(model)
    x, _ = sf.read(WORK / "noisy" / f"{item_id}.wav", dtype="float32")
    y = eng.process(x, align=True)
    sf.write(CACHE / system / f"{item_id}.wav", y, M.SR, subtype="FLOAT")


_dns = None


def _metrics_one(args):
    global _dns
    system, it = args
    if _dns is None:
        _dns = M.Dnsmos()
    c, _ = sf.read(WORK / "clean" / f"{it['id']}.wav", dtype="float64")
    n, _ = sf.read(WORK / "noisy" / f"{it['id']}.wav", dtype="float64")
    e, _ = sf.read(CACHE / system / f"{it['id']}.wav", dtype="float64")
    e = e[: len(c)]
    if len(e) < len(c):
        e = np.pad(e, (0, len(c) - len(e)))
    sig, bak, ovr = _dns(e)
    return {
        "id": it["id"], "noise": it["noise"], "snr": it["snr"],
        "si_sdr": M.si_sdr(c, e), "stoi": M.stoi(c, e), "pesq_wb": M.pesq_wb(c, e),
        "dnsmos_sig": sig, "dnsmos_bak": bak, "dnsmos_ovrl": ovr,
        "noise_reduction_db": M.noise_reduction_db(c, n, e) if it["noise"] != "none" else float("nan"),
        "hf_ratio_db": M.hf_ratio_db(c, e),
        "peak": float(np.max(np.abs(e))),
        "finite": bool(np.all(np.isfinite(e))),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = ["si_sdr", "stoi", "pesq_wb", "dnsmos_sig", "dnsmos_bak", "dnsmos_ovrl", "noise_reduction_db", "hf_ratio_db"]

    def agg(sel):
        return {k: float(np.nanmean([r[k] for r in sel])) if sel else float("nan") for k in keys} | {"n": len(sel)}

    out = {"all_noisy": agg([r for r in rows if r["noise"] != "none"]),
           "clean_only": agg([r for r in rows if r["noise"] == "none"])}
    for noise in sorted({r["noise"] for r in rows}):
        out[f"noise:{noise}"] = agg([r for r in rows if r["noise"] == noise])
    for snr in sorted({r["snr"] for r in rows if r["snr"] is not None}):
        out[f"snr:{snr}"] = agg([r for r in rows if r["snr"] == snr and r["noise"] not in ("reverb", "reverb+office", "onset")])
    out["all_finite"] = all(r["finite"] for r in rows)
    out["max_peak"] = max(r["peak"] for r in rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="noisy,df3,dpdfnet2,dpdfnet8")
    ap.add_argument("--jobs", type=int, default=min(14, os.cpu_count() or 4))
    a = ap.parse_args()
    items = json.loads((WORK / "manifest.json").read_text())
    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for system in a.systems.split(","):
        enhance_system(system, items)
        with ProcessPoolExecutor(max_workers=a.jobs) as ex:
            rows = list(ex.map(_metrics_one, [(system, it) for it in items], chunksize=4))
        with open(RESULTS / f"metrics_{system}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        summary[system] = aggregate(rows)
        s = summary[system]
        print(f"[{system}] noisy-set: SI-SDR {s['all_noisy']['si_sdr']:.2f} STOI {s['all_noisy']['stoi']:.3f} "
              f"PESQ {s['all_noisy']['pesq_wb']:.2f} OVRL {s['all_noisy']['dnsmos_ovrl']:.2f} "
              f"NR {s['all_noisy']['noise_reduction_db']:.1f} dB | clean-set: SI-SDR {s['clean_only']['si_sdr']:.2f} "
              f"PESQ {s['clean_only']['pesq_wb']:.2f} HF {s['clean_only']['hf_ratio_db']:.2f} dB", flush=True)
        summary_path.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
