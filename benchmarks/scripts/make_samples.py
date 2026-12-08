#!/usr/bin/env python3
"""Copy representative before/after pairs into benchmarks/results/samples/ (16-bit WAV).

For each scenario: *_1_noisy.wav (input), *_2_neural_focus_75.wav (default setting),
*_3_neural_focus_100.wav (maximum), *_4_deepfilternet3.wav (evaluated alternative),
*_5_clean_reference.wav. All files are latency-aligned and level-identical (no normalisation).
"""
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "benchmarks/datasets/work"
CACHE = ROOT / "benchmarks/cache/enhanced"
OUT = ROOT / "benchmarks/results/samples"

SCENARIOS = [
    ("keyboard", 0), ("keyboard", 5), ("mouseclick", 5), ("fan", 0), ("hum", 5), ("traffic", 0),
    ("office", 5), ("cafeteria", 5), ("kitchen", 0), ("pink", -5), ("reverb", None), ("none", None),
]


def main():
    items = json.loads((WORK / "manifest.json").read_text())
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    index = []
    for noise, snr in SCENARIOS:
        it = next(i for i in items if i["noise"] == noise and (snr is None or i["snr"] == snr)
                  and (noise != "none" or i["level_db"] == -26.0))
        tag = f"{noise}" + (f"_snr{snr:+d}" if snr is not None else "")
        files = [("1_noisy", WORK / "noisy"), ("2_neural_focus_75", CACHE / "native75"),
                 ("3_neural_focus_100", CACHE / "native"), ("4_deepfilternet3", CACHE / "df3"),
                 ("5_clean_reference", WORK / "clean")]
        entry = {"scenario": tag, "item": it["id"], "files": []}
        for suffix, d in files:
            x, sr = sf.read(d / f"{it['id']}.wav", dtype="float32")
            x = np.clip(x, -1.0, 1.0)
            name = f"{tag}_{suffix}.wav"
            sf.write(OUT / name, x, sr, subtype="PCM_16")
            entry["files"].append(name)
        index.append(entry)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))
    (OUT / "README.md").write_text(
        "# Before / after samples\n\n"
        "Each scenario has: `1_noisy` (input), `2_neural_focus_75` (default Voice Focus 75 %),\n"
        "`3_neural_focus_100` (maximum), `4_deepfilternet3` (evaluated alternative) and `5_clean_reference`.\n"
        "Rendered by the production C++ engine (`build/release/nf_render`), latency-aligned, no level changes.\n\n"
        "Sources: Valentini/VCTK speech (CC BY 4.0), DEMAND noise (CC BY-SA 3.0), ESC-50 keyboard/mouse\n"
        "(CC BY-NC 3.0, non-commercial), synthetic fan/hum/pink noise and room reverb. See THIRD_PARTY_NOTICES.md.\n")
    print(f"wrote {len(index)} scenarios to {OUT}")


if __name__ == "__main__":
    main()
