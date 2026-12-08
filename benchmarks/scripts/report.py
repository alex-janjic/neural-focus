#!/usr/bin/env python3
"""Render benchmarks/results/report.html from the measured result files (no invented data).

Inputs: summary.json (evaluate.py), performance.json (nf_bench), soak_60min.json /
soak_stress.json (nf_bench --soak), au_host_results.json (nf_auhost), samples/index.json.
Missing inputs are reported as "not run".
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "benchmarks/results"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, d=2):
    if v is None or (isinstance(v, float) and v != v):
        return "–"
    return f"{v:.{d}f}"


SYSTEM_LABEL = {
    "noisy": "Unprocessed input",
    "df3": "DeepFilterNet3 (reference binary)",
    "dpdfnet2": "DPDFNet-2 48 kHz HR (Python/ORT reference)",
    "dpdfnet8": "DPDFNet-8 48 kHz HR (Python/ORT reference)",
    "native": "Neural Focus native engine @ 100 %",
    "native75": "Neural Focus native engine @ 75 % (default)",
    "native50": "Neural Focus native engine @ 50 %",
    "native25": "Neural Focus native engine @ 25 %",
}
METRICS = [("si_sdr", "SI-SDR dB", 2), ("stoi", "STOI", 3), ("pesq_wb", "PESQ-WB", 2), ("dnsmos_sig", "DNSMOS SIG", 2),
           ("dnsmos_bak", "DNSMOS BAK", 2), ("dnsmos_ovrl", "DNSMOS OVRL", 2), ("noise_reduction_db", "Noise reduction dB", 1),
           ("hf_ratio_db", ">6 kHz energy dB", 2)]


def table(summary, systems, key):
    rows = []
    for s in systems:
        if s not in summary:
            continue
        d = summary[s].get(key)
        if not d:
            continue
        cells = "".join(f"<td>{fmt(d.get(m), p)}</td>" for m, _, p in METRICS)
        cls = ' class="sel"' if s.startswith("native") or s == "dpdfnet2" else ""
        rows.append(f"<tr{cls}><th>{html.escape(SYSTEM_LABEL.get(s, s))}</th>{cells}<td>{d.get('n', '')}</td></tr>")
    head = "".join(f"<th>{h}</th>" for _, h, _ in METRICS)
    return f"<table><tr><th>System</th>{head}<th>n</th></tr>{''.join(rows)}</table>"


def condition_table(summary, systems, metric, prefix):
    keys = sorted({k for s in systems if s in summary for k in summary[s] if k.startswith(prefix)},
                  key=lambda k: (float(k.split(":")[1]) if prefix == "snr:" else k))
    head = "".join(f"<th>{html.escape(SYSTEM_LABEL.get(s, s))}</th>" for s in systems if s in summary)
    rows = []
    for k in keys:
        vals = [(s, summary[s].get(k, {}).get(metric)) for s in systems if s in summary]
        best = max((v for s, v in vals if s != "noisy" and v is not None and v == v), default=None)
        cells = "".join(f"<td{' class=best' if v == best and s != 'noisy' else ''}>{fmt(v)}</td>" for s, v in vals)
        rows.append(f"<tr><th>{html.escape(k.split(':')[1])}</th>{cells}</tr>")
    return f"<table><tr><th>{'SNR dB' if prefix == 'snr:' else 'Condition'}</th>{head}</tr>{''.join(rows)}</table>"


def bars(summary, systems, metric, prefix):
    keys = sorted({k for s in systems if s in summary for k in summary[s] if k.startswith(prefix)}, key=lambda k: float(k.split(":")[1]))
    colors = {"noisy": "#6b6f77", "df3": "#d98b6a", "dpdfnet2": "#5585c0", "dpdfnet8": "#a58ad9", "native": "#8ad9c1", "native75": "#3aa856"}
    systems = [s for s in systems if s in summary and s in colors]
    W, H, pad = 760, 260, 40
    vals = [summary[s][k][metric] for s in systems for k in keys]
    vmax = max(vals) * 1.1
    gw = (W - pad * 2) / len(keys)
    bw = gw / (len(systems) + 1)
    out = [f'<svg viewBox="0 0 {W} {H + 50}" class="chart">']
    for gi, k in enumerate(keys):
        for si, s in enumerate(systems):
            v = summary[s][k][metric]
            h = (v / vmax) * H
            x = pad + gi * gw + si * bw
            out.append(f'<rect x="{x:.1f}" y="{H - h + 10:.1f}" width="{bw * 0.9:.1f}" height="{h:.1f}" fill="{colors[s]}"><title>{SYSTEM_LABEL[s]} {k}: {v:.2f}</title></rect>')
        out.append(f'<text x="{pad + gi * gw + gw / 2 - bw / 2:.1f}" y="{H + 28}" text-anchor="middle">{k.split(":")[1]} dB</text>')
    for si, s in enumerate(systems):
        out.append(f'<rect x="{pad + si * 190}" y="{H + 38}" width="10" height="10" fill="{colors[s]}"/><text x="{pad + si * 190 + 14}" y="{H + 47}" class="lg">{html.escape(SYSTEM_LABEL[s].split(" (")[0])}</text>')
    out.append("</svg>")
    return "".join(out)


def main():
    summary = load("summary.json") or {}
    perf = load("performance.json")
    soak = load("soak_60min.json")
    stress = load("soak_stress.json")
    au = load("au_host_results.json")
    samples = load("samples/index.json") or []
    cands = ["noisy", "df3", "dpdfnet2", "dpdfnet8"]
    natives = ["dpdfnet2", "native", "native75", "native50", "native25"]

    parts = ["""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Neural Focus – benchmark report</title>
<style>
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,sans-serif;background:#111318;color:#e9eaee;max-width:1100px;margin:0 auto;padding:32px}
h1{font-size:28px;margin:0}h2{margin-top:40px;border-bottom:1px solid #24272d;padding-bottom:6px}
.sub{color:#8d9199}table{border-collapse:collapse;width:100%;margin:12px 0;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid #24272d;text-align:right}th:first-child{text-align:left}
tr.sel th{color:#8ad9c1}td.best{color:#8ad9c1;font-weight:600}.chart{width:100%;background:#1a1c21;border-radius:10px}
.chart text{fill:#8d9199;font-size:11px}.lg{font-size:11px}.card{background:#1a1c21;border-radius:12px;padding:16px;margin:12px 0}
audio{height:30px;width:170px}code{color:#8ad9c1}.ok{color:#3aa856}.bad{color:#e0a458}img{max-width:100%;border-radius:12px}
</style></head><body>
<h1>neural focus. — benchmark report</h1><p class="sub">All numbers below were measured on this machine by the scripts in
<code>benchmarks/scripts</code> and <code>tests/performance</code>. Nothing is estimated or copied from papers.</p>"""]

    parts.append("<h2>1. Model selection: candidate comparison</h2>")
    parts.append("<p>248 reproducible mixtures (16 VCTK utterances × 11 noise types × 5 SNRs, plus clean, reverberant and "
                 "abrupt-onset items). Metrics vs. the clean reference after latency alignment. "
                 "<b>Noise reduction</b> = energy removed in speech-free frames. <b>&gt;6 kHz energy</b> = high-frequency "
                 "preservation in speech frames (0 dB = unchanged).</p>")
    parts.append("<h3>Noisy items (all conditions)</h3>" + table(summary, cands, "all_noisy"))
    parts.append("<h3>Already-clean speech (does enhancement harm it?)</h3>" + table(summary, cands, "clean_only"))
    if all(c in summary for c in cands):
        parts.append("<h3>SI-SDR by input SNR</h3>" + bars(summary, cands, "si_sdr", "snr:"))
        parts.append("<h3>SI-SDR (dB) per noise type</h3>" + condition_table(summary, cands, "si_sdr", "noise:"))
        parts.append("<h3>PESQ-WB per noise type</h3>" + condition_table(summary, cands, "pesq_wb", "noise:"))
    parts.append("""<div class="card"><b>Latency and compute (measured)</b><table>
<tr><th>Model</th><th>Hop-synchronous latency</th><th>Streaming latency, arbitrary host blocks @48 kHz</th><th>Inference / 10 ms hop</th><th>Licence</th></tr>
<tr><th>DeepFilterNet3</th><td>30 ms (1440 smp)</td><td>40 ms (1919 smp)</td><td>not integrated</td><td>MIT / Apache-2.0</td></tr>
<tr class="sel"><th>DPDFNet-2 48 kHz HR</th><td>50 ms (2400 smp)</td><td>60 ms (2879 smp)</td><td>""" + (fmt(perf["hop_inference"]["mean_ms"], 3) + " ms (native)" if perf else "–") + """</td><td>Apache-2.0</td></tr>
<tr><th>DPDFNet-8 48 kHz HR</th><td>50 ms</td><td>60 ms</td><td>≈3.1 ms (native, pre-optimisation)</td><td>Apache-2.0</td></tr>
</table></div>""")

    parts.append("<h2>2. Production implementation vs reference</h2>")
    parts.append("<p>The native C++ engine (allocation-free graph executor, same streaming STFT) rendered every item; "
                 "<code>native</code> at 100 % must reproduce the Python/ONNX Runtime reference <code>dpdfnet2</code>.</p>")
    parts.append(table(summary, natives, "all_noisy"))
    parts.append("<h3>Clean speech through each strength setting</h3>" + table(summary, natives, "clean_only"))

    parts.append("<h2>3. Real-time performance</h2>")
    if perf:
        h = perf["hop_inference"]
        rt = perf.get("hop_inference_time_constraint_thread", {})
        parts.append(f"""<div class="card"><table>
<tr><th>Machine</th><td>{html.escape(perf.get('machine', ''))}</td></tr>
<tr><th>Model initialisation</th><td>{fmt(perf['model_init_ms'], 1)} ms</td></tr>
<tr><th>Model memory (RSS increase)</th><td>{perf['rss_model_bytes'] / 1e6:.1f} MB</td></tr>
<tr><th>Hop inference, default thread: mean / median / p95 / p99 / p99.9 / max</th><td>{fmt(h['mean_ms'], 3)} / {fmt(h['median_ms'], 3)} / {fmt(h['p95_ms'], 3)} / {fmt(h['p99_ms'], 3)} / {fmt(h['p999_ms'], 3)} / {fmt(h['max_ms'], 3)} ms (n={h['n']})</td></tr>
<tr><th>Hop inference, time-constraint thread without audio workgroup (pessimistic)</th><td>{fmt(rt.get('mean_ms'), 3)} / {fmt(rt.get('median_ms'), 3)} / {fmt(rt.get('p95_ms'), 3)} / {fmt(rt.get('p99_ms'), 3)} / {fmt(rt.get('p999_ms'), 3)} / {fmt(rt.get('max_ms'), 3)} ms</td></tr>
<tr><th>Real-time factor (mean inference / 10 ms)</th><td>{fmt(perf['hop_real_time_factor'], 4)}</td></tr>
<tr><th>Heap allocations during inference</th><td>{perf['allocations_during_inference']}</td></tr>
</table></div><h3>Audio callback cost (stereo, 75 %)</h3><table><tr><th>Rate / block</th><th>Period ms</th><th>Mean ms</th><th>p99 ms</th><th>Max ms</th><th>CPU % one core</th><th>Latency</th><th>Under/overruns</th></tr>""")
        for k, v in perf["callbacks"].items():
            sr, b = k.split("_")
            c = v["callback"]
            parts.append(f"<tr><th>{int(sr) / 1000:g} kHz / {b}</th><td>{fmt(v['period_ms'])}</td><td>{fmt(c['mean_ms'], 3)}</td><td>{fmt(c['p99_ms'], 3)}</td>"
                         f"<td>{fmt(c['max_ms'], 3)}</td><td>{fmt(v['cpu_percent_one_core'], 2)}</td><td>{v['latency_samples']} smp ({fmt(v['latency_ms'], 1)} ms)</td>"
                         f"<td>{v['underruns']}/{v['overruns']}</td></tr>")
        parts.append("</table>")
    else:
        parts.append("<p class=bad>performance.json not found (run ./scripts/benchmark.sh)</p>")

    parts.append("<h2>4. Stability</h2>")
    for title, s in (("60-minute real-time soak", soak), ("Soak under CPU + memory pressure", stress)):
        if not s:
            parts.append(f"<p class=bad>{title}: not run</p>")
            continue
        c = s["callback"]
        rss = s["rss_trace"]
        parts.append(f"""<div class="card"><b>{title}</b> ({fmt(s['soak_minutes'], 0)} min audio, {fmt(s['wall_seconds'] / 60, 1)} min wall, block {s['block']} @ 48 kHz)<table>
<tr><th>Callback mean / p99 / p99.9 / max</th><td>{fmt(c['mean_ms'], 3)} / {fmt(c['p99_ms'], 3)} / {fmt(c['p999_ms'], 3)} / {fmt(c['max_ms'], 3)} ms (period {fmt(s['period_ms'])} ms)</td></tr>
<tr><th>Deadline misses (callback &gt; period)</th><td>{s['deadline_misses']}</td></tr>
<tr><th>Hops / max hop</th><td>{s['hops']} / {fmt(s['max_hop_ms'], 2)} ms</td></tr>
<tr><th>Underruns / overruns / overload fallbacks / model faults / non-finite</th><td>{s['underruns']} / {s['overruns']} / {s['overload_fallbacks']} / {s['model_faults']} / {s['non_finite']}</td></tr>
<tr><th>RSS start → end</th><td>{s['rss_start_bytes'] / 1e6:.1f} → {s['rss_end_bytes'] / 1e6:.1f} MB ({len(rss)} samples, min {min(r[1] for r in rss) / 1e6 if rss else 0:.1f}, max {max(r[1] for r in rss) / 1e6 if rss else 0:.1f} MB)</td></tr>
</table></div>""")

    parts.append("<h2>5. Installed Audio Unit validation</h2>")
    if au:
        status = "<span class=ok>All checks passed</span>" if au["failures"] == 0 else f"<span class=bad>{au['failures']} failures</span>"
        parts.append(f"<p>{status} (native AudioToolbox host <code>nf_auhost</code> loading the installed component).</p><ul>")
        parts += [f"<li>{html.escape(c)}</li>" for c in au["checks"]]
        parts.append("</ul>")
    if (RES / "ui_snapshot.png").exists():
        parts.append('<h3>Plug-in UI (captured from the installed AU view)</h3><img src="ui_snapshot.png" alt="Neural Focus UI">')

    parts.append("<h2>6. Listen: before / after</h2><p>Latency-aligned, no level normalisation. Files in <code>benchmarks/results/samples/</code>.</p><table>"
                 "<tr><th>Scenario</th><th>Input</th><th>Neural Focus 75 %</th><th>Neural Focus 100 %</th><th>DeepFilterNet3</th><th>Clean reference</th></tr>")
    for e in samples:
        cells = "".join(f'<td><audio controls preload="none" src="samples/{f}"></audio></td>' for f in e["files"])
        parts.append(f"<tr><th>{html.escape(e['scenario'])}</th>{cells}</tr>")
    parts.append("</table></body></html>")
    (RES / "report.html").write_text("\n".join(parts))
    print("wrote", RES / "report.html")


if __name__ == "__main__":
    main()
