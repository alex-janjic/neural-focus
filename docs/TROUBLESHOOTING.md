# Troubleshooting

### Neural Focus does not appear in Wave Link
1. Check it is installed: `ls ~/Library/Audio/Plug-Ins/Components/"Neural Focus.component"`.
2. Check macOS sees it: `auval -a | grep Nfoc` should print `aufx Nfoc Nfcs - Neural Focus: Neural Focus`.
3. **Quit Wave Link completely** (menu *Elgato Wave Link → Quit*, not just closing the window) and
   reopen it. Wave Link scans Audio Units only at launch.
4. Still missing: run `./scripts/validate.sh` and read the first failing step.

### Status shows "Model unavailable"
The bundled model file is missing or failed its SHA-256 check (for example the bundle was
modified). Reinstall with `./scripts/install.sh` (or `./scripts/install.sh --build`). Audio keeps
passing through, latency-aligned, while the model is unavailable.

### Status shows "Unsupported sample rate"
Neural Focus supports 44.1, 48 and 96 kHz. At other rates it passes audio through unchanged.
Set the audio device or Wave Link to 48 kHz in *Audio MIDI Setup*.

### Crackles or dropouts
- Neural Focus runs about 1 ms of neural inference inside the audio callback every 10 ms. With very
  small host buffers (64 samples at 96 kHz = 0.67 ms) that single callback can overrun.
  Use a buffer of **128 samples or more** (Wave Link measured 512).
- Click the version number in the plug-in footer to open diagnostics. *Overloads* > 0 means
  inference took over 5 ms three hops in a row: the plug-in then bypasses the model for 2 s rather
  than drop audio. Close CPU-heavy apps; check Low Power Mode is off.
- *Underruns* should always be 0. If not, please report it with the diagnostics text.

### "It sounds delayed when I monitor myself"
The plug-in adds about 60 ms of latency (61 ms at 44.1/96 kHz). This is inherent to the selected neural model
(see docs/MODEL_SELECTION.md). For calls and streams it is not noticeable to listeners. For
monitoring your own voice in headphones, monitor the dry microphone or lower the monitor level.

### Voice sounds thin or processed
Lower **Voice Focus** to 50–60 %. At 75 % noise is limited to about −30 dB; at 50 % about −19 dB,
which keeps more natural room tone. Also make sure only one noise-removal effect runs: with
Neural Focus on, turn off *Elgato Noise Removal* in the same chain.

### Effect order in Wave Link
Wave Link adds new effects at the end of the chain. For best results Neural Focus should come
**first** (before EQ / compressor), so compressors do not lift the noise before it is removed.
If your Wave Link version lets you reorder effects, drag Neural Focus to the top.

### Uninstall
`./scripts/uninstall.sh`. It removes only `Neural Focus.component` from your user Components folder.
If you installed the `.pkg`, it lives in `/Library/Audio/Plug-Ins/Components` and needs
`sudo rm -rf "/Library/Audio/Plug-Ins/Components/Neural Focus.component"`.

### Build problems
- `xcode-select: error`: Xcode is not required. Install Command Line Tools with `xcode-select --install`.
- `cmake`/`ninja` missing: run `brew install cmake ninja`.
- `Model ... missing`: run `./scripts/bootstrap.sh`. It needs internet once. The checksum of every
  download is verified, and any mismatch aborts with the expected and actual hash.
- The conversion step needs Python 3.10–3.13 (bootstrap uses `uv` with Python 3.12 if available).
