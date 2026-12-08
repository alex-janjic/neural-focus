# Third-party notices

Neural Focus is licensed under the GNU Affero General Public License v3.0 (see `LICENSE`).
It incorporates or is built with the following third-party components.

## Shipped inside `Neural Focus.component`

### JUCE 9.0.7
- Source: https://github.com/juce-framework/JUCE (tag 9.0.7, commit ae9ad0d7bc5f7a96d11c69b23c1560132aadb99a)
- License: dual-licensed, GNU AGPLv3 **or** the commercial JUCE 9 End User Licence Agreement.
  Neural Focus uses JUCE under the AGPLv3. Distributing a closed-source build would require a
  commercial JUCE licence; this project does not assume one.

### DPDFNet-2 48 kHz HR pretrained model (Ceva-IP)
- Weights: https://huggingface.co/Ceva-IP/DPDFNet, revision dd6818d00f50c836fed43a6243ebe49116de5964,
  file `onnx/dpdfnet2_48khz_hr.onnx` (sha256 7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b).
  Shipped converted to the Neural Focus `.nfm` format (`dpdfnet2_48khz_hr.nfm`, sha256
  bb46ed3ca3b7c5f3a1b333207219e184715129a8be5c9e93b3185a664f1a22d0) by `tools/convert_model.py`.
  The conversion is lossless (weights copied bit-for-bit; graph constant-folded).
- Code/reference: https://github.com/ceva-ip/DPDFNet (commit 9bd9844a)
- License: Apache License 2.0 (code and weights). Full text: `licenses/DPDFNet-LICENSE.txt`.
- Attribution: "DPDFNet: Boosting DeepFilterNet2 via Dual-Path RNN", Ceva Inc. (arXiv:2512.16420).
  DPDFNet builds on DeepFilterNet2 by Hendrik Schröter et al. (MIT / Apache-2.0).
- Modifications: format conversion only (see above). The network, weights and DSP
  parameters are unchanged; the streaming STFT / overlap-add follow the official
  `real_time_demo.py`.

### Apple frameworks
Accelerate, AudioToolbox, CoreAudio, AppKit and CommonCrypto are part of macOS and are
linked dynamically from the operating system.

## Used only for development, testing and evaluation (not shipped)

| Component | Version | License | Use |
|---|---|---|---|
| ONNX Runtime | 1.32.0 (osx-arm64 release) | MIT | reference inference in parity tests |
| GoogleTest | 1.18.0 | BSD-3-Clause | unit/integration tests |
| ONNX (Python) | 1.23.2 | Apache-2.0 | model conversion |
| NumPy / SciPy / soundfile | pinned in `tools/requirements.txt` | BSD | evaluation tooling |
| pystoi | 0.4.1 | MIT | STOI metric |
| pesq | 0.0.4 | MIT wrapper of ITU-T P.862 reference code | PESQ metric (research/evaluation use only) |
| DNSMOS P.835 models | microsoft/DNS-Challenge | CC BY 4.0 | DNSMOS metric |
| DeepFilterNet `deep-filter` 0.5.6 | release binary | MIT OR Apache-2.0 | candidate model reference |

## Evaluation data (not shipped)

| Dataset | License | Use |
|---|---|---|
| Valentini-Botinhao clean test set (VCTK p232, p257), https://doi.org/10.7488/ds/2117 | CC BY 4.0 | clean speech |
| DEMAND (Thiemann, Ito, Vincent 2013), https://zenodo.org/records/1227121 | CC BY-SA 3.0 | office, traffic, kitchen, living room, cafeteria noise |
| ESC-50 (Piczak 2015), https://github.com/karolpiczak/ESC-50 | CC BY-NC 3.0 | keyboard typing and mouse click noise (non-commercial evaluation only) |

Before/after audio samples in `benchmarks/results/samples/` are derived from these datasets and
inherit their licences (the keyboard/mouse samples inherit CC BY-NC 3.0).
