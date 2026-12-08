# Before / after samples

Each scenario has: `1_noisy` (input), `2_neural_focus_75` (default Voice Focus 75 %),
`3_neural_focus_100` (maximum), `4_deepfilternet3` (evaluated alternative) and `5_clean_reference`.
Rendered by the production C++ engine (`build/release/nf_render`), latency-aligned, no level changes.

Sources: Valentini/VCTK speech (CC BY 4.0), DEMAND noise (CC BY-SA 3.0), ESC-50 keyboard/mouse
(CC BY-NC 3.0, non-commercial), synthetic fan/hum/pink noise and room reverb. See THIRD_PARTY_NOTICES.md.
