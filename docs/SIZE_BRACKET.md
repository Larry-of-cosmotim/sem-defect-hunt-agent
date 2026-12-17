# Size calibration, offline 2026-12-17

Reproduce with `python scripts/replay_sizes.py runs > sizes.csv` from an installed checkout.
[Replay](size-replay.csv) lists every accepted particle-size and patch-unetched submit/verdict pair
in the saved logs (9 + 8 practice, one scored). Paths relative to runs; lengths in µm except
pixel_nm and sigma_px; saturation is a fraction. Medians of the last three scans using readout
pixel, inspection box and image centre (exact inspection seed not logged). Replayed model and
brightness agree with sent values within 0.033%. Truth lies in [sent/(1+t),sent/(1-t)].
These are selected successes, not unbiased estimates.

* Particle: in-window counts model/local_half/gradient 9/9 each, centre_half 8/9, foot 0/9.
  Median deviations from sent: 0%, +0.13%, +0.37%, -1.18%, +5.81%. The foot is +4.69 to
  +14.18%. Dome shading and clipping make centre levels unreliable: at 31% saturation
  (091020) centre_half is -4.53%, gradient -2.33%; at 97% (091317) -0.82%, +0.97%.
  Saturation ranges 31–97%, model sigma 2.54–5.89 px, sampling 52–89 nm/px. Defocus,
  uncorrected astigmatism and detector blur are confounded, not separately measured.
* Square: all four variants inside all eight windows. Texture median -1.53%, or -0.98%
  with nominal 0.77 µm pitch. Brightness with pitch changes by at most 0.051% vs sent.
  Sampling 121–261 nm/px leaves only 3–6 pixels/pitch. Pitch smoothing is not a
  geometric correction.
* Scored 225920: 21.40259 µm at 111.966 nm/px. q≈0.68 gives 20.9994 or 21.8216.
  Brightness 21.4000 (pitch 21.4045); texture 21.1306 (pitch 21.1469) is closest
  and suggests an overestimate, but predicts q≈0.785, not 0.68. Neither matches.
  In the three-frame mean, oriented profiles (scipy map_coordinates,
  cubic interpolation, ±80 tangential pixels per face, inner plateau radii 75–84,
  background 110–149 px) give mean opposite widths 20.835/21.352/22.130 µm at
  90/50/10% brightness. 10–90 widths are ~7 vs ~4 px on orthogonal faces,
  consistent with anisotropic blur. Clipping can push the midpoint outwards.
  Both solutions are inside the transition. Subtracting half a pitch from the
  *whole side* gives 21.018 (q≈0.695); adding it gives 21.788 (q≈0.706).
  A half-pitch shift **per edge** would change the side by 0.77, not 0.385.
  No known pillar phase/footprint or independent pixel calibration fixes the sign.

## Practice experiment

From the configured checkout after merging, repeat individually (serially):
```
HF_HUB_OFFLINE=1 uv run --extra vision python scripts/bracket_size.py try-hunt-patch-unetched --restart
HF_HUB_OFFLINE=1 uv run --extra vision python scripts/bracket_size.py try-hunt-particle-size --restart
```
Omit --restart for offline analysis. Use --root runs/cohort2 for independent repeats.
On failed acquisition no dummy answers are sent; practice slot may remain open.
Each size_probe in events.jsonl links three PNGs, measurement, prior, answer and verdict.
Bias here means correction truth/measured - 1; positive means measured too small.
Conditional on a constant correction and a passing baseline, the low probe passes iff
truth/measured <= cut. Choose successive quartiles of the initial interval, because
correct ends the session. Four equiprobable leaves give 2 bits/run under a uniform prior.
Two full runs give widths 0.3753 and 0.5008 percentage points (square and particle);
three give 0.0938 and 0.1252. Thus two for ±0.5%, three for strictly ≤0.5% full width
on particles. --bisect gives 1.75 expected bits/run and at least one bit/run.

These are conditional identification bounds, **not** statistical confidence intervals.
Sample-dependent errors can silently invalidate them because probes target the current
interval. Repeat independent cohorts and compare, especially by saturation, size and
pitch/px. Do not infer any production change without replication. No live tests.
