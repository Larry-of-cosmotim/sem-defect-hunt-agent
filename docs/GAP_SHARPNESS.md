# Gap focus calibration (offline)

Run `uv run --extra vision python scripts/dev/gap_blur.py` and
`uv run --extra vision python scripts/dev/replay_gap_focus.py` with the runs directory mounted.
The latter replays the seven requested sweep frames; it cannot evaluate a new stigmator setting from old frames.

## What the verdicts constrain

Use **B = (pixel/DoF) hypot(focus−midpoint, half line separation)**, an RMS geometric blur
proxy, not a measured PSF diameter. A different DoF convention would scale the numbers.
Outside gaps, fit the directional log-power peaks vs focus (last usable increasing sweep).
Texture, hard clipping, noise, stage motion and broad sweeps bias those fits. Inside gaps the
single dominant horizontal edge doesn't constrain both axes. Use the pooled midpoint −84 µm
and 76 µm times the recorded residual ratio; the latter is noisy, especially near zero.
One accepted particle-find (181639) lacks a usable fit. Size is the maximum measured image
extent including blur, **not** a known ground truth diameter.

75 verdicts with reasons across the archive: 50 correct, 9 not sharp, 7 misplaced,
1 too small and 8 wrong measurements. Do not infer sharpness from other failures.
No single tested threshold separates the correct and not-sharp sets. Even restricting
to particle-find, 021430 failed at 13.48 px, 464 nm, 6.90%, while 072528 passed at
15.59 px, 436 nm, 8.66% and 025433 passed at 9.51 px, 492 nm, 10.81%.
A limit relative to **true** target size is plausible (the small gap objects fail at
much lower absolute blur), but a task-specific criterion or different PSF model
cannot be excluded. There is no positive gap example to bracket a threshold.

## Gap submissions refused for sharpness

Time, signed defocus and remaining half-separation (µm), B (nm, px, % of measured extent):

    130416    +4.5  76.0   264  15.54  45.7
    021854   +13.7   3.4    49   2.88   9.3
    022523    -1.5  20.5    71   4.20  11.4
    024514   -21.5  76.0   331  11.05  36.8
    024836    +2.9   7.2    33   1.11   5.6
    084033   -11.6  10.2    54   2.68  15.8
    084331    +2.8  11.1    44   2.03  10.7
    084655    -4.9  11.4    48   2.06  10.8

084655's horizontal edge vertex was −91.7 µm, ~8 µm from the assumed midpoint:
edge focus alone can still follow residual astigmatism. 085605 restored the original
stigmator and 085853 stopped before correction. Their replayed particle fits give
−84.6 and −81.4 µm respectively, not proof of successful correction.

Design target: 3 µm each of defocus and half-separation (4% of initial astigmatism),
or ~0.017 control units at 180 µm/unit. At 3.5–4.2 mrad that gives 15–18 nm,
2.5–4.5% of a 0.4–0.6 µm object. The two live-scale synthetic cases gave
(2.63, 3.02) and (0.65, 1.27) µm absolute errors respectively: ~14–17 and
5–6 nm under that conversion. Simulated Gaussian width uses 1.8 mrad, not
necessarily the simulator's exact transfer function. No live validation.

Practice only: `uv run --extra vision python scripts/dev/probe_gap_sharp.py --offsets 0 -6 6`.
A correct answer closes the session; this is not three independent observations.
