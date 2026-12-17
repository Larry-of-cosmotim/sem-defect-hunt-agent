# Gap particle (try-hunt-gap-particle), stage 1: where to look (2026-12-16, offline; collector NOT run live)

## What the survey shows
From runs/20261216-081747-collect-try-hunt-gap-particle (mag 300, 0.413 um/px, stitched):
- Two comb areas, left and right of the perforated proof mass, fingers along stage X.
  Stage um: x 37 to 147, y -82 to 34, and x -248 to -139, y -76 to 40.
- Per comb: 18 fingers, 17 gaps, finger pitch 7.0 um, finger width 4.5 um, gaps alternating 2.1 and 3.3 um.
  Total gap length 1.8 mm per comb (3.7 mm together).
- The sensor differs per sample: over 9 saved SOI sensors the combs are 48 to 118 um by 116 to 167 um, pitch 6 to
  10 um, gaps from about 0.5 to 10 um (narrow and wide alternate), total gap length 1.5 to 4.8 mm.

`regions.find_finger_gaps(img, pixel)`: thin dark strips at a regular pitch, at least 5, stacked at least 0.45 times
as high as wide (this rejects the serpentine springs). Use it on the stitched survey. On all 9 sensors it gives
exactly the two combs, 0 false areas (including the pad-crack survey). Limits: where the narrow gap is about 1 um it
is not seen, and `pitch_um` and `n_gaps` then describe the wide gaps only (the area is still right). The thresholds
were set on these same 9 sensors, so this is not an independent test.

## Detectability
Survey noise at 32 e-/px: sigma 25 to 30 counts (of 255); finger minus gap about 90. The particle's BSE contrast is
NOT known; assume half that step (45), so contrast/sigma about 1.6 per pixel. Matched filter: SNR = 1.6 x sqrt(pixels).

| mag | um/px | 0.5 um particle | SNR 0.5 um | SNR 1 um |
|---|---|---|---|---|
| 300 | 0.41 | 1.2 px across | 1.8 | 3.5 |
| 1000 | 0.124 | 4 px | 6 | 11 |
| 1400 | 0.089 | 5.6 px | 8 | 16 |

Chosen: mag 1400 (field 91 x 68 um), about 40 e-/px. A threshold near 5 sigma over about 1e6 gap pixels, plus a
shape of several rows (scan streaks are one row high), should hold. No detector for the particle exists yet.

## Cost
Full coverage fits easily; no strip or coarse pass is needed.
- Tiles over both combs, margin 6 um: 6 to 12 at mag 1400 (8 on this sample); 4 to 8 at mag 1000.
- Writes: prepare about 25, survey 21, refocus 12 to 16, one per tile: about 65 to 70 (fake run: 64).
- Time: about 70 s (estimate from the saved run: 47 s for prepare and survey, under 2 s per frame).
- Left of a scored run's 150 writes / 600 s for finding, zooming and answering: about 80 writes, over 500 s.

## Charging
Probe 3.4 to 4.3 pA gives 5.4 to 6.9e-4 C/m2/s at mag 1400, under `SAFE_DOSE_RATE` (7e-4); each tile is scanned once
and the next stage move drops the charge. The collector lowers the magnification if the current is higher, and takes
one spot step down (dwell up) if a tile shows `charging`. The refocus scans a 60 % area (about 1.5 to 1.9e-3 C/m2/s for
some seconds): by the model in CHARGING.md it stays just under the flag, not tested.

## Collector
`scripts/collect_gaps.py <try-id> [--restart]`: practice only; prepare, survey, finder, refocus, search tiles,
<run>/gaps.json (areas, tiles planned and taken with frame numbers, writes, seconds). Stops at 120 writes, 450 s or
a touch alarm; never writes wd or a non-zero tilt. After a touch alarm the slot is not released.

## Not solved
- Finding the particle in the tiles (needs real tiles first: its contrast, and how sharp mag 1400 is).
- Astigmatism is not corrected; focus at mag 1400 is untested.
- The answer needs the particle at least 15 px across and sharp: mag about 3800 or more for 0.5 um. The dose rate
  there is 4 to 5e-3 C/m2/s, so lower the current first. Centring within 0.45 um at that magnification is untested.
- A particle wholly under a finger or outside the two combs (springs, proof-mass holes) is not searched.

## Stage 2 — saved tile replay, 2026-12-16 (supersedes estimates and open items above)

All detections, pixel (u,v) and stage (X,Y) in µm from Frame.to_stage:

- 093956 tile 0051 (355.97,683.14) → (-95.261,-14.371), 0.761 µm, +30.5/255, SNR 17.26.
- 093956 tile 0054 (356.64,234.86) → (-95.320,-14.441), 0.761 µm, +29.3/255, SNR 16.52.
- 094219 tile 0059 (329.09,279.54) → (207.340,84.729), 0.806 µm, +43.6/255, SNR 33.85.

The first two are the same particle (0.092 µm apart; SNR difference 0.74), independently imaged.
The last is the sole compact core in the second sample; less certain because only one view and
elongated (13 × 6 px at half peak, with broad shoulders, not a one-row streak). No other distinct
shape-qualified peak even with SNR cut disabled; no runner-up margin can be measured. Headroom
above SNR 9 is 8.26 and 24.85 respectively. No verdict. These are development data, not validation.

regions.find_gap_particles uses median row levels on squared-up horizontal comb tiles, requires
both flanking fingers locally present, removes one-line streaks by vertical median, segments both
signs at half local peak with contrast/noise floors and a 3×3 opening, checks lateral background
beyond a guard band and measures equivalent circular diameter. SNR = mean raw signed residual
in the core times sqrt(area) / robust band noise (absolute value); correlated pixels and selection
make this a ranking statistic, not Gaussian significance. A clipped gap, target on a tip or edge,
very narrow gap, weak particle, vertical comb or comb occupying too little of a row may be missed.

Only particle + gap + fingers invokes the shared gaps.py planner in survey. Keep the normal survey
coverage, omit generic dust candidates entirely, merge overlap by stage, stop on charging and reserve
45 writes / 300 s during tiling. Inspect re-detects near centre with matching polarity and size.
Trim zoom from the generic 192 px goal to 20 px (about 4960× for 0.5 µm), lower spot by the
predicted dose excess in 1.75× steps with compensating dwell, focus full-field to avoid concentrating
dose. The guarded approach is unchanged. Model and control limits may still allow charging.

Estimate 72–74 writes / 127–155 s through search plus ~50 writes / 100–220 s for approach,
focus, centre and answer: ~122–124 writes, 230–375 s, one inspect. Dose-enabled fake:
63 writes through search, 112 through inspect, 273 simulated seconds, spot 8→4, 21 px,
0.3 px off centre. Submission passed. No live zoom, drift, sharpness or acceptance validation.
Fake seed 1 with saved briefs, HEAD vs modified Toolbox: identical ordered session.set dictionaries
through survey and suggested inspect where available, measure/submit when successful (particle-find
62, particle-size 62, pad-crack 43, patch-etched 62, patch-unetched 62). Fake lacks real pads/lenses.

## Stage 3: narrow gaps (2026-12-16)

Finger gaps alternate narrow and wide; in 5 of 7 saved runs the likely particle lies in a narrow gap near its centre line
(no server verdict). `regions.gap_lines` runs a 1-D matched filter along narrow-gap centre lines, with both fingers required
and tips, roots and one-row streaks excluded. Best z: 093956 16.6, 094219 11.5, 110556 14.3 (2-D SNR to 33), 110010 8.5,
114535 7.3. Largest false response with the cut off: 5.7 (114241); cut 6. These are development data, the margin is thin.
Hits under z 9 need a second view within 0.45 um: an overlapping tile or a 2600x scan at lower current. Nothing found: pairs
of new scans are averaged while the reserve (45 writes, 300 s) holds. 113824 and 114241 show no candidate. Not run live.

## Stage 4: first verdicts (2026-12-16 12:30, 1394005) and shape focus

123023: 'not at the target'. Not a decoy: the streak turns through focus, so it is a round particle seen with an
uncorrected astigmatic beam. tune.focus had locked on the horizontal finger edges (a line focus) about 75 um off; the image
moves about 9 nm per um of focus here, so the answer was about 0.67 um off (tolerance 0.45). 123555: 'target too small in
the image' at 40 nm/px, so the particle is under 0.6 um. 123957: no candidate, unexplained.
Now: gaps.true_focus fits major^2 + minor^2 of the particle against focus (vertex = circle of least confusion), then
_gap_final zooms to 17 nm/px with less current and centres within 80 nm. Stigmator still not corrected.
Second-opinion test (scripts/dev/vision_gap_test.py, 7 positives chosen with the line filter, so biased towards it):
line filter 7/7, Gemma 4/7 with 2 false of 70, DINOv2 5/7 with 0 false; faint ones 3/3, 0/3, 1/3.

## Stage 5: "target not sharp" (2026-12-16 13:12)

130416 was refused only for sharpness, so position and size probably passed: the narrow-gap particle is the target. The particle
turns from one diagonal streak to the other through focus (astigmatism 70 to 180 um). gaps.correct_stigmator nulls it on the
particle: pairs at focus +-40 um, self-scaling trial steps on stigX and stigY, then a finer focus. First live use pending.
