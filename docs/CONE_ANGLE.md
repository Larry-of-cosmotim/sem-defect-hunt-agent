# Pillar taper: offline feasibility, not an answer path

## Target
One isolated bright square right of the disc in each of 17 saved 20261216 BSE
patch surveys (053600 through 092142), 61–63 µm side by smoothed segmentation.
These are the development data, not independent validation. Stage X decreases
to the right. Examples (stage µm, approximate):
- 062106 patch-unetched 0028.png/0029.png: square (-284,87), lens (-28,30),
  edge gap ~38. Do not use the smaller white defect *inside* the lens.
- 053600 patch-etched 0026.png/0027.png: (-235,-74), lens (28,-9).
- 092142 patch-unetched 0028.png/0029.png: (-268,-26), lens (-29,30).

Likely test field, not confirmed: at 300x (413 nm/px) its interior looks like
noise. No convincing periodic peak in central 110 px crops (FFT max/mean
magnitude 3.4–3.8 in these three). Array, pitch and diameter unknown; even
ideal sampling would alias pitches below 827 nm.

## Model and error
An outward flare gives w=(Db-Dt)/2, angle=atan(w/600 nm) in radians.
SE yield can increase on slopes and at the top rim; BSE may separate
substrate from pillar by composition but show little wall contrast.
For an isolated bright annulus use azimuthal means, inner half step
(top to wall) for Dt/2 and outer half step (wall to substrate) for Db/2.
Neither a single bright edge nor a pair of intensity maxima defines w.
Edge enhancement, shadow, charging, clipping or asymmetric blur may shift
both half steps; compare detectors and scales before trusting a result.
The estimator assumes separated round pillars and does not validate this physics.

10% permits about 0.1*h*angle*sec²(angle) width error: 3.2 to 24 nm.
Require at least five wall pixels. For independent 0.5 px rms errors per
radius, 25 pillars give ~0.35 px two-sigma median error
(2*1.253*sqrt(2)*0.5/sqrt(25)), ~7% at five pixels. Bias does not average out.
Synthetic 25 pillars, 300 nm top diameter, Gaussian sigma 0.85 px, Poisson
40 e/px on wall, 20 top, 10 floor (tests/test_cone.py):

angle | w nm | tested nm/px | required mag at that pixel | relative error
---|---|---|---|---
3° | 31 | 6 | 20671 | +3.8%
6° | 63 | 12 | 10335 | +5.3%
10° | 106 | 20 | 6201 | +4.3%
20° | 218 | 30 | 4134 | +0.2%

At 4.9 pA spot 8, 7e-4 C/m²/s allows ~1315x. Even spot 1
(1.75 per step) allows only ~9300x, 13.3 nm/px and ~6 e/px at
10 µs maximum dwell. Same synthetic model at 14 nm and 6 e/px:
3° reads 4.81° (flagged), 6° marginal, 10° and 20° within 1%.
Thus 10% is plausible for larger angles only, unproven on real images.
Alternative within the start envelope: known small tilt β changes
opposite apparent widths to w cos β ± h sin β before occlusion;
fit multiple views with projection correction. Not implemented.

## Practice only
HF_HUB_OFFLINE=1 uv run --extra vision python scripts/collect_cone.py try-hunt-cone-angle --restart

## First live square (20261216-104112, original ladder)
Survey segmentation 67 µm at (-247.7,123.1) µm. At 1000× the half-contrast
extent (central 300-pixel strips, subtract left background for row means)
is 481×482 px BSE and 482×481 ETD, about 59.7 µm square. This is consistent
with the test area, **not confirmation of pillars**. At 124.02 nm/px BSE
looks like granular noise, ETD like noise plus horizontal bands (drift
352 vs 761 nm; only ETD flagged). Central 400×400 row-mean SD 582 vs 3777
on the 16-bit scale. After row demeaning FFT max/mean magnitudes 4.48 and
5.06, no common lattice peaks. No countable pillars or resolved annulus in
either detector; pitch, diameter and population unknown, not zero. Nyquist
pitch 248 nm; even a hypothetical 300 nm diameter spans only 2.4 px.
Full frame 38 pillar_wall_angle: angle=None, spread=None, n=0,
problems=['too few bright rings'] (same on 39). The 14 px object gate
alone needs 1.74 µm; a 6° wall would be 0.51 px.

## Revised acquisition (offline only)
Prepare and survey as before. BSE ladder predictions using the actual 4.267 pA
at spot 8, 40 e/px and 1.75× per step. Lower before zoom, recheck measured
rate extrapolated by mag², cap if necessary. Dwell cannot preserve signal
past 10 µs. Values: mag / spot / µs / e per px / rate (C/m²/s):
- 1000 / 7 / 2.63 / 40 / 0.000202
- 2200 / 6 / 4.60 / 40 / 0.000557
- 4500 / 3 / 10 / 16 / 0.000435
- 9300 / 1 / 10 / 5.3 / 0.000607

One recovery per run: lower another step if possible, retreat to 300×,
shift by one field width (13.66 µm at top), poll up to 12 simulated s,
retry only when clear. Where a full shifted field cannot fit use the final
width instead; the first two fields exceed the square, so fresh material
cannot be guaranteed. At spot 1 only retreat and translation remain.
A clear flag doesn't prove drift has stopped. If robust sharpness falls
from 4500×, compare ±20 µm electronic focus at top once; compare images
manually too, since scale and noise affect this trigger. No stage Z; use --max-tilt-deg 0 to reproduce the flat plan.
Check cone.json best_frame and events.jsonl. Estimated 54–62 writes,
~180–230 s based on 45 writes through survey and 162 s old total.
Stop budget 119 writes / 275 s plus in-flight calls and teardown, not a
network timeout guarantee. SIGTERM runs practice slot cleanup (except
touch alarm); allow time for cleanup, not SIGKILL.

At 9300× five pixels = 66.7 nm, atan(66.7/600) = 0.111 rad (6.34°).
That is a sampling floor, NOT demonstrated 10% accuracy. Top-down is
unlikely to be reliable in general; plausible for larger angles (e.g.
10–20°) only with isolated, correctly interpreted bright walls and low
bias. No resolved BSE wall yet. If absent, a tilt experiment would need
calibrated opposite views, tilt axis and pixel scale, registered equivalent
pillars, both visible rims and a fit accounting for foreshortening and
occlusion. Tilt changes specimen/holder clearance and can bring an edge
toward the pole piece. operator must approve safe geometry, limits and
eucentric procedure first for excursions above start. See below.

## Wiring for the manager
After validation only: in agent/tools.py add angle to KINDS and measure
schema/prompt; route this task's survey to find_test_area on the mosaic
and convert via to_stage. Inspect using a shared budget-guarded BSE ladder
(extract from the script; do not open a new session), retaining the best
clean full Frame, not just the last focus trial. In Toolbox._measure keep
the existing guards and add an explicit angle branch before the diameter/
side dispatch. Call cone.pillar_wall_angle(frame.view, frame.pixel,
height=0.6e-6); refuse charging, missing angle, any problems, fewer than
25 rings or unvalidated contrast. Return ok, value_rad=result["angle"],
spread, n and problems. Update _status and _submit to read value_rad for
angle instead of value_um/value_m; pass radians unchanged to submit_value,
never convert to degrees or length. Keep scored approval and attempt gates.

## Start-state audit (2026-12-16, through 111808)

First open event, not focus setting. Grouped by identical readings; time
is the run directory suffix after date, all Dec 16 unless noted. Z is the
wd control and exactly equals stage.wd in each opening event. Sample WD is
the separately displayed lensMeta value (rounded); no independent physical
gap measurement is implied. Every panel says “Z limit ≥ 3.00 mm (touch
alarm) · eucentric”; 004604 appends “· charge drift 5.62 µm”.

- Patch etched: 28.7881°, Z 9.78415 mm, sample WD 9.78 mm:
  Dec 15 233946*, then 004619, 005029, 005742, 053600, 061849, 062551,
  065058, 065610, 071231, 071836, 072840, 073317, 075840, 111808.
- Patch etched 004604: **0°**, same Z and sample WD; already flat on
  opening, no tilt write (consistent with resumption, not proof).
- Patch unetched: 32.9061°, Z 10.97885 mm, sample WD 10.98 mm:
  062106, 064833, 072045, 073055, 073524, 080320, 092142.
- Cone 104112*: **25.3966°** (0.443253972071 rad), Z 10.72907 mm,
  sample WD 10.73 mm.

Only * runs save schema.json: tilt 0–π/4 rad, wd 3–30 mm, XY ±0.6 mm
each. Other 22 schema limits unknown; never borrow them. Every nonflat
run first commands tilt 0; hunt.prepare calls pilot.level and sets scan
rotation opposite stage rotation. Neither approach nor stage rotation is
needed. In particular quick_approach requires level, not tilted operation.

Organiser evidence (docs/requirements/2026-12-15): guide.txt:234–235
“stageX, stageY [m], wd [m], tilt, rot [rad]”; 274–276 “touchAlarm (the
stage is too near the lens: this decreases the score)”; 286 assumes “no
tilt”. docs.txt:667–669 schema gives “SI range, current value”; 705
“clamps values that are outside the range of a control”; 780–781 example
“wdMin”: 0.003; 798–800 “touchAlarm: the stage is too near the lens.”
1175 explicitly assumes no tilt. Neither text specifies a safe tilt,
eucentric height or holder envelope. A control range isn't clearance.
geometry_probe.py tested 0.4 rad in sandbox, not clearance on this sample.

## Projection and 10% budget

At zero scan rotation, image Y = y cos b − z sin b (or reverse polarity).
Base endpoints ±(r+h tan a), z=0; top ±r, z=h. Subtracting homologous
endpoints gives W± = h(tan a cos b ± sin b). Negative W− is hidden, not
a measurable absolute width. Through the central column of each isolated
pillar, use separate top/wall and wall/floor half steps, not peak spacing.
For two visible sides tan a=(W+ + W−)/(2h cos b); check difference
2h sin b. Otherwise use near only: q=(W+/h−sin b)/cos b, a=atan q.
At two tilts average q with inverse variance weights (or regress W+/h−sin b
against cos b through zero); check consistency on matched pillars first.
No opposite-sign mechanical tilt needed. Require visible base, no overlap,
and known height. At high b a neighbour can hide the foot.

Entries: near width nm / permitted width error nm / maximum nm per pixel.
Linearized error 0.1 a h cos b sec²a, radians. Last number is the smaller
of width/5 and error/0.35, assuming the same 25-pillar random model above,
zero systematic error. This is an optimistic ceiling, not a guarantee.

b \ a | 3° | 6° | 10° | 20°
---|---|---|---|---
5° | 84/3.14/9.0 | 115/6.33/18.1 | 158/10.76/30.7 | 270/23.63/54.0
10° | 135/3.10/8.9 | 166/6.26/17.9 | 208/10.63/30.4 | 319/23.36/63.9
20° | 235/2.96/8.5 | 264/5.97/17.1 | 305/10.15/29.0 | 410/22.29/63.7
30° | 327/2.73/7.8 | 355/5.50/15.7 | 392/9.35/26.7 | 489/20.54/58.7

At 25.4°, 10° taper gives 353 vs 106 nm: 3.34× coarser sampling
for visibility alone (~11× lower rate at fixed current), but precision
only permits ~28 vs 21 nm/px (~4500 vs 5900×, ~42% lower rate).
At 6° aim for 13.3 nm/px; 3° needs ≤8 nm/px, beyond planned ladder.
Subtracting a large offset amplifies calibration bias: 1% height or scale
error costs ~2.9% on a 10° taper; 0.5° tilt error costs ~4.4%
(da/db=cos²a(tan a tan b−1)). Drift, edge bias and blur matter more
than apparent width. Detector orientation and shadowing can change contrast.

Tilt spreads incident current over ~1/cos b more planar area; SE escape
and backscatter yield often rise, possibly reducing negative charging or
causing positive charging. SE is sensitive to surface fields; BSE may
retain compositional contrast but lose wall signal to shadow or interaction
volume. Neither guarantees neutralization. Simulator tilt response unknown:
no relaxation of the dose guard. Synthetic tests use 40/20/10 electrons
(wall/top/floor), sigma 0.85 px blur and isolated projected discs, not the
~5 electrons expected at 9300×. Do not submit based on these tests.

## Tilt collection (practice frames only, not live validated)

Flat by default. The start tilt remains an upper bound, not a permit:
pilot.level resets tilt_ceiling to zero after levelling. The ≤5° BSE
registration ladder (300×, srot=0, Frame.to_stage recentering) is dormant.
--max-tilt-deg prints a planning table; positive requests stop before
preparation or control writes, even within start. Above 35° the table
uses saved limits and exits before opening; smaller options including 0
use live schema and may open/release a practice session. For offline
planning call _clearance_table(20) in a test, not the runner.

## CLEARANCE

guide.txt:176–177,234,274–276,571 and docs.txt:780,798,1175–1177
describe chamber, controls, alarm and travel, not stub diameter, holder,
pole profile, pivot offset or chamber clearance. Saved cone schema:
XY ±0.600 mm (corner radius 0.849 mm), tilt 0–45°, wd labelled Z · WD
3–30 mm, no stageZ key, electronic focus 1.5–40 mm. wdMin 3 mm;
“Z limit ≥ 3.00 mm (touch alarm) · eucentric” does not establish
collision detection for an off-axis rim.

104112 frames 0000/0001: flat HFW 1.270 mm, 4:3, Y centres ±0.12375 mm,
combined field 1.270 × 1.200 mm (~1.24 µm/px). Mostly saturated, no
reliable perimeter. Order-mm survey region, not a measured sample size;
only the ~60 µm square gives a firm patterned span. Neither travel nor
FOV bounds the sample, holder or moving stage. No defensible upper
radius or statistical uncertainty. Use 0.85 mm as travel proxy only,
10 and 25 mm as hypothetical radii (20/50 mm diameter sensitivity
cases, NOT hardware estimates or safe bounds). Include XY translation
and mounting eccentricity in any measured worst-case envelope.

For pivot-relative transverse coordinate y and height z toward the
lens, new height is y sin b + z cos b; rise is y sin b + z(cos b−1).
Eucentricity keeps the on-axis reference fixed, not the rim. For a
coplanar centred surface with |y|≤R, axial WD ≥ wdMin + 3 mm margin
+ R sin b. For real hardware bound absolute height relative to the
reference over the entire sweep, including protrusions, pivot error,
uncertainty and intermediate extrema; verify lateral chamber clearance
separately. Planning minimum WD in mm (rounded, never command from table):

    deg    R=.85   R=10   R=25
      5    6.074   6.872   8.179
     10    6.148   7.736  10.341
     20    6.291   9.420  14.551
     30    6.425  11.000  18.500
     45    6.601  13.071  23.678
     60    6.736  14.660  27.651
     90    6.850  16.000  31.000

At cone start 25.3966°, WD 10.729 mm permits only R≤11.03 mm in this
model. 90° exceeds schema tilt, exceeds WD for R=25 and makes inverse
Y registration singular. CLI screens the largest example, never uses
it to certify a move.

## For the operator's decision

11:20 conditional permission up to 90° cannot supersede hardware limits.
Obtain measured swept geometry and instrument eucentric procedure first.
Propose 20° initially. Keep 35° administrative cap (observed max rounded
up to next step), live schema and start ceiling until independently
reviewed. Scope.set (scope.py:86–87) must retain immutable
start bound and require a separate verified pose/WD-specific permit for
any extension. pilot.level must still reset to zero; a reviewed re-arm
after survey would have to validate that permit, not restore blindly.
Keep quick_approach level-only and unchanged. Collector would need a
dedicated level-only increase of wd (make room FIRST, never approach),
verified stage.wd and updated locked floor before enabling tilt; never
use focus to create space. If changing Z breaks eucentricity, stop.
Verify a stationary fiducial, refocus electronically, remeasure pixel/HFW
against known spacing and correct Y by cos b; expect a focus gradient.
Step ≤5°, settle, check touchAlarm, Z, WD, wdMin, tilt and registration
after every move. Missing or inconsistent data stops motion. Alarm:
latch immediately, no writes, retreat, reset or release; notify operator.

## Fixed opening view (offline build)

    HF_HUB_OFFLINE=1 uv run --extra vision python scripts/collect_cone.py try-hunt-cone-angle --tilted-start --restart

Omit --restart for an already open sample. Practice, frames only. Check
cone.json start (radians/metres; Z = wd control), fallback and stopped.
Below 10° use ordinary flat preparation. Otherwise require 10–35°,
eucentric indication, alarm false, WD ≥6 mm and ≥wdMin + 3 mm at entry.
No stage rotation, tilt, Z or WD writes; no optional flat repeat. Not a
permit to raise tilt. The ±0.6 mm box bounds displacement from centre by
0.849 mm and between arbitrary points by 1.697 mm. At 45° these project
to 0.600 and 1.200 mm of height: even at 6 mm start, ≥1.800 mm remains
above the 3 mm limit for a planar surface. At 35° full travel costs
≤0.974 mm (≥2.026 mm spare); at 25.4°, 10.729 mm, ≤0.728 mm (≥7.001 mm
spare). Not a bound on holder protrusions or sample relief.

With zero scan rotation and beam shift, boost BSE and set levels near
the expected lens edge (-170,0 µm), then focus electronically using the
central eighth of rows (parallel to tilt axis) within the 50% scan.
Repeat focus over the detected square. Failed peaks retain prior focus;
inspect both reports. One centred 100× overview is resampled into the
largest inscribed stage-axis square via Frame.matrix; use the 99.8th
percentile because the target may cover <1%, then Frame.to_stage.
Not a full travel survey. Offline projections of the three example flat
surveys and 104112 at their opening poses recovered centres within 3 µm;
real angled focus, contrast, drift and visibility remain untested.
Use the same falling-current ladder and single recovery above (27.6 and
13.3 nm/px at 4500 and 9300×). geometry records every scan, frames the
ladder; wall estimates are diagnostic only, especially on focus crops,
charged frames and unresolved views. Estimate 40–60 writes and 140–220 s
(two 9+5 sweeps, levels, one overview, four rungs plus possible trials;
network latency unknown). Same 119-write/275 s gates as flat.

## 113018 practice BSE replay (offline, 16 Dec)

At tilt 0.443254 and rotation 5.794145 rad, 0027 has reciprocal peaks
(66.18,-29.17) and (35.16,54.98) FFT bins (1024 by 768). Invert the
cycles/px rows, multiply by pixel size, divide image Y by cos(tilt),
then rotate by -rot. Up to sign, the columns are (0.7704,0.0007)
and (-0.0007,0.7699) µm, along stage X and Y. Projected image angles
are -25.6° and +59.6° (Y down). 0028 supports ~0.77 µm via the first
peak and a weak difference reflection, not two strong fundamentals.
This is a candidate square repeat, not proof of pillar shape or count.

Fold at that common pitch and pose by binning fractional lattice coordinates;
offline previews /tmp/unit27.png and /tmp/unit28.png (independent min/max).
About 4664 and 1120 repeats, nominal independent-noise gains 68 and 33.
Both show a continuous stripe with at most faint longitudinal modulation,
not a distinct top, near wall and floor. No angle or uncertainty for either:
0027 only ~13 pixels per repeat, 0028 no supported band even at ~26.
The previous component medians are not measurements.

Incident electrons = probeCurrent*dwell/e. For 0026–29 respectively:
40.0, 40.0, 16.23, 5.30. Pixel periodic RMS / residual RMS estimated
from the covariance of independently centred upper/lower folds (shared
frequency fit; background counts as residual): undetected in central
280² of 0026, 0.24, 0.29, 0.14 (last severely censored). Not detector
electron yield. Drift at simulator times 16.55/18.65/21.10/23.55 s:
1.37/1.42/1.38/1.29 µm, slopes +24/-16/-37 nm/s. Peak interval growth
~66 nm/s below the lowest empirical flag onset, not a guaranteed margin.
4500× spot 4 would exceed 7e-4; retain spot 3. 9300× spot 1 ~6.07e-4.

Fixed-start ladder now requests 90 e/px capped by 10 µs (~90,87,16,5);
four extra full scans at 4500 and eight at selected 9300 focus give
~65 and 42 incident e/px summed. Unregistered means are diagnostic:
motion may smear them. Each repeat is saved individually; a recovery
or level change resets the mean. NoiseError records null sharpness,
applies one full-field gain/brightness correction and retries once;
persistent failure stops cleanly. 0029 actually clipped 9.6% black
and 2.0% white; 92% refers to invalid binned gradient neighbourhoods.
Original JSON already contained nonzero scientific notation in pixel_m;
native floats and pixel_nm now make this explicit. Budget estimate
~48–60 writes and 125–170 s from the 83 s baseline plus 12 x 2.45 s,
retry, focus, processing and latency. No live validation.

Per-frame wall diagnostics include reciprocal-fit direct vectors in pixels
when available. A square-grid prior is used; a missing independent peak
vetoes measurement. Profile along image Y through the bright crescent,
separate half steps as above. Spread is maximum deviation from the full
estimate in two horizontal halves, not a confidence interval; common fit,
blur, drift, overlap and assumed height remain systematic uncertainties.

## Tilted optics update (supersedes the earlier fixed-start budget)

113018, native 16-bit PNGs, no display conversion. Evaluate the 2-D DFT
at the projected stage-axis fundamentals (inverse Frame.matrix times
pixel/770 nm); subtract DC. Moduli in units of image SD times sqrt(N)
are 147.26 vs 5.85 (0027) and 167.99 vs 2.36 (0028). Power ratios
~634 and ~5060, the latter noise-limited. The projected frequencies
differ by only ~6% (0.075 vs 0.079 cycles/px at 2200×); affine
foreshortening shifts peaks, not their relative amplitudes. Strong
directional contrast loss is consistent with astigmatism, not proof
of an anisotropic probe: wall shadow, specimen structure, drift and
transfer function are confounded. No stigmation writes in events.jsonl:
stigX +0.013618, stigY −0.002869 throughout.

Six equal horizontal strips, top first: strong fundamental amplitude
(2|DFT|/N divided by whole-frame SD, using the measured 0027 bins above
scaled inversely with magnification) is .264/.359/.375/.362/.331/.304
and .341/.379/.387/.380/.391/.400. Some edge loss in 27 and a modest
increase downward in 28, not a single sharply resolved band. Weak
amplitudes range .004–.021 and .003–.012; strip white-noise RMS ~.0055.
Vertical relief 0.75 HFW tan(25.4°) = 20.56/10.05 µm, versus 19.4 µm
nominal but **11.2/7.04 µm** in these frames' lensMeta. A gradient
is plausible; this is a contrast proxy, not a measured focal surface.

Schema inventory (literal labels; paired keys each label themselves):
- focus “Focus · WD [W/S, right-drag]” 1.5–40 mm electronic;
  wd “Z · WD [↑/↓]” 3–30 mm mechanical. tilt “T · tilt [T/G]”
  0–π/4; rot “R · rotation [R/F]” 0–2π; srot “Rotation” −π to π.
- stigX/stigY, apX/apY, scX/scY, gtX/gtY, gsX/gsY each −1…1;
  bsX/bsY ±25 µm. wamp “Amplitude” 0.2–4; wobble, wobbleTV,
  xover, smodX, smodY, bdOn, tvScan, reduced are self-labelled
  toggles. bias “Stage Bias” 0–4000 V. No lens-mode selector,
  dynamic focus, tilt compensation or line/frame averaging control.
- hv “High Voltage” 1000–30000 V, spot “Spot” 1–10, dwell “Dwell time”
  0.1–10 µs, mag “Magnification [wheel]” 100–500000, rsize “Reduced
  area size” 10–60%, detector “Detector” etd/bse/inlens/lvd (inlens
  is a detector), res “Scan resolution (pixels)” and tvres “TV scan
  resolution (pixels)” 1024×768 through 16×12 by successive halves.
  zeroStig and beamShiftReset are actions, not used.

guide.txt: “aperture, stigmator centring, source tilt and shift (column
alignment)” for ap, sc, gt, gs respectively. Saved panel: “Wobble image
swing ≈ 15.1 px · aim for 0 (no sideways motion)” and “Image shift on
stigmating ≈ 6.4 px per modulation · aim for 0”. At final WD use one
five-point meter fit per ap/sc pair, restore on no improvement. Zero
beam shift and scan rotation at setup; leave source alone (gunMeta:
“Source Tilt for maximum brightness (Crossover), then Source Shift
(Modulator)” changes current, not an image-centre meter).

At each rung compare central-half strong reflection at current focus and
±20 µm (upper two ±8 µm), keeping baseline if no score exceeds 3.
At 2200× with a detectable lattice, scan stigX then Y, ±0.2 then ±0.1,
maximising the weaker full-frame reflection; refocus after each axis
(±10 then ±5 µm). Pitch/pose prior may fail on a new array. Up to 24
extra scans, 36 writes plus ~12 alignment writes. Reject charged or
unscorable optical trials. At 4500/9300 keep 4/8 repeats, extend to
12 if needed, stop if summed incident electrons <40/px; individual
focus trials are still noisy. No registration within a burst.

## Working distance, for the operator's decision

Shorter WD can reduce probe aberrations and may improve BSE collection
if detector solid angle increases; it can also reduce depth of field.
At 10.73 mm spotMeta reports 24.3/7.96 nm probes at spots 6/3, **not**
a WD comparison; no calibrated resolution or BSE gain at 7 mm is given.
the operator's 7 mm is a judgement, not a measured clearance: at 25.4° and
wdMin 3.398 mm the coplanar rule above requires 6.398 + 0.429 R mm
(R in mm), so 7 mm permits only ~1.4 mm radius; 10 mm radius would
require ~10.69 mm. Holder size and off-axis clearance remain unknown.

Default WD locked. Opt-in practice command (not run):

    HF_HUB_OFFLINE=1 uv run --extra vision python scripts/collect_cone.py try-hunt-cone-angle --restart --tilted-start --approach-wd-mm 7

Only opening tilt 10–26°, no change of tilt or stage rotation. Reject
below max(7 mm, wdMin + 3 mm) or above start. At 100× after survey,
first single-key WD step ≤0.5 mm; settle and refresh every step, verify alarm explicitly
false, both WD and tilt readbacks, rotation and unchanged wdMin. Track
focus electronically by the WD delta (feed-forward, not a peak fit),
redetect the unique square and log both shift and offset in pixels.
After each verified image, split remaining travel evenly into steps
≤1.1 mm only if extrapolating the latest shift per mm puts the entire
projected square inside the central half in both axes; otherwise take
≤0.5 mm. Include residual offset when skipping XY inside the central
quarter. Recenter at the end or if outside that quarter. Lost square or invalid pose stops; no blind
rollback. At final WD use five central-band samples instead of 9+5,
then ladder optics. 10.729→7 mm: 0.5 then 3 × 1.07633 mm for small
shifts. Stub measured 9 writes/4 scans (~18–25 s estimated) vs 24/8
(~35–50 s) for fixed steps and XY every time, excluding initial XY.
Large shifts can still cost 24/8. From 44 writes/83 s baseline, estimate ~90–98 writes/205–235 s
without approach, ~91–100/210–245 s with short-shift approach and shorter focus,
~106–115/225–270 s if all steps stay small with XY moves.
Latency, recovery, signal and alignment are unverified; 119 writes and
275 s remain stop gates, not guaranteed completion or a network timeout.

## Registered rim experiment (offline, Dec 16)

`cone.joint_rim_angle` needs labelled edge samples for the **same**
pillar, registered relative to its nominal foot, with known scale and pose.
Undo the top's −600 sin(tilt) nm row shift, divide rows by cos(tilt),
then undo in-plane rotation. Fit a shared centre and two radii to all
deprojected points by radial least squares; report atan((base−top)/600 nm)
from vertical. One good view suffices because height and circularity are
assumed. Rotation changes which arcs survive, not the circular model.

`pytest -qs tests/test_cone_joint.py`: 40 seeds each at 0.030, 0.055,
0.090 rad; 2 nm/px, 96 nm top radius, Gaussian 1.5 px blur on isolated
normal step profiles, 6.5% intensity noise, 0.6 px SD translation per
axis per view. Fixed blocked sector plus hidden far base. All 120 fits
per budget accepted within 10% relative error. Worst errors:
15° alone 1.69%; 15° + 30° same azimuth 0.91%; replacing second
with 30° at 90° azimuth 4.36%; all three 4.62%. Prefer two same-azimuth
frames here; changed visibility made registration errors matter more.
These are simulated frames per site, not acquisition instructions.

Require ≥8 samples and ≥60° extent per rim, Jacobian condition ≤30,
consistent per-view rim residuals and positive flare. Propagate independent
edge SD (0.3 px or larger observed RMS) and coherent view translations
through the linearized fit; reject if twice estimated angle SD exceeds
10%. This is a screening heuristic, not calibrated coverage. Sample
independent profiles only. No modelling of merged steps, systematic
edge offsets, pose or height bias, mismatched pillars or noncircularity.
Visibility and labels supplied; real SEM rim extraction remains unverified.

## Fixed-pose two-axis practice (2026-12-17; supersedes tilted ladder above)

Offline reproduction: `UV_OFFLINE=1 uv run --extra vision python scripts/cone_spectral.py`.
Focus offsets in µm from 10729.07 µm WD. Each pair is the 770 nm
projected fundamentals in Fourier RMS units, not physical sharpness.
At 1000× use a central 350×360 crop to exclude square edges.

* 113018: −18.9 only, 2200× 147/5.8, 4500× 168/2.4,
  9300× 74.5/0.6 (last PNG not in cone.json).
* 030512: 1000× −203 0.6/0.5, −183 1.2/0.3, −163 0.1/0.7
  (charged). No detectable fundamentals. 300× preparation aliases.
* 085016: original stig, after recovery at 2200×, −153 7.6/97,
  −143 11/88, −133 13/78, −123 11/67, −113 6/52, −93 16/18.
  Then changed both controls, ending −153 at 9300× 8.6/79.7.
  The old objective drove toward one direction and away from the other.
  Initial 2200× frame 27 was charged, not a valid baseline.

Opposite stripes support, but do NOT prove, a line pair. Treating −19
and −153 as approximate maxima suggests split 134 and midpoint −86
(focus 10.643 mm), consistent with −84/−100 elsewhere. Neither maximum
is bracketed at common settings; no measured surface offset yet.

Practice only:
`HF_HUB_OFFLINE=1 uv run --extra vision python scripts/collect_cone.py try-hunt-cone-angle --restart --tilted-start`.
No approach option. Below 10° CLI stops rather than levelling. Prepare
on the disc; one 100× overview; no square band scans or 1000× rung.
At 2200× cap rate at 0.00035 (spot 5 expected), align_fast once,
sample WD−90 ±140 in 20 µm steps. Fit local log-amplitude vertices;
require both peaks bracketed. Optimize product at midpoint (one split
cannot identify two controls), remeasure both lines after each round.
Accept ≤10 µm split after at least two scales without losing >5% product.
Otherwise restore initial stig. See frames[].line_search; absent/false
ok means unverified, including recovery. End rungs use local product only.
15+16 per round (2–3 rounds) trial scans; ~65–82 writes for optical
search including control restores, ~100–130 total, ~170–230 simulated
seconds at observed 2.45 s per full scan, excluding retries. CLI guard
140 writes/515 wall seconds, not a server clock. Collection only.

**Do not answer from current data.** Final eight 9300× frames averaged
in magnitude give harmonics (8.6,79.7), (1.5,23.5), (0.8,10.3),
(1.2,0.9). Weak axis has no clear second harmonic. Stress test a
folded symmetric wall band with unknown yield and Gaussian blur, using
measured amplitudes as the effective transfer, even counting noise bins
as signal. A 6° band (63 nm) versus 8° (84 nm) with 16.16 nm less blur
in quadrature (e.g. 50 to 47.3 nm) matches variance. Sinc × Gaussian
response difference across these modes is only 0.23 sigma even with
perfect phase registration, white noise and eight independent scans.
Equal-prior Gaussian discrimination error ~45%; minimax relative error
for one common answer 14.3%. This is a counterexample for the observed
axis profiles, not a PSF measurement or a bound for all 2D detectors.
No calibrated wall contrast/PSF or identified top and base; cannot
certify 5% uncertainty or 10% accuracy. Reassess mixed harmonics and
edge physics after verified correction. No answer path enabled.

## 2026-12-17 cone3 — offline only; not scored-ready

092446 did not hit a 0.5 control limit. The first focus scan measured
10.54376 and 10.72425 mm (180.49 µm split). At their midpoint the two
peaks were 1.1 and 1.6. Even the best first-round trial (+0.2 Y) only
reached 2.9 and 2.4. The objective set every product to zero below
3 on either axis; no trial could win. The next two scans failed to
bracket both lines; the last split was still 172.93 µm. Baseline
restoration was inevitable.

The flat agent now levels only, locks the verified pose and WD, prepares
on the disc, takes one overview at 100×, then jumps to the square at
2200× BSE after reducing current. No square retries at low mag. Stop
on charging, missing charging flag, touch alarm or loss of pose.
No approach or positive tilt in the agent, bracket or collector CLI.
At 2200× cap 0.00035 C/m²/s; later 0.0007. Search a ring of eight
control offsets, radius clamp(split/360 µm, 0.36, 0.65), plus origin,
using both peaks at midpoint ±18 µm. Refine with ±0.18 and ±0.10
parabolic fits on each axis, max displacement 0.9 per control.
Verify on an independent 11-frame scan. Require a weighted log-parabola
on each direction, estimated split + 2 standard errors <10 µm, and
preserved midpoint product. A single split does not prove isotropic blur.

Flat avoids subtracting 257 nm of height parallax, focus variation
and far-side occlusion. Register each 9300× scan by two continuous
phases of the known rotated 770 nm lattice. Fold into 96×96 bins and
save cell.npy. Fit complex harmonics to a pair of nested uniform disks
with independent signed contrasts, Gaussian PSF and bin aperture.
Angle = atan((base radius − top radius)/600 nm). Check both possible
centres, residual, physical radii, blur, and independent temporal halves.
Relative uncertainty proxy = max(2×local width SE/width, half-burst
discrepancy, 2.5% floor); raise to ≥15% if width <58 nm or <2.5σ blur.
Reject above 8%. This is conditional on the model, NOT a calibrated CI.

Offline reproduction: HF_HUB_OFFLINE=1 uv run --extra vision python scripts/sim_cone.py
Eight cases per angle: 15/30 nm Gaussian sigma, 40/200 total incident
electrons per pixel over four frames, yields background/top/wall
0.50/0.75/(0.85 or 1.05), Poisson counts, 160 nm top radius, random
translations, ~230 pillars/frame. Tilt comparison: optimistic isolated
projected front meridian, known direction, 200 independent pillars,
three yields and two blurred steps, with or without 5 nm differential
edge bias. No claim that real yields, registration or PSF match.

Degrees:                  2     3     4     5     6     8    10    12    15
Flat max error %, raw:   76    77    12    28   7.1   1.1   .51   .50   .28
Flat accepted / 8:        0     0     0     0     4     8     8     8     8
Tilt max error %:        30    20    16    13    12   9.1   7.0   5.3   3.8
Tilt +5 nm max %:        37    25    19    15    13  10.0   7.9   6.4   5.0

None of 36 accepted flat cases missed 10%; selection thresholds tuned
on this grid. Neither geometry demonstrated reliable 2–5° recovery.
Initial ungated fit had bad accepts at 2° and 5°. No real resolved
flat BSE wall yet. Saved 092446 tilted burst rejected. Unknown model
bias, taper distribution, PSF, charging and flat survey success remain.
A weak or invisible wall may make the angle unidentifiable.

Practice commands (run separately on a live runner, never offline):
- HF_HUB_OFFLINE=1 uv run --extra vision semhunt agent try-hunt-cone-angle --scripted --restart
- HF_HUB_OFFLINE=1 uv run --extra vision python scripts/bracket_size.py try-hunt-cone-angle --restart
- Omit --restart on the second command to summarize prior probes only.
The second command uses up to three low probes, stopping on acceptance;
assumes constant multiplicative bias and that the raw estimate passes.
Do not apply that inferred correction without independent validation.
A refused bracket measurement sends no probes and can leave a practice
slot open. Allow for the server timeout. As with other tasks, the
existing scored gate is unchanged. Budget estimate ~110–130 writes,
210–260 s server from 092446's 112 writes, 209.8 s / 101 scans and
the added pairs minus the intermediate burst. Hard acquisition limits
140 writes, 515 wall seconds. Server and wall clocks need not agree.
