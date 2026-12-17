# Charging under the beam (2026-12-16, offline; nothing here is tested live)

## Model (fitted to the saved runs of 2026-12-16)
- What counts is the dose RATE per scanned area, R = probe current / (HFW x 0.75 HFW) [C/m2/s], on an insulating
  object, held for some seconds. R grows with mag^2. Dwell does not enter: the beam scans all the time, so less
  current with longer dwell helps only through the lower current.
- Charge builds up and leaks: Q' = R - Q/tau on the sim clock `t`. The flag is on while Q >= Qc. A large stage move
  resets Q; a 0.7 um centring move does not. Fit on the flag alone: tau 8 to 10 s, Qc 0.008 to 0.015 C/m2 for seven
  objects (BSE). Not exact: 081214 (tau 10) and 071456 still have 2 to 4 wrongly predicted frames each.
- Independent read-out: panel `stageMeta` "charge drift N nm". Its growth per second follows the charge (tau about
  4 to 5 s from its curve, so tau is only known to a factor 2). The flag came on at about 90 to 120 nm/s (071456,
  075225, 081214). The drift itself decays slowly (order 60 s), up to 4 to 6 um after a charged spell.
- The object matters. At the same kV, spot, dwell, mag and timing, 071456 (bright, contrast 161 %) charged after about
  5 s and 080620 (65 %) never did: its drift grows too, but levels off near 75 nm/s. 124 to 156 % charged; 061554
  (177 %, another sample) never did at 5 times that rate. So survey contrast does NOT predict it.
- At mag 300 (R about 4e-5) nothing charges in the particle runs, so the survey cannot warn in advance.
- ETD on the etched metalens charges at far lower doses (charge_probe.json 004619); BSE is off there at once.

## What the code does
`Toolbox._plan`, diameter tasks only, and only when there is a `charging` read-out: the inspect magnification is capped
so that R <= `SAFE_DOSE_RATE` (7e-4 C/m2/s: mag about 1390 at spot 8), but the particle keeps `MEASURE_PX` = 80 px.
At spot 8 this is enough from 6.6 um up (10 um: 112 px). Smaller particles exceed the safe rate.
If `charging` still shows, `_uncharge` (during inspect and now also `measure diameter`) takes both current steps at
once (spot 8 -> 6, dwell x 3), rests at mag 300, returns. Other tasks keep one step at a time, as before.
`measure diameter` never measures a frame taken while `charging` is True; it fails with "target is charging".
Stage Z, tilt and wd are never written.

Diameter on saved frames resampled to fewer pixels, with noise added (model definition), against native:
10 um particles (081506, 080620) -0.1 to -0.5 % at 112 to 80 px; 081214 +0.2 %; 4.3 um (061554) +1.0 to +1.7 %.

## Cost (estimated from saved runs, not measured live)
Particle >= 6.6 um: as a correct run today, about 75 writes and 150 s (one intermediate zoom fewer).
Smaller insulating particle: 2 writes and about 10 s more. Budget: 150 writes, 600 s.

## Unchanged
Locate, side-length and all runs without a `charging` read-out: identical control writes and waits, old and new code
(16 fake runs of locate and diameter; only the 4 diameter runs with the read-out differ). Other tasks are excluded by
`_diameter_task()`.

## Not solved
- Not tested live. The lower magnification is checked on resampled frames only; a real frame there, and the focus
  sweep's contrast there (a scored run needs 1.25), have not been seen.
- If a particle does charge, the leftover drift (um, slow to decay) can still make centring fail (075225). The fix
  here is to avoid onset, not to recover from it.
- Small insulating particles (< 6.6 um) rely on the reactive step; whether spot 6 is enough at their mag is from the
  model only.
- The fake's model (`enable_dose_charging`) has build-up, leak and the flag, no image drift.
- 080900 (only faint candidates) is a different failure and is not addressed.
