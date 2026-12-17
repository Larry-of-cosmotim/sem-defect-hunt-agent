# ASIC tracks — offline, 2026-12-16. Not ready to score.

## What the frames actually show

BSE, squared, image left to right = decreasing stage X. Four strips across
X -301 to -487, Y -148 to +249 µm. Nominal boundaries from the earlier
233635 and 081917 surveys and full 300× surveys, not a depth calibration.
1600× = 0.077515 µm/px, field 79.375 × 59.531 µm. Estimates from perpendicular
profiles averaged along routes, dominant repeat and typical half-prominence
width. Do not equate weak apparent ridges to a measured conductor cross-section.

- A, -301 to -348, horizontal: crack 0050–55 pitch ~2.26, width ~1.0 µm
  (25–26 bright peaks/frame, median spacing 29 px). Not in short close-ups.
- B, -348 to -394, vertical: short 0050–55 ~1.34 / 0.64 µm (24–25 troughs
  per 430 px, ~17 px spacing). Crack 0057–58 has weak competing ~1.8 and
  2.2 µm scales, apparent width ~0.72 µm; not a clean repeat.
- C, -394 to -441, horizontal: short ~0.94 µm modulation and ~4 µm envelope,
  typical peak width ~0.5 µm; crack 0058 ~3.72 µm modulation, irregular
  peaks ~2.03 apart, width ~0.57 µm. Not enough to assign one pitch reliably.
- D, -441 to -487, vertical: no 1600× data. 300× only, 104407 and 105113:
  ~2.2–2.35 / 1.18–1.20 µm apparent, only ~3 pixels across, alias risk.

Working hypothesis A=M4 over B=M3 over C=M2 over D=M1, **low confidence**.
Alternating routing and coarser A than B than fine C in the pooled frames
are consistent with that stack. But at A/B (crack 0052) and B/C (short
0052 and crack 0058) a dark step separates terminating orthogonal patterns;
no resolved overlap or via proves which passes underneath. D does not
continue a clear shrinking trend. Even A in the crack survey reads ~5.1 µm
instead of 2.26. Don't transfer phase/pitch from survey to close-up, or
claim a confirmed layer from top-down contrast. Need practice confirmation.

## Detections and coverage

0000–01 at 100×; 0002–23 at 300× reduced, fixed location during prepare;
0024–43 one 4×5 survey. 0044–48 at 1600× are reduced focus scans, not
five independent tiles. On full fields cropped to nominal target X:

- 104407 short 0049–55: **zero bridges**, no position or runner-up margin.
  X -433.94 to -354.57, Y -154.27 to +204.7 µm. Missing B's entire
  high-X ~7 µm strip and north end above +205. No A coverage.
- 105113 crack 0049–56: **zero breaks**, no position or margin. X -374.61
  to -295.24, Y -154.27 to +254.60: nominal A fully imaged. 0057–58 add
  X -433.94 to -354.57, Y -154 to -45, no A. Most of C and all D missing.
  A non-detection here is **not** explained by missing A tiles.

No proof of absence. Wire modulation SD only ~5–6 against pixel SD 20–25.
A ~10-count change over 10×5 pixels at sigma 20 gives ideal SNR ~3.5.
Detector tests both orientations, fits local half-prominence bands with
both adjacent pitches within 22% of median for breaks; bridges allow
one within 40% if the other stays within 22%. Breaks use half-prominence
midpoints for pitch, search 0.2/0.4/0.6/0.8/1.2/1.6/2.0 wire widths and
check for surviving metal row by row. Bridges search 0.4–2.4 gap widths
in 0.4 increments. Requires both edges and middle, flanks, recovery and persistence;
SNR ≥9 relative to the larger of independent noise and robust filtered
variation. Confidence is a shape/SNR heuristic, not probability. Weak,
oblique, clipped, narrow, nonperiodic or near-step defects can be missed;
a deep full-width scratch can mimic a break. Development data, no verdict.

## Collector timing

At last full survey frame already 311 / 295 wall seconds; last full
close-up ~406 / 411. Short had four ~56–57 s gaps on sets/waits; crack
had 30, 72, 57, 55 s gaps (requested waits 0.37–1.99 s). Consistent with
server throttling/retries (client.py sleeps up to 60 s per retry), not
proof of an HTTP status. Not a double survey. Old 450 s guard exceeded
the runner deadline and could not interrupt a blocked call.

Now 119 writes max, real-time alarm at 270 s from main plus 20 s release
allowance, SIGTERM unwinds through practice release except on touch alarm.
No guarantee of server acknowledgement on network failure, kill -9 or
interrupt before open returns. Atomic tracks.json after planning and each
tile/retry and on exit. Retain prepare focus, no second sweep. Same three
survey positions as 0031/32/39 short or 0028/35/36 crack. Replayed both
orders. The threshold mask can include adjacent logic (crack A estimated
-280 to -333); require four strips within 25 µm of known edges then use
nominal X and measured Y. Not portable to a displaced mask.

## Wiring for the manager

Only track-short / track-crack briefs. Use BSE and normal hunt.prepare
once, squared full 1024×768, no change to approach or working distance.
In Toolbox.survey bypass generic search and dust fallback:

1. fs = list(tracks.window_scan(scope)); areas = tracks.window_areas(fs).
   Stop if empty, charging, unsafe, poor focus or not BSE. i = 1 for short,
   0 for crack. Call tracks.plan_tiles(areas, 1600, scope.ro["hfw"] *
   scope.ro["mag"], (scope.c["stageX"], scope.c["stageY"]), i).
2. For each t, f = scope.grab(mag=1600, stageX=t["x"], stageY=t["y"]).
   Reserve 55 writes / 300 s for inspection; stop on charging. Limit to
   target X: x = f.ro["stage"]["x"] - (np.arange(f.img.shape[1]) -
   f.img.shape[1]/2)*f.pixel; lo, hi = areas[i]["x"]; cols =
   np.flatnonzero((x>=lo)&(x<=hi)). Skip empty. Call tracks.find_wire_bridges
   (short) or tracks.find_wire_breaks (crack) on
   (f.img[:, cols], f.pixel). For each hit use f.to_stage(hit.u+cols[0],
   hit.v), hit.size_um, hit.snr, hit.confidence. Merge overlapping views
   within 0.3 µm, rank distinct by SNR, retain repeats as corroboration.
   No qualified unique candidate or unresolved layer: abstain.
3. In inspect use gap-style dose reduction with compensating dwell and
   full-field focus; aim for 20 pixels across the smaller dimension:
   ceil(20 * hfw_times_mag / (1024 * min(hit.size_um)*1e-6)), e.g. 8270×
   for 0.3 µm. Refit on centred terrace, verify same topology and location,
   continuous metal touching both wires or complete loss through both edges,
   not a scratch. Require sharp, centred, in view, ≥15 px and agreement
   within 0.3 µm; reject charging or unresolved fit. No blind submission.

Both tasks: ~28–33 prepare + 4 survey + 8 search (batch mag with first
move) + ~50 inspect/answer = ~90–95 writes. Observed prepare through
survey handoff ~190 s with stalls; 11 fields ~33 s plus possible ~57 s
stall; inspect allowance 300 s => ~580 s. Enforce remaining budgets,
not a time guarantee. No live zoom, layer, acceptance or timer validation.
