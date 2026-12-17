# Charge drift

Insulating samples charge under the beam, and the whole image slides. A position read from a late frame is off by that shift.
The stage panel gives its size ("charge drift 1.95 um"), not its direction.

While a target is inspected the drift grows, so its apparent stage position is a straight line in the drift. `semhunt.drift` fits
position = offset(column alignment) + slope * drift + shift * focus and answers with the position at zero drift. The fit is used only
when the slope is between 0.5 and 1.25 and the scatter is small. In the recorded runs the slope is usually 0.8 to 1.0.

Check on the three scored position tasks, which were answered before this was known:

| Task | Panel drift at the answer | Fitted correction | Error implied by the score |
|---|---|---|---|
| Pad crack | 0.12 um | 0.10 um | 0.16 um |
| Loose particle | 1.95 um | 1.90 um | 1.69 um |
| Etched square | 2.33 um | 2.01 um | 1.77 um |

The implied error uses score = 1000 q exp(-t/900) and q = 1 - 0.5 error/tolerance, with t from the server's budget counter.
`scripts/dev/drift_fit.py` repeats the fit on saved runs.
