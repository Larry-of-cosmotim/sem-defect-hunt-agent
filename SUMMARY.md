# Universal SEM Defect Hunt Agent | Challenge 3.2

Team Larry_on_SEM

One agent, nine defect tasks on a simulated scanning electron microscope (SEM). So far it has answered five scored tasks, all correctly, for **3630.53 points**. Each took a single attempt.

## Who makes each decision?

A small language model (gemma4:e4b), running locally through Ollama, reads the task and the text reports of a handful of tools. It picks the next tool and the candidate to inspect. It never sees raw controls and makes about six calls per run.

Python does the microscopy. It levels the stage, raises the signal, finds focus, surveys the sample, ranks candidates, zooms in, checks the target and measures it. Preparation, coordinates, budgets and inspection are shared by all tasks. Only the detectors are specific: a crack matters inside a pad, a square inside a lens, a particle between sensor fingers.

## What the instrument taught us

**Focus must survive noise.** The focus test estimates how much edge strength noise alone would give, and refuses a peak that does not stand clear of it.

**Straight edges can lie about focus.** With an astigmatic beam, parallel sensor fingers look sharpest about 75 µm away from true focus. Half of our early gap-particle searches ran there and missed the particle. The agent now recognises these line foci, aligns the column, and corrects the stigmator on the particle itself. Practice answers with about 4% of the astigmatism left were accepted as sharp; those with 7% or more were refused.

**Charging moves the image.** Insulating samples slid by up to 2.3 µm while we looked at them. The panel gives the size of this drift but not its direction. Tracking the target as the drift grows gives both, and extrapolating to zero drift gives the true position. We found this only after scoring: the correction predicts errors of 0.10, 1.90 and 2.01 µm for three scored answers, and the scores imply about 0.16, 1.69 and 1.77 µm. It is in the code now, but those scores do not include it.

**Practice verdicts can calibrate a ruler.** Practice allows three answers. Deliberately shifted values showed that we read particle diameters 2 to 4% too small on four samples. After a 2.8% correction, the scored diameter earned about 99% of the accuracy points.

**Safety.** The model cannot move the stage toward the lens. One guarded routine can, after estimating the clearance. A touch alarm ends the run. None occurred in a scored run.

## Results and limits

<!-- results -->
Task | Practice evidence | Points
---|---|---:
Particle diameter | 6 in a row since the centring fix | 921.63
Pad crack | 7 in a row | 894.38
Etched square | 8 in a row | 666.14
Unetched square | 9 in a row | 622.47
Loose particle | 11 of the last 12 | 525.91
Gap particle | 7 of 16 since the new focus method | [pending]
Wire short | Planted defects only | [pending]
Wire break | Planted defects only | [pending]
Pillar angle | No readable wall yet | [pending]

Code: [CODE LINK]
<!-- end -->

Practice earns no points, and the counts come from successive code versions, so they are not success rates of the final code. The unetched square was scored under the operator name Yitian, the other four under sem-agent. All five scored runs used the same agent and model.

Not solved: the wire detectors have only found defects that we planted in real images, and the pillar images do not yet show a readable sidewall. In a separate offline test, Gemma and Claude Haiku 5.5 each solved 20 of 20 simulated cases against 16 of 20 for a fixed script, so the larger model brought no gain there. The code was written largely by AI coding agents under the direction of the team.

## Reproduce

Needs uv, Ollama with `gemma4:e4b`, and a competition key in `.env`. A practice run: `uv run --extra vision semhunt agent try-hunt-particle-find --restart`. Offline tests: `HF_HUB_OFFLINE=1 uv run --extra vision pytest -q`.
