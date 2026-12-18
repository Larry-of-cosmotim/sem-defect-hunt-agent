# Universal SEM Defect Hunt Agent | Challenge 3.2

Team Larry_on_SEM

One agent, nine defect tasks on a simulated scanning electron microscope (SEM). Six of nine tasks are solved in scored runs, for **4747.52 points** (best operator per task). Each scored run allows one answer; we used three operators running the same agent.

## Who makes each decision?

A small language model (gemma4:e4b), running locally through Ollama, reads the task and the text reports of a handful of tools. It picks the next tool and the candidate to inspect. It never sees raw controls and makes about six calls per run.

Python does the microscopy. It levels the stage, raises the signal, finds focus, surveys the sample, ranks candidates, zooms in, checks the target and measures it. Preparation, coordinates, budgets and inspection are shared by all tasks. Only the detectors are specific: a crack matters inside a pad, a square inside a lens, a particle between sensor fingers.

## What the instrument taught us

**Focus must survive noise.** The focus test estimates how much edge strength noise alone would give, and refuses a peak that does not stand clear of it.

**Straight edges can lie about focus.** With an astigmatic beam, parallel sensor fingers look sharpest about 75 µm away from true focus. Half of our early gap-particle searches ran there and missed the particle. The agent now recognises these line foci, aligns the column, and corrects the stigmator on the particle itself. Practice answers with about 4% of the astigmatism left were accepted as sharp; those with 7% or more were refused. Our first scored gap-particle answer was refused as not sharp: that beam was about twice as astigmatic as in practice, and the stigmator steps we had tuned on practice samples were too small to show a response. The agent now jumps straight to a stigmator setting learned from earlier runs, then refines it; the second operator's gap-particle answer scored 859.85.

**Charging moves the image.** Insulating samples slid by up to 2.3 µm while we looked at them. The panel gives the size of this drift but not its direction. Tracking the target as the drift grows gives both, and extrapolating to zero drift gives the true position. We found this only after scoring: the correction predicts errors of 0.10, 1.90 and 2.01 µm for three scored answers, and the scores imply about 0.16, 1.69 and 1.77 µm. It is in the code now, but those scores do not include it.

**Practice verdicts can calibrate a ruler.** Practice allows three answers. Deliberately shifted values showed that we read particle diameters 2 to 4% too small on four samples. After a 2.8% correction, the scored diameter earned about 99% of the accuracy points.

**Every scan should count.** Talking to the server, not imaging, took much of the time: about 80 s of wall time for 50 counted seconds. Sharing one budget reading between tools and batching the stage moves cut needless state requests; all eight practice runs on this version were correct. Frames from focus sweeps are now reused to estimate astigmatism instead of taking separate test scans.

**Safety.** The model cannot move the stage toward the lens. One guarded routine can, after estimating the clearance. A touch alarm ends the run. None occurred in a scored run.

## Results and limits

<!-- results -->
Task | Practice evidence | Points
---|---|---:
Particle diameter | 6 in a row since the centring fix | 925.81
Pad crack | 7 in a row | 903.93
Etched square | 8 in a row | 909.55
Unetched square | 9 in a row | 622.47
Loose particle | 11 of the last 12 | 525.91
Gap particle | 7 in a row | 859.85
Wire short | Planted defects only | 0.00
Wire break | Planted defects only | 0.00
Pillar angle | No readable wall yet | 0.00

Code: https://github.com/Larry-of-cosmotim/sem-defect-hunt-agent
<!-- end -->

Practice earns no points, and the counts come from successive code versions, so they are not success rates of the final code. Operators: Yitian (unetched square), sem-agent (particle-find; first tries of the rest) and sem-agent-2 (gap particle, etched square, pad crack, particle diameter). All scored runs used the same agent and model; only the best score per task counts.

Not solved (scored tries gave up): the wire detectors have only found defects that we planted in real images. Live images showed why: the stepped window has four terraces (four metal layers), the wires are about 450 nm apart (5 to 8 pixels at search magnification), and our route assumed two terraces at fixed positions. The pillar images do not yet show a readable sidewall: charging streaks the top view. A second operator's retry of the unetched square gave up on a flat film. Our own sharpness gate, which practice runs bypass, found no texture to focus on. Scored-only code paths need their own practice. In a separate offline test, Gemma and Claude Haiku 5.5 each solved 20 of 20 simulated cases against 16 of 20 for a fixed script, so the larger model brought no gain there. The code was written largely by AI coding agents under the direction of the team.

## Reproduce

Needs uv, Ollama with `gemma4:e4b`, and a competition key in `.env`. A practice run: `uv run --extra vision semhunt agent try-hunt-particle-find --restart`. Offline tests: `HF_HUB_OFFLINE=1 uv run --extra vision pytest -q`.
