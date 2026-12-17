# Universal SEM Defect Hunt Agent

Entry of team Larry_on_SEM for Challenge 3.2 of the Microscopy Hackathon 3: one agent that finds and measures nine kinds of defects
on a simulated scanning electron microscope.

- **[Summary](SUMMARY.md)** ([PDF](SUMMARY.pdf)): approach, results, limits
- **[Video](video/hunt_narrated.mp4)** (about 2 minutes, with [captions](video/hunt_narrated.srt))
- **Code:** `src/semhunt` (microscopy tools and agent), `prompts/agent.md` (the one prompt for all tasks), `scripts`, `tests`
- **Method notes:** `docs` (charging, charge drift, gap particles, sharpness, size calibration, wires, pillars, model comparison)

## How it works

A small local language model (gemma4:e4b through Ollama) chooses the next tool from text reports. Python does the microscopy:
prepare, survey, inspect, measure, submit. See `src/semhunt/agent/tools.py` for the tools and `src/semhunt/agent/loop.py` for the loop.

## Run it

Needs [uv](https://docs.astral.sh/uv/), Python 3.12 and, for the agent, [Ollama](https://ollama.com) with `ollama pull gemma4:e4b`.

```
HF_HUB_OFFLINE=1 uv run --extra vision pytest -q                                  # offline tests
uv run semhunt set-key                                                            # store a competition key in .env
uv run semhunt briefs                                                             # save the task descriptions
uv run --extra vision semhunt agent try-hunt-particle-find --restart              # one practice run
```

Tests that replay recorded microscope runs are skipped here, because the recordings are not part of the repository.
A scored run needs an entry in `docs/SCORED_GO.json` and a typed confirmation: see `scripts/scored_run.py`.

Built on the official [semtwin](https://github.com/daguiam/semtwin-hackathon) client (CeCILL-B).
