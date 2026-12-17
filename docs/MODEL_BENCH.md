# Step-choosing model: Gemma against Haiku (2026-12-16, offline)

`scripts/bench_models.py`: same prompt, tools, seeds and fake microscope; 4 cases x 5 seeds. Haiku through
`agent/claude_cli.py` (Claude CLI, subscription login). Raw rows: bench/2026-12-16-gemma-haiku-fake.json.

| Model | Correct | Steps | Model time per run |
|---|---|---|---|
| gemma4:e4b | 20/20 | 5.5 | 5.5 s |
| claude-haiku-5-5 | 20/20 | 5.5 | 12.9 s |
| rule script (no model) | 16/20 | 5.9 | 0 |

The script's 4 misses are all in the no-hint case (unranked list with decoys): there the model's choice matters.
Both models are at the ceiling, so this does not rank them. 7.4 s more is about 0.8 % of a score (t_ref 900 s).
Not covered: live runs, images, real gap or wire candidates. scored_run.py still supports Ollama models only.
