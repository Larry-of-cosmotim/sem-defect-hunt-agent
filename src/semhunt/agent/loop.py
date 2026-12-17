"""Let a model drive a Toolbox: message list in, tool calls out, until it submits, gives up or hits a limit.

``model(messages, tools)`` returns a dict ``{"content": str, "tool_calls": [{"name": str, "arguments": dict|str}]}``
(Ollama-style messages: roles system/user/assistant/tool). Set ``model.vision = True`` to receive images.
"""
import json
import time

from .tools import b64

NUDGE = ("You have not finished. Call exactly one tool now. When the work is done call submit; "
         "if you cannot continue call give_up_reason.")


def run(toolbox, model, prompt, max_steps=40, max_errors=6, log=None):
    """Returns a summary dict: completed, submitted, verdict, gave_up, steps, tool_calls, errors, stopped, seconds."""
    log = log if log is not None else toolbox.log
    event = (lambda kind, **d: log.event(kind, **d)) if log else (lambda *a, **k: None)
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": "Begin. Call read_task first."}]
    event("agent_message", role="user", content=messages[1]["content"])
    schemas = toolbox.schemas()
    t0, steps, consecutive, stopped = time.monotonic(), 0, 0, "step limit"
    last = None                                      # ((tool, arguments), was it refused)
    while steps < max_steps and not toolbox.finished:
        steps += 1
        try:
            reply = model(messages, schemas) or {}
        except Exception as e:                       # a dead model server ends the run, not the process
            stopped = f"model error: {type(e).__name__}: {e}"
            event("agent_model_error", error=stopped)
            break
        content = reply.get("content") or ""
        calls = [c for c in (reply.get("tool_calls") or [])]
        messages.append({"role": "assistant", "content": content,
                         **({"tool_calls": [{"function": {"name": c.get("name"), "arguments": c.get("arguments")}}
                                            for c in calls]} if calls else {})})
        event("agent_message", role="assistant", content=content, tool_calls=calls)
        if not calls:
            consecutive += 1
            toolbox.counts["errors"] += 1
            if consecutive >= max_errors:
                stopped = "model stopped calling tools"
                break
            messages.append({"role": "user", "content": NUDGE})
            event("agent_message", role="user", content=NUDGE)
            continue
        for call in calls[:1]:                       # one tool per step: the state changes after each
            name, args = call.get("name"), call.get("arguments")
            result = toolbox.call(name if isinstance(name, str) else "", args)
            # An inspect that says "not this one" (result["rejected"]) is the procedure working. Errors are bad
            # calls, tool failures and refusals, in particular repeating a call that was just refused.
            repeat = last is not None and last[0] == (name, json.dumps(args, sort_keys=True, default=str)) and last[1]
            failed = not result.get("ok", True) and not result.get("rejected")
            consecutive = consecutive + 1 if (failed or (repeat and not result.get("ok", True))) else 0
            last = ((name, json.dumps(args, sort_keys=True, default=str)), not result.get("ok", True))
            text = json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":"))
            messages.append({"role": "tool", "tool_name": name, "content": text})
            event("agent_tool", name=name, arguments=args, result=result)
            images = toolbox.take_images()
            if images and getattr(model, "vision", False):
                messages.append({"role": "user", "content": "Image for the last result (crop of the target, or a "
                                 "sheet of numbered candidates).", "images": [b64(i) for i in images]})
        if len(calls) > 1:
            messages.append({"role": "user", "content": f"Only the first tool call was run; "
                             f"{len(calls) - 1} other call(s) were ignored. Make one call at a time."})
        if consecutive >= max_errors:
            stopped = "too many consecutive errors"
            break
    if toolbox.finished:
        stopped = "submitted" if toolbox.submitted is not None else "gave up"
    summary = {"completed": toolbox.finished, "submitted": toolbox.submitted, "verdict": toolbox.verdict,
               "gave_up": toolbox.gave_up, "steps": steps, "tool_calls": toolbox.counts["calls"],
               "errors": toolbox.counts["errors"], "stopped": stopped, "seconds": round(time.monotonic() - t0, 1)}
    event("agent_summary", **summary)
    return summary
