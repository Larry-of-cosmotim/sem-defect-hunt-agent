"""A deterministic stand-in for the model that follows the ideal procedure by rule.

It reads only what a model would read (the JSON tool results in the message list), so it is both a test
driver and a baseline that needs no model at all.
"""
import json


class ScriptedModel:
    vision = False

    def __init__(self):
        self.tried = []

    def __call__(self, messages, tools):
        results = [(m.get("tool_name"), json.loads(m["content"])) for m in messages if m["role"] == "tool"]
        if not results:
            return call("read_task")
        name, r = results[-1]
        task = next((x for n, x in results if n == "read_task"), {})
        if name == "read_task":
            return call("measure_cone" if r.get("cone") else "prepare")
        if name == "measure_cone":
            if r.get("ok"):
                return call("submit", candidate_id=r["id"])
            return call("give_up_reason", text=r.get("error", "unverified angle"))
        if name == "prepare":
            return call("survey") if r.get("ok") else call("prepare")
        if name == "survey":
            if not r.get("ok"):
                return call("give_up_reason", text="survey found no candidates")
            return self._inspect(r.get("suggested") or _biggest(r["candidates"]))
        if name == "inspect":
            if r.get("ok"):
                self.last = r["id"]
                if task.get("answer") == "measure":
                    return call("measure", kind=(task.get("quantity") or "diameter").replace(" ", "_"))
                return call("submit", candidate_id=r["id"])
            nxt = [i for i in range(1, 9) if i not in self.tried]
            if not nxt or len(self.tried) >= 4:
                return call("give_up_reason", text="no candidate passed the checks")
            return self._inspect(nxt[0])
        if name == "measure":
            if r.get("ok"):
                return call("submit", candidate_id=self.last)
            return call("measure", kind=r.get("kind", "diameter"))
        return call("give_up_reason", text=f"unexpected state after {name}")

    def _inspect(self, i):
        self.tried.append(i)
        return call("inspect", candidate_id=i)


def call(name, **arguments):
    return {"content": "", "tool_calls": [{"name": name, "arguments": arguments}]}


def _biggest(rows):
    """Id of the largest candidate in the survey rows (used when the tools make no suggestion)."""
    def size(row):
        return float(row.split(":", 1)[1].split("um")[0].split("x")[0])
    return int(max(rows, key=size).split(":")[0])
