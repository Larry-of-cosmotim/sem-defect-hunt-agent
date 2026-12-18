"""Model callable for a local Ollama server (POST /api/chat with tools)."""
import httpx


class OllamaModel:
    def __init__(self, model="gemma4:e4b", base_url="http://localhost:11434", temperature=0.0, think=False,
                 timeout=300.0, num_ctx=16384, vision=False):
        self.model, self.think, self.temperature, self.num_ctx = model, think, temperature, num_ctx
        self.vision = vision
        self.client = httpx.Client(base_url=base_url, timeout=timeout)

    def __call__(self, messages, tools):
        body = {"model": self.model, "messages": messages, "tools": tools, "stream": False, "think": self.think,
                "keep_alive": "30m", "options": {"temperature": self.temperature, "num_ctx": self.num_ctx}}
        r = self.client.post("/api/chat", json=body)
        r.raise_for_status()
        msg = r.json().get("message", {})
        calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
                 for c in msg.get("tool_calls") or []]
        return {"content": msg.get("content") or "", "tool_calls": calls}
