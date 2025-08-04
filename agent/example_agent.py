# local-ai-stack/agent/example_agent.py
"""Tool-calling loop over the local /generate API.

Model emits `TOOL: name: arg` on a line to call a tool; we run it, feed the
result back, and continue until it emits `ANSWER: ...`.
"""

import re

import requests

from .tools import run_tool

API = "http://127.0.0.1:8000/generate"
TOOL_RE = re.compile(r"^TOOL:\s*(\w+):\s*(.*)$", re.M)
ANSWER_RE = re.compile(r"^ANSWER:\s*(.*)$", re.M)

SYSTEM = (
    "You can call tools. To call one, output a line:\n"
    "TOOL: <name>: <argument>\n"
    "When done, output:\nANSWER: <final answer>\n"
    "Tools: calculator, search.\n"
)


def call_model(prompt, max_tokens=256):
    r = requests.post(API, json={"prompt": prompt, "max_tokens": max_tokens})
    r.raise_for_status()
    return r.json()["text"]


def run(question, max_steps=6):
    prompt = f"{SYSTEM}\nQuestion: {question}\n"
    for _ in range(max_steps):
        out = call_model(prompt)
        prompt += out
        m = ANSWER_RE.search(out)
        if m:
            return m.group(1).strip()
        t = TOOL_RE.search(out)
        if t:
            result = run_tool(t.group(1), t.group(2).strip())
            prompt += f"\nRESULT: {result}\n"
    return "[no answer within step budget]"


if __name__ == "__main__":
    import sys
    print(run(" ".join(sys.argv[1:]) or "What is 2+2?"))
