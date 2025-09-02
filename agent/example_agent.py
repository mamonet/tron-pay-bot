# local-ai-stack/agent/example_agent.py
"""Multi-step reasoning + tool-calling loop over the local /generate API.

Model works in a Thought/Action/Observation cycle:
  THOUGHT: <reasoning>
  TOOL: <name>: <argument>       # optional, one per step
  ANSWER: <final answer>         # ends the loop
Observations are fed back so the model can chain several tool calls.
"""

import re

import requests

from .tools import run_tool

API = "http://127.0.0.1:8000/generate"
TOOL_RE = re.compile(r"^TOOL:\s*(\w+):\s*(.*)$", re.M)
ANSWER_RE = re.compile(r"^ANSWER:\s*(.*)$", re.M)

SYSTEM = (
    "Solve the question step by step. Each step, reason then optionally call a tool.\n"
    "Format:\n"
    "THOUGHT: <your reasoning>\n"
    "TOOL: <name>: <argument>   (optional)\n"
    "When you have enough to answer:\n"
    "ANSWER: <final answer>\n"
    "Tools: calculator, search.\n"
)


def call_model(prompt, max_tokens=256):
    r = requests.post(
        API,
        json={"prompt": prompt, "max_tokens": max_tokens, "stop": ["RESULT:"]},
    )
    r.raise_for_status()
    return r.json()["text"]


def run(question, max_steps=8, verbose=False):
    prompt = f"{SYSTEM}\nQuestion: {question}\n"
    for step in range(max_steps):
        out = call_model(prompt).strip()
        prompt += out + "\n"
        if verbose:
            print(f"--- step {step} ---\n{out}")
        m = ANSWER_RE.search(out)
        if m:
            return m.group(1).strip()
        t = TOOL_RE.search(out)
        if t:
            result = run_tool(t.group(1), t.group(2).strip())
            obs = f"RESULT: {result}\n"
            prompt += obs
            if verbose:
                print(obs)
    return "[no answer within step budget]"


if __name__ == "__main__":
    import sys
    print(run(" ".join(sys.argv[1:]) or "What is 2+2?", verbose=True))
