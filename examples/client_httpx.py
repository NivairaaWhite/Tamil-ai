"""Talk to a running server with plain HTTP (no OpenAI SDK needed).

    tamil-ai serve --model run/sft/model &
    python examples/client_httpx.py http://127.0.0.1:8000 [api-key]
"""
import json
import sys

import httpx

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
headers = {"Authorization": f"Bearer {sys.argv[2]}"} if len(sys.argv) > 2 else {}
body = {"messages": [{"role": "user", "content": "வணக்கம்!"}], "max_tokens": 60, "temperature": 0.2}

r = httpx.post(f"{base}/v1/chat/completions", json=body, headers=headers, timeout=120)
r.raise_for_status()
print("reply:", r.json()["choices"][0]["message"]["content"])
print("usage:", r.json()["usage"])

print("\nstreaming: ", end="")
with httpx.stream("POST", f"{base}/v1/chat/completions", json={**body, "stream": True}, headers=headers, timeout=120) as s:
    for line in s.iter_lines():
        if line.startswith("data:") and line[5:].strip() != "[DONE]":
            print(json.loads(line[5:])["choices"][0]["delta"].get("content") or "", end="", flush=True)
print()
