"""Tool-using agent loop (model decides -> tool runs -> result fed back -> repeat)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

from .. import constants as C
from .tools import ToolRegistry

MAX_PARALLEL_CALLS = 4


@dataclass
class Completion:
    content: str
    tool_calls: list[dict] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_truncated: bool = False


class ChatBackend(Protocol):
    def complete(self, messages: list[dict], tools: Optional[list[dict]] = None, params=None) -> Completion: ...


@dataclass
class ToolTrace:
    name: str
    arguments: dict
    output: str
    ok: bool
    seconds: float


@dataclass
class AgentResult:
    answer: str
    messages: list[dict]
    traces: list[ToolTrace]
    steps: int
    finish_reason: str   # "answer" | "max_steps"


class Agent:
    def __init__(self, backend: ChatBackend, tools: ToolRegistry, system_prompt: Optional[str] = C.DEFAULT_SYSTEM_PROMPT,
                 max_steps: int = 6, params=None):
        self.backend, self.tools, self.system_prompt = backend, tools, system_prompt
        self.max_steps, self.params = max_steps, params

    def run(self, task, on_event: Optional[Callable[[dict], None]] = None) -> AgentResult:
        """``task`` is a user string or a list of chat messages."""
        emit = on_event or (lambda e: None)
        messages = [{"role": "user", "content": task}] if isinstance(task, str) else [dict(m) for m in task]
        if self.system_prompt and messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        specs = self.tools.specs()
        traces: list[ToolTrace] = []

        for step in range(1, self.max_steps + 1):
            comp = self.backend.complete(messages, specs or None, self.params)
            if comp.tool_calls:
                calls = comp.tool_calls[:MAX_PARALLEL_CALLS]
                messages.append({"role": "assistant", "content": comp.content, "tool_calls": calls})
                for call in calls:
                    emit({"type": "tool_call", "step": step, **call})
                    res = self.tools.call(call["name"], call.get("arguments"))
                    traces.append(ToolTrace(call["name"], call.get("arguments", {}), res.output, res.ok, res.seconds))
                    messages.append({"role": "tool", "content": res.output})
                    emit({"type": "tool_result", "step": step, "name": call["name"], "ok": res.ok, "output": res.output})
                continue
            if comp.parse_errors and step < self.max_steps:
                # malformed call: show the model its mistake and let it retry
                messages.append({"role": "assistant", "content": comp.content})
                messages.append({"role": "tool", "content": "Error: " + "; ".join(comp.parse_errors)
                                 + ". Reply with a valid tool call or answer directly."})
                emit({"type": "retry", "step": step, "errors": comp.parse_errors})
                continue
            messages.append({"role": "assistant", "content": comp.content})
            emit({"type": "answer", "step": step, "content": comp.content})
            return AgentResult(comp.content, messages, traces, step, "answer")

        last = next((m["content"] for m in reversed(messages) if m["role"] == "assistant" and m.get("content")), "")
        return AgentResult(last, messages, traces, self.max_steps, "max_steps")
