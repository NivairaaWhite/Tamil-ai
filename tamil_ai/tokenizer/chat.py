"""Pure-text helpers for the chat / tool-calling format (no tokenizer needed)."""

from __future__ import annotations

import json
import re
from typing import Any

_CALL_RE = re.compile(r"<\|tool_call\|>(.*?)(?:<\|/tool_call\|>|$)", re.S)
_ANY_SPECIAL_RE = re.compile(r"<\|/?[a-z_0-9]+\|>")


def normalize_tool_spec(tool: dict) -> dict:
    """Accept both ``{"name", "description", "parameters"}`` and the OpenAI
    ``{"type": "function", "function": {...}}`` shapes."""
    fn = tool.get("function", tool)
    return {
        "name": fn["name"],
        "description": fn.get("description", ""),
        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
    }


def format_tools_prompt(tools: list[dict]) -> str:
    specs = [normalize_tool_spec(t) for t in tools]
    listing = "\n".join(json.dumps(s, ensure_ascii=False) for s in specs)
    return (
        "You can call tools. Available tools, one JSON schema per line:\n"
        f"{listing}\n"
        "To call a tool, reply with <|tool_call|>{\"name\": \"<tool name>\", "
        "\"arguments\": {...}}<|/tool_call|> and nothing else. "
        "The tool result will arrive in the next message. "
        "When you have what you need, answer the user directly."
    )


def normalize_tool_call(call: dict) -> dict:
    """Return ``{"name": str, "arguments": dict}`` from either call shape."""
    fn = call.get("function", call)
    args = fn.get("arguments", {})
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            args = {"value": args}
    if not isinstance(args, dict):
        args = {"value": args}
    return {"name": fn["name"], "arguments": args}


def render_tool_call(call: dict) -> str:
    c = normalize_tool_call(call)
    return json.dumps({"name": c["name"], "arguments": c["arguments"]}, ensure_ascii=False)


def strip_specials(text: str) -> str:
    return _ANY_SPECIAL_RE.sub("", text)


def parse_tool_calls(raw: str) -> tuple[str, list[dict], list[str]]:
    """Split raw model output (decoded *with* special tokens) into
    ``(content, tool_calls, errors)``."""
    calls: list[dict] = []
    errors: list[str] = []
    for m in _CALL_RE.finditer(raw):
        body = m.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as e:
            errors.append(f"tool call is not valid JSON ({e.msg} at position {e.pos})")
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            errors.append('tool call must be a JSON object with a string "name"')
            continue
        try:
            calls.append(normalize_tool_call(obj))
        except (KeyError, TypeError) as e:  # pragma: no cover - defensive
            errors.append(f"malformed tool call: {e}")
    content = strip_specials(_CALL_RE.sub("", raw)).strip()
    return content, calls, errors


def content_to_text(content: Any) -> str:
    """Flatten message content (str | None | list of parts) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) and p.get("type", "text") == "text" else ""
            for p in content
        )
    return str(content)
