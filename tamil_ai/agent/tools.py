"""Tool registry and built-in tools (calculator, date/time, retrieval, memory,
sandboxed Python, guarded web search / fetch)."""

from __future__ import annotations

import ast
import html.parser
import ipaddress
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

MAX_OUTPUT_CHARS = 4000

_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


@dataclass
class ToolResult:
    ok: bool
    output: str
    seconds: float = 0.0


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def validate(self, args: dict) -> Optional[str]:
        props = self.parameters.get("properties", {})
        for req in self.parameters.get("required", []):
            if req not in args:
                return f"missing required argument {req!r}"
        for k, v in args.items():
            if k not in props:
                return f"unknown argument {k!r}; allowed: {sorted(props)}"
            t = props[k].get("type")
            if t in _JSON_TYPES and not _JSON_TYPES[t](v):
                return f"argument {k!r} must be of type {t}"
        return None


class ToolRegistry:
    def __init__(self, tools=()):
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} already registered")
        self._tools[tool.name] = tool
        return tool

    def tool(self, name: str, description: str, parameters: Optional[dict] = None):
        """Decorator form: ``@registry.tool("name", "what it does", {...schema...})``."""
        def deco(fn):
            self.register(Tool(name, description, parameters or {"type": "object", "properties": {}}, fn))
            return fn
        return deco

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict]:
        return [t.spec() for t in self._tools.values()]

    def call(self, name: str, arguments: Optional[dict] = None) -> ToolResult:
        t0 = time.time()
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"Error: unknown tool {name!r}. Available tools: {self.names()}")
        args = arguments or {}
        problem = tool.validate(args)
        if problem:
            return ToolResult(False, f"Error: {problem}", time.time() - t0)
        try:
            out = tool.fn(**args)
            text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
            if len(text) > MAX_OUTPUT_CHARS:
                text = text[:MAX_OUTPUT_CHARS] + f"... [truncated {len(text) - MAX_OUTPUT_CHARS} chars]"
            return ToolResult(True, text, time.time() - t0)
        except Exception as e:  # tool errors go back to the model, they do not crash the agent
            return ToolResult(False, f"Error: {type(e).__name__}: {e}", time.time() - t0)


# ------------------------------------------------------------------ calculator
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin,
    "acos": math.acos, "atan": math.atan, "exp": math.exp, "log": math.log, "log10": math.log10,
    "log2": math.log2, "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
    "radians": math.radians, "degrees": math.degrees, "gcd": math.gcd, "min": min, "max": max,
    "factorial": math.factorial,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b}


def safe_eval(expression: str) -> Any:
    """Evaluate an arithmetic expression without ``eval``: only numbers, + - * / // % **,
    parentheses, a fixed set of math functions and constants.  Exponentiation is bounded."""
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if not expr or len(expr) > 500:
        raise ValueError("expression must be 1-500 characters")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.Name) and n.id in _CONSTS:
            return _CONSTS[n.id]
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow):
                if abs(b) > 10000 or (a not in (0, 1, -1) and abs(b) * math.log2(abs(a) or 1) > 20000):
                    raise ValueError("exponent too large")
                return a ** b
            fn = _BIN.get(type(n.op))
            if fn is None:
                raise ValueError("operator not allowed")
            return fn(a, b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            args = [ev(x) for x in n.args]
            if n.func.id == "factorial" and (len(args) != 1 or not isinstance(args[0], int) or not 0 <= args[0] <= 500):
                raise ValueError("factorial needs an integer between 0 and 500")
            return _FUNCS[n.func.id](*args)
        raise ValueError("unsupported expression")

    result = ev(ast.parse(expr, mode="eval"))
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise ValueError("result is not a finite number")
    return result


# --------------------------------------------------------------------- web guard
def assert_public_url(url: str) -> None:
    """Reject non-http(s) URLs and hosts resolving to private, loopback, link-local or
    otherwise non-public addresses (SSRF guard).  Best effort: pair with an egress firewall."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("only http and https URLs are allowed")
    host = parts.hostname
    if not host:
        raise ValueError("URL has no host")
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise ValueError(f"cannot resolve host {host!r}: {e}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise ValueError(f"refusing to fetch non-public address {ip}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        assert_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _TextExtractor(html.parser.HTMLParser):
    _SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(markup: str) -> str:
    p = _TextExtractor()
    p.feed(markup)
    text = "".join(p.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def fetch_url(url: str, max_bytes: int = 1_000_000, timeout: float = 10.0) -> str:
    assert_public_url(url)
    opener = urllib.request.build_opener(_SafeRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "TamilAI-agent/0.1", "Accept": "text/html,text/plain,*/*;q=0.5"})
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(max_bytes + 1)[:max_bytes]
        ctype = resp.headers.get("Content-Type", "")
        charset = resp.headers.get_content_charset() or "utf-8"
    text = raw.decode(charset, errors="replace")
    return html_to_text(text) if "html" in ctype.lower() or text.lstrip().startswith("<") else text


class _ResultParser(html.parser.HTMLParser):
    """Parses DuckDuckGo's HTML endpoint (result__a links and result__snippet)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.results: list[dict] = []
        self._mode = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag == "a" and "result__a" in cls:
            href = a.get("href", "")
            q = urllib.parse.parse_qs(urllib.parse.urlsplit(href).query)
            if "uddg" in q:
                href = q["uddg"][0]
            self.results.append({"title": "", "url": href, "snippet": ""})
            self._mode = "title"
        elif "result__snippet" in cls and self.results:
            self._mode = "snippet"

    def handle_endtag(self, tag):
        if tag in ("a", "td", "div", "span"):
            self._mode = None

    def handle_data(self, data):
        if self._mode and self.results:
            self.results[-1][self._mode] += data


def default_search_backend(query: str, max_results: int = 5) -> list[dict]:
    """SearXNG JSON API when ``TAMIL_AI_SEARXNG_URL`` is set, else DuckDuckGo HTML."""
    searx = os.environ.get("TAMIL_AI_SEARXNG_URL")
    if searx:
        url = searx.rstrip("/") + "/search?" + urllib.parse.urlencode({"q": query, "format": "json"})
        # the operator configured this endpoint explicitly, so it is trusted (often localhost)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "TamilAI-agent/0.1"}), timeout=10) as r:
            data = json.loads(r.read(2_000_000).decode("utf-8", "replace"))
        return [{"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")}
                for x in data.get("results", [])[:max_results]]
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    markup = fetch_raw(url)
    parser = _ResultParser()
    parser.feed(markup)
    return [{k: " ".join(v.split()) for k, v in r.items()} for r in parser.results[:max_results]]


def fetch_raw(url: str, max_bytes: int = 1_000_000, timeout: float = 10.0) -> str:
    assert_public_url(url)
    opener = urllib.request.build_opener(_SafeRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (TamilAI-agent/0.1)"})
    with opener.open(req, timeout=timeout) as resp:
        return resp.read(max_bytes).decode(resp.headers.get_content_charset() or "utf-8", errors="replace")


# ---------------------------------------------------------------------- python
def run_python(code: str, timeout: float = 10.0) -> str:
    """Run ``code`` in a separate interpreter (isolated mode, temp cwd, empty env, CPU /
    memory / file-size limits on POSIX).  This is a convenience, NOT a security boundary:
    run the whole service in a container if the code is untrusted."""
    def limits():  # pragma: no cover - runs in the child
        import resource
        cpu = int(timeout) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))

    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", code], cwd=tmp, capture_output=True, timeout=timeout,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8", "HOME": tmp},
                preexec_fn=limits if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return f"Error: timed out after {timeout:g}s"
    out = proc.stdout.decode("utf-8", "replace")
    err = proc.stderr.decode("utf-8", "replace")
    if proc.returncode != 0:
        return (out + "\n" + err).strip() or f"Error: exited with status {proc.returncode}"
    return out.strip() or "(no output)"


# --------------------------------------------------------------------- memory
class MemoryStore:
    """Tiny persistent note store the agent can write to and search (JSONL file)."""

    def __init__(self, path: Optional[str] = None):
        from .retrieval import KnowledgeBase
        self.path = path
        self.kb = KnowledgeBase(chunk_chars=2000, overlap=0)
        if path and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.kb.add_text(json.loads(line)["text"], "memory")

    def remember(self, text: str) -> str:
        self.kb.add_text(text, "memory")
        if self.path:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"text": text, "ts": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
        return "Saved."

    def recall(self, query: str, k: int = 3) -> str:
        hits = self.kb.search(query, k)
        return "\n".join(f"- {h.text}" for h in hits) or "Nothing found."


# ---------------------------------------------------------------- default set
def default_tools(knowledge_base=None, memory_path: Optional[str] = None, enable_python: bool = False,
                  enable_web: bool = False, search_backend: Optional[Callable] = None) -> ToolRegistry:
    """Safe-by-default toolbox.  ``python`` and web tools are opt-in."""
    reg = ToolRegistry()
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}  # noqa: E731

    reg.register(Tool("calculator", "Evaluate an arithmetic expression, e.g. '(15+27)/6' or 'sqrt(144)'.",
                      obj({"expression": {"type": "string"}}, ["expression"]),
                      lambda expression: str(safe_eval(expression))))

    def get_datetime(timezone_name: str = "UTC") -> str:
        try:
            from zoneinfo import ZoneInfo
            tz = ZoneInfo(timezone_name)
        except Exception:
            raise ValueError(f"unknown timezone {timezone_name!r} (use an IANA name such as 'Asia/Kolkata')") from None
        return datetime.now(tz).strftime("%A, %Y-%m-%d %H:%M:%S %Z (UTC%z)")

    reg.register(Tool("get_datetime", "Current date and time in an IANA timezone (default UTC).",
                      obj({"timezone_name": {"type": "string"}}), get_datetime))

    if knowledge_base is not None:
        def retrieve(query: str, k: int = 3) -> str:
            hits = knowledge_base.search(query, k)
            return "\n\n".join(f"[{i + 1}] ({h.source}) {h.text}" for i, h in enumerate(hits)) or "No matching documents."
        reg.register(Tool("retrieve", "Search the local knowledge base and return the best passages.",
                          obj({"query": {"type": "string"}, "k": {"type": "integer"}}, ["query"]), retrieve))

    mem = MemoryStore(memory_path)
    reg.register(Tool("remember", "Save a short note for later conversations.",
                      obj({"text": {"type": "string"}}, ["text"]), lambda text: mem.remember(text)))
    reg.register(Tool("recall", "Search previously saved notes.",
                      obj({"query": {"type": "string"}}, ["query"]), lambda query: mem.recall(query)))

    if enable_python:
        reg.register(Tool("python", "Run Python code and return what it prints.",
                          obj({"code": {"type": "string"}}, ["code"]), lambda code: run_python(code)))
    if enable_web:
        backend = search_backend or default_search_backend
        reg.register(Tool("web_search", "Search the web; returns titles, URLs and snippets.",
                          obj({"query": {"type": "string"}, "max_results": {"type": "integer"}}, ["query"]),
                          lambda query, max_results=5: backend(query, min(int(max_results), 10))))
        reg.register(Tool("web_fetch", "Download a public web page and return its text.",
                          obj({"url": {"type": "string"}}, ["url"]), lambda url: fetch_url(url)))
    return reg
