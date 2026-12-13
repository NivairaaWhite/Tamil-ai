"""OpenAI-compatible HTTP server (FastAPI) with SSE streaming, tool calls, embeddings,
an agent endpoint, optional bearer-token auth and per-client rate limiting."""

from __future__ import annotations

import hmac
import json
import os
import queue
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Iterator, Optional

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from .. import __version__
from ..agent import Agent, KnowledgeBase, default_tools
from ..api import TamilAI
from ..generation import SamplingParams
from ..tokenizer import content_to_text, parse_tool_calls

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "tamil-ai"
    messages: list[dict]
    tools: Optional[list[dict]] = None
    stream: bool = False
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0, le=5)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0)
    min_p: Optional[float] = Field(default=None, ge=0, le=1)
    presence_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    frequency_penalty: Optional[float] = Field(default=None, ge=-2, le=2)
    repetition_penalty: Optional[float] = Field(default=None, gt=0)
    stop: Optional[Any] = None
    seed: Optional[int] = None
    response_format: Optional[dict] = None


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "tamil-ai"
    prompt: str
    max_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = Field(default=None, ge=0, le=5)
    top_p: Optional[float] = Field(default=None, ge=0, le=1)
    top_k: Optional[int] = Field(default=None, ge=0)
    stop: Optional[Any] = None
    seed: Optional[int] = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str = "tamil-ai"
    input: Any


class AgentRequest(BaseModel):
    """Either a single ``task`` string or a full ``messages`` conversation."""
    task: Optional[str] = None
    messages: Optional[list[dict]] = None
    max_steps: int = Field(default=6, ge=1, le=20)
    use_knowledge_base: bool = True


class DocumentRequest(BaseModel):
    text: str
    source: str = "api"


def _stops(v) -> list[str]:
    if v is None:
        return []
    return [v] if isinstance(v, str) else [str(s) for s in v][:8]


def _params(req, defaults: dict) -> SamplingParams:
    kw = dict(defaults)
    cap = defaults.get("max_new_tokens", 512)
    mt = getattr(req, "max_completion_tokens", None) or req.max_tokens
    if mt:
        kw["max_new_tokens"] = min(mt, cap)
    for name in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                 "repetition_penalty", "seed"):
        v = getattr(req, name, None)
        if v is not None:
            kw[name] = v
    kw["stop"] = _stops(req.stop)
    rf = getattr(req, "response_format", None)
    if rf and rf.get("type") in ("json_object", "json_schema"):
        kw["json_mode"] = True
    return SamplingParams(**kw)


class RateLimiter:
    """Sliding-window limiter keyed by client; thread-safe, memory-bounded."""

    def __init__(self, per_minute: int):
        self.limit, self.hits, self.lock = per_minute, defaultdict(deque), threading.Lock()

    def check(self, key: str) -> Optional[int]:
        """Return None if allowed, else seconds until the next slot."""
        if self.limit <= 0:
            return None
        now = time.monotonic()
        with self.lock:
            q = self.hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(60 - (now - q[0])) + 1)
            q.append(now)
            if len(self.hits) > 10000:
                for k in [k for k, v in self.hits.items() if not v or now - v[-1] > 60]:
                    self.hits.pop(k, None)
            return None


class _CleanupStreamingResponse(StreamingResponse):
    """A StreamingResponse that always runs ``on_close`` when the response ends, however it ends.

    When a client disconnects, Starlette cancels the task that is sending the body. The cancellation
    lands in the sender, not inside the body generator, which stays suspended at its ``yield``; its
    own ``finally`` then runs only whenever the garbage collector gets to it, which can be long after
    (the exception's traceback keeps it alive). Cleanup that must happen promptly - here, telling the
    worker thread to stop so the model is freed - therefore belongs in this ``finally`` instead.
    """

    def __init__(self, content, *, on_close, **kwargs):
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()
            aclose = getattr(self.body_iterator, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()                            # finish the generator now, not at GC time
                except BaseException:                         # incl. cancellation: we are unwinding anyway
                    pass


def create_app(ai: TamilAI, *, api_key: Optional[str] = None, rate_limit_per_minute: int = 0,
               cors_origins: Optional[list[str]] = None, model_name: str = "tamil-ai",
               max_new_tokens_cap: int = 1024, default_max_new_tokens: int = 256,
               knowledge_base: Optional[KnowledgeBase] = None, enable_python: bool = False,
               enable_web: bool = False, memory_path: Optional[str] = None,
               max_body_bytes: int = 8_000_000, max_concurrent: int = 1,
               queue_timeout: float = 120.0, stall_timeout: float = 15.0) -> FastAPI:
    app = FastAPI(title="Tamil AI", version=__version__, docs_url="/docs", redoc_url=None)
    kb = knowledge_base if knowledge_base is not None else KnowledgeBase(embedder=None)
    gate = threading.BoundedSemaphore(max(1, max_concurrent))   # the model is not thread-safe per request
    limiter = RateLimiter(rate_limit_per_minute)
    defaults = {"max_new_tokens": min(default_max_new_tokens, max_new_tokens_cap)}
    started = time.time()
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_methods=["*"], allow_headers=["*"])

    def err(status: int, message: str, etype: str = "invalid_request_error", **extra):
        return JSONResponse({"error": {"message": message, "type": etype, **extra}}, status_code=status)

    @app.exception_handler(StarletteHTTPException)   # also covers FastAPI's HTTPException, 404, 405 ...
    async def _http_err(_, e: StarletteHTTPException):
        headers = getattr(e, "headers", None)
        kind = ("authentication_error" if e.status_code == 401 else "rate_limit_error" if e.status_code == 429
                else "invalid_request_error" if 400 <= e.status_code < 500 else "api_error")
        r = err(e.status_code, str(e.detail), kind)
        if headers:
            r.headers.update(headers)
        return r

    @app.exception_handler(RequestValidationError)
    async def _validation_err(_, e: RequestValidationError):
        first = e.errors()[0] if e.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        return err(400, f"invalid request{' (' + where + ')' if where else ''}: {first.get('msg', 'bad input')}")

    @app.exception_handler(Exception)
    async def _unhandled(_, e: Exception):   # never leak stack traces to clients
        return err(500, "internal server error", "server_error")

    ui_csp = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
              "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")

    @app.middleware("http")
    async def limits(request: Request, call_next):
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_body_bytes:
            return err(413, f"request body larger than {max_body_bytes} bytes", "invalid_request_error")
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):   # the UI: no inline script, no third parties
            response.headers["Content-Security-Policy"] = ui_csp
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def guard(request: Request):
        if api_key:
            auth = request.headers.get("authorization", "")
            token = auth[7:] if auth.lower().startswith("bearer ") else ""
            if not hmac.compare_digest(token.encode(), api_key.encode()):
                raise HTTPException(401, "invalid or missing API key")
        client = request.client.host if request.client else "unknown"   # per client IP, not per shared key
        retry = limiter.check(client)
        if retry is not None:
            raise HTTPException(429, f"rate limit exceeded; retry in {retry}s", headers={"Retry-After": str(retry)})

    def acquire_gate() -> None:
        """Wait for the model; give up with 503 instead of queueing forever."""
        if not gate.acquire(timeout=queue_timeout):
            raise HTTPException(503, "the server is busy; try again shortly", headers={"Retry-After": "5"})

    def run_locked(fn, *a, **kw):
        acquire_gate()
        try:
            return fn(*a, **kw)
        finally:
            gate.release()

    # ------------------------------------------------------------------ meta
    @app.get("/health")
    def health():
        return {"status": "ok", "version": __version__, "uptime_s": round(time.time() - started, 1)}

    @app.get("/v1/models", dependencies=[Depends(guard)])
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": int(started),
                                            "owned_by": "tamil-ai", "info": ai.info()}]}

    # ------------------------------------------------------------------ chat
    def _chat_response(req: ChatRequest, comp, rid: str):
        calls = [{"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                 for c in comp.tool_calls]
        msg: dict = {"role": "assistant", "content": comp.content or (None if calls else "")}
        if calls:
            msg["tool_calls"] = calls
        return {"id": rid, "object": "chat.completion", "created": int(time.time()), "model": model_name,
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if calls else comp.finish_reason}],
                "usage": {"prompt_tokens": comp.prompt_tokens, "completion_tokens": comp.completion_tokens,
                          "total_tokens": comp.prompt_tokens + comp.completion_tokens,
                          **({"prompt_truncated": True} if comp.prompt_truncated else {})}}

    def _sse(obj) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    @app.post("/v1/chat/completions", dependencies=[Depends(guard)])
    def chat(req: ChatRequest, request: Request):
        if not req.messages:
            raise HTTPException(400, "messages must not be empty")
        try:
            params = _params(req, defaults)
        except ValueError as e:
            raise HTTPException(400, str(e))
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        if not req.stream:
            try:
                comp = run_locked(ai.complete, req.messages, req.tools, params)
            except ValueError as e:
                raise HTTPException(400, str(e))
            return _chat_response(req, comp, rid)

        # Streaming: plain text is streamed token by token; with tools the turn is buffered
        # because a tool call is only recognisable once it has been fully generated.
        #
        # A worker thread owns the concurrency gate for the whole generation and hands events to
        # the HTTP generator through a bounded queue. The gate's lifetime must NOT depend on the
        # HTTP generator: a client that disconnects mid-stream leaves that generator suspended,
        # and a gate held by a suspended generator would block every later request forever.
        try:
            ids, images, audios = ai._prepare(req.messages, req.tools, params.max_new_tokens)
        except ValueError as e:
            raise HTTPException(400, str(e))
        acquire_gate()
        q: "queue.Queue[tuple]" = queue.Queue(maxsize=64)
        cancel = threading.Event()

        def put(item) -> bool:
            if cancel.is_set():
                return False
            try:
                q.put(item, timeout=stall_timeout)       # blocks only while nobody drains the queue
                return True
            except queue.Full:
                cancel.set()                              # reader is gone: stop generating
                return False

        def work() -> None:
            try:
                finish = "length"
                if req.tools:
                    res = ai.generator.generate(ids, params, images=images, audios=audios)
                    content, calls, _ = parse_tool_calls(res.raw_text)
                    if calls:
                        tc = [{"index": i, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                               "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                              for i, c in enumerate(calls)]
                        if content:
                            put(("content", content))
                        put(("tool_calls", tc))
                        finish = "tool_calls"
                    else:
                        put(("content", res.text))
                        finish = res.finish_reason
                else:
                    for d in ai.generator.stream(ids, params, images=images, audios=audios):
                        if cancel.is_set():
                            return
                        if d.text and not put(("content", d.text)):
                            return
                        if d.finish_reason:
                            finish = d.finish_reason
                put(("end", finish))
            except Exception:   # headers are already sent: report in-band, never leak details
                put(("error", None))
            finally:
                gate.release()

        threading.Thread(target=work, daemon=True, name="tamil-ai-stream").start()

        async def events():
            # An async generator on purpose: when the client goes away, Starlette cancels this task
            # and CancelledError is raised at an await, so the finally block below always runs.
            # (A sync generator is simply abandoned, without cleanup, when its client disconnects.)
            base = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model_name}
            waited = 0.0

            def chunk(delta, finish=None):
                return _sse({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

            try:
                yield chunk({"role": "assistant", "content": ""})
                while True:
                    if await request.is_disconnected():       # some servers swallow writes after a disconnect
                        return
                    try:
                        kind, val = await run_in_threadpool(q.get, True, 0.2)
                        waited = 0.0
                    except queue.Empty:
                        waited += 0.2
                        if waited < 600:
                            continue
                        kind, val = "error", None
                    if kind == "content":
                        yield chunk({"content": val})
                    elif kind == "tool_calls":
                        yield chunk({"tool_calls": val})
                    elif kind == "end":
                        yield chunk({}, val)
                        yield "data: [DONE]\n\n"
                        return
                    else:
                        yield _sse({"error": {"message": "generation failed", "type": "server_error"}})
                        yield "data: [DONE]\n\n"
                        return
            finally:
                cancel.set()                                  # tells the worker to stop if we got here early

        return _CleanupStreamingResponse(events(), on_close=cancel.set, media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/v1/completions", dependencies=[Depends(guard)])
    def completions(req: CompletionRequest):
        try:
            params = _params(req, defaults)
            res = run_locked(ai.generator.generate, ai.tokenizer.encode(req.prompt, add_bos=True), params)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"id": f"cmpl-{uuid.uuid4().hex[:24]}", "object": "text_completion", "created": int(time.time()),
                "model": model_name, "choices": [{"index": 0, "text": res.text, "finish_reason": res.finish_reason}],
                "usage": {"prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
                          "total_tokens": res.prompt_tokens + res.completion_tokens}}

    @app.post("/v1/embeddings", dependencies=[Depends(guard)])
    def embeddings(req: EmbeddingRequest):
        texts = [req.input] if isinstance(req.input, str) else req.input
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts) or len(texts) > 128:
            raise HTTPException(400, "input must be a string or a list of 1-128 strings")
        vecs = run_locked(ai.embed, texts)
        n = sum(len(ai.tokenizer.encode(t)) for t in texts)
        return {"object": "list", "model": model_name,
                "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vecs)],
                "usage": {"prompt_tokens": n, "total_tokens": n}}

    # ----------------------------------------------------------------- agent / RAG
    @app.post("/v1/agent", dependencies=[Depends(guard)])
    def agent_run(req: AgentRequest):
        if bool(req.task) == bool(req.messages):
            raise HTTPException(400, "send exactly one of 'task' (a string) or 'messages' (a conversation)")
        tools = default_tools(knowledge_base=kb if (req.use_knowledge_base and len(kb)) else None,
                              memory_path=memory_path, enable_python=enable_python, enable_web=enable_web)
        agent = Agent(ai, tools, system_prompt=ai.system_prompt, max_steps=req.max_steps,
                      params=SamplingParams(**defaults))
        try:
            res = run_locked(agent.run, req.task if req.task else req.messages)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return {"answer": res.answer, "finish_reason": res.finish_reason, "steps": res.steps,
                "tool_calls": [{"name": t.name, "arguments": t.arguments, "output": t.output, "ok": t.ok}
                               for t in res.traces]}

    @app.post("/v1/documents", dependencies=[Depends(guard)])
    def add_document(req: DocumentRequest):
        if len(req.text) > 2_000_000:
            raise HTTPException(413, "document too large (max 2,000,000 characters)")
        n = kb.add_text(req.text, req.source)
        return {"chunks_added": n, "total_chunks": len(kb)}

    @app.get("/v1/documents/search", dependencies=[Depends(guard)])
    def search_documents(q: str, k: int = 4):
        return {"results": [{"text": h.text, "source": h.source, "score": h.score} for h in kb.search(q, max(1, min(k, 20)))]}

    # --------------------------------------------------------------------- UI
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    return app
