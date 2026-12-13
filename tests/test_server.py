import base64
import io
import json
import os
import re
import socket
import threading
import time

import httpx
import pytest
import torch
from fastapi.testclient import TestClient

from tamil_ai import constants as C
from tamil_ai.agent import Completion, KnowledgeBase
from tamil_ai.api import TamilAI
from tamil_ai.config import get_preset
from tamil_ai.generation import Delta
from tamil_ai.generation.constrained import feed, initial_state
from tamil_ai.model import Transformer
from tamil_ai.serve import create_app
from tamil_ai.serve.server import STATIC_DIR


@pytest.fixture(scope="module")
def ai(tok):
    torch.manual_seed(0)
    return TamilAI(Transformer(get_preset("tiny", tok.vocab_size)).eval(), tok)


@pytest.fixture()
def client(ai):
    return TestClient(create_app(ai), raise_server_exceptions=False)


def chat_body(text="வணக்கம்", **kw):
    return {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 12, **kw}


def sse_events(text: str):
    out = []
    for block in text.split("\n\n"):
        block = block.strip()
        if block.startswith("data:"):
            out.append(block[5:].strip())
    return out


# ------------------------------------------------------------------ basic API
def test_health_and_models(client):
    assert client.get("/health").json()["status"] == "ok"
    m = client.get("/v1/models").json()
    assert m["data"][0]["id"] == "tamil-ai" and m["data"][0]["info"]["parameters"] > 0


def test_chat_completion_shape_and_usage(client):
    r = client.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 200
    j = r.json()
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["role"] == "assistant"
    u = j["usage"]
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"] and u["completion_tokens"] <= 12
    assert j["choices"][0]["finish_reason"] in ("stop", "length")


def test_streaming_equals_non_streaming(client):
    body = chat_body("Hello தமிழ்", max_tokens=20)
    full = client.post("/v1/chat/completions", json=body).json()["choices"][0]["message"]["content"]
    r = client.post("/v1/chat/completions", json={**body, "stream": True})
    assert r.headers["content-type"].startswith("text/event-stream")
    ev = sse_events(r.text)
    assert ev[-1] == "[DONE]"
    chunks = [json.loads(e) for e in ev[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == full
    assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")


def test_completions_and_embeddings(client):
    r = client.post("/v1/completions", json={"prompt": "வணக்கம்", "max_tokens": 5, "temperature": 0}).json()
    assert r["object"] == "text_completion" and r["usage"]["completion_tokens"] <= 5
    e = client.post("/v1/embeddings", json={"input": ["வணக்கம்", "hello"]}).json()
    assert [d["index"] for d in e["data"]] == [0, 1]
    v = torch.tensor(e["data"][0]["embedding"])
    assert v.shape[0] == 128 and abs(float(v.norm()) - 1.0) < 1e-4
    for bad in ({"input": []}, {"input": [1, 2]}, {"input": ["x"] * 200}):
        assert client.post("/v1/embeddings", json=bad).status_code == 400


def test_json_mode_output_is_a_valid_json_prefix(client):
    r = client.post("/v1/chat/completions", json=chat_body(max_tokens=60, temperature=1.0, seed=3,
                                                          response_format={"type": "json_object"}))
    text = r.json()["choices"][0]["message"]["content"]
    assert feed(initial_state(), text) is not None, text


def test_max_tokens_is_capped_by_server(ai):
    c = TestClient(create_app(ai, max_new_tokens_cap=7, default_max_new_tokens=7))
    j = c.post("/v1/chat/completions", json={**chat_body(), "max_tokens": 5000, "temperature": 1.0, "seed": 1}).json()
    assert j["usage"]["completion_tokens"] <= 7


# --------------------------------------------------------------------- errors
def test_error_shapes_and_types(client):
    cases = [
        (client.get("/nope"), 404, "invalid_request_error"),
        (client.post("/v1/chat/completions", json={"messages": []}), 400, "invalid_request_error"),
        (client.post("/v1/chat/completions", json={"bogus": 1}), 400, "invalid_request_error"),
        (client.post("/v1/chat/completions", json=chat_body(temperature=99)), 400, "invalid_request_error"),
        (client.post("/v1/chat/completions", content=b"{not json", headers={"content-type": "application/json"}), 400,
         "invalid_request_error"),
        (client.post("/v1/chat/completions", json={"messages": [{"role": "robot", "content": "x"}]}), 400,
         "invalid_request_error"),
    ]
    for resp, status, etype in cases:
        assert resp.status_code == status, resp.text
        err = resp.json()["error"]
        assert err["type"] == etype and err["message"]


def test_unhandled_errors_do_not_leak_details(ai, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal path /srv/models/x")
    monkeypatch.setattr(ai, "complete", boom)
    c = TestClient(create_app(ai), raise_server_exceptions=False)
    r = c.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 500 and "secret" not in r.text and r.json()["error"]["type"] == "server_error"


def test_request_body_limit(ai):
    c = TestClient(create_app(ai, max_body_bytes=500))
    r = c.post("/v1/chat/completions", json=chat_body("x" * 2000))
    assert r.status_code == 413


# --------------------------------------------------------------- auth / limits
def test_api_key_required_and_health_open(ai):
    c = TestClient(create_app(ai, api_key="s3cret-key"))
    assert c.get("/health").status_code == 200
    r = c.post("/v1/chat/completions", json=chat_body())
    assert r.status_code == 401 and r.json()["error"]["type"] == "authentication_error"
    assert c.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer nope"}).status_code == 401
    assert c.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "s3cret-key"}).status_code == 401
    ok = c.post("/v1/chat/completions", json=chat_body(), headers={"Authorization": "Bearer s3cret-key"})
    assert ok.status_code == 200
    assert c.get("/v1/models").status_code == 401 and c.get("/v1/documents/search?q=x").status_code == 401


def test_rate_limit(ai):
    c = TestClient(create_app(ai, rate_limit_per_minute=3))
    codes = [c.get("/v1/models").status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    r = c.get("/v1/models")
    assert r.json()["error"]["type"] == "rate_limit_error" and int(r.headers["retry-after"]) >= 1
    assert c.get("/health").status_code == 200       # health is never limited


# ----------------------------------------------------------- agent / documents
def test_agent_endpoint_runs_tools_over_http(ai, monkeypatch):
    script = [Completion("", [{"name": "calculator", "arguments": {"expression": "123*45"}}], finish_reason="tool_calls"),
              Completion("123 × 45 = 5535.")]
    seen = []

    def fake_complete(messages, tools=None, params=None):
        seen.append(list(messages))        # the agent keeps appending to its own list: snapshot it
        return script.pop(0)

    monkeypatch.setattr(ai, "complete", fake_complete)
    c = TestClient(create_app(ai))
    r = c.post("/v1/agent", json={"messages": [{"role": "user", "content": "What is 123*45?"}]}).json()
    assert r["answer"] == "123 × 45 = 5535." and r["steps"] == 2
    assert r["tool_calls"] == [{"name": "calculator", "arguments": {"expression": "123*45"}, "output": "5535", "ok": True}]
    assert seen[1][-1] == {"role": "tool", "content": "5535"}
    assert c.post("/v1/agent", json={}).status_code == 400
    assert c.post("/v1/agent", json={"task": "a", "messages": [{"role": "user", "content": "b"}]}).status_code == 400


def test_documents_are_searchable_and_exposed_to_the_agent(ai, monkeypatch):
    c = TestClient(create_app(ai))
    r = c.post("/v1/documents", json={"text": "மதுரையில் மீனாட்சி அம்மன் கோயில் உள்ளது. Pongal is a harvest festival.",
                                      "source": "notes.txt"}).json()
    assert r["chunks_added"] >= 1
    hits = c.get("/v1/documents/search", params={"q": "மதுரைக்கு", "k": 3}).json()["results"]
    assert hits and hits[0]["source"] == "notes.txt"
    names = []
    monkeypatch.setattr(ai, "complete", lambda m, tools=None, params=None: (names.extend(t["name"] for t in tools), Completion("ok"))[1])
    c.post("/v1/agent", json={"task": "hi"})
    assert "retrieve" in names and "python" not in names and "web_fetch" not in names
    assert c.post("/v1/documents", json={"text": "x" * 2_000_001}).status_code == 413


# ------------------------------------------------------------------ multimodal
@pytest.fixture(scope="module")
def mm_ai(tok):
    torch.manual_seed(0)
    return TamilAI(Transformer(get_preset("tiny", tok.vocab_size, multimodal=True)).eval(), tok)


def png_data_uri():
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (200, 30, 30)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_openai_style_image_input(mm_ai):
    c = TestClient(create_app(mm_ai))
    assert c.get("/v1/models").json()["data"][0]["info"]["vision"] is True
    content = [{"type": "image_url", "image_url": {"url": png_data_uri()}}, {"type": "text", "text": "இது என்ன?"}]
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}], "max_tokens": 5, "temperature": 0})
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["prompt_tokens"] >= mm_ai.model.cfg.vision.num_tokens
    # the same message sent as a stream also works
    s = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}], "max_tokens": 5, "stream": True})
    assert s.status_code == 200 and sse_events(s.text)[-1] == "[DONE]"


def test_remote_image_urls_are_never_fetched(mm_ai):
    c = TestClient(create_app(mm_ai))
    content = [{"type": "image_url", "image_url": {"url": "http://169.254.169.254/latest/meta-data/"}}]
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
    assert r.status_code == 400 and "never fetched" in r.json()["error"]["message"]


def test_images_rejected_by_text_only_model(ai):
    c = TestClient(create_app(ai))
    content = [{"type": "image_url", "image_url": {"url": png_data_uri()}}]
    r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": content}]})
    assert r.status_code == 400 and "vision" in r.json()["error"]["message"]


# --------------------------------------------------------------------- the UI
def test_ui_is_served_with_a_strict_csp(client):
    r = client.get("/")
    assert r.status_code == 200 and "Tamil AI" in r.text
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "default-src 'none'" in csp
    for path in ("/static/app.js", "/static/app.css", "/static/kolam.js"):
        got = client.get(path)
        assert got.status_code == 200 and "content-security-policy" in got.headers
    assert client.get("/static/../server.py").status_code in (400, 404)
    assert "content-security-policy" not in client.get("/health").headers


def test_ui_has_no_inline_script_style_or_third_party_requests():
    html = open(os.path.join(STATIC_DIR, "index.html"), encoding="utf-8").read()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), "inline <script> would break the CSP"
    assert not re.search(r"\sstyle\s*=", html) and not re.search(r"\son[a-z]+\s*=", html)
    for name in ("index.html", "app.js", "app.css", "kolam.js"):
        text = open(os.path.join(STATIC_DIR, name), encoding="utf-8").read()
        for url in re.findall(r"https?://[^\s\"')]+", text):
            assert url.startswith("http://www.w3.org/"), f"{name} references {url}"
    for name in ("app.js", "kolam.js"):
        js = open(os.path.join(STATIC_DIR, name), encoding="utf-8").read()
        for banned in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert banned not in js, f"{name} uses {banned}"


def test_hidden_attribute_is_not_overridden_by_display_rules():
    """Regression: `.empty { display: flex }` beat the UA's [hidden] rule, so the greeting screen
    stayed on top of the conversation after the first message."""
    css = open(os.path.join(STATIC_DIR, "app.css"), encoding="utf-8").read()
    assert re.search(r"\[hidden\]\s*\{[^}]*display:\s*none\s*!important", css)
    js = open(os.path.join(STATIC_DIR, "app.js"), encoding="utf-8").read()
    assert "emptyEl.hidden" in js, "the UI hides its greeting screen through the hidden attribute"


# ---------------------------------------------------- disconnect regression
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def live_server(mm_ai, monkeypatch):
    """A real uvicorn server whose generator is slow and endless, to expose lifecycle bugs."""
    import uvicorn

    def slow_stream(ids, params=None, images=None, audios=None):
        for _ in range(min(getattr(params, "max_new_tokens", 400), 400)):
            time.sleep(0.02)
            yield Delta("x")
        yield Delta("", None, "length")

    monkeypatch.setattr(mm_ai.generator, "stream", slow_stream)
    port = free_port()
    app = create_app(mm_ai, queue_timeout=1.0, stall_timeout=0.5)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.5).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    th.join(timeout=5)


def test_client_disconnect_mid_stream_does_not_wedge_the_server(live_server):
    """Regression: a streaming client that vanished used to leave the single-request gate held
    by a suspended generator, so every later request hung forever (health still answered)."""
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 400}
    for round_ in range(3):                                   # repeat: leaks accumulate
        with httpx.Client(timeout=5) as c:
            with c.stream("POST", live_server + "/v1/chat/completions", json=body) as r:
                lines = 0
                for line in r.iter_lines():
                    if line.startswith("data:"):
                        lines += 1
                    if lines >= 3:
                        break                                 # drop the connection mid-stream
        t0 = time.time()
        follow = httpx.post(live_server + "/v1/chat/completions", timeout=20,
                            json={"messages": [{"role": "user", "content": "again"}], "max_tokens": 5})
        assert follow.status_code == 200, f"round {round_}: {follow.status_code} {follow.text}"
        assert time.time() - t0 < 10


def test_busy_server_answers_503_instead_of_hanging(live_server):
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 400}
    started = threading.Event()

    def hold():
        with httpx.Client(timeout=30) as c:
            with c.stream("POST", live_server + "/v1/chat/completions", json=body) as r:
                for line in r.iter_lines():
                    started.set()

    th = threading.Thread(target=hold, daemon=True)
    th.start()
    assert started.wait(5)
    t0 = time.time()
    r = httpx.post(live_server + "/v1/chat/completions", timeout=10,
                   json={"messages": [{"role": "user", "content": "me too"}], "max_tokens": 5})
    assert r.status_code == 503 and r.headers["retry-after"] == "5" and time.time() - t0 < 5
    th.join(timeout=15)
    assert httpx.post(live_server + "/v1/chat/completions", timeout=20,
                      json={"messages": [{"role": "user", "content": "now"}], "max_tokens": 5}).status_code == 200


# ------------------------------------------------------------------ long conversations
def _overflowing_history():
    msgs = []
    for i in range(14):
        msgs += [{"role": "user", "content": f"TURN{i:02d} " + "alpha beta gamma delta " * 5},
                 {"role": "assistant", "content": f"REPLY{i:02d}"}]
    return msgs + [{"role": "user", "content": "FINALQUESTION"}]


def test_overflowing_chat_history_is_trimmed_and_flagged_not_rejected(client):
    r = client.post("/v1/chat/completions", json={"messages": _overflowing_history(), "temperature": 0, "max_tokens": 8})
    assert r.status_code == 200
    usage = r.json()["usage"]
    assert usage["prompt_truncated"] is True and usage["prompt_tokens"] <= 256 - 8
    ok = client.post("/v1/chat/completions", json=chat_body())
    assert "prompt_truncated" not in ok.json()["usage"], "only reported when it happened"


def test_overflowing_history_also_works_when_streaming(client):
    r = client.post("/v1/chat/completions", json={"messages": _overflowing_history(), "temperature": 0,
                                                   "max_tokens": 8, "stream": True})
    assert r.status_code == 200 and sse_events(r.text)[-1] == "[DONE]"
