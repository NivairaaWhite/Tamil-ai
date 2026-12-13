# Deployment guide

```bash
pip install -e ".[serve,vision]"
tamil-ai serve --model run/sft/model --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the chat UI, `/docs` for interactive API documentation.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--model DIR` | required | Model directory (`config.json`, `model.safetensors`, `tokenizer.json`). |
| `--device` | `auto` | `cpu`, `cuda`, `cuda:1`, ... `auto` picks CUDA when present. Weights load as bf16/fp16 on GPU and fp32 on CPU. |
| `--host`, `--port` | `127.0.0.1`, `8000` | Listening address. A non-loopback host without a key prints a warning. |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY` on `/v1/*`. Also read from `TAMIL_AI_API_KEY`. |
| `--rate-limit N` | `0` (off) | Requests per minute per client address. |
| `--cors ORIGIN ...` | none | Allowed browser origins. No CORS headers are sent unless you set this. |
| `--max-new-tokens-cap N` | `1024` | Upper limit on any request's `max_tokens`. The default when unset is 256. |
| `--max-concurrent N` | `1` | Generations running at once. See "Concurrency". |
| `--docs FILE ...` | none | Text files indexed for retrieval (`/v1/agent` and `/v1/documents/search`). |
| `--dense-retrieval` | off | Fuse the model's embeddings with BM25 when searching documents. |
| `--memory FILE` | none | JSONL file backing the agent's `remember` / `recall` tools. |
| `--enable-python` | off | Let the agent run Python. **Container only**, see below. |
| `--enable-web` | off | Let the agent search and fetch public web pages. |
| `--system TEXT` | built-in | Replace the default system prompt. |

## Endpoints

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness (always open, for load balancers). |
| `GET /v1/models` | The model and its details: parameters, context, vision/audio. |
| `POST /v1/chat/completions` | Chat. Streaming (SSE), tools, JSON mode, images, audio. |
| `POST /v1/completions` | Raw text continuation with no chat template. |
| `POST /v1/embeddings` | Up to 128 strings; unit-length vectors. |
| `POST /v1/agent` | Run the tool-using agent on a `task` string or a `messages` list (not both). Returns the answer, steps and a trace of every tool call. |
| `POST /v1/documents`, `GET /v1/documents/search?q=&k=` | Add text to the retrieval index; search it. |
| `GET /`, `/static/*` | The chat UI. |

Chat accepts: `messages`, `tools`, `stream`, `max_tokens` / `max_completion_tokens`, `temperature` (0 to 5),
`top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stop` (string or
up to 8), `seed`, `response_format`.

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "வணக்கம்"}], "temperature": 0.3, "max_tokens": 100}'

# JSON mode: the output is guaranteed to be syntactically valid JSON
curl ... -d '{"messages": [{"role": "user", "content": "Name three rivers as JSON"}],
              "response_format": {"type": "json_object"}}'

# Image input (OpenAI shape); needs a model built with --multimodal and Pillow installed
curl ... -d '{"messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0..."}},
      {"type": "text", "text": "What is this?"}]}]}'
```

Audio uses `{"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}}`. Only PCM WAV is
decoded, and `http(s)` image or audio URLs are refused: the server never fetches a URL on a client's behalf.

### Differences from the OpenAI API

- **`json_schema` is not enforced.** `response_format` of `json_object` or `json_schema` both turn on JSON
  mode, which guarantees valid JSON *syntax*; it does not make the output match your schema.
- **Tool replies are not streamed token by token.** With `tools`, the reply is generated in full (a call is
  only recognisable once complete) and then sent at once: the text, any tool calls and the finish reason
  arrive together, not word by word.
- `n`, `logprobs`, `tool_choice`, `user` and other unknown fields are accepted and ignored.
- `model` is ignored; there is one model per server.
- A conversation longer than the context window loses its **oldest whole turns** (the system prompt and
  the latest message are kept). When that happens `usage.prompt_truncated` is `true` in the response.
  The usage field is absent otherwise. A single message too long for the window is cut from the left.
- Errors use OpenAI's shape: `{"error": {"message", "type"}}` with 400 / 401 / 413 / 429 / 503 and, for 429
  and 503, a `Retry-After` header.

## Concurrency and limits

The model runs **one generation at a time by default**. There is no continuous batching; requests queue
for a slot, and one that waits more than 120 seconds gets `503` with `Retry-After: 5`. `--max-concurrent N`
allows N generations in parallel threads: on CPU this can help with small models, on a GPU it mostly
trades latency between requests rather than adding throughput. For real traffic, run several processes
behind a load balancer.

A client that disconnects mid-stream stops its generation within a token and frees the slot (this is
tested against a real server). Other limits: request body 8 MB (`Content-Length` is what is checked),
document upload 2,000,000 characters, embeddings 128 strings, `max_tokens` capped by `--max-new-tokens-cap`.

**Memory for serving:** weights take `parameters × 2 bytes` in bf16 (`× 4` in fp32), plus a KV cache of
`2 × layers × kv_heads × head_dim × context × 2 bytes` per sequence in flight. For the `large` preset
(1.2B, 4096 context) that is about 2.4 GB of weights and 0.4 GB per full-length sequence.

## Security model

The server is meant to sit **behind a reverse proxy**. What it does and does not do:

| Concern | Behaviour |
|---|---|
| Authentication | One shared bearer key, compared in constant time. `/health` and the UI's static files are public; `/v1/*` needs the key. The UI keeps the key in the browser's local storage. There are no per-user accounts. |
| Transport | **No TLS.** Terminate it at the proxy. A key sent over plain HTTP can be read by anyone on the path. |
| Rate limit | `--rate-limit` is per client address, kept in memory (resets on restart, not shared between processes). Behind a proxy every request arrives from the proxy's address unless uvicorn is told to trust it: it honours `X-Forwarded-For` from `127.0.0.1` by default, and the `FORWARDED_ALLOW_IPS` environment variable names other trusted proxies. |
| Request size | Rejected when `Content-Length` exceeds 8 MB. A client that omits it is not stopped by this check; set a body limit at the proxy as well. |
| Browser | Strict Content-Security-Policy on the UI (no inline script or style, no third-party requests), `nosniff`, no referrer. Model output is rendered as text, never as HTML. CORS is off unless `--cors` lists origins. |
| Errors | Unhandled errors return a generic 500; details are not sent to clients. |
| Logging | uvicorn's access log (method, path, status, address). Prompts and replies are not logged. |
| `--enable-python` | Runs model-written code in a subprocess with isolated interpreter flags, a scratch directory and resource limits. **This is not a sandbox**: it prevents accidents, not a determined attacker, and the code can still reach the network and any file the server's user can read. Enable it only inside a container or VM with no secrets, with a read-only filesystem, no network, and CPU and memory limits. |
| `--enable-web` | Fetches pages for the agent. It refuses non-public addresses and re-checks every redirect, which blocks the common SSRF routes, but treat it as best effort and keep the server away from internal services you cannot afford to expose. Search uses DuckDuckGo's HTML page unless `TAMIL_AI_SEARXNG_URL` points at a SearXNG instance; the first is a scraper that can break or be rate-limited. |
| Prompt injection | Text from documents, memory or web pages is fed to the model and can contain instructions. The agent is **not hardened against this**. Give it only the tools the task needs, and never connect tools that can change anything you care about. |
| Stored data | `--memory` and uploaded documents persist for the life of the process (memory also on disk). Do not put secrets in them. |

### nginx in front

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $remote_addr;
    proxy_buffering off;               # required so streamed tokens arrive as they are produced
    proxy_read_timeout 300s;
    client_max_body_size 8m;
}
```

## Container

A `Dockerfile` is included. **It has not been built or run**: the environment this project was written in
has no Docker daemon, so treat it as a starting point and test it. The packaging it relies on (the wheel
contents and the `tamil-ai` entry point) was checked separately.

```bash
docker build -t tamil-ai .
docker run --rm -p 8000:8000 -v "$PWD/run/sft/model:/model:ro" -e TAMIL_AI_API_KEY=change-me tamil-ai
```

For `--enable-python`, add at least `--read-only --tmpfs /tmp --network none --cap-drop ALL
--pids-limit 128 --memory 2g --cpus 2`, and note that `--network none` also cuts off the published port, so
put a proxy container on a shared internal network instead.

## Operating notes

- **Health check:** `GET /health` returns `{"status": "ok", "version", "uptime_s"}`.
- **Updating the model** means restarting the process with a new `--model`.
- **Python API:** `from tamil_ai.serve import create_app; app = create_app(ai, api_key=...)` gives an ASGI
  app you can mount in your own FastAPI project or run with `uvicorn`.
- **Fonts for the UI:** on Linux install `fonts-noto-core` so Tamil renders with proper glyph shapes.
