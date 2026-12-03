#!/usr/bin/env python3
"""Side-by-side live decode demo: Dense vs SSA (2%) on Inkling-2-Mini.

Stdlib-only HTTP server (no extra deps). Loads the model once with the Round-9 fast path installed,
prefills the prompt once, then decodes the same prompt with Dense and with SSA, streaming tokens and
tok/s to a two-panel page. Runs one generation at a time (single GPU).

Env vars:
  DEMO_HOST (0.0.0.0)  DEMO_PORT (7860)  DEMO_MAX_PROMPT (131072)  DEMO_MAX_NEW (4096)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, "/data/prithvi/inkling-work/inkling")

import torch
from transformers import StaticCache

import inkling_fa as FA  # noqa: F401  (ensures FA module is loaded before fast install)
import inkling_fast as IF
import inkling_rows as RW
import lb2_local as L

HOST = os.environ.get("DEMO_HOST", "0.0.0.0")
PORT = int(os.environ.get("DEMO_PORT", "7860"))
MAX_PROMPT = int(os.environ.get("DEMO_MAX_PROMPT", "524288"))
MAX_NEW_CAP = int(os.environ.get("DEMO_MAX_NEW", "4096"))
Q_TAIL = 256      # trailing prompt tokens go through the sparse question chunk (same split as lb2 runs)
# The optimized decode path needs the 1024-token sliding window to be full (ring buffer), so prompts must be
# longer than the window. Shorter prompts would hit a dummy relative-distance path and crash.
MIN_PROMPT = 1280
_PARA = (
    "In computer architecture, modern GPU accelerators achieve peak throughput when memory accesses are "
    "coalesced and arithmetic intensity exceeds the hardware ridge point. Consider a Hopper H100 SXM GPU "
    "with 132 Streaming Multiprocessors, 80 GB of HBM3 memory at 3.35 TB/s bandwidth, and FP16/BF16 Tensor "
    "Cores delivering 989 TFLOPS. When performing autoregressive LLM decoding with batch size 1, every linear "
    "layer is strictly memory-bandwidth bound because each weight byte is loaded once per generated token. "
)
WARMUP_CONTEXT = (_PARA * 16).strip()  # ~1.9k tokens: clears MIN_PROMPT for the startup warmup only
DEFAULT_TARGET_TOKENS = 495_000
DEFAULT_QUESTION = (
    "Using the document, list the three biggest bottlenecks for single-stream LLM decoding on H100 GPUs "
    "and, for each one, name the technique in the document that addresses it. Answer in three bullet points."
)
DEFAULT_CONTEXT = ""  # filled at startup by build_default_context() once the tokenizer is loaded

_SECTIONS = [
    "Memory bandwidth is the dominant constraint when generating one token at a time. Every decoder layer must "
    "stream its full weight matrices from HBM for each token, so with batch size one the arithmetic intensity is "
    "roughly one multiply-accumulate per weight byte, far below the H100 ridge point of about 295 FLOP per byte. "
    "The GPU spends most of each step waiting on memory, not on Tensor Cores, and adding more FLOPs does nothing.",

    "The KV cache grows linearly with context length. At 500k tokens, every full-attention layer must read the "
    "keys and values of the entire history on every decode step, so attention bandwidth scales with the prompt. "
    "Sliding-window layers cap their reads at 1024 tokens, but the full-attention layers still dominate the "
    "cost of long-context decoding, and their share of time grows as the prompt gets longer.",

    "Weight quantization reduces the bytes that must be streamed per token. The shipped checkpoint uses NVFP4 "
    "for the early expert layers and MXFP8 for the last few layers, and both are kept exactly as shipped. "
    "Decoding the packed 4-bit and 8-bit values inside the matrix-vector kernel keeps the traffic low without "
    "changing any weight values, so the numerics match the reference model.",

    "Kernel launch overhead and small operations add up across 24 layers and many steps per second. Capturing the "
    "whole decode step in a CUDA graph removes most launch cost, and fusing elementwise work such as residual "
    "adds, RMS norms, and gating into the neighbouring kernels removes the round trips to global memory that "
    "would otherwise appear between them.",

    "Stratified sparse attention reads only a small budget of keys per query. A two percent budget is split "
    "between heavy hitters chosen by importance sampling and a uniform stratified sample of the rest, which gives "
    "an unbiased estimate of the softmax denominator. Because the selection is done on the GPU with the same "
    "random seed as the dense reference, the sparsity pattern is reproducible and can be checked exactly.",

    "Mixture-of-experts layers route each token to eight of 128 experts. Only the selected experts' weights are "
    "read, so the expert traffic per token is small, but the routing step itself is a latency-bound reduction "
    "over 128 logits. Fusing the router's sigmoid, bias, top-eight selection, and normalization into one kernel "
    "avoids several extra launches on the critical path of every layer.",

    "Benchmarking decode speed requires care. Results should be reported as tokens per second at a fixed context "
    "length, measured after warmup, with the GPU clocks and the memory footprint recorded. Prefill is a separate "
    "phase that is compute bound and should not be mixed into the decode number. Comparing methods only makes "
    "sense when they share the same prompt, the same weights, and the same sampling settings.",

    "Tensor parallelism splits the matrices across GPUs but adds an all-reduce per layer, which is expensive at "
    "batch size one. On a single H100 the best strategy is to keep everything on one device, keep the weights "
    "resident in fast memory as far as capacity allows, and spend the effort on reducing bytes read per token "
    "rather than on splitting the work.",
]


def _section(i: int) -> str:
    return f"## Section {i}\n\n" + _SECTIONS[(i - 1) % len(_SECTIONS)]


def build_default_context(tok, target: int = DEFAULT_TARGET_TOKENS) -> tuple[str, int]:
    """Generate a mock document of roughly `target` tokens by repeating numbered sections."""
    # Calibrate on a full cycle of sections (they differ in length), then correct once against the real count.
    cycle = len(_SECTIONS)
    per = len(tok.encode("\n\n".join(_section(i) for i in range(1, cycle + 1)), add_special_tokens=False)) / cycle
    k = max(1, round(target / per))
    for _ in range(2):
        text = "\n\n".join(_section(i) for i in range(1, k + 1))
        n = len(tok.encode(text, add_special_tokens=False))
        k = max(1, round(k * target / n))
    text = "\n\n".join(_section(i) for i in range(1, k + 1))
    n = len(tok.encode(text, add_special_tokens=False))
    return text, n
PREFILL_CHUNK = 8192
BURST = 16        # tokens per streamed update
EOS = L.EOS

LOCK = threading.Lock()
STATE: dict = {}


def build_ids(tok, context: str, question: str, effort: str) -> list[int]:
    user = question if not context.strip() else f"{context.strip()}\n\n{question.strip()}"
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                add_generation_prompt=True, reasoning_effort=effort)
    return tok.encode(s, add_special_tokens=False)


def prefill_cache(model, ids, n_pre, max_new):
    """Prefill the prompt prefix (all but the sparse tail) into a fresh StaticCache. Returns (cache, seconds)."""
    n = len(ids)
    cache = StaticCache(config=model.config, max_cache_len=n + max_new + 64)
    torch.cuda.synchronize()
    t = time.time()
    IF.set_fast_decode(model, None, False)
    x = torch.tensor(ids[:n_pre], device="cuda")[None] if n_pre > 0 else None
    if x is not None:
        for s in range(0, n_pre, PREFILL_CHUNK):
            model(x[:, s:min(s + PREFILL_CHUNK, n_pre)], past_key_values=cache, use_cache=True, logits_to_keep=1)
    torch.cuda.synchronize()
    return cache, time.time() - t


def run_mode(model, tok, c, ids, n_pre, mode, max_new):
    """Decode one mode ("dense" or "ssa") from a freshly prefilled cache `c`. Yields streaming events."""
    n = len(ids)
    rows = None
    g = None
    try:
        rows = RW.Rows(c, [mode], L0=n_pre, n_prompt=n, max_new=max_new, scaling=128 ** -0.5,
                       budget=0.02, heavy_share=1.0 / 3.0, seed=0, fast="v6")
        rows.install()
        IF.set_fast_decode(model, None, False)
        x = torch.tensor(ids[n_pre:], device="cuda")[None]
        out = model(x, past_key_values=c, use_cache=True, logits_to_keep=1)
        first = RW.sample_first(out.logits[:, -1], 0.0)
        IF.set_fast_decode(model, c, True)
        g = RW.GraphedRowsDecode(model, c, first, start_pos=n, max_steps=max_new,
                                 temperature=0.0, warmup=2)
        base = g.n_done
        text_prev = ""
        t0 = time.time()
        finished = False
        while not finished:
            k = min(BURST, max_new - 1 - g.n_done)
            if k > 0:
                for _ in range(k):
                    g.graph.replay()
                g.n_done += k
            seq = g.tokens[0, :g.n_done].tolist()
            if EOS in seq:
                seq = seq[:seq.index(EOS)]
                finished = True
            if g.n_done >= max_new - 1:
                finished = True
            elapsed = time.time() - t0
            gen = len(seq)
            timed = max(gen - base, 0)
            tps = timed / elapsed if elapsed > 0 else 0.0
            text = tok.decode(seq, skip_special_tokens=True)
            delta = text[len(text_prev):] if text.startswith(text_prev) else text
            text_prev = text
            yield {"mode": mode, "delta": delta, "n": gen, "tps": round(tps, 2),
                   "elapsed": round(elapsed, 3), "done": finished}
    finally:
        RW.Rows.uninstall()
        IF.set_fast_decode(model, None, False)
        g = None
        rows = None
        torch.cuda.empty_cache()


def generate(req: dict):
    model, tok = STATE["model"], STATE["tok"]
    context = str(req.get("context", "") or "")
    question = str(req.get("question", "") or "").strip()
    if not question:
        raise ValueError("empty question")
    effort = req.get("effort") if req.get("effort") in ("low", "high") else "high"
    max_new = max(16, min(MAX_NEW_CAP, int(req.get("max_new", 512))))

    ids = build_ids(tok, context, question, effort)
    n = len(ids)
    if n < MIN_PROMPT:
        raise ValueError(f"prompt is {n} tokens; the optimized decode path needs at least {MIN_PROMPT}. "
                         "Paste a longer context.")
    if n > MAX_PROMPT:
        raise ValueError(f"prompt is {n} tokens; the demo limit is {MAX_PROMPT}")
    n_tail = min(Q_TAIL, n - 1)
    n_pre = n - n_tail

    # Each mode gets its own freshly prefilled cache (decode mutates the cache, and copying a
    # 500k-token KV cache per mode would not fit in GPU memory alongside the other one).
    for i, mode in enumerate(("dense", "ssa")):
        cache, pre_s = prefill_cache(model, ids, n_pre, max_new)
        yield {"event": "start" if i == 0 else "prefill", "mode": mode, "n_prompt": n,
               "prefill_s": round(pre_s, 2)}
        yield from run_mode(model, tok, cache, ids, n_pre, mode, max_new)
        del cache
        torch.cuda.empty_cache()


HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><title>Inkling-2-Mini: Dense vs SSA</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#0f1115;color:#e6e6e6}
h1{font-size:20px;margin:0 0 8px}
textarea{width:100%;background:#171a21;color:#e6e6e6;border:1px solid #2a2f3a;border-radius:6px;padding:8px;box-sizing:border-box;font-family:inherit;font-size:14px}
#ctx{height:110px} #q{height:60px}
.row{display:flex;gap:12px;align-items:center;margin:8px 0;flex-wrap:wrap}
select,input{background:#171a21;color:#e6e6e6;border:1px solid #2a2f3a;border-radius:6px;padding:4px}
button{background:#3b82f6;color:white;border:0;border-radius:6px;padding:8px 16px;font-weight:600;cursor:pointer}
button:disabled{opacity:.5;cursor:default}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px}
.panel{background:#171a21;border:1px solid #2a2f3a;border-radius:8px;padding:12px;min-height:320px}
.title{font-weight:700;margin-bottom:4px}
.tps{font-size:34px;font-weight:800;font-variant-numeric:tabular-nums}
.meta{color:#9aa4b2;font-size:13px;margin-bottom:8px}
.out{white-space:pre-wrap;word-wrap:break-word;font-size:14px;line-height:1.45;max-height:520px;overflow:auto}
.err{color:#f87171}
.summary{margin-top:10px;font-size:16px;font-weight:600}
</style></head><body>
<h1>Inkling-2-Mini &middot; Dense vs SSA (2% budget) &middot; live decode speed</h1>
<div class="meta" id="status">Loading...</div>
<div class="meta">Context must be at least 1,280 tokens (the sparse path needs more than the 1,024-token window). The default is a mock document of about 495k tokens, loaded from the server.</div>
<textarea id="ctx" placeholder="Loading the default mock document..."></textarea>
<textarea id="q">__DEFAULT_QUESTION__</textarea>
<div class="row">
  <label>effort <select id="effort"><option value="high" selected>high</option><option value="low">low</option></select></label>
  <label>max new tokens <input id="maxnew" type="number" value="512" min="16" max="4096" style="width:90px"></label>
  <button id="run">Run Dense + SSA</button>
  <span class="meta" id="runmeta"></span>
</div>
<div class="grid">
  <div class="panel">
    <div class="title">Dense (full attention)</div>
    <div class="tps" id="t-dense">-- tok/s</div>
    <div class="meta" id="m-dense">waiting</div>
    <div class="out" id="o-dense"></div>
  </div>
  <div class="panel">
    <div class="title">SSA (2% stratified sparse attention)</div>
    <div class="tps" id="t-ssa">-- tok/s</div>
    <div class="meta" id="m-ssa">waiting</div>
    <div class="out" id="o-ssa"></div>
  </div>
</div>
<div class="summary" id="summary"></div>
<script>
const $ = id => document.getElementById(id);
const results = {};

function resetPanels() {
  for (const m of ['dense', 'ssa']) {
    $('t-' + m).textContent = '-- tok/s';
    $('m-' + m).textContent = 'waiting';
    $('o-' + m).textContent = '';
    $('o-' + m).className = 'out';
    delete results[m];
  }
  $('summary').textContent = '';
}

function handle(ev) {
  if (ev.error) {
    $('runmeta').textContent = 'error';
    $('runmeta').className = 'err';
    $('summary').className = 'summary err';
    $('summary').textContent = ev.error;
    return;
  }
  if (ev.event === 'start' || ev.event === 'prefill') {
    $('runmeta').textContent = `prompt ${ev.n_prompt} tokens | ${ev.mode} prefill ${ev.prefill_s}s`;
    return;
  }
  const m = ev.mode;
  if (ev.delta) $('o-' + m).textContent += ev.delta;
  $('t-' + m).textContent = ev.tps.toFixed(1) + ' tok/s';
  const msTok = ev.tps > 0 ? (1000 / ev.tps).toFixed(2) : '-';
  $('m-' + m).textContent = `${ev.n} tokens | ${msTok} ms/token | decode ${ev.elapsed.toFixed(1)}s` + (ev.done ? ' | done' : '');
  if (ev.done) {
    results[m] = ev.tps;
    if (results.dense && results.ssa) {
      $('summary').textContent = `SSA is ${(results.ssa / results.dense).toFixed(2)}x the dense decode speed ` +
        `(${results.ssa.toFixed(1)} vs ${results.dense.toFixed(1)} tok/s)`;
    }
  }
}

async function run() {
  const btn = $('run');
  btn.disabled = true;
  resetPanels();
  $('runmeta').className = 'meta';
  $('runmeta').textContent = 'starting...';
  const body = {
    context: $('ctx').value,
    question: $('q').value,
    effort: $('effort').value,
    max_new: parseInt($('maxnew').value || '512', 10),
  };
  try {
    const res = await fetch('/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let i;
      while ((i = buf.indexOf('\n')) >= 0) {
        const line = buf.slice(0, i);
        buf = buf.slice(i + 1);
        if (line.trim()) handle(JSON.parse(line));
      }
    }
  } catch (e) {
    handle({error: String(e)});
  } finally {
    btn.disabled = false;
  }
}

$('run').addEventListener('click', run);
fetch('/default').then(r => r.json()).then(j => {
  if (!$('ctx').value) $('ctx').value = j.context;
  if (!$('q').value) $('q').value = j.question;
}).catch(() => {});
fetch('/health').then(r => r.json()).then(j => {
  $('status').textContent = j.ready ? 'Model ready on GPU' : 'Model still loading...';
}).catch(() => { $('status').textContent = 'Server not reachable'; });
</script>
</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[demo] " + (fmt % args) + "\n")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            import html as _html
            page = HTML.replace("__DEFAULT_QUESTION__", _html.escape(DEFAULT_QUESTION))
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/default":
            body = json.dumps({"context": DEFAULT_CONTEXT, "question": DEFAULT_QUESTION}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            body = json.dumps({"ready": bool(STATE.get("ready"))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/generate":
            self.send_error(404)
            return
        n = int(self.headers.get("Content-Length", "0") or 0)
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            self.send_error(400, "bad json")
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def send(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            if not STATE.get("ready"):
                raise RuntimeError("model is still loading")
            with LOCK:
                for ev in generate(req):
                    send(ev)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as e:  # report to the page instead of dropping the stream
            traceback.print_exc()
            try:
                send({"error": f"{type(e).__name__}: {e}"})
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    torch.set_grad_enabled(False)
    global DEFAULT_CONTEXT
    model, tok = L.load_model()
    IF.install_fast(model)
    STATE.update(model=model, tok=tok)

    t = time.time()
    DEFAULT_CONTEXT, n_default = build_default_context(tok)
    print(f"[demo] default mock context: {n_default} tokens (built in {time.time() - t:.1f}s)", flush=True)

    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[demo] listening on http://{HOST}:{PORT} (warming up)", flush=True)

    t = time.time()
    with LOCK:
        for _ in generate({"context": WARMUP_CONTEXT, "question": "Say hello in five words.",
                           "effort": "low", "max_new": 16}):
            pass
    print(f"[demo] warmup done in {time.time() - t:.1f}s", flush=True)
    STATE["ready"] = True
    print(f"[demo] READY http://{HOST}:{PORT}", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
