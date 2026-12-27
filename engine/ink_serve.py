#!/usr/bin/env python3
"""Minimal OpenAI-compatible HTTP server for Inkling-2-Mini on Tenstorrent Blackhole.

Supports 1-card (InklingTT) and multi-card EP (InklingEP) meshes via:
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions
  POST /tokenize
"""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

os.environ.setdefault("INK_KDIR", str(ENGINE_DIR / "kernels"))
if "INK_MODEL" not in os.environ and "INK_MODEL_DIR" in os.environ:
    os.environ["INK_MODEL"] = os.environ["INK_MODEL_DIR"]

import torch
import ttnn
from transformers import AutoTokenizer

import ink_w as W

LOCK = threading.Lock()
CTRL = ("<|end_message|>", "<|content_model_end_sampling|>", "<|end|>", "<|return|>")


def _sample(logits: object, gen: torch.Generator, temp: float, top_p: float) -> int:
    x = torch.as_tensor(logits).reshape(-1)[: W.VOCAB].float()
    if temp <= 0:
        return int(x.argmax())
    probs = torch.softmax(x / temp, dim=-1)
    srt, idx = torch.topk(probs, 4096)
    cum = torch.cumsum(srt, dim=-1)
    if float(cum[-1]) < top_p:
        srt, idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(srt, dim=-1)
    srt = srt * (cum - srt < top_p)
    return int(idx[torch.multinomial(srt / srt.sum(), 1, generator=gen)])


def main() -> None:
    model_dir = os.environ["INK_MODEL"]
    tok = AutoTokenizer.from_pretrained(model_dir)

    setup = os.environ.get("INK_SETUP", "").lower()
    scheme = os.environ.get("INK_SCHEME", "")
    if not scheme:
        scheme = "ep" if setup in ("ep2", "ep4") else "1c"
    if setup == "ep2":
        os.environ.setdefault("INK_TP", "2")
    elif setup == "ep4":
        os.environ.setdefault("INK_TP", "4")
        os.environ.setdefault("TT_MESH_GRAPH_DESC_PATH", str(ENGINE_DIR / "mgd_1x4_ring.textproto"))

    if scheme == "1c":
        from ink_open import dev_kw
        from ink_tt import InklingTT

        trace_mb = int(os.environ.get("INK_TRACE_MB", "400"))
        dev = ttnn.open_device(
            device_id=0,
            l1_small_size=32768,
            trace_region_size=trace_mb * 1024 * 1024,
            **dev_kw(),
        )
        model = InklingTT(dev)
    else:
        from ink_ep import InklingEP
        from tpopen import open_mesh

        dev = open_mesh()
        model = InklingEP(dev)

    model.capture()
    import ink_pftrace as pt

    prefill = (pt.rows_class() if scheme != "1c" else pt.PrefillT)(model)

    def generate(body: dict) -> dict:
        temp = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 0.95))
        seed = int(body.get("seed", 0))
        max_tokens = int(body.get("max_tokens", 2048))
        ids = tok.apply_chat_template(
            body["messages"],
            add_generation_prompt=True,
            return_dict=True,
            reasoning_effort=body.get("reasoning_effort", "none"),
        ).input_ids
        gen = torch.Generator().manual_seed(seed)
        model.reset()
        t0 = time.time()
        nxt = _sample(prefill(ids), gen, temp, top_p)
        ttft = time.time() - t0
        out_ids = [nxt]
        t1 = time.time()
        while len(out_ids) < max_tokens and nxt != W.EOS:
            nxt = _sample(model.step(nxt), gen, temp, top_p)
            out_ids.append(nxt)
        td = time.time() - t1
        raw = tok.decode(out_ids, skip_special_tokens=False)
        text = raw.split("<|content_text|>")[-1] if "<|content_text|>" in raw else raw
        for ctrl in CTRL:
            text = text.replace(ctrl, "")
        return {
            "object": "chat.completion",
            "model": "inkling2-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text.strip()},
                    "finish_reason": "stop" if out_ids[-1] == W.EOS else "length",
                }
            ],
            "usage": {
                "prompt_tokens": len(ids),
                "completion_tokens": len(out_ids),
                "total_tokens": len(ids) + len(out_ids),
            },
            "timings": {
                "ttft_s": round(ttft, 3),
                "decode_s": round(td, 2),
                "decode_tok_s": round((len(out_ids) - 1) / td, 2) if td > 0 else None,
            },
        }

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            payload = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                self._json(200, {"status": "ready", "model": "inkling2-mini", "scheme": scheme})
                return
            if self.path.startswith("/v1/models"):
                self._json(200, {"object": "list", "data": [{"id": "inkling2-mini", "object": "model"}]})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path.startswith("/tokenize"):
                if "messages" in body:
                    ids = tok.apply_chat_template(body["messages"], add_generation_prompt=True, return_dict=True).input_ids
                else:
                    ids = tok.encode(body.get("prompt", ""))
                self._json(200, {"count": len(ids), "tokens": ids})
                return
            if self.path.startswith("/v1/chat/completions"):
                with LOCK:
                    try:
                        out = generate(body)
                    except Exception as exc:  # noqa: BLE001
                        self._json(500, {"error": repr(exc)})
                        return
                self._json(200, out)
                return
            self._json(404, {"error": "not found"})

        def log_message(self, *args: object) -> None:
            return

    host = os.environ.get("SERVE_HOST", "127.0.0.1")
    port = int(os.environ.get("SERVE_PORT", sys.argv[1] if len(sys.argv) > 1 else "8095"))
    srv = HTTPServer((host, port), Handler)

    def _shutdown(*_args: object) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    print(f"READY http://{host}:{port}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        try:
            if scheme == "1c":
                ttnn.close_device(dev)
            else:
                ttnn.close_mesh_device(dev)
        except Exception:  # noqa: BLE001
            pass
        print("inkling2-mini: mesh closed", flush=True)


if __name__ == "__main__":
    main()
