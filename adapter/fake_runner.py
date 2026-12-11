"""Fake runner for MOATGATE_FAKE=1: serves greedy chat + /tokenize for Inkling-2-Mini without cards."""

import os

from fastapi import Request
from fastapi.responses import JSONResponse
from moatgate_runner import Runner
from moatgate_runner.fakes import build_chat, fake_load


def main() -> None:
    names = os.environ.get("MOATGATE_MODEL_NAMES", "inkling2-mini").split(",")
    r = Runner("inkling2-mini", close_marker="inkling2-mini: mesh closed (fake)")

    @r.app.middleware("http")
    async def greedy_only(request: Request, call_next):
        if request.url.path == "/v1/chat/completions":
            body = await request.json()
            if body.get("temperature", 0) not in (0, 0.0):
                return JSONResponse({"error": {"message": "temperature must be 0 (greedy only)",
                                               "type": "invalid_request_error", "param": "temperature"}},
                                    status_code=400)
        return await call_next(request)

    build_chat(r, names)
    topo = os.environ.get("MOATGATE_TOPOLOGY", "1card")
    r.on_close(lambda: r.log(f"closing inkling2-mini ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.8, load_s=2.0, warm_s=1.0, cache_s=2.5))


if __name__ == "__main__":
    main()
