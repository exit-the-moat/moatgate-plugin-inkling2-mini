import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "inkling2-mini" and m.greedy_only
    assert m.topology("4card").context == 1048576


def test_chat_and_tokenize(runner):
    base, _ = runner
    body = {"model": "inkling2-mini", "messages": [{"role": "user", "content": "hello"}], "temperature": 0}
    r = httpx.post(base + "/v1/chat/completions", json=body, timeout=10)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"]
    assert httpx.post(base + "/tokenize", json={"messages": body["messages"]}, timeout=10).json()["count"] > 0
