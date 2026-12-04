import json
import logging
import threading

import httpx
import pytest

from src.core.errors import ApiKeyMissingError, OpenRouterError, OpenRouterTimeoutError, RateLimitError
from src.core.schemas import LLMUsage
from src.core.synthetic_phi import fake_openrouter_key
from src.core.telemetry import TelemetryRecorder
from src.llm.openrouter_client import OpenRouterClient

KEY = fake_openrouter_key(1)
OK_CHAT = {"model": "m/x", "choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7, "cost": 0.001}}


def _client(handler, key=KEY, sleeps=None, **kw):
    return OpenRouterClient(key, transport=httpx.MockTransport(handler), sleep=(sleeps.append if sleeps is not None else (lambda _s: None)), **kw)


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_key_raises_before_any_http(key):
    calls = []
    c = _client(lambda r: calls.append(r) or httpx.Response(200, json=OK_CHAT), key=key)
    with pytest.raises(ApiKeyMissingError):
        c.chat("m/x", [{"role": "user", "content": "hi"}])
    with pytest.raises(ApiKeyMissingError):
        c.embeddings("m/e", ["a"])
    assert calls == [] and not c.has_key
    assert c.test_connection().ok is False and calls == []


def test_chat_success_parses_usage_and_forwards_params(tmp_path):
    seen = {}

    def h(req):
        seen.update(json.loads(req.content), auth=req.headers["authorization"])
        return httpx.Response(200, json=OK_CHAT)

    rec = TelemetryRecorder(tmp_path / "t.jsonl")
    c = _client(h, telemetry=rec)
    r = c.chat("m/x", [{"role": "user", "content": "q"}], temperature=0.0, response_format={"type": "json_object"}, route="RAG")
    assert r.text == "hello" and r.usage.total_tokens == 7 and r.usage.cost_usd == 0.001
    assert seen["temperature"] == 0.0 and seen["response_format"] == {"type": "json_object"} and seen["usage"] == {"include": True}
    assert seen["auth"] == f"Bearer {KEY}"
    assert rec.read_all()[0]["route"] == "RAG" and KEY not in (tmp_path / "t.jsonl").read_text()


def test_missing_cost_is_none():
    c = _client(lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], "usage": {"total_tokens": 3}}))
    assert c.chat("m", []).usage.cost_usd is None


def test_429_backoff_grows_then_succeeds():
    n, sleeps = {"i": 0}, []

    def h(req):
        n["i"] += 1
        return httpx.Response(429) if n["i"] < 4 else httpx.Response(200, json=OK_CHAT)

    assert _client(h, sleeps=sleeps).chat("m", []).text == "hello"
    assert len(sleeps) == 3 and sleeps == sorted(sleeps) and sleeps[2] > sleeps[0] * 2


def test_429_exhaustion_raises_rate_limit_after_exact_attempts():
    n, sleeps = {"i": 0}, []
    c = _client(lambda r: n.__setitem__("i", n["i"] + 1) or httpx.Response(429), sleeps=sleeps, max_retries=3)
    with pytest.raises(RateLimitError) as e:
        c.chat("m", [])
    assert n["i"] == 4 and len(sleeps) == 3 and KEY not in str(e.value)


def test_retry_after_is_honoured_and_capped():
    sleeps = []
    c = _client(lambda r: httpx.Response(429, headers={"Retry-After": "9999"}), sleeps=sleeps, max_retries=1)
    with pytest.raises(RateLimitError):
        c.chat("m", [])
    assert sleeps == [20.0]


def test_5xx_retried_and_auth_errors_not():
    n = {"i": 0}
    c = _client(lambda r: n.__setitem__("i", n["i"] + 1) or httpx.Response(503), max_retries=2)
    with pytest.raises(OpenRouterError):
        c.chat("m", [])
    assert n["i"] == 3
    n["i"] = 0
    c2 = _client(lambda r: n.__setitem__("i", n["i"] + 1) or httpx.Response(401))
    with pytest.raises(OpenRouterError) as e:
        c2.chat("m", [])
    assert n["i"] == 1 and e.value.status_code == 401


def test_timeouts_retry_then_typed_error():
    def h(req):
        raise httpx.ReadTimeout("slow", request=req)

    c = _client(h, max_retries=2)
    with pytest.raises(OpenRouterTimeoutError):
        c.chat("m", [])


@pytest.mark.parametrize("resp", [httpx.Response(200, content=b"not json"), httpx.Response(200, json=["list"]), httpx.Response(200, json={"choices": []})])
def test_malformed_bodies_are_typed_errors(resp):
    with pytest.raises(OpenRouterError):
        _client(lambda r: resp).chat("m", [])


def test_embeddings_order_restored_from_index():
    body = {"data": [{"index": 1, "embedding": [0.0, 1.0]}, {"index": 0, "embedding": [1.0, 0.0]}], "usage": {"total_tokens": 4}}
    r = _client(lambda q: httpx.Response(200, json=body)).embeddings("m/e", ["a", "b"])
    assert r.vectors == [[1.0, 0.0], [0.0, 1.0]] and r.usage.kind == "embedding"


def test_embeddings_count_mismatch_rejected():
    with pytest.raises(OpenRouterError):
        _client(lambda q: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})).embeddings("m", ["a", "b"])


def test_test_connection_never_raises():
    assert _client(lambda r: httpx.Response(200, json={"data": {"label": "dev"}})).test_connection().label == "dev"
    bad = _client(lambda r: httpx.Response(401)).test_connection()
    assert not bad.ok and KEY not in bad.message


def test_key_never_in_repr_or_logs(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    c = _client(lambda r: httpx.Response(429), max_retries=1)
    with pytest.raises(RateLimitError):
        c.chat("m", [{"role": "user", "content": "q"}])
    out = capsys.readouterr()
    assert KEY not in repr(c) and KEY not in caplog.text and KEY not in out.out + out.err


def test_context_manager_closes():
    with _client(lambda r: httpx.Response(200, json=OK_CHAT)) as c:
        c.chat("m", [])
    assert c._http.is_closed


# ------------------------------------------------------------------ telemetry
def test_telemetry_threaded_appends_summarize_and_truncation(tmp_path):
    rec = TelemetryRecorder(tmp_path / "sub" / "t.jsonl")
    ts = [threading.Thread(target=lambda i=i: rec.record(LLMUsage(model=f"m{i%2}", total_tokens=10, cost_usd=0.5))) for i in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    s = rec.summarize()
    assert s["calls"] == 20 and s["total_tokens"] == 200 and s["cost_usd"] == pytest.approx(10.0) and s["by_model"]["m0"]["calls"] == 10
    with rec.path.open("a") as fh:
        fh.write('{"model": "trunc')
    assert len(rec.read_all()) == 20
    assert set(rec.read_all()[0]) == {"ts", "model", "kind", "prompt_tokens", "completion_tokens", "total_tokens", "cost_usd", "latency_ms", "route"}
