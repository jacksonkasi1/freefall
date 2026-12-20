"""Deepgram: speech-to-text spec and the Voice Agent live backend (offline)."""

import asyncio
import json

import pytest

from freefall.audio.stt import DeepgramTranscription, MissingSTTKey, make_stt
from freefall.config import Config
from freefall.live import LIVE_VENDORS, TOOLS, make_backend
from freefall.live.deepgram import DeepgramAgentBackend, parse_model, think_provider
from freefall.providers.base import ProviderError


def cfg(**kw):
    c = Config(**kw)
    c.key_envs["deepgram"] = ["DEEPGRAM_TEST_KEY"]
    return c


def test_stt_spec_and_params(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_TEST_KEY", "k")
    stt = make_stt("deepgram:nova-3", cfg())
    assert isinstance(stt, DeepgramTranscription) and stt.name == "deepgram:nova-3"
    assert stt.params() == {"model": "nova-3", "smart_format": "true", "detect_language": "true"}
    assert make_stt("deepgram:nova-3", cfg(stt_language="es")).params()["language"] == "es"


def test_stt_missing_key():
    stt = make_stt("deepgram:nova-3", cfg())
    assert stt.key_missing
    with pytest.raises(MissingSTTKey):
        asyncio.run(stt.transcribe(b"\0\0", 16000))


def test_model_parsing():
    assert parse_model("") == ("gpt-4.1-mini", "aura-2-thalia-en")
    assert parse_model("agent")[0] == "gpt-4.1-mini"
    assert parse_model("claude-3-5-haiku-latest@aura-2-orion-en") == ("claude-3-5-haiku-latest", "aura-2-orion-en")
    assert think_provider("claude-3-5-haiku-latest")["type"] == "anthropic"
    assert think_provider("gemini-2.5-flash")["type"] == "google"
    assert think_provider("gpt-4o-mini")["type"] == "open_ai"


def test_backend_needs_key():
    with pytest.raises(ProviderError):
        make_backend("deepgram:agent", cfg())
    assert LIVE_VENDORS["deepgram"] == "deepgram"


def test_settings_message(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_TEST_KEY", "k")
    b = make_backend("deepgram:agent", cfg())
    s = b.settings("SYSTEM", TOOLS)
    assert s["type"] == "Settings"
    assert s["audio"]["input"] == {"encoding": "linear16", "sample_rate": 24000}
    a = s["agent"]
    assert a["listen"]["provider"]["model"] == "nova-3"
    assert a["think"]["prompt"].startswith("SYSTEM") and "CANNOT see" in a["think"]["prompt"]
    assert [f["name"] for f in a["think"]["functions"]] == [t.name for t in TOOLS]
    assert a["speak"]["provider"] == {"type": "deepgram", "model": "aura-2-thalia-en"}
    assert b.vision is False


class FakeWS:
    def __init__(self, incoming):
        self.q = asyncio.Queue()
        for m in incoming:
            self.q.put_nowait(m)
        self.sent = []

    async def recv(self):
        return await self.q.get()

    async def send(self, data):
        self.sent.append(data)


def run_events(msgs):
    async def go():
        b = DeepgramAgentBackend("", api_key="k")
        b._ws = FakeWS([*msgs, json.dumps({"type": "AgentAudioDone"})])
        out = []
        async for ev in b.events():
            out.append(ev)
            if ev.kind == "turn_complete":
                return b, out

    return asyncio.run(go())


def test_events_map_to_live_events():
    call = {"type": "FunctionCallRequest", "functions": [
        {"id": "c1", "name": "act", "arguments": json.dumps({"lines": ["press enter"]}), "client_side": True},
        {"id": "c2", "name": "x", "arguments": "{}", "client_side": False},
    ]}
    b, evs = run_events([
        json.dumps({"type": "UserStartedSpeaking"}),
        json.dumps({"type": "ConversationText", "role": "user", "content": "hi"}),
        json.dumps(call),
        b"\x01\x02",
        json.dumps({"type": "ConversationText", "role": "assistant", "content": "done"}),
    ])
    kinds = [e.kind for e in evs]
    assert kinds == ["activity", "activity", "transcript_in", "tool_call", "audio_out", "transcript_out", "turn_complete"]
    tc = next(e for e in evs if e.kind == "tool_call")
    assert (tc.call_id, tc.name, tc.args) == ("c1", "act", {"lines": ["press enter"]})  # server-side call skipped


def test_tool_result_and_audio_gate():
    async def go():
        b = DeepgramAgentBackend("", api_key="k")
        b._ws = FakeWS([])
        await b.send_audio(b"\0\0" * 10, 24000)  # not ready: dropped
        await b.send_tool_result("c1", "act", {"ok": True})
        b._ready.set()
        await b.send_audio(b"\0\0" * 10, 24000)
        return b._ws.sent

    sent = asyncio.run(go())
    assert json.loads(sent[0]) == {"type": "FunctionCallResponse", "id": "c1", "name": "act", "content": '{"ok": true}'}
    assert isinstance(sent[1], bytes) and len(sent) == 2


def test_claude_uses_users_anthropic_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_TEST_KEY", "k")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    b = make_backend("deepgram:agent", cfg())
    assert b.think_model == "claude-sonnet-5-5"
    think = b.settings("S", TOOLS)["agent"]["think"]
    assert think["provider"] == {"type": "anthropic", "model": "claude-sonnet-5-5"}
    assert think["endpoint"]["url"].startswith("https://api.anthropic.com/")
    assert think["endpoint"]["headers"]["x-api-key"] == "sk-ant-test"
    gpt = make_backend("deepgram:gpt-4.1-mini", cfg())
    assert "endpoint" not in gpt.settings("S", TOOLS)["agent"]["think"]


def test_no_anthropic_key_keeps_managed_gpt(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_TEST_KEY", "k")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_KEY", raising=False)
    b = make_backend("deepgram:agent", cfg())
    assert b.think_model == "gpt-4.1-mini"
    assert "endpoint" not in b.settings("S", TOOLS)["agent"]["think"]
