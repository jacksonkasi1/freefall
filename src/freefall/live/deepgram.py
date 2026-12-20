"""Deepgram Voice Agent backend for the always-on session.

One WebSocket (wss://agent.deepgram.com/v1/agent/converse) that does the whole
voice loop: Deepgram listens (Nova-3), a language model thinks and calls our
tools, Deepgram speaks (Aura 2). One Deepgram key covers all three: the
thinking model is one of Deepgram's managed ones, so no OpenAI/Anthropic key.

Unlike Gemini Live and OpenAI Realtime, the Voice Agent takes no images, so
the model cannot see the screen. Freefall still works: the `act` and `find`
tools resolve targets through the accessibility tree and the grounder on the
real screen, and `check` asks the safety decider about it. The prompt tells
the model it is blind and to use those tools. Frames are never sent.

Spec: `deepgram:<think model>[@<voice>]`, e.g. `deepgram:gpt-4.1-mini`
(default) or `deepgram:claude-3-5-haiku-latest@aura-2-orion-en`.

Wire format (developers.deepgram.com/docs/configure-voice-agent): wait for
`Welcome`, send `Settings`, wait for `SettingsApplied`, then stream binary
PCM16 and play the binary frames that come back. `FunctionCallRequest`
(client_side) is answered with `FunctionCallResponse`. `KeepAlive` every 5 s.
"""

from __future__ import annotations

import asyncio
import json
import ssl
from typing import Any, AsyncIterator, Sequence

import certifi
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..config import ws_proxy
from ..providers.base import ProviderError
from ..types import Frame, ToolSpec
from .base import LiveEvent

DEFAULT_URL = "wss://agent.deepgram.com/v1/agent/converse"
DEFAULT_THINK = "gpt-4.1-mini"
DEFAULT_CLAUDE = "claude-sonnet-5-5"
DEFAULT_VOICE = "aura-2-thalia-en"
LISTEN_MODEL = "nova-3"
RATE = 24_000  # same as the client's mic and speaker rate: no resampling
KEEPALIVE_S = 5.0
SETTINGS_TIMEOUT_S = 10.0

BLIND_NOTE = """

You hear the user but you CANNOT see their screen: no video reaches you. Never claim to see anything. To learn what is on screen use find(target) and check(question); to act use act(lines) with @"target" descriptions, which Freefall locates on the real screen.

How to work:
- Do the task yourself with tools. Never ask the user to click, type or press anything for you, and never say what you are about to do: call the tool, then report the result in one short sentence.
- Prefer keyboard shortcuts, they need no target: to open a site in a browser use act with press cmd+l, type "example.com", press enter. To switch app use the app's name with open or cmd+tab.
- A line that comes back "denied ... (not confirmed)" means a confirmation appeared on the user's screen and was not approved yet. Say once, in a few words, "Please confirm on screen", then wait for them; do not repeat the line or ask again.
- Your words are read aloud: one short sentence at a time, no lists, no thinking out loud."""


ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"


def think_endpoint(model: str, anthropic_key: str | None) -> dict[str, Any] | None:
    """Deepgram's managed Claude models are old; a newer Claude runs on the user's own Anthropic key,
    which Deepgram calls from its servers (the key goes to Deepgram in this one case)."""
    if model.lower().startswith("claude") and anthropic_key:
        return {"url": ANTHROPIC_URL, "headers": {"x-api-key": anthropic_key, "anthropic-version": "2023-06-01"}}
    return None


def think_provider(model: str) -> dict[str, Any]:
    """Deepgram `think.provider` for a model name; the company is read from the name."""
    m = model.lower()
    if m.startswith(("claude", "anthropic/")):
        kind = "anthropic"
    elif m.startswith(("gemini", "google/")):
        kind = "google"
    elif m.startswith("openai/gpt-oss"):
        kind = "groq"
    else:
        kind = "open_ai"
    return {"type": kind, "model": model}


def parse_model(model: str) -> tuple[str, str]:
    """`gpt-4.1-mini@aura-2-orion-en` -> (think model, voice). "" or "agent" -> defaults."""
    think, _, voice = (model or "").partition("@")
    think = think.strip()
    if think in ("", "agent"):
        think = DEFAULT_THINK
    return think, voice.strip() or DEFAULT_VOICE


class DeepgramAgentBackend:
    max_fps = 0.2  # unused: vision is False, the agent sends no frames
    audio_rate = RATE
    prefers_crops = False
    vision = False  # LiveAgent starts no frame loop for a backend that cannot see

    def __init__(
        self,
        model: str = "",
        *,
        api_key: str | None,
        url: str = DEFAULT_URL,
        language: str = "",
        anthropic_key: str | None = None,
    ):
        if not api_key:
            raise ProviderError("no deepgram API key")
        self.think_model, self.voice = parse_model(model)
        self.model = self.think_model
        self.name = f"deepgram:{self.think_model}"
        self._key = api_key
        self.url = url
        self.language = language or "multi"
        self._anthropic_key = anthropic_key
        self._ws = None
        self._cm = None
        self._lock = asyncio.Lock()
        self._ready = asyncio.Event()
        self._keepalive: asyncio.Task | None = None
        self._speaking = False
        self.frames_sent = 0
        self.reconnects = 0

    # ------------------------------------------------------------------ setup
    def settings(self, system: str, tools: Sequence[ToolSpec]) -> dict[str, Any]:
        return {
            "type": "Settings",
            "audio": {
                "input": {"encoding": "linear16", "sample_rate": RATE},
                "output": {"encoding": "linear16", "sample_rate": RATE, "container": "none"},
            },
            "agent": {
                "listen": {"provider": {"type": "deepgram", "model": LISTEN_MODEL, "language": self.language}},
                "think": {
                    "provider": think_provider(self.think_model),
                    **({"endpoint": ep} if (ep := think_endpoint(self.think_model, self._anthropic_key)) else {}),
                    "prompt": system + BLIND_NOTE,
                    "functions": [
                        {"name": t.name, "description": t.description, "parameters": t.parameters} for t in tools
                    ],
                },
                "speak": {"provider": {"type": "deepgram", "model": self.voice}},
            },
        }

    async def connect(self, system: str, tools: Sequence[ToolSpec]) -> None:
        self._ready.clear()
        self._cm = connect(
            self.url,
            ssl=ssl.create_default_context(cafile=certifi.where()),
            additional_headers={"Authorization": f"Token {self._key}"},
            max_size=16 << 20,
            proxy=ws_proxy(self.url),
        )
        self._ws = await self._cm.__aenter__()
        try:
            await self._send(self.settings(system, tools))
            async with asyncio.timeout(SETTINGS_TIMEOUT_S):
                await self._wait_applied()
        except Exception:
            await self.close()
            raise
        self._keepalive = asyncio.create_task(self._keep_alive())

    async def _wait_applied(self) -> None:
        """Read until SettingsApplied; a refusal (bad key, bad settings) raises with Deepgram's words."""
        while True:
            msg = await self._ws.recv()
            if isinstance(msg, bytes):
                continue
            ev = json.loads(msg)
            kind = ev.get("type")
            if kind == "SettingsApplied":
                self._ready.set()
                return
            if kind == "Error":
                raise ProviderError(f"Deepgram: {ev.get('description') or ev.get('code') or 'error'}")

    async def _keep_alive(self) -> None:
        while True:
            await asyncio.sleep(KEEPALIVE_S)
            try:
                await self._send({"type": "KeepAlive"})
            except Exception:
                return

    async def _send(self, payload: dict | bytes) -> None:
        if self._ws is None:
            raise ProviderError("Deepgram WebSocket is not connected")
        data = payload if isinstance(payload, bytes) else json.dumps(payload)
        async with self._lock:
            await self._ws.send(data)

    # ------------------------------------------------------------------ input
    async def send_audio(self, pcm: bytes, rate: int) -> None:
        if not self._ready.is_set():
            return
        from .base import resample_pcm16

        await self._send(resample_pcm16(pcm, rate, RATE))

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        return False  # the Voice Agent has no image input

    async def send_text(self, text: str) -> None:
        await self._send({"type": "InjectUserMessage", "content": text})

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        await self._send({"type": "FunctionCallResponse", "id": call_id, "name": name, "content": json.dumps(result)})

    # ----------------------------------------------------------------- output
    async def events(self) -> AsyncIterator[LiveEvent]:
        while True:
            try:
                msg = await self._ws.recv()
            except ConnectionClosed as exc:
                yield LiveEvent("error", text=f"closed ({exc.code})")
                yield LiveEvent("closed")
                return
            if isinstance(msg, bytes):
                yield LiveEvent("audio_out", audio=msg)
                continue
            try:
                ev = json.loads(msg)
            except ValueError:
                continue
            kind = ev.get("type", "")
            if kind == "UserStartedSpeaking":
                yield LiveEvent("activity", active=True)
                if self._speaking:  # barge-in: the client drops what it queued
                    self._speaking = False
                    yield LiveEvent("interrupted")
            elif kind == "ConversationText":
                text = ev.get("content") or ""
                if ev.get("role") == "user":
                    yield LiveEvent("activity", active=False)
                    yield LiveEvent("transcript_in", text=text, final=True)
                elif text:
                    yield LiveEvent("transcript_out", text=text)
            elif kind == "AgentStartedSpeaking":
                self._speaking = True
            elif kind == "AgentAudioDone":
                self._speaking = False
                yield LiveEvent("turn_complete")
            elif kind == "FunctionCallRequest":
                for fn in ev.get("functions") or []:
                    if fn.get("client_side") is False:
                        continue  # Deepgram runs it itself
                    raw = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw)
                    except ValueError:
                        args = {"_raw": raw}
                    if not isinstance(args, dict):
                        args = {"_raw": raw}
                    yield LiveEvent("tool_call", call_id=fn.get("id", ""), name=fn.get("name", ""), args=args)
            elif kind == "FunctionCallCancelled":
                ids = [f.get("id") for f in ev.get("functions") or [] if f.get("id")]
                yield LiveEvent("tool_cancel", args={"ids": ids})
            elif kind == "Error":
                yield LiveEvent("error", text=str(ev.get("code") or ev.get("description") or "error"))

    async def close(self) -> None:
        task, self._keepalive = self._keepalive, None
        if task is not None:
            task.cancel()
        cm, self._cm, self._ws = self._cm, None, None
        self._ready.clear()
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass


def create(model: str, config, **kw) -> DeepgramAgentBackend:
    anthropic = config.api_key("anthropic")
    if anthropic and (model or "agent").split("@")[0].strip() in ("", "agent"):
        # `deepgram:agent` thinks with Claude on the user's own Anthropic key when one is set; without it,
        # with Deepgram's managed GPT. `deepgram:gpt-4.1-mini` picks GPT either way.
        model = f"{DEFAULT_CLAUDE}@{model.partition('@')[2]}" if "@" in (model or "") else DEFAULT_CLAUDE
    return DeepgramAgentBackend(
        model,
        api_key=config.api_key("deepgram"),
        language=getattr(config, "stt_language", "") or "",
        anthropic_key=config.api_key("anthropic"),
    )
