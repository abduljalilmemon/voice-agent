import asyncio
import json

import app.main as main
from app.metrics import metrics
from app.voice import tts

REPLY = "We're open Monday to Saturday. We're closed on Sundays. Would you like to book?"


def _collect(text):
    async def run():
        return [item async for item in tts.speak_in_chunks(text)]
    return asyncio.run(run())


def test_chunks_come_back_in_order_even_if_later_ones_finish_first(monkeypatch):
    delays = {"We're open Monday to Saturday.": 0.15, "We're closed on Sundays.": 0.0,
              "Would you like to book?": 0.05}

    async def synth(text):
        await asyncio.sleep(delays[text])
        return text.encode()

    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)
    assert _collect(REPLY) == [(0, b"We're open Monday to Saturday.", False),
                               (1, b"We're closed on Sundays.", False),
                               (2, b"Would you like to book?", True)]


def test_at_most_two_sentences_are_synthesised_at_once(monkeypatch):
    running, peak = 0, 0

    async def synth(text):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return b"x"

    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)
    _collect(REPLY + " Our address is 123 Main Street. See you soon then, goodbye!")
    assert peak == tts.TTS_LOOKAHEAD


def test_stopping_early_cancels_pending_synthesis(monkeypatch):
    started, finished = [], []

    async def synth(text):
        started.append(text)
        await asyncio.sleep(0.2)
        finished.append(text)
        return b"x"

    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)

    async def take_first():
        chunks = tts.speak_in_chunks(REPLY)
        first = await chunks.__anext__()
        await chunks.aclose()   # e.g. the caller hung up
        return first

    assert asyncio.run(take_first())[0] == 0
    assert len(finished) < 3


def test_empty_reply_produces_no_audio():
    assert _collect("   ") == []


# ── over the voice WebSocket ───────────────────────────────────

def _voice_turn(client, monkeypatch, reply, synth):
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda data, mimetype: "hello")
    monkeypatch.setattr(main, "run_turn", lambda sid, text: {"messages": [type("M", (), {"content": reply})()],
                                                             "intent": "FAQ"})
    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_bytes(b"audio")
        while True:
            event = json.loads(ws.receive_text())
            events.append(event)
            if event["type"] == "error" or (event["type"] == "audio" and event["last"]):
                return events


async def _echo(text):
    return text.encode()


def test_multi_sentence_reply_streams_as_numbered_chunks(client, monkeypatch):
    audio = [e for e in _voice_turn(client, monkeypatch, REPLY, _echo) if e["type"] == "audio"]
    assert [(e["index"], e["last"]) for e in audio] == [(0, False), (1, False), (2, True)]
    assert "turn.voice.first_audio" in metrics.summary()


def test_a_failing_later_sentence_keeps_the_earlier_audio_and_reports_an_error(client, monkeypatch):
    async def second_fails(text):
        if text.startswith("We're closed"):
            raise RuntimeError("tts outage")
        return text.encode()

    events = _voice_turn(client, monkeypatch, REPLY, second_fails)
    assert [e["type"] for e in events if e["type"] in ("audio", "error")] == ["audio", "error"]
    assert "Voice playback is unavailable" in events[-1]["message"]


# ── startup warm-up ────────────────────────────────────────────

def test_edge_tts_is_warmed_up_at_startup(monkeypatch):
    calls = []

    async def synth(text):
        calls.append(text)
        return b"x"

    monkeypatch.setattr(tts, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)
    asyncio.run(main.warm_up_tts())
    assert calls == ["Hello."]


def test_paid_tts_providers_are_not_warmed_up(monkeypatch):
    calls = []

    async def synth(text):
        calls.append(text)
        return b"x"

    monkeypatch.setattr(tts, "TTS_PROVIDER", "elevenlabs")
    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)
    asyncio.run(main.warm_up_tts())
    assert calls == []   # warming a paid provider would spend credits on every restart


def test_failed_tts_warm_up_does_not_stop_the_server(monkeypatch):
    async def broken(text):
        raise RuntimeError("offline")

    monkeypatch.setattr(tts, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(tts, "text_to_speech_bytes", broken)
    asyncio.run(main.warm_up_tts())   # logs a warning, doesn't raise
