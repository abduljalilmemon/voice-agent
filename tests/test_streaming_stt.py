"""Streaming speech-to-text over the voice WebSocket, with a fake Deepgram live connection."""
import asyncio
import json
from types import SimpleNamespace

import pytest

import app.main as main
import app.security as security
from app.voice import stt, tts


def _results(text, is_final=False, from_finalize=False, heard_seconds=0.0):
    alternative = SimpleNamespace(transcript=text)
    return SimpleNamespace(type="Results", channel=SimpleNamespace(alternatives=[alternative]),
                           is_final=is_final, from_finalize=from_finalize, start=0.0, duration=heard_seconds)


class FakeLiveSocket:
    """Behaves like Deepgram live: interim results while audio arrives, the final on Finalize."""

    def __init__(self, final_text, connect_delay=0.0, seconds_per_chunk=0.25):
        self.final_text = final_text
        self.connect_delay = connect_delay
        self.seconds_per_chunk = seconds_per_chunk   # how much audio Deepgram reports having heard
        self.received = []
        self.closed = False
        self.queue = None

    async def __aenter__(self):
        self.queue = asyncio.Queue()
        await asyncio.sleep(self.connect_delay)   # Deepgram takes ~1 s to connect
        return self

    async def __aexit__(self, *args):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.queue.get()
        if message is None:
            raise StopAsyncIteration
        return message

    async def send_media(self, chunk):
        self.received.append(chunk)
        await self.queue.put(_results(f"heard {len(self.received)} chunks",   # a live caption
                                      heard_seconds=self.seconds_per_chunk * len(self.received)))

    async def send_close_stream(self):
        # like Deepgram: process all audio sent, send the final transcript, then close
        if self.final_text:
            await self.queue.put(_results(self.final_text, is_final=True,
                                          heard_seconds=self.seconds_per_chunk * len(self.received)))
        await self.queue.put(None)


@pytest.fixture
def live(monkeypatch):
    """Fake Deepgram live + recorded batch calls; the agent echoes and TTS returns the text."""
    state = {"socket": FakeLiveSocket("I'd like to book a cleaning"), "batch_calls": [], "connect_fails": False}

    def connect():
        if state["connect_fails"]:
            raise ConnectionError("deepgram unreachable")
        return state["socket"]

    def batch(audio, mimetype="audio/webm"):
        state["batch_calls"].append(audio)
        return "transcribed after recording"

    async def echo_tts(text):
        return text.encode()

    monkeypatch.setattr(stt, "connect_live", connect)
    monkeypatch.setattr(stt, "transcribe_audio_bytes", batch)
    monkeypatch.setattr(tts, "text_to_speech_bytes", echo_tts)
    return state


def _stream_turn(client, chunks, duration_ms=0, stop=True):
    """Stream a recording and collect events until the spoken reply (or an error)."""
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "start"}))
        for chunk in chunks:
            ws.send_bytes(chunk)
        if not stop:
            return events
        ws.send_text(json.dumps({"type": "stop", "duration_ms": duration_ms}))
        while True:
            event = json.loads(ws.receive_text())
            events.append(event)
            if event["type"] == "error" or (event["type"] == "audio" and event.get("last")):
                return events


def _transcript(events):
    return next(e["text"] for e in events if e["type"] == "transcript")


def test_streamed_recording_uses_the_live_transcript(client, live):
    events = _stream_turn(client, [b"a", b"b", b"c"])
    assert _transcript(events) == "I'd like to book a cleaning"
    assert live["socket"].received == [b"a", b"b", b"c"]   # forwarded while "speaking"
    assert live["batch_calls"] == []                        # no after-the-fact transcription
    assert events[-1]["type"] == "audio"


def test_live_captions_reach_the_browser(client, live):
    events = _stream_turn(client, [b"a", b"b"])
    assert [e["text"] for e in events if e["type"] == "partial_transcript"] == ["heard 1 chunks", "heard 2 chunks"]


def test_audio_that_arrived_in_a_burst_is_transcribed_after_the_recording(client, live):
    # a 30-second recording whose audio all arrived at once can't be trusted from live
    events = _stream_turn(client, [b"a", b"b"], duration_ms=30_000)
    assert _transcript(events) == "transcribed after recording"
    assert live["batch_calls"] == [b"ab"]


def test_failed_live_connection_falls_back_to_after_the_recording(client, live):
    live["connect_fails"] = True
    events = _stream_turn(client, [b"a", b"b"])
    assert _transcript(events) == "transcribed after recording"


def test_empty_live_result_falls_back_to_after_the_recording(client, live):
    live["socket"] = FakeLiveSocket("")
    events = _stream_turn(client, [b"a"])
    assert _transcript(events) == "transcribed after recording"


def test_live_connection_is_closed_after_the_turn(client, live):
    _stream_turn(client, [b"a"])
    assert live["socket"].closed


def test_hanging_up_mid_recording_closes_the_live_connection(client, live):
    _stream_turn(client, [b"a", b"b"], stop=False)   # leaves the WebSocket without "stop"
    assert live["socket"].closed


def test_oversized_streamed_recording_is_rejected(client, live, monkeypatch):
    monkeypatch.setattr(main, "MAX_AUDIO_BYTES", 3)
    events = _stream_turn(client, [b"ab", b"cd"])
    errors = [e["message"] for e in events if e["type"] == "error"]
    assert errors and "Recording too long" in errors[0]


def test_rate_limit_applies_when_a_streamed_recording_ends(client, live, monkeypatch):
    monkeypatch.setattr(main, "turn_limiter", security.RateLimiter(max_events=0))
    events = _stream_turn(client, [b"a"])
    assert events[-1]["message"] == main.RATE_LIMITED


def test_unknown_control_message_gets_an_error_and_the_connection_stays_open(client, live):
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text("not json")
        assert json.loads(ws.receive_text())["type"] == "error"
        ws.send_text(json.dumps({"type": "start"}))   # still usable
        ws.send_bytes(b"a")
        ws.send_text(json.dumps({"type": "stop", "duration_ms": 0}))
        while (event := json.loads(ws.receive_text()))["type"] != "transcript":
            pass
        assert event["text"] == "I'd like to book a cleaning"


def test_single_message_recordings_still_work(client, live, monkeypatch):
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda data, mimetype: "one complete recording")
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_bytes(b"whole recording")
        while (event := json.loads(ws.receive_text()))["type"] != "transcript":
            pass
    assert event["text"] == "one complete recording"


def test_stop_without_start_is_rejected(client, live):
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "stop", "duration_ms": 1000}))
        assert json.loads(ws.receive_text())["type"] == "error"


def test_audio_sent_while_connecting_reaches_deepgram_in_order(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", connect_delay=0.3)
    events = _stream_turn(client, [b"a", b"b", b"c", b"d"])
    assert live["socket"].received == [b"a", b"b", b"c", b"d"]
    assert _transcript(events) == "I'd like to book a cleaning"
    assert live["batch_calls"] == []
