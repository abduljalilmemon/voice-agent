"""Streaming speech-to-text over the voice WebSocket, with a fake Deepgram live connection."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

import app.main as main
import app.security as security
from app.voice import stt
from tests.fakes import fake_speech


def _results(text, is_final=False, from_finalize=False, heard_seconds=0.0, speech_final=False):
    alternative = SimpleNamespace(transcript=text)
    return SimpleNamespace(type="Results", channel=SimpleNamespace(alternatives=[alternative]),
                           is_final=is_final, from_finalize=from_finalize, start=0.0, duration=heard_seconds,
                           speech_final=speech_final)


class FakeLiveSocket:
    """Behaves like Deepgram live: interim results while audio arrives, the final on Finalize."""

    def __init__(self, final_text, connect_delay=0.0, seconds_per_chunk=0.25, end_after=None,
                 end_signal="speech_final", captions=True):
        self.final_text = final_text
        self.connect_delay = connect_delay
        self.seconds_per_chunk = seconds_per_chunk   # how much audio Deepgram reports having heard
        self.end_after = end_after                   # hands-free: signal end of speech after N chunks
        self.end_signal = end_signal                 # "speech_final" or "UtteranceEnd"
        self.captions = captions                     # send interim results (i.e. words were heard)
        self.final_sent = False
        self.received = []
        self.closed = False
        self.keep_alives = 0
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
        heard = self.seconds_per_chunk * len(self.received)
        if self.captions:
            await self.queue.put(_results(f"heard {len(self.received)} chunks", heard_seconds=heard))
        if self.end_after == len(self.received):
            if self.end_signal == "speech_final":
                self.final_sent = True
                await self.queue.put(_results(self.final_text, is_final=True, speech_final=True, heard_seconds=heard))
            else:
                await self.queue.put(SimpleNamespace(type="UtteranceEnd"))

    async def send_keep_alive(self):
        self.keep_alives += 1

    async def send_close_stream(self):
        # like Deepgram: process all audio sent, send the final transcript, then close
        if self.final_text and not self.final_sent:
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
    fake_speech(monkeypatch, echo_tts)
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


def test_stray_stop_is_ignored_and_the_connection_stays_usable(client, live, monkeypatch):
    """Hands-free may end a turn just before the browser's own "stop" arrives: ignore it."""
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda data, mimetype: "next recording")
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "stop", "duration_ms": 1000}))
        ws.send_bytes(b"whole recording")
        first = json.loads(ws.receive_text())
        while (event := json.loads(ws.receive_text()))["type"] != "transcript":
            pass
    assert first["type"] == "status"          # no error for the stray stop
    assert event["text"] == "next recording"

def test_audio_sent_while_connecting_reaches_deepgram_in_order(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", connect_delay=0.3)
    events = _stream_turn(client, [b"a", b"b", b"c", b"d"])
    assert live["socket"].received == [b"a", b"b", b"c", b"d"]
    assert _transcript(events) == "I'd like to book a cleaning"
    assert live["batch_calls"] == []



# ── hands-free: the server detects the end of speech ───────────

def _hands_free_turn(client, chunks, until=("audio", "listen_timeout", "error")):
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "start", "hands_free": True}))
        for chunk in chunks:
            ws.send_bytes(chunk)
        while True:   # note: no "stop" is ever sent
            event = json.loads(ws.receive_text())
            events.append(event)
            if event["type"] in until and (event["type"] != "audio" or event.get("last")):
                return events


def test_hands_free_turn_ends_when_deepgram_detects_the_end_of_speech(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", end_after=2)
    events = _hands_free_turn(client, [b"a", b"b"])
    kinds = [e["type"] for e in events]
    assert "end_of_speech" in kinds and kinds.index("end_of_speech") < kinds.index("transcript")
    assert _transcript(events) == "I'd like to book a cleaning"
    assert live["batch_calls"] == []


def test_utterance_end_also_ends_the_turn(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", end_after=2, end_signal="UtteranceEnd")
    events = _hands_free_turn(client, [b"a", b"b"])
    assert "end_of_speech" in [e["type"] for e in events]
    assert _transcript(events) == "I'd like to book a cleaning"


def test_nobody_speaking_ends_listening(client, live, monkeypatch):
    monkeypatch.setattr(stt, "LISTEN_TIMEOUT_SECONDS", 0.2)
    events = _hands_free_turn(client, [])
    assert events[-1]["type"] == "listen_timeout"
    assert "transcript" not in [e["type"] for e in events]
    assert live["socket"].closed


def test_utterance_end_before_any_words_is_not_the_end_of_a_turn(client, live, monkeypatch):
    monkeypatch.setattr(stt, "LISTEN_TIMEOUT_SECONDS", 0.3)
    live["socket"] = FakeLiveSocket("", end_after=1, end_signal="UtteranceEnd", captions=False)
    events = _hands_free_turn(client, [b"noise"])
    assert events[-1]["type"] == "listen_timeout"


def test_speech_that_never_pauses_is_capped(client, live, monkeypatch):
    monkeypatch.setattr(stt, "MAX_UTTERANCE_SECONDS", 0.2)
    events = _hands_free_turn(client, [b"a", b"b", b"c"])   # captions, but never an end signal
    assert "end_of_speech" in [e["type"] for e in events]
    assert _transcript(events) == "I'd like to book a cleaning"


def test_push_to_talk_ignores_end_of_speech_signals(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", end_after=1)   # speech_final early
    events = _stream_turn(client, [b"a", b"b"])
    assert "end_of_speech" not in [e["type"] for e in events]   # waited for the browser's stop
    assert _transcript(events) == "I'd like to book a cleaning"



def test_audio_still_in_flight_after_hands_free_ends_a_turn_is_dropped(client, live):
    live["socket"] = FakeLiveSocket("I'd like to book a cleaning", end_after=1)
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "start", "hands_free": True}))
        ws.send_bytes(b"a")
        while not ((event := json.loads(ws.receive_text()))["type"] == "audio" and event["last"]):
            pass
        ws.send_bytes(b"late chunk")                      # arrived after the turn ended
        live["socket"] = FakeLiveSocket("and a cleaning too")   # each recording gets a new connection
        ws.send_text(json.dumps({"type": "start"}))       # next push-to-talk recording
        ws.send_bytes(b"b")
        ws.send_text(json.dumps({"type": "stop", "duration_ms": 0}))
        kinds = []
        while (event := json.loads(ws.receive_text()))["type"] != "transcript":
            kinds.append(event["type"])
    assert live["batch_calls"] == []            # the late chunk didn't start a turn of its own
    assert kinds.count("status") == 1            # only the next recording's "Transcribing..."
    assert event["text"] == "and a cleaning too"


class DyingLiveSocket(FakeLiveSocket):
    """Deepgram's stream dies after some words (seen in a real check: a 1011 timeout)."""

    def __init__(self, die_after):
        super().__init__("I'd like to book a cleaning")
        self.die_after = die_after

    async def __anext__(self):
        message = await self.queue.get()
        if message == "die":
            raise ConnectionError("received 1011 (internal error) Deepgram did not receive audio data")
        return message

    async def send_media(self, chunk):
        await super().send_media(chunk)
        if len(self.received) == self.die_after:
            await self.queue.put("die")

    async def send_close_stream(self):
        raise ConnectionError("the stream is closed")


def test_a_live_stream_that_dies_mid_turn_ends_the_turn_at_once(client, live, monkeypatch):
    # it used to wait MAX_UTTERANCE_SECONDS for an end-of-speech signal that could never come
    monkeypatch.setattr(stt, "MAX_UTTERANCE_SECONDS", 10)
    live["socket"] = DyingLiveSocket(die_after=2)
    started = time.perf_counter()
    events = _hands_free_turn(client, [b"a", b"b"])
    assert time.perf_counter() - started < 5
    assert "end_of_speech" in [e["type"] for e in events]
    assert _transcript(events) == "transcribed after recording"   # the recording, transcribed after
    assert live["batch_calls"] == [b"ab"]


# ── KeepAlive: Deepgram closes a stream that gets no audio for ~10 s ──

def _record(socket, gaps):
    """Stream chunks with the given pauses between them; returns the transcript."""
    async def run():
        live = stt.LiveTranscriber()
        await live.start()
        for gap in gaps:
            await live.send(b"a")
            await asyncio.sleep(gap)
        return await live.finish(0)
    return asyncio.run(run())


def test_a_pause_in_the_audio_keeps_the_stream_open(live, monkeypatch):
    monkeypatch.setattr(stt, "KEEPALIVE_SECONDS", 0.1)
    assert _record(live["socket"], [0.45]) == "I'd like to book a cleaning"   # the browser's chunks stalled
    assert live["socket"].keep_alives >= 3 and live["batch_calls"] == []


def test_no_keep_alives_while_audio_flows(live, monkeypatch):
    monkeypatch.setattr(stt, "KEEPALIVE_SECONDS", 0.1)
    _record(live["socket"], [0.03] * 15)
    assert live["socket"].keep_alives == 0


def test_keep_alives_stop_when_the_turn_ends(live, monkeypatch):
    monkeypatch.setattr(stt, "KEEPALIVE_SECONDS", 0.05)

    async def run():
        live_stt = stt.LiveTranscriber()
        await live_stt.start()
        await live_stt.send(b"a")
        await live_stt.finish(0)
        sent = live["socket"].keep_alives
        await asyncio.sleep(0.2)
        return sent
    assert live["socket"].keep_alives == asyncio.run(run())
