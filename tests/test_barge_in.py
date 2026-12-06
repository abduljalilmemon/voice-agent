"""Interrupting the agent by speaking: the mic stays open while it talks, echo is ignored."""
import asyncio
import json
from types import SimpleNamespace

import pytest

import app.main as main
from app.voice import stt
from app.voice.echo import EchoFilter
from tests.fakes import fake_speech

AGENT_REPLY = "echo: Your cleaning is booked for Friday at 10 AM"   # what the stubbed agent says


def _results(text, is_final=False, speech_final=False, start=0.0):
    return SimpleNamespace(type="Results", channel=SimpleNamespace(alternatives=[SimpleNamespace(transcript=text)]),
                           is_final=is_final, speech_final=speech_final, from_finalize=False, start=start, duration=0.0)


class ScriptedSocket:
    """Fake Deepgram live connection that "hears" scripted results after each audio chunk."""

    def __init__(self, script=None, final_on_close=None):
        self.script = script or {}           # chunk number -> list of results heard after it
        self.final_on_close = final_on_close
        self.received = []
        self.closed = False
        self.queue = None

    async def __aenter__(self):
        self.queue = asyncio.Queue()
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
        for message in self.script.get(len(self.received), []):
            await self.queue.put(message)

    async def send_close_stream(self):
        if self.final_on_close:
            await self.queue.put(_results(self.final_on_close, is_final=True))
        await self.queue.put(None)


@pytest.fixture
def voice(monkeypatch):
    """Each recording gets the next scripted socket; the agent echoes; TTS is slow (still speaking)."""
    state = {"sockets": [], "tts_delay": 0.0}

    def connect():
        return state["sockets"].pop(0)

    async def slow_tts(text):
        await asyncio.sleep(state["tts_delay"])
        return text.encode()

    monkeypatch.setattr(stt, "connect_live", connect)
    fake_speech(monkeypatch, slow_tts)
    monkeypatch.setattr(main, "run_turn", lambda sid, text: {"messages": [SimpleNamespace(content=AGENT_REPLY)],
                                                             "intent": "FAQ"})
    return state


def _read_until(ws, predicate, events):
    while True:
        event = json.loads(ws.receive_text())
        events.append(event)
        if predicate(event):
            return event


def _first_turn(ws, events):
    """A push-to-talk turn, so the agent has a reply to speak."""
    ws.send_text(json.dumps({"type": "start"}))
    ws.send_bytes(b"q")
    ws.send_text(json.dumps({"type": "stop", "duration_ms": 0}))
    _read_until(ws, lambda e: e["type"] == "reply", events)


def test_echo_alone_never_interrupts_or_ends_the_turn(client, voice, monkeypatch):
    monkeypatch.setattr(stt, "LISTEN_TIMEOUT_SECONDS", 0.3)
    echo = [_results("Your cleaning is booked for Friday"),
            _results("Your cleaning is booked for Friday at 10 AM", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: echo})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"agent voice through the speakers")
        ws.send_text(json.dumps({"type": "playback_ended"}))
        _read_until(ws, lambda e: e["type"] == "listen_timeout", events)   # nobody actually spoke
    kinds = [e["type"] for e in events]
    assert "barge_in" not in kinds and "end_of_speech" not in kinds


def test_speaking_over_the_agent_interrupts_it(client, voice):
    voice["tts_delay"] = 0.5   # the agent's reply is still being synthesised/spoken
    interruption = [_results("Sorry can we make it Saturday"),
                    _results("Sorry can we make it Saturday instead", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: interruption})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"caller talking over the agent")
        _read_until(ws, lambda e: e["type"] == "transcript" and e["text"].startswith("Sorry"), events)
    kinds = [e["type"] for e in events]
    barge_in = kinds.index("barge_in")
    assert barge_in < kinds.index("end_of_speech")
    # the interrupted reply was still being synthesised: none of its audio went out
    assert "audio" not in kinds


def test_echo_heard_before_the_interruption_is_kept_out_of_the_transcript(client, voice):
    voice["tts_delay"] = 0.5
    mixed = [_results("booked for Friday sorry can we make it Saturday", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: mixed})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"echo then the caller")
        transcript = _read_until(ws, lambda e: e["type"] == "transcript" and "Saturday" in e["text"], events)
    assert transcript["text"] == "sorry can we make it Saturday"


def test_the_silence_timer_starts_when_the_agent_finishes_speaking(client, voice, monkeypatch):
    monkeypatch.setattr(stt, "LISTEN_TIMEOUT_SECONDS", 0.2)
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket()]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        _read_until(ws, lambda e: e["type"] == "audio" and e["last"], events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"silence")
        # the agent is still "speaking" on the caller's side for longer than the timeout: no timeout yet
        ws.send_text(json.dumps({"type": "nonsense"}))           # a round trip to let time pass
        error = _read_until(ws, lambda e: e["type"] in ("error", "listen_timeout"), events)
        assert error["type"] == "error"
        ws.send_text(json.dumps({"type": "playback_ended"}))
        _read_until(ws, lambda e: e["type"] == "listen_timeout", events)


def test_pressing_the_mic_while_the_agent_speaks_cancels_its_reply(client, voice):
    voice["tts_delay"] = 1.0
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket()]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_text(json.dumps({"type": "interrupt"}))
        ws.send_text(json.dumps({"type": "nonsense"}))
        _read_until(ws, lambda e: e["type"] == "error", events)
    assert "audio" not in [e["type"] for e in events]   # the reply's speech was cancelled


def test_without_a_previous_reply_there_is_no_echo_to_filter(client, voice):
    heard = [_results("Your cleaning is booked", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(script={1: heard})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"a")
        transcript = _read_until(ws, lambda e: e["type"] == "transcript", events)
    assert transcript["text"] == "Your cleaning is booked"
    assert "barge_in" not in [e["type"] for e in events]


def test_echo_that_arrives_after_the_agent_stopped_is_still_ignored(client, voice):
    # Deepgram lags the audio: echo of the agent's last words comes back after playback ended.
    # It's placed early in the audio, so it's still filtered; what the caller says later is kept.
    late_echo = [_results("booked for Friday at 10 AM", is_final=True, start=0.0)]
    caller = [_results("can I also get a whitening", is_final=True, speech_final=True, start=60.0)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"),
                        ScriptedSocket(script={1: late_echo, 2: caller})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_text(json.dumps({"type": "playback_ended"}))
        ws.send_bytes(b"echo tail")
        ws.send_bytes(b"caller")
        transcript = _read_until(ws, lambda e: e["type"] == "transcript" and e["text"] != "first question", events)
    assert transcript["text"] == "can I also get a whitening"


def test_misheard_echo_does_not_count_as_the_caller(client, voice, monkeypatch):
    # real echo comes back slightly wrong: one stray word must not end the turn as "speech"
    monkeypatch.setattr(stt, "LISTEN_TIMEOUT_SECONDS", 0.3)
    misheard = [_results("Your cleaning I'll"),
                _results("Your cleaning I'll", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: misheard})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"agent voice, misheard")
        ws.send_text(json.dumps({"type": "playback_ended"}))
        ended = _read_until(ws, lambda e: e["type"] in ("listen_timeout", "end_of_speech"), events)
    assert ended["type"] == "listen_timeout"


def test_a_recording_of_only_echo_is_not_transcribed_again(monkeypatch):
    # the live stream dropped everything as echo: the batch fallback would bring the echo back
    monkeypatch.setattr(stt, "transcribe_audio_bytes", lambda audio: "Your cleaning is booked")
    socket = ScriptedSocket(script={1: [_results("Your cleaning is booked", is_final=True)]})
    monkeypatch.setattr(stt, "connect_live", lambda: socket)

    async def record():
        live = stt.LiveTranscriber(echo=EchoFilter(AGENT_REPLY))
        await live.start()
        await live._connecting
        await live.send(b"echo")
        return await live.finish(duration_ms=0)

    assert asyncio.run(record()) == ""


def test_an_interruption_at_the_end_of_a_segment_of_echo_still_interrupts(client, voice):
    # seen in a real check: the caller's words came after the agent's, in the same segment
    voice["tts_delay"] = 0.5
    mixed = [_results("Your cleaning is booked for Friday at 10 AM Saturday instead"),
             _results("Your cleaning is booked for Friday at 10 AM Saturday instead", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: mixed})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"echo then the caller")
        transcript = _read_until(ws, lambda e: e["type"] == "transcript" and e["text"] != "first question", events)
    assert "barge_in" in [e["type"] for e in events]
    assert transcript["text"] == "Saturday instead"


def test_a_final_result_that_reads_as_echo_keeps_the_words_that_interrupted(client, voice):
    # the partial interrupted the agent; Deepgram's final version of it came back as only echo:
    # the turn must not end with nothing to answer ("Could not transcribe audio")
    voice["tts_delay"] = 0.5
    results = [_results("Your cleaning is booked sorry"),
               _results("Your cleaning is booked for Friday", is_final=True, speech_final=True)]
    voice["sockets"] = [ScriptedSocket(final_on_close="first question"), ScriptedSocket(script={1: results})]
    events = []
    with client.websocket_connect("/ws/voice/v1") as ws:
        _first_turn(ws, events)
        ws.send_text(json.dumps({"type": "start", "hands_free": True, "while_agent_speaks": True}))
        ws.send_bytes(b"caller over the agent")
        ended = _read_until(ws, lambda e: e["type"] == "error" or (e["type"] == "transcript" and e["text"] != "first question"), events)
    assert ended == {"type": "transcript", "text": "sorry"}
