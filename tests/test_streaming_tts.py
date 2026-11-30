import asyncio
import base64
import json

import app.main as main
from app.metrics import metrics
from app.voice import tts
from tests.fakes import fake_speech

REPLY = "We're open Monday to Saturday. We're closed on Sundays. Would you like to book?"


def _collect(text):
    async def run():
        return [item async for item in tts.speak_in_chunks(text)]
    return asyncio.run(run())


def _stream(pieces_by_sentence, delays=None):
    """A fake streaming TTS: each sentence's audio arrives as these pieces, after these delays."""
    delays = delays or {}

    async def stream(text):
        for piece in pieces_by_sentence[text]:
            if text in delays:
                await asyncio.sleep(delays[text])
            yield piece
    return stream


def test_pieces_come_back_in_order_even_if_later_sentences_finish_first(monkeypatch):
    pieces = {"We're open Monday to Saturday.": [b"open"], "We're closed on Sundays.": [b"closed"],
              "Would you like to book?": [b"book"]}
    delays = {"We're open Monday to Saturday.": 0.15, "Would you like to book?": 0.05}
    monkeypatch.setattr(tts, "stream_speech", _stream(pieces, delays))
    played = _collect(REPLY)
    assert b"".join(p.data for p in played) == b"openclosedbook"
    assert [p.index for p in played] == list(range(len(played)))
    assert sum(p.sentence_end for p in played) == 3
    assert [p.last for p in played] == [False] * (len(played) - 1) + [True]


def test_the_first_audio_goes_out_before_its_sentence_is_finished(monkeypatch):
    released = asyncio.Event()

    async def stream(text):
        yield b"first frames"
        await released.wait()        # the rest of the sentence is still being synthesised
        yield b"the rest"

    monkeypatch.setattr(tts, "stream_speech", stream)

    async def run():
        chunks = tts.speak_in_chunks("Teeth whitening costs PKR 8,000.")
        first = await asyncio.wait_for(chunks.__anext__(), 1)
        released.set()
        rest = [piece async for piece in chunks]
        return first, rest

    first, rest = asyncio.run(run())
    assert first == tts.SpeechPiece(0, b"first frames", sentence_end=False, last=False)
    assert b"".join(p.data for p in [first, *rest]) == b"first framesthe rest"
    assert rest[-1].last and rest[-1].sentence_end


def test_pieces_that_arrived_together_are_sent_as_one(monkeypatch):
    monkeypatch.setattr(tts, "stream_speech", _stream({"Teeth whitening costs PKR 8,000.": [b"a", b"b", b"c"]}))
    assert _collect("Teeth whitening costs PKR 8,000.") == [tts.SpeechPiece(0, b"abc", sentence_end=True, last=True)]


def test_at_most_two_sentences_are_synthesised_at_once(monkeypatch):
    running, peak = 0, 0

    async def synth(text):
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.05)
        running -= 1
        return b"x"

    fake_speech(monkeypatch, synth)
    _collect(REPLY + " Our address is 123 Main Street. See you soon then, goodbye!")
    assert peak == tts.TTS_LOOKAHEAD


def test_stopping_early_cancels_pending_synthesis(monkeypatch):
    started, finished = [], []

    async def synth(text):
        started.append(text)
        await asyncio.sleep(0.2)
        finished.append(text)
        return b"x"

    fake_speech(monkeypatch, synth)

    async def take_first():
        chunks = tts.speak_in_chunks(REPLY)
        first = await chunks.__anext__()
        await chunks.aclose()   # e.g. the caller hung up
        return first

    assert asyncio.run(take_first()).index == 0
    assert len(finished) < 3


def test_a_failing_sentence_raises_after_the_earlier_audio(monkeypatch):
    async def second_fails(text):
        if text.startswith("We're closed"):
            raise RuntimeError("tts outage")
        return text.encode()

    fake_speech(monkeypatch, second_fails)

    async def run():
        got = []
        try:
            async for piece in tts.speak_in_chunks(REPLY):
                got.append(piece)
        except RuntimeError:
            return got, True
        return got, False

    got, raised = asyncio.run(run())
    assert raised and [p.data for p in got] == [b"We're open Monday to Saturday."]


def test_edge_audio_is_streamed_frame_by_frame(monkeypatch):
    import edge_tts

    class FakeCommunicate:
        def __init__(self, text, voice, **kwargs):
            pass

        async def stream(self):
            yield {"type": "audio", "data": b"frame1"}
            yield {"type": "WordBoundary"}
            yield {"type": "audio", "data": b"frame2"}

    monkeypatch.setattr(edge_tts, "Communicate", FakeCommunicate)
    monkeypatch.setattr(tts, "TTS_PROVIDER", "edge")

    async def run():
        return [piece async for piece in tts.stream_speech("hi")]

    assert asyncio.run(run()) == [b"frame1", b"frame2"]


def test_a_stalled_edge_stream_times_out(monkeypatch):
    async def stalls(text):
        yield b"frame1"
        await asyncio.sleep(10)

    monkeypatch.setattr(tts, "_edge_stream", stalls)
    monkeypatch.setattr(tts, "TTS_PROVIDER", "edge")
    monkeypatch.setattr(tts, "TTS_TIMEOUT_SECONDS", 0.1)

    async def run():
        return [piece async for piece in tts.stream_speech("hi")]

    try:
        asyncio.run(run())
    except TimeoutError:
        return
    raise AssertionError("a stalled stream must time out")


def test_other_providers_send_the_whole_sentence_at_once(monkeypatch):
    async def synth(text):
        return b"whole"

    monkeypatch.setattr(tts, "TTS_PROVIDER", "openai")
    monkeypatch.setattr(tts, "text_to_speech_bytes", synth)

    async def run():
        return [piece async for piece in tts.stream_speech("hi")]

    assert asyncio.run(run()) == [b"whole"]


def test_empty_reply_produces_no_audio():
    assert _collect("   ") == []


# ── over the voice WebSocket ───────────────────────────────────

def _voice_turn(client, monkeypatch, reply, synth, pieces=1):
    monkeypatch.setattr(main, "transcribe_audio_bytes", lambda data, mimetype: "hello")
    monkeypatch.setattr(main, "run_turn", lambda sid, text: {"messages": [type("M", (), {"content": reply})()],
                                                             "intent": "FAQ"})
    fake_speech(monkeypatch, synth, pieces)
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


def test_a_reply_streams_as_numbered_pieces(client, monkeypatch):
    audio = [e for e in _voice_turn(client, monkeypatch, REPLY, _echo) if e["type"] == "audio"]
    assert [e["index"] for e in audio] == list(range(len(audio)))
    assert sum(e["sentence_end"] for e in audio) == 3
    assert [e["last"] for e in audio] == [False] * (len(audio) - 1) + [True]
    assert "turn.voice.first_audio" in metrics.summary()


def test_the_pieces_add_up_to_the_whole_reply(client, monkeypatch):
    audio = [e for e in _voice_turn(client, monkeypatch, REPLY, _echo, pieces=3) if e["type"] == "audio"]
    spoken = b"".join(base64.b64decode(e["data"]) for e in audio)
    assert spoken == b"We're open Monday to Saturday.We're closed on Sundays.Would you like to book?"


def test_a_failing_later_sentence_keeps_the_earlier_audio_and_reports_an_error(client, monkeypatch):
    async def second_fails(text):
        if text.startswith("We're closed"):
            raise RuntimeError("tts outage")
        return text.encode()

    events = _voice_turn(client, monkeypatch, REPLY, second_fails)
    kinds = [e["type"] for e in events if e["type"] in ("audio", "error")]
    assert kinds[-1] == "error" and kinds.count("audio") >= 1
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
