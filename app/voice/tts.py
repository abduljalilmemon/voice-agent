import asyncio
import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

from app.voice.sentences import split_sentences

logger = logging.getLogger(__name__)

load_dotenv()

TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge")
TTS_TIMEOUT_SECONDS = 20  # synthesis normally takes 2-3 s

# Voice config per provider
VOICES = {
    "edge": "en-US-JennyNeural",
    "elevenlabs": "EXAVITQu4vr4xnSDxMaL",  # Sarah
    "openai": "nova"
}

async def text_to_speech_bytes(text: str) -> bytes:
    """Convert text to speech and return raw bytes. Never blocks the event loop."""
    provider = TTS_PROVIDER.lower()

    if provider == "edge":
        # receive_timeout only bounds the gap between chunks, so also cap the whole synthesis
        return await asyncio.wait_for(_edge_tts(text), timeout=TTS_TIMEOUT_SECONDS)
    elif provider == "elevenlabs":
        return await asyncio.to_thread(_elevenlabs_tts, text)
    elif provider == "openai":
        return await asyncio.to_thread(_openai_tts, text)
    else:
        raise ValueError(f"Unknown TTS provider: {provider}")

TTS_LOOKAHEAD = 2  # sentences synthesised ahead of the one being sent


async def stream_speech(text: str):
    """Yield the mp3 for `text` in pieces as it is synthesised (one piece for non-streaming providers).

    Edge sends the audio in small frames well before it finishes the request, so playback can start
    on the first frame instead of waiting for the whole sentence (~0.3 s sooner).
    """
    if TTS_PROVIDER.lower() != "edge":
        yield await text_to_speech_bytes(text)
        return
    async with asyncio.timeout(TTS_TIMEOUT_SECONDS):   # receive_timeout only bounds gaps between frames
        async for piece in _edge_stream(text):
            yield piece


@dataclass(frozen=True)
class SpeechPiece:
    index: int           # position in the whole reply: 0 is its first audio
    data: bytes          # mp3 bytes; pieces of a sentence played back to back make that sentence
    sentence_end: bool   # the last piece of a sentence
    last: bool           # the last piece of the reply


_DONE = object()


async def speak_in_chunks(text: str):
    """Yield the spoken reply as SpeechPieces, in order, as soon as each piece is synthesised.

    Sentences are synthesised up to TTS_LOOKAHEAD at a time, and each one is streamed as it is made,
    so the caller hears the first words while the rest is still being made. Pieces that arrived
    together are sent as one. If the consumer stops early, pending syntheses are cancelled.
    """
    parts = split_sentences(text)
    if not parts:
        return
    lookahead = asyncio.Semaphore(TTS_LOOKAHEAD)
    queues = [asyncio.Queue() for _ in parts]

    async def synthesise(part: str, queue: asyncio.Queue) -> None:
        async with lookahead:
            try:
                async for piece in stream_speech(part):
                    queue.put_nowait(piece)
                queue.put_nowait(_DONE)
            except Exception as error:   # handed to the consumer, in order
                queue.put_nowait(error)

    tasks = [asyncio.create_task(synthesise(part, queue)) for part, queue in zip(parts, queues, strict=True)]
    index = 0
    try:
        for sentence, queue in enumerate(queues):
            last_sentence = sentence == len(queues) - 1
            while True:
                items = [await queue.get()]
                while not queue.empty():   # pieces that arrived meanwhile go out together
                    items.append(queue.get_nowait())
                for item in items:
                    if isinstance(item, Exception):
                        raise item
                done = items[-1] is _DONE
                data = b"".join(item for item in items if item is not _DONE)
                if data or (done and index > 0):   # an empty end-marker only closes the sentence
                    yield SpeechPiece(index, data, sentence_end=done, last=done and last_sentence)
                    index += 1
                if done:
                    break
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

def text_to_speech(text: str, output_path: str = "output.mp3") -> str:
    """Convert text to speech and save to file (sync helper for scripts)."""
    audio_bytes = asyncio.run(text_to_speech_bytes(text))
    with open(output_path, "wb") as f:
        f.write(audio_bytes)
    logger.info("Saved speech to %s", output_path)
    return output_path

# ── Edge TTS (free) ────────────────────────────────────────────

async def _edge_stream(text: str):
    import edge_tts
    voice = os.getenv("EDGE_VOICE", VOICES["edge"])
    communicate = edge_tts.Communicate(text, voice, receive_timeout=TTS_TIMEOUT_SECONDS)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            yield chunk["data"]

async def _edge_tts(text: str) -> bytes:
    audio_bytes = b"".join([piece async for piece in _edge_stream(text)])
    logger.debug("TTS (edge): %d bytes", len(audio_bytes))
    return audio_bytes

# ── ElevenLabs TTS ─────────────────────────────────────────────

def _elevenlabs_tts(text: str) -> bytes:
    from elevenlabs import VoiceSettings
    from elevenlabs.client import ElevenLabs
    voice_id = os.getenv("ELEVENLABS_VOICE_ID", VOICES["elevenlabs"])
    client = ElevenLabs(api_key=os.getenv("ELEVENLABS_API_KEY"), timeout=TTS_TIMEOUT_SECONDS)
    audio = client.text_to_speech.convert(
        text=text,
        voice_id=voice_id,
        voice_settings=VoiceSettings(
            stability=0.5,
            similarity_boost=0.75,
            style=0.3,
            use_speaker_boost=True
        ),
        model_id="eleven_turbo_v2",
        output_format="mp3_44100_128"
    )
    audio_bytes = b""
    for chunk in audio:
        if isinstance(chunk, bytes):
            audio_bytes += chunk
    logger.debug("TTS (elevenlabs): %d bytes", len(audio_bytes))
    return audio_bytes

# ── OpenAI TTS ─────────────────────────────────────────────────

def _openai_tts(text: str) -> bytes:
    from openai import OpenAI
    voice = os.getenv("OPENAI_VOICE", VOICES["openai"])
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=TTS_TIMEOUT_SECONDS)
    response = client.audio.speech.create(
        model="tts-1",
        voice=voice,
        input=text
    )
    audio_bytes = response.content
    logger.debug("TTS (openai): %d bytes", len(audio_bytes))
    return audio_bytes
