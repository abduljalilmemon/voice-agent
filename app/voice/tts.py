import asyncio
import logging
import os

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

async def speak_in_chunks(text: str):
    """Yield (index, mp3 bytes, is_last) per sentence, in order, as soon as each is synthesised.

    The caller hears the first sentence while later ones are still being made, instead of
    waiting for the whole reply. If the consumer stops early, pending syntheses are cancelled.
    """
    parts = split_sentences(text)
    if not parts:
        return
    lookahead = asyncio.Semaphore(TTS_LOOKAHEAD)

    async def synthesise(part: str) -> bytes:
        async with lookahead:
            return await text_to_speech_bytes(part)

    tasks = [asyncio.create_task(synthesise(part)) for part in parts]
    try:
        for index, task in enumerate(tasks):
            yield index, await task, index == len(tasks) - 1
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

async def _edge_tts(text: str) -> bytes:
    import edge_tts
    voice = os.getenv("EDGE_VOICE", VOICES["edge"])
    communicate = edge_tts.Communicate(text, voice, receive_timeout=TTS_TIMEOUT_SECONDS)
    chunks = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    audio_bytes = b"".join(chunks)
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
