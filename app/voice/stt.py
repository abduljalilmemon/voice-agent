import asyncio
import logging
import math
import os
import time

import httpx
from deepgram import AsyncDeepgramClient, DeepgramClient
from dotenv import load_dotenv

from app.voice.echo import NO_ECHO, EchoFilter

logger = logging.getLogger(__name__)

load_dotenv()

def get_deepgram_client():
    return DeepgramClient(api_key=os.getenv("DEEPGRAM_API_KEY"))

STT_ATTEMPTS = 2  # one retry: dropped connections to Deepgram are usually transient
STT_TIMEOUT_SECONDS = 15  # transcription normally takes 1.5-2.5 s

def transcribe_audio_bytes(audio_bytes: bytes, mimetype: str = "audio/webm") -> str:
    """Transcribe raw audio bytes and return transcript."""
    client = get_deepgram_client()

    for attempt in range(1, STT_ATTEMPTS + 1):
        try:
            response = client.listen.v1.media.transcribe_file(
                request=audio_bytes,
                model="nova-2",
                language="en-US",
                smart_format=True,
                punctuate=True,
                request_options={"timeout_in_seconds": STT_TIMEOUT_SECONDS},
            )
            break
        except httpx.TransportError as e:  # network-level failure, not an API error
            if attempt == STT_ATTEMPTS:
                raise
            logger.warning("Deepgram connection failed (%s), retrying", e)

    transcript = response.results.channels[0].alternatives[0].transcript
    logger.debug("Transcript: %s", transcript)
    return transcript

def transcribe_audio_file(file_path: str) -> str:
    with open(file_path, "rb") as f:
        audio_bytes = f.read()
    return transcribe_audio_bytes(audio_bytes)

# ── Live (streaming) transcription ─────────────────────────────

FINALIZE_TIMEOUT_SECONDS = 5
# Deepgram transcribes live audio at real-time pace: audio that arrives in a burst (e.g. queued
# while the server was still speaking the previous reply) comes back empty or cut short. So the
# live result is only trusted when audio streamed in for most of the recording's length.
MIN_STREAMED_FRACTION = 0.7

# Hands-free end of speech. endpointing: silence (ms) before Deepgram marks speech_final -- its
# default of 10 ms would end the turn at every comma. utterance_end_ms: a gap between words that
# ends the utterance regardless of background noise (the backup signal).
END_OF_SPEECH_SILENCE_MS = 800
UTTERANCE_END_MS = 1000
LISTEN_TIMEOUT_SECONDS = 8      # hands-free: stop listening if nobody speaks
MAX_UTTERANCE_SECONDS = 30      # hands-free: end the turn even if speech never pauses
MAX_PLAYBACK_SECONDS = 120      # listening during the agent's reply: start the silence timer anyway
# Deepgram's results lag the audio by up to a second, so echo of the agent's last words arrives
# after it stopped. Results are filtered by WHERE they are in the audio: anything starting before
# the agent stopped (plus this margin for timing between browser and server) can be echo.
ECHO_TAIL_SECONDS = 0.6
# Deepgram closes a live stream (error 1011) after ~10 s without audio. The browser sends a chunk
# every 250 ms, but chunks can stall (a background tab, a slow network): a KeepAlive message keeps
# the stream open when no audio has been sent for this long.
KEEPALIVE_SECONDS = 3

def connect_live():
    """A Deepgram live connection (an async context manager yielding the socket)."""
    client = AsyncDeepgramClient(api_key=os.getenv("DEEPGRAM_API_KEY"))
    return client.listen.v1.connect(model="nova-2", language="en-US", smart_format="true",
                                    punctuate="true", interim_results="true",
                                    endpointing=str(END_OF_SPEECH_SILENCE_MS),
                                    utterance_end_ms=str(UTTERANCE_END_MS))

class LiveTranscriber:
    """Streams the caller's audio to Deepgram while they speak, so the transcript is nearly
    ready when they stop (~0.2 s instead of ~1.5-2 s to transcribe the whole recording after).

    A copy of the audio is kept: if the live connection fails, comes back empty, or the audio
    arrived in a burst, the recording is transcribed the old way instead.
    """

    def __init__(self, on_partial=None, echo: EchoFilter = NO_ECHO, on_interrupt=None):
        """echo: the agent's reply while it is being spoken (the mic is open so the caller can
        interrupt); on_interrupt: async callback when the caller speaks over it."""
        self._on_partial = on_partial          # async callback(text) for live captions
        self._echo = echo
        self._on_interrupt = on_interrupt
        self._agent_speaking = echo is not NO_ECHO
        self._echo_until = math.inf if self._agent_speaking else 0.0   # seconds into the audio
        self._heard_echo = False               # something was dropped as the agent's own voice
        self._callers_partial = ""             # the caller's words in the segment not yet final
        self._playback_done = asyncio.Event()
        if not self._agent_speaking:
            self._playback_done.set()
        self._audio = bytearray()
        self._finals: list[str] = []
        self._finished = asyncio.Event()        # set when Deepgram has sent everything and closed
        self._closing = False
        self._connection = self._socket = self._reader = self._connecting = self._keepalive = None
        self._last_sent = 0.0                  # when audio (or a KeepAlive) last went to Deepgram
        self._pending: list[bytes] = []        # chunks that arrive while the connection opens
        self._send_lock = asyncio.Lock()       # keeps chunks in order across connect + flush
        self._started_at: float | None = None
        self._speech_started = asyncio.Event()  # some words were heard
        self._speech_ended = asyncio.Event()    # Deepgram detected the end of the caller's speech

    @property
    def size(self) -> int:
        return len(self._audio)

    async def start(self) -> None:
        """Begin a recording. Connecting to Deepgram (~1 s) happens in the background, so the
        server keeps reading the caller's audio meanwhile; early chunks are sent once connected."""
        self._started_at = time.perf_counter()
        self._connecting = asyncio.create_task(self._connect())

    async def _connect(self) -> None:
        try:
            self._connection = connect_live()
            socket = await asyncio.wait_for(self._connection.__aenter__(), STT_TIMEOUT_SECONDS)
            async with self._send_lock:
                for chunk in self._pending:
                    await socket.send_media(chunk)
                self._pending.clear()
                self._socket = socket
                self._last_sent = time.perf_counter()
            self._reader = asyncio.create_task(self._read())
            self._keepalive = asyncio.create_task(self._keep_alive())
        except Exception as e:
            logger.warning("Live transcription unavailable, will transcribe after recording: %s", e)
            self._socket = None

    async def _keep_alive(self) -> None:
        while not self._closing and self._socket is not None:
            await asyncio.sleep(KEEPALIVE_SECONDS - (time.perf_counter() - self._last_sent))
            async with self._send_lock:
                if self._closing or self._socket is None:
                    return
                if time.perf_counter() - self._last_sent >= KEEPALIVE_SECONDS:
                    try:
                        await self._socket.send_keep_alive()
                    except Exception as e:
                        logger.debug("Deepgram KeepAlive failed: %s", e)
                        return   # the stream is gone; _read notices and the turn falls back
                    self._last_sent = time.perf_counter()

    async def _read(self) -> None:
        try:
            async for message in self._socket:
                kind = getattr(message, "type", None)
                if kind == "UtteranceEnd" and self._speech_started.is_set():
                    self._speech_ended.set()
                if kind != "Results":
                    continue
                logger.debug("Live result %.2f-%.2fs final=%s from_finalize=%s %r", message.start or 0,
                             (message.start or 0) + (message.duration or 0), message.is_final,
                             message.from_finalize, message.channel.alternatives[0].transcript)
                text = message.channel.alternatives[0].transcript
                if text and (message.start or 0.0) < self._echo_until:   # audio from while the agent spoke
                    # Echo is often misheard ("Sure. I'll" for "Sure, Ali"), so a stray new word is
                    # not enough: only speech that would interrupt the agent counts as the caller.
                    callers = self._echo.callers_part(text)
                    if not callers and not (message.is_final and self._callers_partial):
                        self._heard_echo = True
                        continue  # the agent's own voice through the mic: not the caller
                    if callers and self._agent_speaking:
                        await self._interrupted()
                    # the final version of a segment can read differently from the partial that
                    # was taken as the caller: never lose words that already interrupted the agent
                    text = callers or self._callers_partial
                    self._callers_partial = "" if message.is_final else text
                if text:
                    self._speech_started.set()
                if message.is_final and text:
                    self._finals.append(text)
                elif text and self._on_partial:
                    await self._on_partial(" ".join([*self._finals, text]))
                if getattr(message, "speech_final", False) and self._finals:
                    self._speech_ended.set()
        except Exception as e:
            logger.warning("Live transcription stream ended: %s", e)
        finally:
            if not self._closing and self._speech_started.is_set():
                # the stream died mid-turn (e.g. Deepgram's 1011 timeout): no end-of-speech signal
                # can come now, so end the turn instead of waiting MAX_UTTERANCE_SECONDS for one;
                # finish() then transcribes the recording
                self._speech_ended.set()
            self._finished.set()   # also when the stream dies: never leave finish() waiting

    async def _interrupted(self) -> None:
        self.playback_ended()
        if self._on_interrupt is not None:
            await self._on_interrupt()

    def playback_ended(self) -> None:
        """The agent has stopped speaking (finished, or interrupted): audio after this point (plus
        a small margin) is the caller's, however late Deepgram's results for it arrive."""
        if self._agent_speaking:
            heard_so_far = time.perf_counter() - self._started_at if self._started_at else 0.0
            self._echo_until = heard_so_far + ECHO_TAIL_SECONDS
        self._agent_speaking = False
        self._playback_done.set()

    async def end_of_turn(self) -> str:
        """Hands-free: wait until the caller has finished speaking.

        Returns "speech" when they spoke and paused (or hit the length cap), "silence" if nobody
        said anything within LISTEN_TIMEOUT_SECONDS of the agent finishing its reply.
        """
        if not self._playback_done.is_set():   # listening while the agent speaks
            speech = asyncio.ensure_future(self._speech_started.wait())
            done = asyncio.ensure_future(self._playback_done.wait())
            await asyncio.wait({speech, done}, timeout=MAX_PLAYBACK_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            speech.cancel()
            done.cancel()
        try:
            await asyncio.wait_for(self._speech_started.wait(), LISTEN_TIMEOUT_SECONDS)
        except TimeoutError:
            return "silence"
        try:
            await asyncio.wait_for(self._speech_ended.wait(), MAX_UTTERANCE_SECONDS)
        except TimeoutError:
            pass  # never paused: end the turn anyway
        return "speech"

    async def send(self, chunk: bytes) -> None:
        self._audio.extend(chunk)
        async with self._send_lock:
            if self._socket is None:
                self._pending.append(chunk)   # still connecting (or failed: kept in _audio anyway)
                return
            try:
                await self._socket.send_media(chunk)
                self._last_sent = time.perf_counter()
            except Exception as e:
                logger.warning("Live transcription send failed, will transcribe after recording: %s", e)
                self._socket = None

    async def finish(self, duration_ms: float) -> str:
        """The transcript, once the caller has stopped. Always closes the live connection."""
        # time since the recording started reaching the server; a burst (start arriving late,
        # e.g. queued behind the previous reply) makes this much shorter than the recording
        streamed = time.perf_counter() - self._started_at if self._started_at else 0.0
        try:
            if self._connecting is not None:
                await asyncio.wait_for(asyncio.shield(self._connecting), STT_TIMEOUT_SECONDS)
            if self._socket is not None and streamed >= MIN_STREAMED_FRACTION * duration_ms / 1000:
                # CloseStream makes Deepgram process ALL audio sent, then close. (Finalize returns
                # only what has been processed so far, which can drop the last words.)
                self._closing = True
                await self._socket.send_close_stream()
                await asyncio.wait_for(self._finished.wait(), FINALIZE_TIMEOUT_SECONDS)
                if transcript := " ".join(self._finals).strip():
                    return transcript
                if self._heard_echo:
                    return ""   # all of it was the agent's voice: transcribing it again would keep the echo
            if self._socket is not None:
                logger.info("Live transcript unusable (streamed %.1fs of a %.1fs recording); transcribing it",
                            streamed, duration_ms / 1000)
        except Exception as e:
            logger.warning("Live transcription failed, transcribing the recording: %s", e)
        finally:
            await self.close()
        return await asyncio.to_thread(transcribe_audio_bytes, bytes(self._audio)) if self._audio else ""

    async def close(self) -> None:
        if self._connecting is not None and not self._connecting.done():
            self._connecting.cancel()
        if self._reader is not None:
            self._reader.cancel()
        if self._keepalive is not None:
            self._keepalive.cancel()
        if self._socket is not None and not self._closing:
            self._closing = True
            try:
                await self._socket.send_close_stream()
            except Exception:
                pass
        if self._connection is not None:
            try:
                await self._connection.__aexit__(None, None, None)
            except Exception:
                pass
        self._socket = self._connection = self._reader = self._keepalive = None
