import asyncio
import base64
import functools
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

import app.security as security
from app.agent.graph import agent
from app.config import BIZ_CONFIG
from app.integrations.booking_store import get_all_bookings
from app.knowledge.retriever import retrieve
from app.llm import is_rate_limited
from app.logging_setup import setup_logging
from app.metrics import metrics
from app.security import (
    ALLOWED_ORIGINS,
    DAILY_TURN_LIMIT,
    MAX_AUDIO_BYTES,
    MAX_MESSAGE_CHARS,
    MAX_SESSION_ID_CHARS,
    client_ip,
    daily_limiter,
    require_admin,
    turn_limiter,
    websocket_origin_allowed,
)
from app.voice import tts
from app.voice.echo import NO_ECHO, EchoFilter
from app.voice.stt import LiveTranscriber, transcribe_audio_bytes
from app.voice.tts import speak_in_chunks

setup_logging()
logger = logging.getLogger(__name__)


def warm_up_knowledge_base() -> None:
    """Load the embedding model now: on first use it took ~2 s, paid by the first caller after a start."""
    try:
        retrieve("warm up")
    except Exception:  # not fatal: the model then loads on first use instead
        logger.warning("Knowledge base warm-up failed", exc_info=True)

async def warm_up_tts() -> None:
    """The first Edge TTS request in a process took ~2.3 s (vs ~0.9 s after); pay it at startup.

    Only for Edge TTS, which is free -- warming ElevenLabs or OpenAI would spend credits per restart.
    """
    if tts.TTS_PROVIDER.lower() != "edge":
        return
    try:
        await tts.text_to_speech_bytes("Hello.")
    except Exception:  # not fatal: the first caller just waits a little longer
        logger.warning("Text-to-speech warm-up failed", exc_info=True)

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Voice Agent API starting -- %s", BIZ_CONFIG["business_name"])
    await asyncio.gather(asyncio.to_thread(warm_up_knowledge_base), warm_up_tts())
    yield
    logger.info("Voice Agent API shutting down")

app = FastAPI(
    title="Voice Agent API",
    description="AI Voice Agent for Business Customer Support",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,  # empty by default: the bundled frontend is same-origin
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

app.mount("/static", StaticFiles(directory="frontend"), name="static")

# ── Helper ─────────────────────────────────────────────────────

# One turn at a time per conversation: two tabs on the same session would otherwise run turns
# concurrently and overwrite each other's checkpoint. Different sessions still run in parallel.
_session_locks: dict[str, threading.Lock] = {}
_session_locks_guard = threading.Lock()

def _session_lock(session_id: str) -> threading.Lock:
    with _session_locks_guard:
        if len(_session_locks) > 10_000:  # forget idle sessions
            for sid in [sid for sid, lock in _session_locks.items() if not lock.locked()]:
                del _session_locks[sid]
        return _session_locks.setdefault(session_id, threading.Lock())

def run_turn(session_id: str, text: str) -> dict:
    """Run one conversation turn through the agent (blocking -- call via asyncio.to_thread).

    Only per-turn fields are passed in. Persistent fields (booking_data, booking_id)
    are left out so the checkpointer keeps them between turns.
    """
    with _session_lock(session_id):
        return _invoke_agent(session_id, text)

def _invoke_agent(session_id: str, text: str) -> dict:
    return agent.invoke(
        {
            "messages": [HumanMessage(content=text)],
            "intent": "",
            "context": "",
            "session_id": session_id,
            "new_booking_id": None,
            "booking_issue": None,
            "booking_card": None
        },
        config={"configurable": {"thread_id": session_id}}
    )

RATE_LIMITED = "You're sending messages too quickly. Please wait a moment and try again."
DAILY_LIMIT_REACHED = "This demo has reached its limit for today. Please try again tomorrow."

def turn_refusal(client: str) -> str | None:
    """Why this client can't have another agent turn right now, or None if it can."""
    if not turn_limiter.allow(client):
        return RATE_LIMITED
    if DAILY_TURN_LIMIT and not daily_limiter.allow("all clients"):
        return DAILY_LIMIT_REACHED
    return None
AGENT_UNAVAILABLE = "Sorry, the assistant is temporarily unavailable. Please try again in a moment."
AGENT_BUSY = "We're getting a lot of requests right now. Please try again in a minute."

def turn_failed_message(error: BaseException) -> str:
    return AGENT_BUSY if is_rate_limited(error) else AGENT_UNAVAILABLE

def finish_turn(kind: str, started: float, timings: dict, session_id: str) -> None:
    """Record the whole turn and log one line with every stage's time."""
    total = time.perf_counter() - started
    metrics.record(f"turn.{kind}", total)
    stages = " ".join(f"{stage}={ms}ms" for stage, ms in timings.items())
    logger.info("Turn timings (%s) [%s]: %s total=%dms", kind, session_id[:8], stages, round(total * 1000))

async def accept_if_allowed(websocket: WebSocket, session_id: str) -> bool:
    """Reject cross-site browser connections and malformed session ids before accepting."""
    if not websocket_origin_allowed(websocket) or len(session_id) > MAX_SESSION_ID_CHARS:
        await websocket.close(code=1008)  # policy violation
        return False
    await websocket.accept()
    return True

async def send_error(websocket: WebSocket, message: str):
    await websocket.send_text(json.dumps({"type": "error", "message": message}))

# ── REST Endpoints ─────────────────────────────────────────────

@app.get("/", include_in_schema=False)
def root():
    # people (and Hugging Face Spaces) open the bare address: send them to the chat page
    return RedirectResponse("/static/index.html")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/business")
def business():
    """Public details for the frontend, so it isn't hardcoded to one business."""
    return {"name": BIZ_CONFIG["business_name"]}

# fields /bookings returns, read by column name (raw_data stays internal)
BOOKING_FIELDS = ("id", "session_id", "business", "name", "phone", "email", "date", "time",
                  "service", "status", "created_at")

@app.get("/metrics", dependencies=[Depends(require_admin)])
def latency_metrics():
    """p50 / p95 / max per stage over the most recent turns (this server process only)."""
    return {"window": "last 500 samples per stage", "stages": metrics.summary()}

@app.get("/bookings", dependencies=[Depends(require_admin)])
def list_bookings():
    bookings = [{field: row[field] for field in BOOKING_FIELDS} for row in get_all_bookings()]
    return {"total": len(bookings), "bookings": bookings}

@app.get("/debug/client-ip", dependencies=[Depends(require_admin)])
def debug_client_ip(request: Request):
    """What the rate limiter sees: to set TRUSTED_PROXY_HOPS on a new host, call this through it."""
    return {
        "connection": request.client.host if request.client else None,
        "x_forwarded_for": request.headers.getlist("x-forwarded-for"),
        "trusted_proxy_hops": security.TRUSTED_PROXY_HOPS,
        "client_ip": client_ip(request),
    }

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()), max_length=MAX_SESSION_ID_CHARS)

@app.post("/chat")
def chat(payload: ChatRequest, request: Request):
    if refusal := turn_refusal(client_ip(request)):
        raise HTTPException(status_code=429, detail=refusal)

    message, session_id = payload.message, payload.session_id
    started, timings = time.perf_counter(), {}
    try:
        with metrics.timer("agent", timings):
            result = run_turn(session_id, message)
    except Exception as error:
        logger.exception("Agent turn failed (session %s)", session_id[:8])
        raise HTTPException(status_code=503, detail=turn_failed_message(error)) from None

    reply = result["messages"][-1].content
    booking_id = result.get("new_booking_id")
    finish_turn("rest", started, timings, session_id)

    return {
        "session_id": session_id,
        "message": message,
        "reply": reply,
        "intent": result.get("intent", ""),
        "booking_saved": booking_id is not None
    }

# ── Text WebSocket ─────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    if not await accept_if_allowed(websocket, session_id):
        return
    logger.info("Text WebSocket connected: %s", session_id[:8])

    try:
        while True:
            data = await websocket.receive_text()
            try:
                message = str(json.loads(data).get("message", "")).strip()
            except (ValueError, AttributeError):
                await send_error(websocket, 'Expected JSON like {"message": "..."}')
                continue

            if not message:
                continue
            if len(message) > MAX_MESSAGE_CHARS:
                await send_error(websocket, f"Message too long (max {MAX_MESSAGE_CHARS} characters).")
                continue
            if refusal := turn_refusal(client_ip(websocket)):
                await send_error(websocket, refusal)
                continue

            logger.debug("Text message [%s]: %s", session_id[:8], message)
            started, timings = time.perf_counter(), {}

            await websocket.send_text(json.dumps({
                "type": "typing",
                "session_id": session_id
            }))

            try:
                with metrics.timer("agent", timings):
                    result = await asyncio.to_thread(run_turn, session_id, message)
            except Exception as error:
                logger.exception("Agent turn failed (session %s)", session_id[:8])
                await send_error(websocket, turn_failed_message(error))
                continue

            reply = result["messages"][-1].content
            intent = result.get("intent", "")

            # set only on the turn the booking was saved
            booking_id = result.get("new_booking_id")

            await websocket.send_text(json.dumps({
                "type": "message",
                "session_id": session_id,
                "message": message,
                "reply": reply,
                "intent": intent,
                "booking_confirmed": booking_id is not None,
                "booking_id": booking_id,
                "booking": result.get("booking_card"),   # shown as a card
            }))
            finish_turn("text", started, timings, session_id)

    except WebSocketDisconnect:
        logger.info("Text WebSocket disconnected: %s", session_id[:8])
    except Exception:  # anything unexpected outside a turn, e.g. a binary frame
        logger.exception("Text WebSocket error (session %s)", session_id[:8])
        await websocket.close(code=1011)

# ── Voice WebSocket ────────────────────────────────────────────

async def voice_turn(websocket: WebSocket, session_id: str, transcribe, on_reply=None) -> None:
    """One spoken turn: transcribe -> agent -> spoken reply, streamed sentence by sentence.

    `transcribe` is an async function returning the transcript (live or after the recording).
    Timing starts when the caller has finished speaking.
    """
    started, timings = time.perf_counter(), {}

    # step 1 -- transcribe
    await websocket.send_text(json.dumps({"type": "status", "message": "Transcribing..."}))
    try:
        with metrics.timer("stt", timings):
            transcript = await transcribe()
    except Exception:
        logger.exception("Transcription failed (session %s)", session_id[:8])
        await send_error(websocket, "Sorry, I couldn't process that audio. Please try again.")
        return

    if not transcript.strip():
        await send_error(websocket, "Could not transcribe audio. Please try again.")
        return

    await websocket.send_text(json.dumps({"type": "transcript", "text": transcript}))

    # step 2 -- run agent
    await websocket.send_text(json.dumps({"type": "status", "message": "Thinking..."}))
    try:
        with metrics.timer("agent", timings):
            result = await asyncio.to_thread(run_turn, session_id, transcript)
    except Exception as error:
        logger.exception("Agent turn failed (session %s)", session_id[:8])
        await send_error(websocket, turn_failed_message(error))
        return

    reply = result["messages"][-1].content
    if on_reply is not None:
        on_reply(reply)   # what the agent is about to say: the echo to ignore while it speaks
    booking_id = result.get("new_booking_id")  # set only on the turn the booking was saved
    await websocket.send_text(json.dumps({
        "type": "reply",
        "text": reply,
        "intent": result.get("intent", ""),
        "booking_confirmed": booking_id is not None,
        "booking_id": booking_id,
        "booking": result.get("booking_card"),   # shown as a card
    }))

    # step 3 -- text to speech, streamed as it is synthesised: playback starts on the first piece
    # of the first sentence while the rest is still being made
    await websocket.send_text(json.dumps({"type": "status", "message": "Generating voice..."}))
    try:
        with metrics.timer("tts", timings):
            async for piece in speak_in_chunks(reply):
                await websocket.send_text(json.dumps({
                    "type": "audio",
                    "data": base64.b64encode(piece.data).decode("utf-8"),
                    "format": "mp3",
                    "index": piece.index,
                    "sentence_end": piece.sentence_end,
                    "last": piece.last,
                }))
                if piece.index == 0:  # what the caller feels: end of their speech -> first sound back
                    first_audio = time.perf_counter() - started
                    metrics.record("turn.voice.first_audio", first_audio)
                    timings["first_audio"] = round(first_audio * 1000)
    except Exception:
        logger.exception("Text-to-speech failed (session %s)", session_id[:8])
        await send_error(websocket, "Voice playback is unavailable right now -- the reply is shown above.")
        return

    finish_turn("voice", started, timings, session_id)

@app.websocket("/ws/voice/{session_id}")
async def voice_websocket_endpoint(websocket: WebSocket, session_id: str):
    """Three ways to send speech:

    - push-to-talk (streamed): {"type": "start"}, audio chunks while the caller speaks, then
      {"type": "stop", "duration_ms": ...}. Audio is transcribed live, so the transcript is
      nearly ready when they stop. Live captions arrive as "partial_transcript" events.
    - hands-free: {"type": "start", "hands_free": true} and audio chunks, no stop: the server
      detects the end of speech, sends "end_of_speech" and answers. If nobody speaks it sends
      "listen_timeout" instead.
    - one complete recording as a single binary message, transcribed after the fact.
    """
    if not await accept_if_allowed(websocket, session_id):
        return
    logger.info("Voice WebSocket connected: %s", session_id[:8])
    client = client_ip(websocket)
    live: LiveTranscriber | None = None
    end_of_turn: asyncio.Task | None = None   # hands-free: resolves when the caller stops speaking
    receiving: asyncio.Task | None = None
    # after hands-free ends a turn, chunks already in flight from the browser must not be taken
    # for a complete recording: drop audio until the next "start"
    drop_audio_until_start = False

    async def send_caption(text: str) -> None:
        await websocket.send_text(json.dumps({"type": "partial_transcript", "text": text}))

    # Each turn runs in the background, so the caller's audio keeps being read while the agent
    # answers and speaks -- that is what lets them interrupt. A new turn waits for the previous
    # one (keeping events in order) unless the previous one was interrupted and cancelled.
    turn: asyncio.Task | None = None
    last_reply = ""

    def remember_reply(reply: str) -> None:
        nonlocal last_reply
        last_reply = reply

    def start_turn(transcribe) -> None:
        nonlocal turn
        previous = turn

        async def run() -> None:
            if previous is not None and not previous.done():
                await asyncio.wait({previous})   # doesn't raise if it was cancelled
            await voice_turn(websocket, session_id, transcribe, on_reply=remember_reply)

        turn = asyncio.create_task(run())
        turn.add_done_callback(log_turn_failure)

    def log_turn_failure(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("Voice turn failed (session %s)", session_id[:8], exc_info=task.exception())

    def cancel_turn() -> None:
        if turn is not None and not turn.done():
            turn.cancel()   # stops sending the rest of the reply; pending speech synthesis is cancelled

    async def interrupt() -> None:
        """The caller spoke over the agent: stop it and listen."""
        cancel_turn()
        await websocket.send_text(json.dumps({"type": "barge_in"}))

    async def answer(recording: LiveTranscriber, duration_ms: float) -> None:
        if refusal := turn_refusal(client):
            await recording.close()
            await send_error(websocket, refusal)
            return
        start_turn(functools.partial(recording.finish, duration_ms))

    def stop_listening_for_end() -> None:
        nonlocal end_of_turn
        if end_of_turn is not None:
            end_of_turn.cancel()
            end_of_turn = None

    try:
        while True:
            # wait for the next message -- or, hands-free, for the caller to stop speaking
            if receiving is None:
                receiving = asyncio.create_task(websocket.receive())
            waiting = {receiving} | ({end_of_turn} if end_of_turn else set())
            done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)

            if end_of_turn is not None and end_of_turn in done:
                outcome = end_of_turn.result()
                end_of_turn = None
                recording, live = live, None
                drop_audio_until_start = True
                if outcome == "speech":
                    await websocket.send_text(json.dumps({"type": "end_of_speech"}))
                    await answer(recording, 0)   # streamed live, so no burst check needed
                else:
                    await recording.close()
                    await websocket.send_text(json.dumps({
                        "type": "listen_timeout",
                        "message": "I didn't hear anything. Press the mic when you're ready to talk.",
                    }))
                continue

            message = receiving.result()
            receiving = None
            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))
            text, data = message.get("text"), message.get("bytes")

            if text is not None:  # control messages for a streamed recording
                try:
                    control = json.loads(text)
                except ValueError:
                    control = None
                kind = control.get("type") if isinstance(control, dict) else None
                if kind == "start":
                    drop_audio_until_start = False
                    stop_listening_for_end()
                    if live is not None:
                        await live.close()
                    # opened while the agent is speaking: ignore its echo, notice interruptions
                    speaking = bool(control.get("while_agent_speaks")) and bool(last_reply)
                    live = LiveTranscriber(on_partial=send_caption,
                                           echo=EchoFilter(last_reply) if speaking else NO_ECHO,
                                           on_interrupt=interrupt if speaking else None)
                    await live.start()
                    if control.get("hands_free"):
                        end_of_turn = asyncio.create_task(live.end_of_turn())
                elif kind == "stop":
                    if live is None:
                        continue  # e.g. hands-free already ended this turn: nothing to stop
                    stop_listening_for_end()
                    recording, live = live, None
                    await answer(recording, float(control.get("duration_ms") or 0))
                elif kind == "playback_ended":   # the agent finished speaking on the caller's side
                    if live is not None:
                        live.playback_ended()
                elif kind == "interrupt":        # the caller pressed the mic while the agent spoke
                    cancel_turn()
                    if live is not None:
                        live.playback_ended()
                else:
                    await send_error(websocket, 'Expected {"type": "start"} or {"type": "stop"}.')
                continue

            if data is None or (live is None and drop_audio_until_start):
                continue
            if live is not None:  # a chunk of the recording being streamed
                if live.size + len(data) > MAX_AUDIO_BYTES:
                    stop_listening_for_end()
                    await live.close()
                    live = None
                    await send_error(websocket, "Recording too long. Please keep it under a few minutes.")
                    continue
                await live.send(data)
                continue

            # a complete recording in one message: transcribe it after the fact
            logger.debug("Voice [%s]: received %d bytes of audio", session_id[:8], len(data))
            if len(data) > MAX_AUDIO_BYTES:
                await send_error(websocket, "Recording too long. Please keep it under a few minutes.")
                continue
            if refusal := turn_refusal(client):
                await send_error(websocket, refusal)
                continue
            start_turn(functools.partial(asyncio.to_thread, transcribe_audio_bytes, data, "audio/webm"))

    except WebSocketDisconnect:
        logger.info("Voice WebSocket disconnected: %s", session_id[:8])
    except Exception:  # anything unexpected outside a turn
        logger.exception("Voice WebSocket error (session %s)", session_id[:8])
        await websocket.close(code=1011)
    finally:
        stop_listening_for_end()
        cancel_turn()   # nobody is left to hear it
        if receiving is not None:
            receiving.cancel()
        if live is not None:  # hung up mid-recording
            await live.close()
