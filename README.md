# AI Voice Agent for Appointment Booking

[![CI](https://github.com/abduljalilmemon/voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/abduljalilmemon/voice-agent/actions/workflows/ci.yml)

A voice and text assistant for service businesses. Callers ask questions and book appointments in
natural conversation; the agent answers from the business's own knowledge base, collects booking
details over several turns, saves the booking, and emails the owner. Callers can also move or
cancel a booking later, by voice or text.

Built with **LangGraph**, **FastAPI** (WebSockets), **ChromaDB**, **Deepgram** speech-to-text and
pluggable LLM / text-to-speech providers. The included demo business is a dental clinic.

![Demo: two questions by text, then booking an appointment by voice](docs/demo.gif)

*A real run of the app at 1.5× speed: two questions by text, then a booking made by voice. The panel
on the right is driven by the server's actual events and timings; captions stand in for the audio.
The GIF is generated from code: see [`demo/`](demo/).*

Example flow (the LLM's wording varies from run to run):

```
Caller:  I'd like to book a cleaning
Agent:   Sure! Could I get your full name, please?
Caller:  Sara Khan
Agent:   Thanks, Sara. What date and time would suit you?
Caller:  This Friday at 10am
Agent:   Got it. Could I have a phone number to reach you?
Caller:  0300 1234567
Agent:   You're booked for a cleaning this Friday at 10 AM, Sara. The clinic will call you to confirm.
         → booking saved to the database, owner notified by email
```

## Highlights

- **LangGraph agent with two LLM calls per turn**: one structured call reads the intent *and* any
  booking details while the knowledge base is searched alongside it, then the booking is saved and
  the reply written. Conversation memory persists per session in SQLite.
- **Grounded, honest replies**: booking details are understood and saved *before* the reply, so the
  agent knows exactly what has been collected and never says "you're booked" before it is saved.
- **Measured with evals**, not just eyeballed: an intent-classification eval and a multi-turn
  conversation eval that run against the real LLM ([results](#results)).
- **Streaming voice**: speech is transcribed while the caller talks and the reply's audio plays as
  it is synthesised, halving the wait from the end of speech to the reply ([details](#streaming-voice)).
  Optional hands-free mode detects when the caller has finished speaking, and the caller can
  interrupt the agent just by talking over it ([details](#hands-free-conversation)).
- **Animated, dependency-free UI**: a single HTML file. A glowing orb with orbiting light shows
  whether the agent is listening, thinking or speaking, and the waveform beside the mic follows the
  caller's real microphone level. Dark and bright modes (remembered, following the system until
  chosen), suggested questions to start, Space to talk, and a layout that works on a phone.
- **Concurrent by design**: blocking LLM / speech calls run off the event loop, so one caller never
  stalls another.
- **Hardened API**: admin auth, WebSocket origin checks, per-IP rate limiting that works behind a
  proxy and can't be dodged with a forged header, an optional daily cap for a public demo, input
  size limits, HTML-escaped notification emails.
- **Fails gracefully**: speech-to-text, LLM and TTS failures reach the caller as a message and the
  connection stays open; the text reply is still delivered when voice fails. When Groq rate-limits
  the main model, the turn moves to a second model in ~1 s instead of waiting, and the browser
  reconnects on its own if the connection drops.
- **Bookings checked in code**: spoken dates are resolved to real dates, then checked against
  opening hours and existing bookings (no double-booking, even for simultaneous callers).
- **Change or cancel a booking**: "move it to 3pm" or "cancel booking 12". A booking from another
  conversation needs its number *and* the phone number it was made with, so a guessed number isn't
  enough; after three failed lookups the caller is sent to the clinic's phone line. Before
  cancelling, the agent reads the booking back and waits for a yes, so a misheard "cancel" can't
  cancel anything. Saved, moved and cancelled bookings appear as a confirmation card in the chat.
- **Swappable providers** via `.env`: Groq / Anthropic Claude / OpenAI / Gemini for the LLM;
  Edge TTS (free) / ElevenLabs / OpenAI for speech.
- **Reproducible demo**: the GIF above is recorded from the real app and rendered by a script
  (Puppeteer, Whisper, HyperFrames, Remotion).
- **Tested and deployable**: 286 offline unit tests (fake LLMs, a frozen clock, no API keys) and a
  Docker build in GitHub Actions CI, which then deploys to Hugging Face Spaces
  ([setup](#live-demo-on-hugging-face-spaces)).

## Architecture

```mermaid
flowchart LR
    B[Browser<br/>text or push-to-talk] -- WebSocket --> API[FastAPI]
    API -- audio --> STT[Deepgram STT]
    STT -- transcript --> G
    API -- text --> G
    subgraph G[LangGraph agent]
        direction LR
        U[Understand<br/>intent + booking details] --> S[Booking<br/>saver]
        R[Knowledge<br/>retriever] --> S
        S -- saves when complete --> X[Booking<br/>manager]
        X -- moves / cancels --> P[Reply<br/>generator]
    end
    R <--> C[(ChromaDB)]
    S --> DB[(SQLite bookings)]
    X --> DB
    S --> M[Gmail notification]
    X --> M
    G <--> MEM[(SQLite conversation memory)]
    P -- reply --> TTS[Edge / ElevenLabs / OpenAI TTS]
    TTS -- mp3 --> B
```

| Node | What it does |
|---|---|
| Understand | One structured-output LLM call (validated against a Pydantic schema) that labels the latest message (`GREETING`, `FAQ`, `BOOK`, `COLLECT`, `RESCHEDULE`, `CANCEL`, `COMPLAINT`, `ESCALATE`, `CONVERSATION`, `OUT_OF_SCOPE`) and pulls out any booking details in it. It sees the last few messages and what's been collected so far, so short answers like "yes" or "Sara Khan" are read in context. New details are merged into the booking in code (a correction overrides the old value), and completeness (name, date, time, phone) is decided in code, not by the LLM. |
| Knowledge retriever | Runs at the same time as Understand, so its time is hidden behind the LLM call; the reply only uses the result for questions, bookings and complaints. Embeds the question (all-MiniLM-L6-v2 via ONNX Runtime) and keeps only chunks within a calibrated distance cut-off, so off-topic questions get no misleading context. |
| Booking rules | Plain code, not the LLM: spoken dates ("this Friday", "the 14th") are resolved with `dateparser`, then checked against opening hours, appointment length and existing bookings; phone and email are validated. A rejected detail is dropped and the reply is told why ("we're closed on Sundays"). |
| Booking saver | Saves the booking once per conversation, re-checking the slot in the same database transaction so two callers can't take it at once, and emails the owner. |
| Booking manager | Moves or cancels an existing booking. The booking made in this conversation is the caller's own; any other needs its number and matching phone number (a failed lookup doesn't say which was wrong; three failures end the attempt). A cancellation waits for a yes to "Shall I cancel it?". A move keeps the day or time that wasn't changed, is checked against the same rules, and can't land on another booking. The owner is emailed either way. |
| Reply generator | One prompt with the business profile, today's date, voice rules and the real booking state. Markdown is stripped before speech. Off-topic and escalation replies are fixed text, with no LLM call. |

## Results

All numbers were measured in this repository; the scripts are in [`evals/`](evals/).

| What | Before | After |
|---|---|---|
| Intent classification accuracy (18 cases × 3 runs, [`intent_eval.py`](evals/intent_eval.py)) | 81% | **100%** |
| Multi-turn conversation checks ([`conversation_eval.py`](evals/conversation_eval.py)) | 77% (24/31) | **100% (24/24)** |
| Replies safe for text-to-speech (no markdown) | 97% | **100%** |
| 4 simultaneous chats, time vs. a single chat | 4.0–6.5× | **1.6×** |
| `/health` response time while those chats run | 0.6–1.2 s | **0.02 s** |
| Knowledge-base lookup per FAQ question | ~1.2 s | **~0.1 s** |
| LLM calls per turn (intent + booking merged into one structured call) | 2.23 | **1.85** |
| Agent time per turn, median (conversation eval) | 1.02 s | **0.79 s** |
| Tokens per turn | 1,419 | **1,360** |

The conversation eval runs scripted chats through the full agent and checks each reply. It checks
that the agent remembers the caller's name, knows which business it is, never claims a booking before
it is saved, gives a real way to reach a human, quotes prices from the knowledge base, doesn't invent a price
the knowledge base lacks, and refuses off-topic questions. In the baseline, a recurring Groq error (`tool_use_failed`) crashed some
conversations early, so fewer checks ran.

Merging intent classification and booking extraction cut calls and latency more than tokens: the
merged prompt and its JSON schema are sent on every turn, while the old extractor only ran on
booking turns. Low reasoning effort on the merged call (it only labels one message) is what brought
tokens and latency down, with no change in either eval. The booking rules added later (today's date
and the validation results in the prompts) raised it to **1,442 tokens per turn** in the latest run
(still 1.85 calls and a median 0.77 s, with both evals at 100%).

### Latency per stage

Every turn is timed per stage and summarised at [`GET /metrics`](#api). From a real session on a
freshly started server (5 text and 4 voice turns, Groq free tier, home connection, so a small sample):

| Stage | p50 | p95 |
|---|---|---|
| **Voice turn, end to end** | **5.2 s** | 7.0 s |
| ↳ speech-to-text (Deepgram) | 2.2 s | 2.4 s |
| ↳ agent | 1.2 s | 1.5 s |
| &nbsp;&nbsp;&nbsp;↳ understand (LLM) | 0.5 s | 1.0 s |
| &nbsp;&nbsp;&nbsp;↳ knowledge lookup | 0.12 s | 0.23 s |
| &nbsp;&nbsp;&nbsp;↳ reply (LLM) | 0.5 s | 0.7 s |
| ↳ text-to-speech (Edge TTS) | 1.7 s | 3.1 s |
| **Text turn, end to end** | **1.2 s** | 1.4 s |

The metrics found a cold start: the first turn after a restart spent 2.1 s loading the embedding
model, so the server now loads it during startup (agent p95 3.7 s → 1.5 s). Speech-to-text and
synthesis took most of a voice turn, which led to streaming both:

### Streaming voice

Speech is transcribed **while the caller is speaking** (Deepgram's live API, with live captions on
screen), and the reply is **spoken sentence by sentence** as each one is synthesised:

| Voice turn, median | Before | Streaming |
|---|---|---|
| Speech-to-text, after the caller stops | 2.2 s | **0.35 s** |
| End of the caller's speech → first reply audio | 5.2 s | **2.5 s** |

*Before: the session above (4 voice turns). Streaming: 6 voice turns driven through the real
frontend in Chrome. Small samples on a home connection, and network speed varies between runs.*

Details that mattered, each found by testing against the real services:
- On stop, the server sends Deepgram `CloseStream` (process everything, then close). `Finalize`
  returns only what has been processed so far, which dropped the caller's last words.
- Deepgram transcribes live audio at real-time pace, so audio that reaches it in a burst (queued
  while the previous reply was still being spoken) came back empty. The server keeps a copy of the
  audio and, for bursts, failed connections or empty results, transcribes the recording instead.
- Deepgram closes a live stream (error 1011) after ~10 s without audio, e.g. when the browser's
  chunks stall in a background tab. The server sends a `KeepAlive` whenever no audio has gone out
  for 3 s.
- Edge TTS costs ~0.9 s per request regardless of length, so sentence streaming mainly helps longer
  replies; the first request after a start took ~2.3 s, so TTS is warmed up at startup too.
- Within a sentence, Edge sends the audio in small frames, the first ~0.3 s before the request
  completes. The server forwards them as they arrive. The browser appends them to one MediaSource
  stream, so sound starts **27–75 ms after the first piece arrives, instead of 0.4–0.6 s** when it
  waited for whole sentences (Chrome, real Edge TTS), and sentences play without gaps. Browsers
  without MediaSource for mp3 (older iOS) still play a sentence at a time.
- Streaming the LLM's reply into speech was measured and not built. On Groq the reply is complete
  ~30 ms after its first sentence: nearly all of the LLM's time is reasoning before the first word.

### Where the agent's time goes

After streaming, the agent (two LLM calls, ~0.9 s) is the largest part of the wait before the first
reply audio. Profiling 12 real Groq calls showed what each one spends:

| Per LLM call | Typical |
|---|---|
| Waiting in Groq's queue (free tier) | **140–290 ms**, the largest part, outside the code's control |
| Processing the prompt | 10–60 ms, so trimming prompts would save almost nothing |
| Generating, including hidden reasoning | 50–175 ms |

What was tried, each measured against the real services:
- **Knowledge lookup alongside the intent call** (kept). The lookup used to wait for the intent,
  only to decide whether to run. It now starts with the LLM call and finishes well before it, so its
  **46–178 ms (median 57 ms) are hidden** on every turn. The reply still uses it only for questions
  and bookings, and a failed lookup no longer fails the turn.
- **Lower reasoning effort for the reply** (not kept). On its own, a reply was 0.2 s faster, but a
  whole turn wasn't (median 0.77 s vs 0.78 s over 42 eval turns each) and the eval scores were the
  same. Low effort also once ran two sentences together ("cleaning?Could"), so the default stayed;
  `REPLY_REASONING_EFFORT` sets it.
- **A shorter first speech chunk** (not built). Edge TTS took the same time to its first audio for
  "Sure, Ali." as for two full sentences (median 731 ms vs 708 ms), and since playback is streamed,
  shorter chunks would only add requests.

### Hands-free conversation

Tick **Hands-free** and press the mic once: the agent detects when the caller has finished
speaking, answers, and reopens the mic when its reply ends, so a whole booking needs one click.
End of speech comes from Deepgram's live stream: `speech_final` after 800 ms of silence (its
default of 10 ms would cut the caller off at every comma), with `UtteranceEnd` (a 1 s gap between
words, robust to background noise) as a backup, and only once words have actually been heard.

In a real hands-free booking in Chrome (2 turns, real Deepgram), the end of speech was detected
**~1.1 s after the caller stopped**, a phone number spoken with pauses wasn't cut short, and the
transcript was ready **~0.15 s** later. If nobody speaks for 8 s the agent stops listening rather
than keeping the mic open, and an utterance is capped at 30 s.

**Interrupting by speaking.** In hands-free mode the mic stays open while the agent talks, so the
caller can cut in ("Sorry, can we make it Saturday?"): the agent stops mid-sentence and answers the
new request. Without headphones the mic also hears the agent itself. The browser's echo
cancellation removes most of it, and the server filters the rest (`app/voice/echo.py`):

- Speech made mostly of the agent's own words is echo.
- An interruption needs two words the agent didn't just say, or a word like "wait" or "sorry", so
  a misheard echo ("Sure. I'll" for "Sure, Ali") doesn't cut the agent off.
- Echo of the agent's last words arrives after it stops, because Deepgram's results lag the audio.
  So results are filtered by where they are in the audio, not by when they arrive.

Checked in Chrome with a worst case, the agent's voice fed straight into the mic with no echo
cancellation at all:

- Echo alone never interrupted the agent or became a turn.
- Talking over the agent stopped it within ~1 s of the first words.

## Quick start

Requires Python 3.11+ and a [Groq](https://console.groq.com) API key (free tier) for the LLM. Voice
also needs a [Deepgram](https://deepgram.com) key; text chat works without it.

```bash
git clone https://github.com/abduljalilmemon/voice-agent.git
cd voice-agent
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then add GROQ_API_KEY (and DEEPGRAM_API_KEY for voice)
python -m app.knowledge.ingest    # build the knowledge base
uvicorn app.main:app --reload
```

Open **http://localhost:8000** (it redirects to the chat page) and use the Text Chat or Voice Chat tab.

### With Docker

```bash
cp .env.example .env              # add your keys
docker compose up --build
```

The container rebuilds the knowledge base from `data/` on every start, runs as a non-root user, has
a health check, and keeps conversations and bookings in a named volume. It uses about 250 MB of
memory (330 MB at peak, while the knowledge base is built at startup).

### Live demo on Hugging Face Spaces

After CI passes on `main`, [`deploy-space.yml`](.github/workflows/deploy-space.yml) pushes the files
the app needs to a Hugging Face Space, which builds the same Dockerfile. Spaces suits a public demo:
the free tier has 2 vCPUs and sleeps only after 48 hours without visitors. To set it up once:

1. On Hugging Face, create a Space with the **Docker** SDK (blank template), and an access token
   with **write** permission.
2. In the Space's settings, add the secrets `GROQ_API_KEY`, `DEEPGRAM_API_KEY` and `ADMIN_API_KEY`,
   and the variables `DAILY_TURN_LIMIT` (e.g. `500`) and `RATE_LIMIT_PER_MINUTE` (e.g. `10`).
3. In this GitHub repo's settings, add the secret `HF_TOKEN` (the token) and the variable `HF_SPACE`
   (`<user>/<space>`), then run the workflow once from the Actions tab.
4. Set `TRUSTED_PROXY_HOPS` so rate limits apply per visitor: call
   `GET /debug/client-ip` on the Space with your admin key, and count the addresses the platform
   added after yours in `x_forwarded_for`.

On free tiers the demo resets conversations and bookings when the Space restarts.

## Configuration

All settings live in `.env`; [`.env.example`](.env.example) lists every one. The main ones:

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` (default, `openai/gpt-oss-20b`), `anthropic` (`claude-haiku-5-5`), `openai`, `gemini`; `LLM_MODEL` overrides the model |
| `REPLY_REASONING_EFFORT` | Reasoning effort of the reply on Groq's gpt-oss: `low`, `medium` (default), `high` |
| `TTS_PROVIDER` | `edge` (free, default), `elevenlabs`, `openai` |
| `DEEPGRAM_API_KEY` | Speech-to-text for voice chat |
| `OWNER_EMAIL`, `GMAIL_USER`, `GMAIL_APP_PASSWORD` | Booking notification emails (skipped if unset) |
| `ADMIN_API_KEY` | Required `X-API-Key` header for `GET /bookings` (endpoint disabled if unset) |
| `CORS_ORIGINS`, `RATE_LIMIT_PER_MINUTE` | Extra allowed browser origins; agent turns per minute per IP (default 20) |
| `DAILY_TURN_LIMIT` | Agent turns per day for all visitors together, to cap API spending on a public demo (default 0, no cap) |
| `TRUSTED_PROXY_HOPS` | Proxies in front of the app that append to `X-Forwarded-For` (default 0: clients connect directly) |
| `LLM_FALLBACK_MODEL` | Groq model that takes the turn when the main one is rate limited (default `openai/gpt-oss-120b`; empty to turn off) |
| `LOG_LEVEL` | `INFO` by default (one timing line per turn); `DEBUG` also logs messages, transcripts and booking data |

### Using it for another business

1. Edit [`data/business_config.json`](data/business_config.json) with the business name, type,
   address, phone, email, timezone, appointment length and opening hours per weekday (`null` for
   closed days). These go into every reply, are searchable, and decide which slots can be booked.
2. Replace [`data/knowledge_base/dental_clinic.txt`](data/knowledge_base/dental_clinic.txt) with the
   business's services, prices, policies and FAQs, as paragraphs separated by blank lines.
3. Re-run `python -m app.knowledge.ingest` (Docker does this on start).

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | One chat turn: `{"message": "...", "session_id": "optional"}` |
| `WS` | `/ws/{session_id}` | Text chat. Send `{"message": "..."}`, receive `typing` / `message` / `error` events |
| `WS` | `/ws/voice/{session_id}` | Voice chat. Stream a recording as `{"type": "start"}`, 250 ms webm chunks, `{"type": "stop", "duration_ms": …}`, or `{"type": "start", "hands_free": true}` with no stop (the server sends `end_of_speech`, or `listen_timeout` if nobody speaks), or one complete recording; receive `partial_transcript` (live captions), and `status`, `transcript`, `reply`, `audio` (base64 mp3 pieces as they are synthesised, with `index`, `sentence_end` and `last`) and `error` events |
| `GET` | `/bookings` | All bookings. Requires `X-API-Key: <ADMIN_API_KEY>` |
| `GET` | `/metrics` | p50 / p95 / max latency per stage over the last 500 samples. Requires `X-API-Key` |
| `GET` | `/debug/client-ip` | The IP the rate limiter sees and the `X-Forwarded-For` chain, for setting `TRUSTED_PROXY_HOPS`. Requires `X-API-Key` |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive OpenAPI docs |

```bash
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"message": "how much is teeth whitening?"}'

curl localhost:8000/bookings -H "X-API-Key: $ADMIN_API_KEY"
```

## Development

```bash
pip install -r requirements-dev.txt
pytest                 # 286 tests, offline: fake LLMs, temp storage, no API keys or email
ruff check .

# evals call the real LLM configured in .env and use API credits
python evals/intent_eval.py 3
EVAL_TURN_DELAY=25 python evals/conversation_eval.py 2   # the delay keeps Groq's free tier under its rate limit
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint, the tests and a Docker image
build on every push and pull request. Manual scripts that do hit real services (send a test email,
chat in the terminal, check voice keys) are in [`scripts/`](scripts/).

```
app/
  agent/          LangGraph graph, state and nodes (understand, retriever, booking saver and manager, responder)
  knowledge/      knowledge-base ingestion and retrieval (ChromaDB)
  voice/          speech-to-text (Deepgram) and text-to-speech providers
  integrations/   booking storage (SQLite) and email notifications
  main.py         FastAPI app: REST + WebSocket endpoints
  security.py     admin auth, origin checks, rate limiting, input limits
  llm.py          LLM provider factory
data/             business config + knowledge base
frontend/         browser UI (text + voice)
evals/            LLM evals with real API calls
tests/            offline unit tests
scripts/          manual checks against real services
```

## Limitations

These are known gaps, listed here rather than hidden:

- **Echo is filtered by words, not audio**: the filter prefers missing an interruption to the
  agent cutting itself off. A caller who talks over the very end of a reply is still heard, but
  the agent may not stop early. When loud echo and the caller overlap, a misheard echo word can
  slip into the transcript. A one-word reply ("yes") while the agent is still talking is ignored.
  Hands-free is off by default; headphones avoid echo entirely.
- **Bookings are checked against opening hours and each other, not a real calendar**: each
  conversation has one booking at a time (cancel it to book another). Rare date phrasings
  ("next week Tuesday") aren't understood; the agent then asks for the date again.
- **Single-instance storage**: SQLite and the in-memory rate limiters work for one server process.
- **Groq free tier**: a turn uses about 1,400 tokens over two LLM calls, and each model allows 8,000
  tokens per minute and 1,000 requests a day. When the main model is rate limited, the turn moves to
  `gpt-oss-120b` (same eval score, 12/12, but ~0.35 s slower per turn), which has its own limits. That
  doubles capacity to roughly ten turns a minute; real traffic still needs a paid tier.
- The OpenAI and Gemini default model names are configurable but not verified against live APIs.

## Roadmap

- [ ] Stream the LLM's reply into speech as it is generated (worth it for slower providers; on Groq it saves ~30 ms)
- [ ] Google Calendar integration for real appointment slots
- [ ] Twilio integration for real phone calls
- [ ] PostgreSQL for multi-instance deployments
