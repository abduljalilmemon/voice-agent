import json

import pytest
from starlette.websockets import WebSocketDisconnect

import app.main as main
import app.security as security
from app.security import MAX_MESSAGE_CHARS, RateLimiter

ADMIN = {"X-API-Key": "test-admin-key"}
OWN_ORIGIN = {"Origin": "http://testserver"}
FOREIGN_ORIGIN = {"Origin": "https://evil.example"}


# ── Admin endpoint ─────────────────────────────────────────────

@pytest.mark.parametrize("headers, status", [({}, 401), ({"X-API-Key": "wrong"}, 401), (ADMIN, 200)])
def test_bookings_requires_admin_key(client, headers, status):
    assert client.get("/bookings", headers=headers).status_code == status


def test_bookings_disabled_when_no_admin_key_configured(client, monkeypatch):
    monkeypatch.delenv("ADMIN_API_KEY")
    assert client.get("/bookings", headers=ADMIN).status_code == 503


# ── CORS ───────────────────────────────────────────────────────

def test_cors_does_not_allow_unknown_origins(client):
    response = client.options("/chat", headers={**FOREIGN_ORIGIN, "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in response.headers


# ── /chat validation ───────────────────────────────────────────

@pytest.mark.parametrize("message", ["", "x" * (MAX_MESSAGE_CHARS + 1)])
def test_chat_rejects_empty_or_oversized_messages(client, message):
    assert client.post("/chat", json={"message": message}).status_code == 422


def test_chat_works_and_assigns_a_session_id(client):
    body = client.post("/chat", json={"message": "hi"}).json()
    assert body["reply"] == "echo: hi"
    assert body["session_id"]


# ── WebSocket origin + session id checks ───────────────────────

def _rejected(client, path, headers):
    try:
        with client.websocket_connect(path, headers=headers) as ws:
            ws.send_text(json.dumps({"message": "hi"}))
            ws.receive_text()
        return False
    except WebSocketDisconnect as exc:
        return exc.code == 1008


@pytest.mark.parametrize("path", ["/ws/abc", "/ws/voice/abc"])
def test_websockets_reject_other_sites(client, path):
    assert _rejected(client, path, FOREIGN_ORIGIN)


def test_websocket_rejects_oversized_session_id(client):
    assert _rejected(client, "/ws/" + "a" * 101, OWN_ORIGIN)


def test_text_websocket_from_own_frontend(client):
    with client.websocket_connect("/ws/s1", headers=OWN_ORIGIN) as ws:
        ws.send_text(json.dumps({"message": "hi"}))
        assert json.loads(ws.receive_text())["type"] == "typing"
        assert json.loads(ws.receive_text())["reply"] == "echo: hi"


def test_text_websocket_survives_bad_input(client):
    with client.websocket_connect("/ws/s1") as ws:
        ws.send_text("not json")
        assert json.loads(ws.receive_text())["type"] == "error"
        ws.send_text(json.dumps({"message": "x" * (MAX_MESSAGE_CHARS + 1)}))
        assert "too long" in json.loads(ws.receive_text())["message"]
        ws.send_text(json.dumps({"message": "still connected?"}))  # connection is still usable
        ws.receive_text()
        assert json.loads(ws.receive_text())["reply"] == "echo: still connected?"


def test_voice_websocket_rejects_oversized_audio(client):
    with client.websocket_connect("/ws/voice/s2") as ws:
        ws.send_bytes(b"\0" * (security.MAX_AUDIO_BYTES + 1))
        assert "too long" in json.loads(ws.receive_text())["message"]


# ── Rate limiting ──────────────────────────────────────────────

def test_rate_limit_applies_across_rest_and_websockets(client, monkeypatch):
    monkeypatch.setattr(main, "turn_limiter", RateLimiter(max_events=3))
    codes = [client.post("/chat", json={"message": "hi"}).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    with client.websocket_connect("/ws/s3") as ws:
        ws.send_text(json.dumps({"message": "hi"}))
        assert "too quickly" in json.loads(ws.receive_text())["message"]


def test_rate_limiter_window_slides(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: now[0])
    limiter = RateLimiter(max_events=2, window_seconds=60)

    assert limiter.allow("ip") and limiter.allow("ip")
    assert not limiter.allow("ip")
    assert limiter.allow("other-ip")  # limits are per client
    now[0] += 61
    assert limiter.allow("ip")        # old events expired


# ── Public business details ────────────────────────────────────

def test_business_endpoint_serves_the_configured_name(client, monkeypatch):
    monkeypatch.setitem(main.BIZ_CONFIG, "business_name", "Smile Studio")
    assert client.get("/business").json() == {"name": "Smile Studio"}


def test_business_endpoint_exposes_only_public_details(client):
    assert set(client.get("/business").json()) == {"name"}


# ── /bookings response shape (columns read by name, not position) ──

def test_bookings_lists_saved_bookings_with_named_fields(client):
    import app.integrations.booking_store as booking_store

    booking_store.save_booking("session-1", "City Dental Clinic", {
        "name": "Sara Khan", "phone": "03001234567", "email": "s@example.com",
        "date": "2026-11-27", "time": "10:00", "service": "cleaning"})
    body = client.get("/bookings", headers=ADMIN).json()
    assert body["total"] == 1
    booking = body["bookings"][0]
    created_at = booking.pop("created_at")
    assert booking == {
        "id": 1, "session_id": "session-1", "business": "City Dental Clinic", "name": "Sara Khan",
        "phone": "03001234567", "email": "s@example.com", "date": "2026-11-27", "time": "10:00",
        "service": "cleaning", "status": "confirmed",
    }
    assert created_at.startswith("20")  # an ISO timestamp; raw_data is never exposed


# ── Client IP behind a proxy ───────────────────────────────────

def _ip_seen(client, monkeypatch, hops, forwarded=None):
    """The client key the rate limiter receives for one /chat request."""
    seen = []
    monkeypatch.setattr(security, "TRUSTED_PROXY_HOPS", hops)
    monkeypatch.setattr(main, "turn_refusal", lambda ip: seen.append(ip))
    headers = {"X-Forwarded-For": forwarded} if forwarded is not None else {}
    client.post("/chat", json={"message": "hi"}, headers=headers)
    return seen[0]


def test_without_a_proxy_the_header_is_ignored(client, monkeypatch):
    # anyone can send X-Forwarded-For: trusting it here would let a client pick a new IP per request
    assert _ip_seen(client, monkeypatch, hops=0, forwarded="1.2.3.4") == "testclient"


def test_behind_one_proxy_the_address_it_added_is_the_client(client, monkeypatch):
    assert _ip_seen(client, monkeypatch, hops=1, forwarded="203.0.113.7") == "203.0.113.7"


def test_a_made_up_forwarded_for_cannot_dodge_the_limit(client, monkeypatch):
    # the client sent "6.6.6.6" itself; the proxy appended the real address
    assert _ip_seen(client, monkeypatch, hops=1, forwarded="6.6.6.6, 203.0.113.7") == "203.0.113.7"


def test_two_proxies_count_from_the_right(client, monkeypatch):
    assert _ip_seen(client, monkeypatch, hops=2, forwarded="6.6.6.6, 203.0.113.7, 10.0.0.2") == "203.0.113.7"


def test_a_missing_header_falls_back_to_the_connection(client, monkeypatch):
    assert _ip_seen(client, monkeypatch, hops=1) == "testclient"


def test_websockets_use_the_forwarded_client_too(client, monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXY_HOPS", 1)
    seen = []
    monkeypatch.setattr(main, "turn_refusal", lambda ip: seen.append(ip))
    with client.websocket_connect("/ws/s9", headers={"X-Forwarded-For": "203.0.113.7"}) as ws:
        ws.send_text(json.dumps({"message": "hi"}))
        ws.receive_text()
    assert seen == ["203.0.113.7"]


# ── Daily cap across all clients ───────────────────────────────

def test_the_daily_cap_counts_every_client_together(client, monkeypatch):
    monkeypatch.setattr(main, "DAILY_TURN_LIMIT", 2)
    monkeypatch.setattr(main, "daily_limiter", RateLimiter(max_events=2, window_seconds=24 * 3600))
    monkeypatch.setattr(security, "TRUSTED_PROXY_HOPS", 1)
    responses = [client.post("/chat", json={"message": "hi"}, headers={"X-Forwarded-For": f"203.0.113.{i}"})
                 for i in range(3)]   # three different visitors
    assert [r.status_code for r in responses] == [200, 200, 429]
    assert "limit for today" in responses[-1].json()["detail"]


def test_no_daily_cap_by_default(client):
    assert main.DAILY_TURN_LIMIT == 0
    assert all(client.post("/chat", json={"message": "hi"}).status_code == 200 for _ in range(5))


def test_the_client_ip_diagnostic_is_admin_only(client):
    assert client.get("/debug/client-ip").status_code == 401


def test_the_client_ip_diagnostic_shows_what_the_limiter_sees(client, monkeypatch):
    monkeypatch.setattr(security, "TRUSTED_PROXY_HOPS", 1)
    seen = client.get("/debug/client-ip", headers={**ADMIN, "X-Forwarded-For": "6.6.6.6, 203.0.113.7"}).json()
    assert seen == {"connection": "testclient", "x_forwarded_for": ["6.6.6.6, 203.0.113.7"],
                    "trusted_proxy_hops": 1, "client_ip": "203.0.113.7"}


# ── Public pages ───────────────────────────────────────────────

def test_the_bare_address_opens_the_chat_page(client):
    # Hugging Face Spaces (and people) open "/": it must lead to the page, not to JSON
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/static/index.html"
    page = client.get("/")
    assert page.status_code == 200 and 'id="mic-btn"' in page.text


def test_health_check_still_answers_json(client):
    assert client.get("/health").json() == {"status": "healthy"}


def test_a_saved_booking_reaches_the_page_as_a_card(client, monkeypatch):
    from langchain_core.messages import AIMessage
    card = {"id": 4, "status": "requested", "name": "Sara Khan", "service": None,
            "date": "Friday 27 November", "time": "10 AM", "phone": "03001234567"}
    monkeypatch.setattr(main, "run_turn", lambda sid, text: {"messages": [AIMessage(content="Booked!")], "intent": "COLLECT",
                                                             "new_booking_id": 4, "booking_card": card})
    with client.websocket_connect("/ws/card-test") as ws:
        ws.send_text(json.dumps({"message": "03001234567"}))
        while (event := json.loads(ws.receive_text()))["type"] != "message":
            pass
    assert event["booking"] == card and event["booking_id"] == 4


def test_replies_without_a_booking_carry_no_card(client):
    with client.websocket_connect("/ws/card-test-2") as ws:
        ws.send_text(json.dumps({"message": "hello"}))
        while (event := json.loads(ws.receive_text()))["type"] != "message":
            pass
    assert event["booking"] is None
