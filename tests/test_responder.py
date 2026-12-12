from langchain_core.messages import HumanMessage

import app.agent.nodes.responder as responder
import app.knowledge.retriever as retriever
from app.config import BIZ_CONFIG
from tests.fakes import FakeLLM, understood

PHONE = BIZ_CONFIG["phone"]


def _reply(monkeypatch, state, llm_output="ok"):
    fake = FakeLLM([llm_output])
    monkeypatch.setattr(responder, "llm", fake)
    result = responder.generate_response({"messages": [HumanMessage(content="hi")], **state})
    system_prompt = fake.calls[0][0].content if fake.calls else None
    return result["messages"][0].content, system_prompt


# ── Prompt contents ────────────────────────────────────────────

def test_prompt_knows_the_business_and_today(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "GREETING"})
    assert BIZ_CONFIG["business_name"] in prompt and PHONE in prompt and BIZ_CONFIG["address"] in prompt
    assert "Today is " in prompt


def test_prompt_includes_retrieved_context(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "FAQ", "context": "Teeth whitening: PKR 8,000"})
    assert "Teeth whitening: PKR 8,000" in prompt


def test_static_replies_make_no_llm_call_and_escalation_is_honest(monkeypatch):
    reply, prompt = _reply(monkeypatch, {"intent": "ESCALATE"})
    assert prompt is None
    assert PHONE in reply and "hold" not in reply.lower()


# ── Booking state is told to the model, not guessed ────────────

def test_booking_in_progress_asks_for_next_missing_item_and_forbids_confirming(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_data": {"name": "Sara", "date": "Friday"}})
    assert "name: Sara" in prompt
    assert "Ask only for the next missing item: the preferred time" in prompt
    assert "NOT booked yet" in prompt


def test_missing_date_and_time_are_asked_together(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_data": {"name": "Sara"}})
    assert "next missing item: the preferred date and time" in prompt


def test_just_saved_booking_is_confirmed(monkeypatch):
    data = {"name": "Sara", "date": "Friday", "time": "10am", "phone": "0300"}
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_data": data, "new_booking_id": 7})
    assert "has just been saved" in prompt and "NOT booked" not in prompt


def test_existing_booking_can_be_changed_here(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_data": {"name": "Sara"}, "booking_id": 7})
    assert "already booked" in prompt and "cancel it, that can be done here" in prompt


# ── Changing or cancelling a booking ───────────────────────────

CARD = {"id": 7, "name": "Sara", "service": "cleaning", "date": "Friday 27 November", "time": "3 PM", "phone": "0300"}


def test_a_change_without_the_booking_found_asks_for_number_and_phone(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "RESCHEDULE", "manage": {"action": "reschedule"}})
    assert "booking number and the phone number" in prompt and "never say it has" in prompt


def test_a_found_booking_asks_only_for_the_new_time(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "RESCHEDULE",
                                     "manage": {"action": "reschedule", "found": {**CARD, "status": "requested"}}})
    assert "Booking number 7 (name: Sara" in prompt and "new date and time" in prompt and "NOT changed yet" in prompt


def test_a_rejected_new_time_is_passed_on(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_issue": "That time is already booked.",
                                     "manage": {"action": "reschedule", "found": {**CARD, "status": "requested"}}})
    assert "That time is already booked." in prompt


def test_a_found_booking_is_read_back_before_cancelling(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "CANCEL",
                                     "manage": {"action": "cancel", "found": {**CARD, "status": "requested"}}})
    assert "Booking number 7 (name: Sara" in prompt and "say yes if they want it cancelled" in prompt
    assert "NOT cancelled yet" in prompt


def test_a_kept_booking_is_left_as_it_is(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "manage": {"action": "cancel", "kept": True,
                                                                     "found": {**CARD, "status": "requested"}}})
    assert "decided to keep booking number 7" in prompt and "nothing was cancelled" in prompt


def test_a_cancellation_is_confirmed(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "CANCEL", "booking_card": {**CARD, "status": "cancelled"}})
    assert "Booking number 7" in prompt and "just been cancelled" in prompt


def test_a_move_is_confirmed_with_the_new_time(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "RESCHEDULE", "booking_card": {**CARD, "status": "changed"}})
    assert "moved to Friday 27 November at 3 PM" in prompt


def test_after_too_many_failed_lookups_only_the_phone_line_is_offered(monkeypatch):
    from app.agent.nodes.booking_manager import TOO_MANY
    _, prompt = _reply(monkeypatch, {"intent": "COLLECT", "booking_issue": TOO_MANY,
                                     "manage": {"action": "cancel", "failures": 3, "gave_up": True}})
    assert PHONE in prompt and "Ask for their booking number" not in prompt


def test_no_booking_guidance_outside_a_booking(monkeypatch):
    _, prompt = _reply(monkeypatch, {"intent": "FAQ"})
    assert "Booking in progress" not in prompt


def test_reply_knows_the_booking_was_saved_on_the_same_turn(fake_llms, saved_bookings, agent):
    fakes = fake_llms(turns=[understood("BOOK", name="Sara", date="2026-11-27", time="10:00", phone="03001234567")],
                      replies=["ok"])
    agent("book Sara for Friday 10am, phone 0300")
    # understanding + save run before the reply, so the reply prompt already knows
    assert "has just been saved" in fakes["responder"].calls[0][0].content


# ── Spoken output ──────────────────────────────────────────────

def test_markdown_is_stripped_before_text_to_speech(monkeypatch):
    reply, _ = _reply(monkeypatch, {"intent": "FAQ"}, "Here you go:\n- **Name:** Sara\n- **Time:** 10am\n1. Arrive early")
    assert reply == "Here you go: Name: Sara Time: 10am Arrive early"


def test_plain_replies_are_unchanged(monkeypatch):
    reply, _ = _reply(monkeypatch, {"intent": "FAQ"}, "We open at 9 AM - 7 PM, Monday to Saturday.")
    assert reply == "We open at 9 AM - 7 PM, Monday to Saturday."


# ── Retrieval relevance cut-off ────────────────────────────────

def test_retriever_drops_chunks_beyond_the_distance_cutoff(monkeypatch):
    class FakeCollection:
        def query(self, query_texts, n_results):
            return {"documents": [["close", "borderline", "far"]], "distances": [[0.5, 0.88, 0.95]]}

    monkeypatch.setattr(retriever, "get_collection", lambda: FakeCollection())
    assert retriever.retrieve("anything") == "close\n\nborderline"


# ── Conversation length is bounded ─────────────────────────────

def test_reply_sees_only_recent_messages_starting_with_the_customer(monkeypatch):
    from langchain_core.messages import AIMessage

    history = []
    for i in range(10):
        history += [HumanMessage(content=f"user {i}"), AIMessage(content=f"agent {i}")]
    history.append(HumanMessage(content="latest"))
    fake = FakeLLM(["ok"])
    monkeypatch.setattr(responder, "llm", fake)
    responder.generate_response({"messages": history, "intent": "FAQ"})
    sent = fake.calls[0][1:]  # after the system prompt
    assert len(sent) <= responder.REPLY_HISTORY
    assert isinstance(sent[0], HumanMessage) and sent[-1].content == "latest"


def test_stored_history_is_capped(fake_llms, saved_bookings, agent):
    turns = 30  # 60 messages without a cap
    fake_llms(turns=[understood("GREETING")] * turns, replies=[f"r{i}" for i in range(turns)])
    for i in range(turns):
        result = agent(f"message {i}")
    assert len(result["messages"]) == responder.MAX_STORED_MESSAGES
    assert result["messages"][-1].content == f"r{turns - 1}"   # newest kept, oldest dropped
