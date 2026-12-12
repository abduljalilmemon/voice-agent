from langchain_core.messages import AIMessage, HumanMessage

import app.agent.nodes.understand as understand_node
from tests.fakes import FakeLLM, understood


def _understand(monkeypatch, messages, result=None, **state):
    fake = FakeLLM([result or understood("COLLECT")])
    monkeypatch.setattr(understand_node, "llm", fake)
    update = understand_node.understand({"messages": messages, **state})
    system, user = fake.calls[0]
    return update, system.content, user.content


def test_prompt_has_recent_history_and_examples(monkeypatch):
    history = [HumanMessage(content=f"user {i}") if i % 2 == 0 else AIMessage(content=f"agent {i}")
               for i in range(6)]
    update, system, user = _understand(monkeypatch, history + [HumanMessage(content="Sara Khan")])

    assert update["intent"] == "COLLECT"
    assert "Examples" in system and "City Dental Clinic" in system
    assert "Latest user message: Sara Khan" in user
    assert "Agent: agent 5" in user and "User: user 2" in user  # last 4 messages
    assert "user 0" not in user and "agent 1" not in user   # older ones dropped


def test_first_message_has_no_history(monkeypatch):
    _, _, user = _understand(monkeypatch, [HumanMessage(content="hi")], understood("GREETING"))
    assert "(start of conversation)" in user


def test_told_when_a_booking_is_in_progress(monkeypatch):
    _, _, user = _understand(monkeypatch, [HumanMessage(content="0300 1234567")],
                             booking_data={"name": "Sara", "date": "Friday"})
    assert "A booking is in progress. Collected so far: name=Sara, date=Friday." in user


def test_not_told_once_the_booking_is_saved(monkeypatch):
    _, _, user = _understand(monkeypatch, [HumanMessage(content="thanks")],
                             booking_data={"name": "Sara"}, booking_id=3)
    assert "booking is in progress" not in user


def test_non_booking_turns_leave_booking_data_untouched(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="hi")], understood("GREETING", name="Sara"))
    assert update == {"intent": "GREETING"}


def test_schema_is_strict_friendly():
    # strict JSON-schema structured output wants every property required (nullable, not optional)
    schema = understand_node.BookingDetails.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])


def test_told_when_a_booking_is_being_changed(monkeypatch):
    _, _, user = _understand(monkeypatch, [HumanMessage(content="it's 7")], manage={"action": "reschedule"})
    assert "The customer is changing the date or time of an existing booking." in user


def test_a_cancellation_collects_the_number_and_phone(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="cancel booking twelve")],
                               understood("CANCEL", booking_number="booking 12", phone="0300 123 4567"))
    assert update["manage"] == {"action": "cancel", "booking_number": 12, "phone": "03001234567"}
    assert update["booking_issue"] is None and "booking_data" not in update


def test_a_new_time_for_a_change_is_resolved_in_code(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="move it to Monday at 3pm")],
                               understood("RESCHEDULE", date="Monday", time="15:00"))
    assert update["manage"] == {"action": "reschedule", "date": "2026-11-30", "time": "15:00"}


def test_answers_during_a_change_go_to_the_change_not_a_new_booking(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="03001234567")],
                               understood("COLLECT", phone="03001234567"), manage={"action": "cancel"})
    assert update["manage"] == {"action": "cancel", "phone": "03001234567"} and "booking_data" not in update


def test_a_bad_phone_number_for_a_change_is_rejected(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="12")],
                               understood("COLLECT", phone="123"), manage={"action": "cancel"})
    assert update["booking_issue"] == "That doesn't sound like a complete phone number."
    assert "phone" not in update["manage"]


def test_a_yes_only_confirms_a_cancellation_that_was_asked_about(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="yes")], understood("COLLECT", confirm="yes"),
                               manage={"action": "cancel"})
    assert "confirmed" not in update["manage"]
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="yes")], understood("COLLECT", confirm="yes"),
                               manage={"action": "cancel", "booking_number": 7, "asked": True})
    assert update["manage"]["confirmed"] is True


def test_a_different_booking_number_must_be_confirmed_again(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="no wait, booking 8, yes")],
                               understood("COLLECT", booking_number="8", confirm="yes"),
                               manage={"action": "cancel", "booking_number": 7, "asked": True, "found": {"id": 7}})
    assert update["manage"] == {"action": "cancel", "booking_number": 8}


def test_a_confirmation_is_not_a_booking_detail(monkeypatch):
    update, _, _ = _understand(monkeypatch, [HumanMessage(content="yes")], understood("COLLECT", confirm="yes"))
    assert "confirm" not in update["booking_data"]
