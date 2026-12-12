"""Changing and cancelling a booking, through the real graph and a real (temporary) booking store.

The clock is frozen at Thursday 2026-11-26 14:00 (conftest).
"""
import pytest

import app.agent.nodes.booking_manager as manager_node
import app.agent.nodes.booking_saver as saver_node
import app.integrations.booking_store as store
from app.agent.nodes.booking_manager import NOT_FOUND, TOO_MANY, same_phone
from tests.fakes import understood

FRIDAY, SATURDAY, SUNDAY, MONDAY = "2026-11-27", "2026-11-28", "2026-11-29", "2026-11-30"
PHONE = "03001234567"
SARA = {"name": "Sara Khan", "phone": PHONE, "date": FRIDAY, "time": "10:00", "service": "cleaning", "complete": True}


@pytest.fixture
def emails(monkeypatch):
    sent = []
    monkeypatch.setattr(saver_node, "send_booking_email", lambda *a, **k: sent.append(("New Booking", a[0])) or True)
    monkeypatch.setattr(manager_node, "send_booking_email", lambda data, biz, owner, event: sent.append((event, data)) or True)
    return sent


def _booked_elsewhere(data=SARA) -> int:
    """A booking made in another conversation."""
    return store.save_booking("someone-else", "City Dental Clinic", data)


def _book_here(fake_llms, agent, extra_turns=(), extra_replies=()):
    fake_llms(turns=[understood("BOOK", name="Sara Khan", date=FRIDAY, time="10:00", phone=PHONE, service="cleaning"),
                     *extra_turns],
              replies=["booked", *extra_replies])
    return agent("book a cleaning Friday 10am, Sara Khan, 03001234567")


# ── the store ──────────────────────────────────────────────────

def test_a_cancelled_booking_frees_its_slot():
    booking_id = _booked_elsewhere()
    assert store.is_slot_taken(FRIDAY, "10:00")
    assert store.cancel_booking(booking_id) is True
    assert not store.is_slot_taken(FRIDAY, "10:00")
    assert store.get_booking(booking_id) is None          # only confirmed bookings are found
    assert store.cancel_booking(booking_id) is False        # nothing left to cancel


def test_a_booking_can_move_within_its_own_slot_but_not_onto_another():
    mine, theirs = _booked_elsewhere(), _booked_elsewhere({**SARA, "time": "11:00"})
    assert store.reschedule_booking(mine, FRIDAY, "10:15") is True     # overlaps only itself
    assert store.reschedule_booking(mine, FRIDAY, "11:00") is False    # someone else's
    assert store.get_booking(mine)["time"] == "10:15" and store.get_booking(theirs)["time"] == "11:00"


@pytest.mark.parametrize("a, b, same", [
    ("03001234567", "+92 300 1234567", True),
    ("0300-123-4567", "03001234567", True),
    ("03001234567", "03001234568", False),
    ("03001234567", None, False),
])
def test_phone_numbers_match_however_they_are_written(a, b, same):
    assert same_phone(a, b) is same


# ── a booking made in this conversation ────────────────────────

YES, NO = understood("COLLECT", confirm="yes"), understood("COLLECT", confirm="no")


def test_cancelling_the_booking_made_in_this_chat(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("CANCEL"), YES], ["sure?", "cancelled"])
    agent("actually please cancel it")
    result = agent("yes")
    assert result["booking_card"]["status"] == "cancelled" and result["booking_card"]["id"] == 1
    assert store.get_booking(1) is None and not store.is_slot_taken(FRIDAY, "10:00")
    assert result["booking_id"] is None and result["booking_data"] == {} and result["manage"] is None
    assert emails[-1][0] == "Booking Cancelled"


def test_after_cancelling_a_new_booking_can_be_made(fake_llms, agent, emails):
    _book_here(fake_llms, agent,
               [understood("CANCEL"), YES, understood("BOOK", name="Sara Khan", date=MONDAY, time="09:00", phone=PHONE)],
               ["sure?", "cancelled", "booked again"])
    agent("cancel it")
    agent("yes")
    result = agent("book me Monday 9am instead")
    assert result["new_booking_id"] == 2 and result["booking_card"]["status"] == "requested"


def test_nothing_is_cancelled_until_the_caller_says_yes(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("CANCEL", confirm="yes")], ["sure?"])
    asking = agent("cancel it, yes")            # a yes before the question isn't an answer to it
    assert asking["manage"]["asked"] and asking["manage"]["found"]["id"] == 1
    assert asking.get("booking_card") is None and store.get_booking(1) is not None
    assert [event for event, _ in emails] == ["New Booking"]


def test_saying_no_keeps_the_booking(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("CANCEL"), NO, understood("FAQ")], ["sure?", "kept", "hours"])
    agent("cancel my booking")
    kept = agent("no, keep it")
    assert kept["manage"]["kept"] and kept.get("booking_card") is None
    assert store.get_booking(1) is not None and kept["booking_id"] == 1
    assert agent("what are your hours?")["manage"] is None    # over: the next turn is a normal one


def test_a_no_read_as_small_talk_still_answers_the_question(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("CANCEL"), understood("GREETING", confirm="no")], ["sure?", "kept"])
    agent("cancel my booking")
    assert agent("no thanks")["manage"]["kept"] and store.get_booking(1) is not None


def test_moving_the_booking_made_in_this_chat_keeps_the_day_when_only_the_time_changes(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("RESCHEDULE", time="15:00")], ["moved"])
    result = agent("can you move it to 3pm?")
    assert result["booking_card"] == {"id": 1, "status": "changed", "name": "Sara Khan", "service": "cleaning",
                                      "date": "Friday 27 November", "time": "3 PM", "phone": PHONE}
    assert store.get_booking(1)["time"] == "15:00" and store.get_booking(1)["date"] == FRIDAY
    assert result["booking_data"]["time"] == "15:00" and result["manage"] is None
    assert emails[-1][0] == "Booking Changed"


def test_moving_onto_a_taken_time_changes_nothing(fake_llms, agent, emails):
    _booked_elsewhere({**SARA, "name": "Ali", "time": "15:00"})
    _book_here(fake_llms, agent, [understood("RESCHEDULE", time="15:00")], ["taken"])
    result = agent("move it to 3pm")
    assert result["booking_issue"] == "That time is already booked."
    assert result.get("booking_card") is None and store.get_booking(2)["time"] == "10:00"
    assert result["manage"]["found"]["id"] == 2   # still changing it: the next time they give is used


def test_moving_to_a_closed_day_is_refused_before_anything_changes(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("RESCHEDULE", date=SUNDAY)], ["closed"])
    result = agent("move it to Sunday")
    assert "closed" in result["booking_issue"].lower()
    assert store.get_booking(1)["date"] == FRIDAY


def test_asking_to_change_without_a_time_asks_for_one(fake_llms, agent, emails):
    _book_here(fake_llms, agent, [understood("RESCHEDULE"), understood("COLLECT", date=SATURDAY, time="12:00")],
               ["when?", "moved"])
    asking = agent("I need to change my appointment")
    assert asking["manage"]["found"]["id"] == 1 and asking.get("booking_card") is None
    moved = agent("Saturday at noon")
    assert moved["booking_card"]["status"] == "changed" and store.get_booking(1)["date"] == SATURDAY


# ── a booking made somewhere else: number AND phone ────────────

def test_a_booking_from_another_chat_needs_its_number_and_phone(fake_llms, agent, emails):
    booking_id = _booked_elsewhere()
    fake_llms(turns=[understood("CANCEL"), understood("COLLECT", booking_number=str(booking_id), phone="+92 300 1234567"),
                     YES],
              replies=["which booking?", "sure?", "cancelled"])
    asking = agent("I want to cancel my appointment")
    assert asking.get("booking_card") is None and asking["manage"] == {"action": "cancel"}
    agent(f"it's booking {booking_id}, my number is +92 300 1234567")
    done = agent("yes")
    assert done["booking_card"]["status"] == "cancelled" and store.get_booking(booking_id) is None


def test_a_wrong_phone_number_finds_nothing_and_says_nothing_about_the_booking(fake_llms, agent, emails):
    booking_id = _booked_elsewhere()
    fake_llms(turns=[understood("CANCEL", booking_number=str(booking_id), phone="03119998888")], replies=["not found"])
    result = agent(f"cancel booking {booking_id}, phone 03119998888")
    assert result["booking_issue"] == NOT_FOUND
    assert store.get_booking(booking_id) is not None and emails == []
    assert "booking_number" not in result["manage"] and "phone" not in result["manage"]   # asked again


def test_after_three_failed_lookups_the_caller_is_sent_to_the_phone_line(fake_llms, agent, emails):
    booking_id = _booked_elsewhere()
    wrong = understood("COLLECT", booking_number=str(booking_id), phone="03119998888")
    fake_llms(turns=[understood("CANCEL", booking_number=str(booking_id), phone="03119998888"), wrong, wrong,
                     understood("COLLECT", booking_number=str(booking_id), phone=PHONE)],
              replies=["1", "2", "3", "4"])
    issues = [agent("try")["booking_issue"] for _ in range(3)]
    assert issues == [NOT_FOUND, NOT_FOUND, TOO_MANY]
    agent("the right number this time")                       # too late: no more lookups
    assert store.get_booking(booking_id) is not None


def test_a_guessed_number_cannot_reveal_or_change_another_booking(fake_llms, agent, emails):
    booking_id = _booked_elsewhere()
    fake_llms(turns=[understood("RESCHEDULE", booking_number=str(booking_id), phone="03119998888", date=MONDAY,
                                time="09:00")],
              replies=["not found"])
    result = agent(f"move booking {booking_id} to Monday 9am, phone 03119998888")
    assert store.get_booking(booking_id)["date"] == FRIDAY and result.get("booking_card") is None
    assert "found" not in result["manage"]


def test_starting_a_new_booking_drops_a_change_in_progress(fake_llms, agent, emails):
    fake_llms(turns=[understood("CANCEL"), understood("BOOK", service="whitening")], replies=["which?", "sure"])
    agent("cancel my booking")
    assert agent("actually I just want to book a whitening")["manage"] is None
