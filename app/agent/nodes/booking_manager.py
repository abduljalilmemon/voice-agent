"""Changing or cancelling an existing booking.

A booking made in this conversation is the caller's own. Any other booking needs its number AND
the phone number it was made with, so a guessed number isn't enough to cancel someone else's
appointment; a failed lookup never says which of the two was wrong, and after a few the caller is
sent to the clinic's phone line. A cancellation is only done after the caller says yes to it.
"""
from app.agent.state import AgentState
from app.booking_rules import booking_card, normalize_phone, now_local, parse_date, parse_time, slot_problem
from app.config import BIZ_CONFIG, OWNER_EMAIL
from app.integrations.booking_store import cancel_booking, get_booking, reschedule_booking
from app.integrations.notifications import send_booking_email
from app.metrics import metrics

MAX_FAILED_LOOKUPS = 3
NOT_FOUND = "I couldn't find a booking with that booking number and phone number."
TOO_MANY = f"I couldn't find that booking. Please call us on {BIZ_CONFIG['phone']} so the team can help."


def same_phone(a: str | None, b: str | None) -> bool:
    """0300 1234567 and +92 300 1234567 are the same number: compare the last 10 digits."""
    a, b = normalize_phone(a), normalize_phone(b)
    return bool(a and b) and a.lstrip("+")[-10:] == b.lstrip("+")[-10:]


def _find(state: AgentState, manage: dict) -> tuple[dict | None, dict, str | None]:
    """The booking to change, once the caller has shown it's theirs."""
    own = state.get("booking_id")
    number = manage.get("booking_number")
    if own and number in (None, own):
        return get_booking(own), manage, None
    if number is None or not manage.get("phone"):
        return None, manage, None   # still asking for them
    booking = get_booking(number)
    if booking and same_phone(booking["phone"], manage["phone"]):
        return booking, manage, None
    failures = manage.get("failures", 0) + 1
    if failures >= MAX_FAILED_LOOKUPS:
        return None, {"action": manage["action"], "failures": failures, "gave_up": True}, TOO_MANY
    return None, {"action": manage["action"], "failures": failures}, NOT_FOUND


def manage_booking(state: AgentState) -> AgentState:
    manage = state.get("manage")
    if not manage or manage.get("gave_up") or manage.get("kept"):
        return {}
    booking, manage, issue = _find(state, manage)
    if booking is None:
        return {"manage": manage, "booking_issue": issue or state.get("booking_issue")}

    # found: the reply can name it while asking for the new time
    manage = {**manage, "booking_number": booking["id"], "found": booking_card(booking["id"], booking)}
    own = booking["id"] == state.get("booking_id")
    if manage["action"] == "cancel":
        if not manage.get("confirmed"):   # read it back and ask first
            return {"manage": {**manage, "asked": True}}
        with metrics.timer("agent.manage_booking"):
            cancel_booking(booking["id"])
            send_booking_email({**booking, "booking_number": booking["id"]}, BIZ_CONFIG["business_name"],
                               OWNER_EMAIL, event="Booking Cancelled")
        update = {"manage": None, "booking_card": booking_card(booking["id"], booking, "cancelled")}
        if own:   # free to book again in this conversation
            update.update(booking_id=None, booking_data={})
        return update

    # reschedule: a new date or time, keeping the other one ("move it to 3pm")
    if not (manage.get("date") or manage.get("time")):
        return {"manage": manage}
    moved = {**booking, "date": manage.get("date") or booking["date"], "time": manage.get("time") or booking["time"]}
    day, at = parse_date(moved["date"]), parse_time(moved["time"])
    problem = slot_problem(day, at, now_local()) if day and at else "I didn't catch the new time."
    if problem or not reschedule_booking(booking["id"], moved["date"], moved["time"]):
        rest = {k: v for k, v in manage.items() if k not in ("date", "time")}
        return {"manage": rest, "booking_issue": problem or "That time is already booked."}
    with metrics.timer("agent.manage_booking"):
        send_booking_email({**moved, "booking_number": booking["id"]}, BIZ_CONFIG["business_name"],
                           OWNER_EMAIL, event="Booking Changed")
    update = {"manage": None, "booking_card": booking_card(booking["id"], moved, "changed")}
    if own:
        update["booking_data"] = {**(state.get("booking_data") or {}), "date": moved["date"], "time": moved["time"]}
    return update

