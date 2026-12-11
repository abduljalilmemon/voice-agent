import pytest

from app.voice.echo import NO_ECHO, EchoFilter

AGENT = "Your appointment is booked for Friday 4 December at 10 AM. We'll call you at 03001234567 to confirm."
echo = EchoFilter(AGENT)


@pytest.mark.parametrize("heard", [
    "Your appointment is booked for Friday",
    "booked for Friday 4 December at 10 AM",
    "we'll call you to confirm",
    "We'll call you at 03001234567.",
])
def test_the_agents_own_words_are_echo_not_an_interruption(heard):
    assert echo.is_echo(heard)
    assert not echo.is_interruption(heard)


@pytest.mark.parametrize("heard", [
    "Sorry, can we make it Saturday instead?",
    "wait",                                    # an interjection on its own
    "Actually make it Monday",
    "No no",
])
def test_the_callers_words_are_an_interruption(heard):
    assert echo.is_interruption(heard)
    assert not echo.is_echo(heard)


def test_one_stray_new_word_is_not_enough():
    assert not echo.is_interruption("booked for Friday um")   # one new filler word


def test_echo_with_the_caller_talking_over_it_is_an_interruption():
    assert echo.is_interruption("booked for Friday sorry can we make it Saturday")


def test_when_the_agent_is_silent_everything_is_the_caller():
    assert not NO_ECHO.is_echo("booked for Friday")
    assert NO_ECHO.is_interruption("booked for Friday")


def test_empty_text_is_neither():
    assert not echo.is_echo("") and not echo.is_interruption("")


def test_echo_matches_however_the_reply_was_written():
    # the LLM writes curly apostrophes and a narrow space before AM; Deepgram hears "I'm" and "10AM"
    echo = EchoFilter("I’m sorry, but 10 am this Friday is already booked.")
    assert echo.new_words("I'm sorry, but 10AM this Friday.") == []
    assert not echo.is_interruption("I'm sorry, but ten this Friday")


def test_spoken_numbers_count_as_the_digits_the_agent_wrote():
    assert EchoFilter("Your cleaning is at 10 AM").new_words("your cleaning is at ten am") == []


@pytest.mark.parametrize("written, heard", [
    ("A cleaning usually takes 30–45 minutes.", "thirty to forty five minutes."),   # seen in a real check
    ("A cleaning usually takes 30-45 minutes.", "takes thirty to forty-five minutes"),
    ("Whitening costs 15,000 rupees.", "whitening costs fifteen"),
    ("We have 2 dentists and 20 staff.", "two dentists and twenty staff"),
    ("Arrive 15 minutes early.", "arrive fifteen minutes early"),
])
def test_numbers_above_twelve_are_echo_too(written, heard):
    echo = EchoFilter(written)
    assert not echo.is_interruption(heard)
    assert echo.is_echo(heard)


def test_compound_numbers_are_one_number():
    # "forty five" is 45, not 40 and 5: the caller saying "forty five" isn't echo of an agent that said "5"
    assert EchoFilter("Bring 5 forms").new_words("forty five") == ["45"]


def test_a_caller_correcting_a_number_still_interrupts():
    echo = EchoFilter("Your appointment is at 10 AM on the 14th.")
    assert echo.is_interruption("no, make it the twentieth")
    assert echo.is_interruption("sorry, I said thirty one")


# Seen in real checks: Deepgram put the agent's voice and the caller's interruption in one segment.
@pytest.mark.parametrize("agent, heard, caller", [
    ("Sure, Ali Khan. Could you please provide your phone number so we can complete the booking?",
     "Sure. Ali Khan. Sorry. Can we", "Sorry. Can we"),
    ("Could you please share your phone number so we can finalize the booking?",
     "Could you please share your phone number so we can finalize the booking?... Saturday instead?",
     "Saturday instead?"),
])
def test_an_interruption_inside_a_segment_of_echo_is_the_callers(agent, heard, caller):
    assert EchoFilter(agent).is_echo(heard)              # judged as a whole it looks like echo
    assert EchoFilter(agent).callers_part(heard) == caller


def test_a_misheard_word_in_the_echo_does_not_hide_the_caller_after_it():
    agent = "Could you please share your phone number so we can finalize the booking?"
    heard = "Could you please shore your phone number so we can finalize the booking? Saturday instead"
    assert EchoFilter(agent).callers_part(heard) == "Saturday instead"


@pytest.mark.parametrize("heard", [
    "Your appointment is booked for Friday",
    "Your appointment I'll call you to confirm",         # one misheard word
    "booked for Friday um",
    "",
])
def test_echo_has_no_callers_part(heard):
    assert echo.callers_part(heard) == ""


def test_without_echo_the_whole_interruption_is_the_callers():
    assert echo.callers_part("Sorry, can we make it Saturday instead?") == "Sorry, can we make it Saturday instead?"


# Seen in real checks: the agent's voice went on for a moment after the caller had spoken.
@pytest.mark.parametrize("agent, heard, caller", [
    ("Sure, Ali Khan. Could you please provide your phone number so we can finalize the booking?",
     "I'll Can we make it Saturday instead?... Provide your phone number", "I'll Can we make it Saturday instead?..."),
    ("Could you please provide your phone number so we can finalize the booking?",
     "Sorry. Can we make it Saturday... Please provide your", "Sorry. Can we make it Saturday..."),
])
def test_the_agents_voice_after_the_caller_is_cut_off(agent, heard, caller):
    assert EchoFilter(agent).callers_part(heard) == caller


def test_a_caller_ending_on_one_or_two_of_the_agents_words_keeps_them():
    agent = "Your cleaning is at 10 AM on Friday."
    assert EchoFilter(agent).callers_part("sorry, make it Saturday at 10") == "sorry, make it Saturday at 10"
