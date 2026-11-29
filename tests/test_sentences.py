import pytest

from app.voice.sentences import split_sentences


@pytest.mark.parametrize("reply, chunks", [
    ("We're open Monday to Saturday. We're closed on Sundays. Would you like to book?",
     ["We're open Monday to Saturday.", "We're closed on Sundays.", "Would you like to book?"]),
    # abbreviations and times don't end a sentence
    ("We're open from 9 a.m. to 7 p.m. on weekdays. Dr. Ayesha Khan does cleanings.",
     ["We're open from 9 a.m. to 7 p.m. on weekdays.", "Dr. Ayesha Khan does cleanings."]),
    # short pieces join the next one so speech isn't choppy
    ("Sure! Could I get your phone number, please?", ["Sure! Could I get your phone number, please?"]),
    ("Thanks, Ali. Your cleaning is booked for Friday at 10 AM.", ["Thanks, Ali. Your cleaning is booked for Friday at 10 AM."]),
    # a short last piece joins the previous chunk
    ("Teeth whitening costs PKR 8,000 at our clinic. Thanks!", ["Teeth whitening costs PKR 8,000 at our clinic. Thanks!"]),
    ("Hi!", ["Hi!"]),
    ("", []),
    ("No full stop at the end", ["No full stop at the end"]),
])
def test_split_sentences(reply, chunks):
    assert split_sentences(reply) == chunks


def test_nothing_is_lost_or_reordered():
    reply = ("Your cleaning is booked for Friday 27 November at 10 AM, Ali Khan. We'll call 03001234567 to confirm. "
             "Dr. Sara Malik will see you. Please arrive 10 minutes early! Anything else?")
    assert " ".join(split_sentences(reply)) == reply
