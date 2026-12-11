"""Tell the caller's voice apart from the agent's own voice coming back through the microphone.

While the agent speaks, the mic stays open so the caller can interrupt. Without headphones it also
hears the agent from the speakers, and the browser's echo cancellation doesn't catch everything.
Echo repeats the agent's words, so anything heard that is made of the agent's own words is
ignored; an interruption is speech with words the agent didn't say.
"""
import re

# a short word like this is enough to interrupt, if the agent didn't just say it
INTERJECTIONS = {"stop", "wait", "hold", "sorry", "excuse", "hey", "no", "hang", "actually"}
MIN_NEW_WORDS = 2          # otherwise: this many words the agent didn't say
ECHO_SHARE = 0.7           # a transcript this much made of the agent's words is echo
TRAILING_ECHO_WORDS = 3    # the agent's words ending what the caller said: this many are echo


# The reply is written ("I\u2019m", "10\u202fAM", "30-45") but the echo is transcribed ("I'm", "10AM",
# "ten", "thirty to forty five"): both are reduced to the same words, so the agent's words are
# recognised however they're spelled. Spoken numbers up to 99 become digits.
UNITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
NUMBER_WORDS = {"zero": 0, **UNITS, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
                "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def words(text: str) -> list[str]:
    text = re.sub(r"[\u2018\u2019\u02bc`]", "'", text.lower())   # curly apostrophes
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)                  # "10am" -> "10 am"
    tokens = re.findall(r"[a-z0-9']+", text)
    result = []
    i = 0
    while i < len(tokens):
        word = tokens[i]
        if word in TENS:                                             # "forty five" / "forty-five" -> "45"
            number = TENS[word]
            if i + 1 < len(tokens) and tokens[i + 1] in UNITS:
                number += UNITS[tokens[i + 1]]
                i += 1
            result.append(str(number))
        else:
            result.append(str(NUMBER_WORDS[word]) if word in NUMBER_WORDS else word)
        i += 1
    return result


class EchoFilter:
    def __init__(self, agent_text: str):
        self.agent_words = set(words(agent_text))

    def new_words(self, heard: str) -> list[str]:
        """Words in what was heard that the agent didn't say."""
        return [w for w in words(heard) if w not in self.agent_words]

    def is_echo(self, heard: str) -> bool:
        heard_words = words(heard)
        if not heard_words:
            return False
        return 1 - len(self.new_words(heard)) / len(heard_words) >= ECHO_SHARE

    def is_interruption(self, heard: str) -> bool:
        new = self.new_words(heard)
        return len(new) >= MIN_NEW_WORDS or any(w in INTERJECTIONS for w in new)

    def callers_part(self, heard: str) -> str:
        """What the caller said in something heard while the agent spoke, or "" if it was echo.

        Deepgram often puts the agent's voice and the caller talking over it in one segment
        ("Sure, Ali Khan. Sorry, can we..."). Judged as a whole, the echo drowns a short
        interruption, so the echo before it is cut off: the result is the segment from the
        earliest word where the rest is an interruption and not mostly the agent's words.
        """
        tokens = heard.split()
        for i, token in enumerate(tokens):
            if not self.new_words(token):
                continue   # the agent's word: the caller hasn't started yet
            rest = " ".join(tokens[i:])
            new = self.new_words(rest)
            if any(w in INTERJECTIONS for w in new) or (len(new) >= MIN_NEW_WORDS and not self.is_echo(rest)):
                return " ".join(self._without_trailing_echo(tokens[i:]))
        return ""

    def _without_trailing_echo(self, tokens: list[str]) -> list[str]:
        """The agent's voice heard after the caller ("Saturday instead? Please provide your")
        is cut off too, when it's a run of TRAILING_ECHO_WORDS or more of the agent's words: a
        caller's own sentence rarely ends that way, but often ends on one or two ("can we")."""
        end, run = len(tokens), 0
        while end > 0 and not self.new_words(tokens[end - 1]):
            run += len(words(tokens[end - 1]))
            end -= 1
        return tokens[:end] if run >= TRAILING_ECHO_WORDS else tokens


NO_ECHO = EchoFilter("")   # when the agent isn't speaking, everything heard is the caller
