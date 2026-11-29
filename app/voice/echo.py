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


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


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


NO_ECHO = EchoFilter("")   # when the agent isn't speaking, everything heard is the caller
