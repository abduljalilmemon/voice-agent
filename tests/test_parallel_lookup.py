"""The knowledge lookup runs alongside the intent call instead of after it."""
import threading

import app.agent.nodes.retriever as retriever_node
import app.agent.nodes.understand as understand_node
from tests.fakes import understood


class WaitsForTheLookup:
    """An intent LLM that only answers once the knowledge lookup has started (or gives up)."""

    def __init__(self, lookup_started, result):
        self.lookup_started, self.result = lookup_started, result
        self.saw_lookup = None

    def invoke(self, messages):
        self.saw_lookup = self.lookup_started.wait(timeout=2)
        return self.result


def test_the_lookup_runs_while_the_intent_call_is_in_flight(fake_llms, agent, monkeypatch):
    fake_llms(turns=[], replies=["We're open 9 to 7."])
    lookup_started = threading.Event()
    intent_llm = WaitsForTheLookup(lookup_started, understood("FAQ"))
    monkeypatch.setattr(understand_node, "llm", intent_llm)
    monkeypatch.setattr(retriever_node, "retrieve", lambda query: lookup_started.set() or "Hours: 9 to 7")
    agent("what are your hours?")
    assert intent_llm.saw_lookup   # one after the other, the intent call would have waited in vain


def test_a_reply_that_needs_no_knowledge_doesnt_get_it(fake_llms, agent, monkeypatch):
    fakes = fake_llms(turns=[understood("GREETING")], replies=["Hello!"])
    monkeypatch.setattr(retriever_node, "retrieve", lambda query: "Teeth whitening: PKR 8,000")
    agent("hi there")
    assert "PKR 8,000" not in fakes["responder"].calls[0][0].content


def test_a_faq_reply_gets_the_knowledge(fake_llms, agent, monkeypatch):
    fakes = fake_llms(turns=[understood("FAQ")], replies=["It's PKR 8,000."])
    monkeypatch.setattr(retriever_node, "retrieve", lambda query: "Teeth whitening: PKR 8,000")
    agent("how much is whitening?")
    assert "PKR 8,000" in fakes["responder"].calls[0][0].content


def test_a_failed_lookup_doesnt_fail_the_turn(fake_llms, agent, monkeypatch):
    fake_llms(turns=[understood("GREETING")], replies=["Hello!"])

    def broken(query):
        raise RuntimeError("chroma missing")

    monkeypatch.setattr(retriever_node, "retrieve", broken)
    assert agent("hi")["messages"][-1].content == "Hello!"
