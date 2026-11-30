"""When the main Groq model is rate limited, the turn moves to the fallback model at once."""
import time

import groq
import httpx
import langchain_groq
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from app import llm as llm_module

LIMITED: set[str] = set()   # models that answer "429 too many requests"
CALLED: list[str] = []
CREATED: list[dict] = []   # the settings each model was made with


def _rate_limited():
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))
    return groq.RateLimitError("Rate limit reached", response=response, body=None)


class FakeGroq(BaseChatModel):
    """Stands in for ChatGroq: answers with its model name, or raises a real Groq rate-limit error."""
    model_name: str = ""

    def __init__(self, model, **kwargs):
        super().__init__(model_name=model)
        CREATED.append(kwargs)

    @property
    def _llm_type(self):
        return "fake-groq"

    def _answer(self):
        CALLED.append(self.model_name)
        if self.model_name in LIMITED:
            raise _rate_limited()
        return self.model_name

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._answer()))])

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda messages: schema(answer=self._answer()))


class Answer(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def fake_groq(monkeypatch):
    monkeypatch.setattr(langchain_groq, "ChatGroq", FakeGroq)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    LIMITED.clear()
    CALLED.clear()
    CREATED.clear()


def _ask(**kwargs):
    return llm_module.get_llm(**kwargs).invoke([HumanMessage(content="hi")])


def test_the_main_model_answers_when_it_can():
    assert _ask().content == "openai/gpt-oss-20b"
    assert CALLED == ["openai/gpt-oss-20b"]


def test_a_rate_limited_main_model_hands_the_turn_to_the_fallback_at_once():
    LIMITED.add("openai/gpt-oss-20b")
    started = time.perf_counter()
    assert _ask().content == "openai/gpt-oss-120b"
    assert time.perf_counter() - started < 0.5   # no backoff before trying the other model
    assert CALLED == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def test_structured_output_falls_back_too():
    # the understand step uses JSON-schema output: the fallback must give the same kind of object
    LIMITED.add("openai/gpt-oss-20b")
    assert _ask(schema=Answer) == Answer(answer="openai/gpt-oss-120b")


def test_other_errors_do_not_switch_models(monkeypatch):
    def broken(self, *args, **kwargs):
        CALLED.append(self.model_name)
        raise RuntimeError("network down")

    monkeypatch.setattr(FakeGroq, "_generate", broken)
    with pytest.raises(RuntimeError):
        _ask()
    assert "openai/gpt-oss-120b" not in CALLED


def test_the_fallback_can_be_turned_off(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)   # skip the backoff between retries
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "")
    LIMITED.add("openai/gpt-oss-20b")
    with pytest.raises(groq.RateLimitError):
        _ask()
    assert set(CALLED) == {"openai/gpt-oss-20b"}


def test_no_fallback_to_the_same_model(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-oss-120b")
    LIMITED.add("openai/gpt-oss-120b")
    with pytest.raises(groq.RateLimitError):
        _ask()
    assert set(CALLED) == {"openai/gpt-oss-120b"}


def test_when_both_are_limited_it_backs_off_and_retries_both(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    LIMITED.update({"openai/gpt-oss-20b", "openai/gpt-oss-120b"})
    with pytest.raises(groq.RateLimitError):
        _ask()
    assert CALLED == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"] * 3   # 3 attempts, each tries both


def test_the_groq_sdk_does_not_wait_out_rate_limits_itself():
    # with its default retries the SDK sat out a real rate limit for 15 s; the fallback answered in 1.2 s
    llm_module.get_llm()
    assert CREATED and all(kwargs.get("max_retries") == 0 for kwargs in CREATED)


def test_network_errors_are_still_retried(monkeypatch):
    attempts = []

    def flaky(self, *args, **kwargs):
        attempts.append(self.model_name)
        if len(attempts) == 1:
            raise groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    monkeypatch.setattr(FakeGroq, "_generate", flaky)
    assert _ask().content == "ok"
    assert attempts == ["openai/gpt-oss-20b", "openai/gpt-oss-20b"]
