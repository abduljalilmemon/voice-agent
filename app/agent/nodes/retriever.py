import logging

from app.agent.state import AgentState
from app.knowledge.retriever import retrieve

logger = logging.getLogger(__name__)

# the reply uses the knowledge base only for these intents
RETRIEVAL_INTENTS = {"FAQ", "BOOK", "COMPLAINT"}

def knowledge_retriever(state: AgentState) -> AgentState:
    """Look up the latest message in the knowledge base.

    Runs alongside the intent call, before the intent is known, so it looks up every message (a
    local query, ~0.1 s); the reply decides whether to use it. A failed lookup only means no context.
    """
    try:
        context = retrieve(state["messages"][-1].content)
    except Exception:
        logger.exception("Knowledge base lookup failed; replying without it")
        return {"context": ""}

    if context:
        logger.debug("Knowledge base: %d chars of context", len(context))
    else:
        logger.info("Knowledge base: no relevant context found")
    return {"context": context}
