"""
graph.py
LangGraph-based conversational agent for AutoStream.

Graph structure
───────────────
  user_input
      │
      ▼
  router_node  ──(greeting)──► greet_node ──► END
      │
      ├──(product_inquiry)──► rag_node ──► respond_node ──► END
      │
      └──(high_intent / collecting)──► lead_collection_node
                                              │
                                        (all fields?)
                                         yes │   no
                                             ▼   ▼
                                       capture  prompt_missing ──► END
                                          │
                                          ▼
                                       END
"""

import os
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from agent.rag_pipeline import retrieve_context
from tools.lead_capture import mock_lead_capture
from utils.intent import Intent, classify_intent


# ─────────────────────────────────────────────────────────────────────────────
# State schema
# ─────────────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # full conversation history
    intent: str                                # latest detected intent
    collecting_lead: bool                      # are we mid-collection?
    lead_name: str | None
    lead_email: str | None
    lead_platform: str | None
    lead_captured: bool                        # has mock_lead_capture fired?


def _default_state() -> AgentState:
    return {
        "messages": [],
        "intent": Intent.UNKNOWN,
        "collecting_lead": False,
        "lead_name": None,
        "lead_email": None,
        "lead_platform": None,
        "lead_captured": False,
    }


# ─────────────────────────────────────────────────────────────────────────────
# LLM
# ─────────────────────────────────────────────────────────────────────────────

def _build_llm():
    api_key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
    provider = os.environ.get("LLM_PROVIDER", "anthropic").lower()

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model="claude-haiku-4-5",
            temperature=0.3,
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.3,
            openai_api_key=os.environ.get("OPENAI_API_KEY"),
        )
    elif provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-flash",
            temperature=0.3,
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}")


_SYSTEM_PROMPT = """You are Aria, the friendly sales assistant for AutoStream — an AI-powered
video editing platform for content creators.

Guidelines:
- Be concise, warm, and professional.
- Only answer questions about AutoStream. Politely deflect unrelated topics.
- When product details are provided in [CONTEXT], use them exactly — do not invent numbers.
- If the user seems ready to sign up, express enthusiasm and guide them through sign-up steps.
- Never ask for personal information unless the user has clearly shown intent to subscribe.
- When collecting lead details, ask for ONE piece of information at a time.
- Confirm receipt of each detail before asking for the next.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Helper: extract field values from a reply using the LLM
# ─────────────────────────────────────────────────────────────────────────────

def _extract_field(llm, field: str, user_text: str) -> str | None:
    """Ask LLM to pull a specific field from an utterance. Returns None if absent."""
    extraction_prompt = (
        f"Extract the user's {field} from this message. "
        f"Reply with ONLY the {field} value, nothing else. "
        f"If it is not present, reply with exactly: NOT_FOUND\n\n"
        f"Message: {user_text}"
    )
    result = llm.invoke([HumanMessage(content=extraction_prompt)])
    value = result.content.strip()
    return None if value == "NOT_FOUND" or not value else value


# ─────────────────────────────────────────────────────────────────────────────
# Graph nodes
# ─────────────────────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> AgentState:
    """Classify intent of the latest human message."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    if last_human is None:
        return {**state, "intent": Intent.UNKNOWN}

    rough_intent = classify_intent(last_human.content)

    # If we're already collecting, stay in that branch regardless of keyword signal
    if state.get("collecting_lead") and not state.get("lead_captured"):
        rough_intent = Intent.HIGH_INTENT

    return {**state, "intent": str(rough_intent)}


def greet_node(state: AgentState) -> AgentState:
    """Respond to casual greetings."""
    llm = _build_llm()
    messages = [SystemMessage(content=_SYSTEM_PROMPT)] + state["messages"]
    reply = llm.invoke(messages)
    return {**state, "messages": state["messages"] + [reply]}


def rag_node(state: AgentState) -> AgentState:
    """Retrieve relevant knowledge base context and inject into messages."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    query = last_human.content if last_human else ""
    context = retrieve_context(query)

    # Inject context as a system-level note just before responding
    augmented_messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        SystemMessage(content=f"[CONTEXT – use this to answer the user]\n\n{context}"),
    ] + state["messages"]

    llm = _build_llm()
    reply = llm.invoke(augmented_messages)
    return {**state, "messages": state["messages"] + [reply]}


def lead_collection_node(state: AgentState) -> AgentState:
    """
    Collect name → email → platform one at a time, then fire the capture tool.
    """
    llm = _build_llm()
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), None
    )
    user_text = last_human.content if last_human else ""

    new_state = dict(state)
    new_state["collecting_lead"] = True

    # ── Try to fill in missing fields from the latest user message ──────────
    if not new_state["lead_name"]:
        extracted = _extract_field(llm, "full name", user_text)
        if extracted:
            new_state["lead_name"] = extracted

    if new_state["lead_name"] and not new_state["lead_email"]:
        extracted = _extract_field(llm, "email address", user_text)
        if extracted:
            new_state["lead_email"] = extracted

    if new_state["lead_name"] and new_state["lead_email"] and not new_state["lead_platform"]:
        extracted = _extract_field(llm, "creator platform (YouTube, Instagram, TikTok, etc.)", user_text)
        if extracted:
            new_state["lead_platform"] = extracted

    # ── All fields collected → fire the tool ────────────────────────────────
    if all([new_state["lead_name"], new_state["lead_email"], new_state["lead_platform"]]):
        lead_result = mock_lead_capture(
            name=new_state["lead_name"],
            email=new_state["lead_email"],
            platform=new_state["lead_platform"],
        )
        new_state["lead_captured"] = True
        confirmation_prompt = (
            f"The lead has been captured in our system (ID: {lead_result['lead_id']}). "
            f"Write a short, warm confirmation message to {new_state['lead_name']} "
            f"welcoming them to the AutoStream Pro plan and letting them know the team "
            f"will reach out at {new_state['lead_email']} within 24 hours."
        )
        messages_for_llm = [SystemMessage(content=_SYSTEM_PROMPT)] + new_state["messages"] + [
            SystemMessage(content=confirmation_prompt)
        ]
        reply = llm.invoke(messages_for_llm)
        new_state["messages"] = new_state["messages"] + [reply]
        return new_state

    # ── Ask for the next missing field ──────────────────────────────────────
    if not new_state["lead_name"]:
        ask = "I'd love to get you started! Could you share your full name?"
    elif not new_state["lead_email"]:
        ask = f"Thanks, {new_state['lead_name']}! What email address should we use for your account?"
    else:
        ask = "Almost there! Which platform do you primarily create content on — YouTube, Instagram, TikTok, or something else?"

    prompt_context = (
        f"Tell the user: '{ask}' — phrase it naturally and warmly in your own voice."
    )
    messages_for_llm = [SystemMessage(content=_SYSTEM_PROMPT)] + new_state["messages"] + [
        SystemMessage(content=prompt_context)
    ]
    reply = llm.invoke(messages_for_llm)
    new_state["messages"] = new_state["messages"] + [reply]
    return new_state


# ─────────────────────────────────────────────────────────────────────────────
# Routing functions
# ─────────────────────────────────────────────────────────────────────────────

def route_after_router(
    state: AgentState,
) -> Literal["greet_node", "rag_node", "lead_collection_node"]:
    intent = state.get("intent", Intent.UNKNOWN)
    collecting = state.get("collecting_lead", False)

    if collecting and not state.get("lead_captured"):
        return "lead_collection_node"
    if intent == Intent.HIGH_INTENT:
        return "lead_collection_node"
    if intent == Intent.PRODUCT_INQUIRY:
        return "rag_node"
    if intent == Intent.GREETING:
        return "greet_node"
    # Default: treat unknown as product inquiry for a graceful fallback
    return "rag_node"


# ─────────────────────────────────────────────────────────────────────────────
# Build the compiled graph
# ─────────────────────────────────────────────────────────────────────────────

def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("router_node", router_node)
    builder.add_node("greet_node", greet_node)
    builder.add_node("rag_node", rag_node)
    builder.add_node("lead_collection_node", lead_collection_node)

    builder.add_edge(START, "router_node")
    builder.add_conditional_edges("router_node", route_after_router)
    builder.add_edge("greet_node", END)
    builder.add_edge("rag_node", END)
    builder.add_edge("lead_collection_node", END)

    return builder.compile()
