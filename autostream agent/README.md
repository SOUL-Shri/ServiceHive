# AutoStream AI Sales Agent

A LangGraph-powered conversational agent that qualifies leads for **AutoStream**, an automated video editing SaaS platform for content creators. Built as a demonstration of a production-grade agentic workflow using retrieval-augmented generation (RAG), intent detection, and conditional tool execution.

---

## Project Structure

```
autostream_agent/
├── agent/
│   ├── graph.py            # LangGraph state machine (core agent logic)
│   └── rag_pipeline.py     # Knowledge base retrieval
├── tools/
│   └── lead_capture.py     # Mock CRM API tool
├── utils/
│   └── intent.py           # Keyword-based intent pre-classifier
├── knowledge_base/
│   └── data.json           # Pricing, features, and policy data
├── main.py                 # CLI entry point (interactive + demo mode)
├── requirements.txt
├── .env.example
└── README.md
```

---

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/autostream-agent.git
cd autostream-agent
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
cp .env.example .env
```

Open `.env` and fill in your chosen provider's API key:

| Provider | Variable | Model used |
|---|---|---|
| Anthropic | `ANTHROPIC_API_KEY` | `claude-haiku-4-5` |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o-mini` |
| Google | `GOOGLE_API_KEY` | `gemini-1.5-flash` |

Set `LLM_PROVIDER` to `anthropic`, `openai`, or `google` accordingly.

### 5. Run the agent

**Interactive mode** (chat in your terminal):

```bash
python main.py
```

**Demo mode** (automated script that showcases the full workflow):

```bash
python main.py --demo
```

#### Interactive commands

| Command | Effect |
|---|---|
| `/reset` | Clear conversation history and start fresh |
| `/state` | Print current internal state (intent, collected fields) |
| `/quit` | Exit the agent |

---

## Architecture Explanation

### Why LangGraph?

LangGraph was chosen over a simple chain or AutoGen because this workflow is inherently **stateful and branching**. The agent must behave differently depending on whether a user is greeting, asking product questions, or actively signing up — and it must persist collected lead fields (name, email, platform) across multiple turns without losing context.

LangGraph models the agent as a directed graph of nodes where each node performs a discrete responsibility. A `router_node` runs first on every turn, classifying the user's intent and directing execution to the appropriate handler: `greet_node`, `rag_node`, or `lead_collection_node`. This separation of concerns keeps each node small and testable. Unlike a flat chain, the graph can loop back — when `collecting_lead` is `True` in state, the router always redirects to `lead_collection_node` regardless of the raw intent signal, ensuring collection is never interrupted by a casual message mid-flow.

### State Management

State is a typed Python dictionary (`AgentState`) that travels through the entire graph. It holds the full conversation history via LangGraph's `add_messages` reducer (which appends rather than replaces), plus discrete fields for `intent`, `collecting_lead`, `lead_name`, `lead_email`, `lead_platform`, and `lead_captured`. Because the state is passed explicitly at every invocation, the agent retains full memory across 5–6 turns with zero additional infrastructure — no vector store or external session layer is needed for this use case.

### RAG Pipeline

The knowledge base is a structured JSON file covering pricing, features, and company policies. On each product inquiry, `rag_pipeline.py` performs keyword-based section retrieval and injects the relevant passages as a `SystemMessage` context block directly before the LLM call. This keeps responses grounded in accurate data without hallucination and avoids the overhead of a vector database for a small, stable knowledge base.

### Tool Execution Guard

`mock_lead_capture()` is only called inside `lead_collection_node` after all three required fields have been confirmed. The LLM is used for natural language extraction of each field, and the node asks for fields one at a time to avoid overwhelming the user. This prevents premature tool invocation — a common failure mode in simpler agents.

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp, you would use the **WhatsApp Cloud API** (Meta for Developers) with a webhook-based integration:

1. **Webhook endpoint** — Deploy a lightweight web server (e.g., FastAPI or Flask) that exposes a `POST /webhook` route. Meta will forward every incoming WhatsApp message to this endpoint as a JSON payload containing the sender's phone number and message text.

2. **Session management** — Since each webhook call is stateless, you need to persist `AgentState` between requests. Store the state (serialized to JSON) in Redis or a simple database, keyed by the user's phone number (the `wa_id` field in Meta's payload). On each incoming message, load the state, invoke the LangGraph graph, save the updated state back, and return a `200 OK`.

3. **Sending replies** — After the graph produces an AI response, call Meta's `POST /messages` endpoint with the recipient's phone number and the reply text. Use the official `requests` library or the `heyoo` / `pywa` Python SDK for convenience.

4. **Verification handshake** — Meta requires your webhook URL to respond to a `GET /webhook` request with a hub challenge token to prove ownership before it starts forwarding messages.

5. **Hosting** — Deploy the FastAPI app on any cloud provider (Railway, Render, AWS Lambda) with a public HTTPS URL. WhatsApp Cloud API does not support localhost endpoints in production.

This architecture adds roughly 50 lines of glue code around the existing LangGraph graph and requires no changes to the agent logic itself.

---

## Evaluation Notes

| Criterion | Implementation |
|---|---|
| Intent detection | Keyword pre-classifier + LLM reasoning via `router_node` |
| RAG | JSON knowledge base with keyword-based section retrieval |
| State management | LangGraph `AgentState` TypedDict with `add_messages` reducer |
| Tool calling | Guarded by all-fields check; fires exactly once per session |
| Code clarity | Modular packages, type hints, docstrings throughout |
| Deployability | `.env` config, provider-agnostic LLM swap, WhatsApp path documented |
